"""One real microservice: an HTTP server that does real work and makes real calls.

Run as its own process:  python -m oncall.real.service <config.json>

Physics (all real, none simulated):
- Every request does backend I/O (30-80 ms) under a deadline of `timeout_ms`.
  A tiny timeout makes that deadline expire for real.
- It then calls each dependency over HTTP with the same deadline. A failing or
  slow dependency makes this service fail too: cascades happen on their own.
- A defective build raises a real exception with a real stack trace.
- Logs go to a file in a normal log format; counters are served at /metrics.

Visible config (what tools may show): name, version, timeout_ms, deps.
Hidden (never shown): `defect`, the bug baked into this build.
"""

import json
import logging
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from oncall.real.app import load_handler

BACKEND_LATENCY_MS = (30, 80)   # healthy timeouts are 1000+ ms; faulty ones are below 30
WINDOW_S = 10                   # sliding metrics window; episodes compress time, so 10 s, not minutes


class DeadlineExceeded(Exception):
    pass


def backend_io(timeout_ms: int) -> None:
    """Pretend database call: real time passes, and the deadline is enforced for real."""
    latency = random.uniform(*BACKEND_LATENCY_MS)
    if latency > timeout_ms:
        time.sleep(timeout_ms / 1000)
        raise DeadlineExceeded(f"deadline exceeded calling db after {timeout_ms}ms")
    time.sleep(latency / 1000)


class Metrics:
    """Requests and errors over a sliding window. Thread-safe: the server is threaded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: deque[tuple[float, bool, float]] = deque()   # (time, ok, latency_ms)

    def record(self, ok: bool, latency_ms: float) -> None:
        with self._lock:
            self._events.append((time.time(), ok, latency_ms))

    def snapshot(self) -> dict:
        cutoff = time.time() - WINDOW_S
        with self._lock:
            while self._events and self._events[0][0] < cutoff:
                self._events.popleft()
            events = list(self._events)
        if not events:
            return {"requests": 0, "error_rate": 0.0, "p99_latency_ms": 0.0}
        lat = sorted(e[2] for e in events)
        errors = sum(1 for e in events if not e[1])
        return {"requests": len(events), "error_rate": round(100 * errors / len(events), 1),
                "p99_latency_ms": round(lat[min(len(lat) - 1, int(0.99 * len(lat)))], 0)}


def make_handler(cfg: dict, log: logging.Logger, metrics: Metrics):
    # The build's code is chosen once at startup. Its lines show up in stack traces,
    # so the frames an agent sees must look like ordinary application code: no hint
    # of the hidden defect flag (an earlier version leaked it through the traceback).
    app = load_handler(cfg.get("defect"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # silence the default stderr access log
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/metrics":
                return self._send(200, metrics.snapshot())
            if self.path == "/healthz":                 # process is up (says nothing about correctness)
                return self._send(200, {"status": "up"})
            if self.path != "/api":
                return self._send(404, {"error": "not found"})

            start, timeout_ms = time.time(), cfg["timeout_ms"]
            try:
                backend_io(timeout_ms)
                for dep, url in sorted(cfg["deps"].items()):
                    try:
                        with urllib.request.urlopen(f"{url}/api", timeout=timeout_ms / 1000) as r:
                            r.read()
                    except urllib.error.HTTPError as e:
                        raise RuntimeError(f"upstream {dep} returned {e.code}") from None
                    except (urllib.error.URLError, TimeoutError, OSError) as e:
                        raise RuntimeError(f"request to {dep} failed: {getattr(e, 'reason', e)}") from None
                body = app.handle({"user": "u1"})
            except DeadlineExceeded as e:
                log.error("request cancelled: %s", e)
                return self._finish(start, 503, {"error": str(e)})
            except RuntimeError as e:
                log.error("%s", e)
                return self._finish(start, 503, {"error": str(e)})
            except Exception:
                log.exception("unhandled exception in request handler (build %s)", cfg["version"])
                return self._finish(start, 500, {"error": "internal error"})
            return self._finish(start, 200, body)

        def _finish(self, start: float, code: int, body: dict) -> None:
            metrics.record(code == 200, (time.time() - start) * 1000)
            self._send(code, body)

    return Handler


def main(config_path: str) -> None:
    cfg = json.load(open(config_path))
    log = logging.getLogger(cfg["name"])
    handler = logging.FileHandler(cfg["log_file"])
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    server = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), make_handler(cfg, log, Metrics()))
    log.info("starting %s version %s on port %d", cfg["name"], cfg["version"], cfg["port"])
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1])
