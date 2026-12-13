"""Real processes, real HTTP, real timeouts. Slower than the sim tests (a few seconds)."""

import pytest
pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def chain(tmp_path):
    """Start frontend -> checkout -> payments as three processes. Yields a launcher."""
    procs = []

    def launch(overrides: dict[str, dict] | None = None) -> dict[str, dict]:
        overrides = overrides or {}
        names = ["payments", "checkout", "frontend"]            # leaf first, so deps are up
        cfgs = {}
        for i, name in enumerate(names):
            port = free_port()
            deps = {names[i - 1]: f"http://127.0.0.1:{cfgs[names[i - 1]]['port']}"} if i else {}
            cfg = {"name": name, "version": "v1.0.0", "timeout_ms": 2000, "deps": deps,
                   "port": port, "log_file": str(tmp_path / f"{name}.log"), **overrides.get(name, {})}
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(cfg))
            procs.append(subprocess.Popen([sys.executable, "-m", "oncall.real.service", str(path)]))
            cfgs[name] = cfg
            for _ in range(100):                                # wait until it accepts connections
                try:
                    get(f"http://127.0.0.1:{port}/healthz", timeout=0.2)
                    break
                except OSError:
                    time.sleep(0.05)
        return cfgs

    yield launch
    for p in procs:
        p.terminate()
        p.wait(timeout=5)


def url(cfgs, name, path):
    return f"http://127.0.0.1:{cfgs[name]['port']}{path}"


def test_healthy_chain_serves_requests(chain):
    cfgs = chain()
    codes = [get(url(cfgs, "frontend", "/api"))[0] for _ in range(10)]
    assert codes == [200] * 10
    assert get(url(cfgs, "frontend", "/metrics"))[1]["error_rate"] == 0.0


def test_tiny_timeout_at_the_bottom_cascades_for_real(chain, tmp_path):
    cfgs = chain({"payments": {"timeout_ms": 20}})               # backend I/O takes 30-80 ms
    codes = [get(url(cfgs, name, "/api"))[0] for name in ("payments", "checkout", "frontend")]
    assert codes == [503, 503, 503]
    assert "deadline exceeded calling db after 20ms" in (tmp_path / "payments.log").read_text()
    assert "upstream payments returned 503" in (tmp_path / "checkout.log").read_text()
    assert "upstream checkout returned 503" in (tmp_path / "frontend.log").read_text()
    assert get(url(cfgs, "checkout", "/metrics"))[1]["error_rate"] == 100.0


def test_defective_build_raises_a_real_stack_trace(chain, tmp_path):
    cfgs = chain({"checkout": {"version": "v1.0.1", "defect": "null_field"}})
    assert get(url(cfgs, "frontend", "/api"))[0] == 503
    log = (tmp_path / "checkout.log").read_text()
    assert "unhandled exception in request handler (build v1.0.1)" in log
    assert "Traceback (most recent call last)" in log and "KeyError: 'cart'" in log
    assert get(url(cfgs, "payments", "/api"))[0] == 200           # failures flow to callers only
