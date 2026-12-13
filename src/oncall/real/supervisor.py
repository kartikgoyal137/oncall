"""Runs one real incident: spec (sim World) + running processes + simulated users.

Control plane: a sim `World` from the same generator and seed as the simulator.
               Every change (fault, agent action) is applied to it through
               oncall.sim.actions, so validation, history and the audit trail
               are identical to the sim.
Data plane:    one OS process per service (oncall.real.service). After any
               change to the spec, the affected process is RESTARTED with its
               new config, like a real deploy.
Users:         a background thread sends steady traffic to frontend, so
               metrics and logs reflect real load.
"""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

from oncall.sim import actions
from oncall.sim.generator import GenConfig
from oncall.sim.tasks import make_task

USER_RPS = 10            # simulated user traffic against frontend
START_TIMEOUT_S = 10


def _die_with_parent() -> None:
    """Runs in each service process before exec: the kernel kills it if the supervisor
    dies for any reason (crash, SIGKILL at rollout teardown). Linux only."""
    import ctypes
    import signal
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)    # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Sandbox:
    def __init__(self, seed: int, cfg: GenConfig, workdir: Path, settle_s: float = 0.0):
        # settle_s: "bake time" after every successful change, right or wrong, before the
        # action returns. Fixed duration and identical text, so it never reveals whether
        # a fix worked (waiting "until healthy" would, through timing). 0 = raw lag.
        self.settle_s = settle_s
        self.cfg = replace(cfg, real_physics=True)      # faults must truly break running services
        self.world, self.incident = make_task(seed, self.cfg)
        self.start_t = self.world.clock                 # handoff point for collateral accounting
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ports = {name: _free_port() for name in self.world.services}
        self.procs: dict[str, subprocess.Popen] = {}
        self._users_stop = threading.Event()
        self._users: threading.Thread | None = None

    # ---- spec -> process config ----
    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.ports[name]}"

    def log_file(self, name: str) -> Path:
        return self.dir / f"{name}.log"

    def _process_config(self, name: str) -> dict:
        svc = self.world.services[name]
        return {
            "name": name,
            "version": svc.version,
            "timeout_ms": svc.config["timeout_ms"],
            "deps": {d: self.url(d) for d in svc.deps},
            "port": self.ports[name],
            "log_file": str(self.log_file(name)),
            # hidden truth: the bug baked into this build. Never exposed by tools.
            "defect": "null_field" if svc.version in svc.bad_versions else None,
        }

    # ---- process lifecycle ----
    def _spawn(self, name: str) -> None:
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps(self._process_config(name)))
        self.procs[name] = subprocess.Popen(
            [sys.executable, "-m", "oncall.real.service", str(path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=_die_with_parent)
        deadline = time.time() + START_TIMEOUT_S
        while time.time() < deadline:
            try:
                urllib.request.urlopen(self.url(name) + "/healthz", timeout=0.2).read()
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError(f"service {name} did not start")       # environment bug: fail loudly

    def _stop(self, name: str) -> None:
        p = self.procs.pop(name, None)
        if p:
            p.terminate()
            p.wait(timeout=5)

    def restart(self, name: str) -> None:
        """A real deploy: stop the old process, start the new config on the same port."""
        self._stop(name)
        self._spawn(name)

    def start(self) -> "Sandbox":
        # deps before callers: the generator only lets a service call services after it
        for name in reversed(list(self.world.services)):
            self._spawn(name)
        self._users = threading.Thread(target=self._user_traffic, daemon=True)
        self._users.start()
        return self

    def stop(self) -> None:
        self._users_stop.set()
        for name in list(self.procs):
            self._stop(name)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _one_user_request(self) -> None:
        try:
            urllib.request.urlopen(self.url("frontend") + "/api", timeout=5).read()
        except OSError:
            pass                                       # users see errors; metrics record them

    def _user_traffic(self) -> None:
        # OPEN-loop load: a request starts every 1/USER_RPS seconds whether or not earlier
        # ones finished, like independent real users. (Waiting for each response first is
        # closed-loop load: throughput collapses with latency and hides slow incidents.)
        while not self._users_stop.is_set():
            threading.Thread(target=self._one_user_request, daemon=True).start()
            self._users_stop.wait(1 / USER_RPS)

    # ---- agent actions: change the spec, then reconcile ----
    def _apply(self, service: str, out: str) -> str:
        if out.startswith("ok"):
            self.restart(service)
            if self.settle_s:
                time.sleep(self.settle_s)
        return out

    def edit_config(self, service: str, key: str, value) -> str:
        return self._apply(service, actions.edit_config(self.world, service, key, value))

    def rollback(self, service: str, version: str) -> str:
        return self._apply(service, actions.rollback(self.world, service, version))
