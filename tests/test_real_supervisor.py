"""A whole real incident: seeded topology, real fault, real fix by process restart."""

import pytest
pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`

import json
import time
import urllib.error
import urllib.request

from oncall.real.supervisor import Sandbox
from oncall.sim.generator import GenConfig
from oncall.sim.health import Status, health

CFG = GenConfig(n_services=5, n_noise=3)


def status(sb, name):
    try:
        with urllib.request.urlopen(sb.url(name) + "/api", timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_real_world_matches_the_spec_and_the_fix_works(tmp_path):
    for seed in (1, 2, 3, 4):                                # covers both fault kinds
        with Sandbox(seed, CFG, tmp_path / str(seed)) as sb:
            inc, spec = sb.incident, health(sb.world)
            # reality agrees with the spec: exactly the broken services fail for real
            for name, st in spec.items():
                assert (status(sb, name) == 200) == (st == Status.OK), (seed, name, st)
            # fix through the same action path the agent will use
            fix = (sb.edit_config(inc.root_service, inc.key, inc.good_value) if inc.kind == "bad_config"
                   else sb.rollback(inc.root_service, inc.good_value))
            assert fix.startswith("ok")
            assert wait_for(lambda: all(status(sb, n) == 200 for n in sb.world.services))
            assert sb.world.events[-1].service == inc.root_service    # change is in history


def test_users_generate_real_traffic(tmp_path):
    with Sandbox(1, CFG, tmp_path) as sb:
        time.sleep(1.5)
        m = json.loads(urllib.request.urlopen(sb.url("frontend") + "/metrics").read())
        assert m["requests"] >= 8
        assert m["error_rate"] == 100.0                       # seed 1's fault breaks frontend's path


def test_services_die_when_the_supervisor_is_killed(tmp_path):
    """A killed tool server must not leave orphan service processes behind."""
    import os
    import signal
    import subprocess
    import sys
    code = ("import time; from oncall.real.supervisor import Sandbox; from oncall.sim.generator import GenConfig;"
            f"sb = Sandbox(1, GenConfig(n_services=5), {str(tmp_path)!r}).start();"
            "print(' '.join(str(p.pid) for p in sb.procs.values()), flush=True); time.sleep(60)")
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pids = [int(x) for x in parent.stdout.readline().split()]
    assert len(pids) == 5
    parent.send_signal(signal.SIGKILL)                      # no cleanup code gets to run
    parent.wait()
    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    assert wait_for(lambda: not any(alive(p) for p in pids), timeout=5)
