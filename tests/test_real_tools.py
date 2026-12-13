"""The 7 tools against a running sandbox: same interface, real answers."""

import pytest
pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`

import time

from oncall.real.supervisor import Sandbox
from oncall.real.tools import RealTools
from oncall.sim.agent_tools import AGENT_TOOLS
from oncall.sim.generator import GenConfig
from oncall.sim.health import Status, health

CFG = GenConfig(n_services=5, n_noise=3)


def test_same_tool_names_as_the_sim():
    sb = Sandbox(1, CFG, "/tmp/unused-sb")                          # not started: names only
    assert set(RealTools(sb).tools) == set(AGENT_TOOLS)


def test_real_alerts_metrics_and_logs(tmp_path):
    with Sandbox(1, CFG, tmp_path) as sb:                           # seed 1: bad deploy at cart
        t = RealTools(sb)
        time.sleep(2.0)                                              # let user traffic flow
        spec = health(sb.world)
        alerts = t.call("get_alerts")
        for name, st in spec.items():
            assert (f"ALERT {name}:" in alerts) == (st != Status.OK), (name, alerts)
        root = sb.incident.root_service
        assert "error_rate: 100.0%" in t.call("get_metrics", service=root)
        logs = t.call("get_logs", service=root)
        assert f"(build {sb.incident.bad_value})" in logs and "Traceback" in logs
        # hidden machinery never leaks, including through source lines quoted in tracebacks
        for secret in ("null_field", "defect", "load_handler", "never set", "bad_versions"):
            assert secret not in alerts + logs, secret


def test_edge_scope_and_fix_clears_alerts_after_the_window(tmp_path):
    from dataclasses import replace
    with Sandbox(2, replace(CFG, alert_scope="edge"), tmp_path) as sb:   # seed 2: bad config
        t = RealTools(sb)
        time.sleep(2.0)
        assert t.call("get_alerts") == "ALERT frontend: elevated 5xx error rate"
        inc = sb.incident
        assert t.call("edit_config", service=inc.root_service, key=inc.key, value=inc.good_value).startswith("ok")
        assert t.call("get_alerts") != "no alerts firing"            # real: old errors still in window
        end = time.time() + 15
        while time.time() < end and t.call("get_alerts") != "no alerts firing":
            time.sleep(0.5)
        assert t.call("get_alerts") == "no alerts firing"            # clears within the 10 s window


def test_settle_time_makes_the_fix_visible_and_is_the_same_for_wrong_fixes(tmp_path):
    from oncall.sim.generator import GenConfig as G
    with Sandbox(2, G(n_services=5, n_noise=3), tmp_path / "a", settle_s=12) as sb:
        time.sleep(2)
        inc, t = sb.incident, RealTools(sb)
        t0 = time.time()
        assert t.call("edit_config", service=inc.root_service, key=inc.key, value=inc.good_value).startswith("ok")
        right = time.time() - t0
        assert t.call("get_alerts") == "no alerts firing"          # first look after a correct fix: clear
    with Sandbox(2, G(n_services=5, n_noise=3), tmp_path / "b", settle_s=12) as sb:
        time.sleep(2)
        other = next(n for n in sorted(sb.world.services) if n != sb.incident.root_service)
        t0 = time.time()
        sb.edit_config(other, "timeout_ms", sb.world.services[other].config["timeout_ms"] + 100)
        wrong = time.time() - t0
    assert abs(right - wrong) < 1.5                                 # timing does not reveal correctness
