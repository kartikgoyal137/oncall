"""M0: an incident solved by hand, using only agent-visible tools."""

from oncall.sim.actions import edit_config
from oncall.sim.health import Status, health
from oncall.sim.logs import get_logs
from oncall.sim.tools import describe, get_alerts, get_history


def test_handsolve_bad_config_push(chain_world):
    # incident: someone pushes a bad timeout to payments
    edit_config(chain_world, "payments", "timeout_ms", 20)

    # 1. three alerts, all identical
    assert len(get_alerts(chain_world).splitlines()) == 3
    # 2. follow the blame chain downstream
    assert "upstream checkout" in get_logs(chain_world, "frontend")
    assert "upstream payments" in get_logs(chain_world, "checkout")
    assert "upstream" not in get_logs(chain_world, "payments")     # blames nobody: suspect
    assert "deadline exceeded after 20ms" in get_logs(chain_world, "payments")
    # 3. what changed there?
    assert "timeout_ms: 2000 -> 20" in get_history(chain_world, "payments")
    assert "timeout_ms=20" in describe(chain_world, "payments")
    # 4. fix and verify
    assert edit_config(chain_world, "payments", "timeout_ms", 2000).startswith("ok")
    assert get_alerts(chain_world) == "no alerts firing"
    assert set(health(chain_world).values()) == {Status.OK}
