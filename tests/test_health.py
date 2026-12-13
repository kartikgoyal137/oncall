import pytest

from oncall.sim.health import Status, health


def test_healthy_world_is_all_ok(chain_world):
    assert set(health(chain_world).values()) == {Status.OK}


def test_bottom_fault_cascades_up(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    assert health(chain_world) == {
        "payments": Status.FAULTY,
        "checkout": Status.DEGRADED,
        "frontend": Status.DEGRADED,
    }


def test_top_fault_does_not_cascade_down(chain_world):
    chain_world.services["frontend"].version = "v2"
    h = health(chain_world)
    assert h["frontend"] == Status.FAULTY
    assert h["checkout"] == h["payments"] == Status.OK


def test_own_fault_wins_over_inherited(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    chain_world.services["checkout"].version = "v2"
    h = health(chain_world)
    assert h["checkout"] == Status.FAULTY       # not DEGRADED: it needs its own fix
    assert h["frontend"] == Status.DEGRADED


def test_cycle_fails_loudly(chain_world):
    chain_world.services["payments"].deps = ["frontend"]
    with pytest.raises(ValueError, match="cycle"):
        health(chain_world)
