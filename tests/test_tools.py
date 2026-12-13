from oncall.sim.tools import describe, get_alerts, get_history
from oncall.sim.world import Event


def test_no_alerts_when_healthy(chain_world):
    assert get_alerts(chain_world) == "no alerts firing"


def test_root_cause_and_victims_alert_identically(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    lines = get_alerts(chain_world).splitlines()
    assert len(lines) == 3
    assert {line.split(":", 1)[1] for line in lines} == {" elevated 5xx error rate"}


def test_describe_shows_visible_fields(chain_world):
    out = describe(chain_world, "checkout")
    assert "version: v1" in out and "depends on: payments" in out
    assert "timeout_ms=2000" in out


def test_unknown_service_is_an_error_string_not_exception(chain_world):
    assert describe(chain_world, "nope").startswith("error: unknown service")


def test_history_newest_first_and_filtered(chain_world):
    chain_world.events = [
        Event(1, "checkout", "deploy", "v0", "v1"),
        Event(2, "payments", "config", 2000, 20, key="timeout_ms"),
    ]
    assert get_history(chain_world).splitlines()[0].startswith("t=2 payments")
    assert "payments" not in get_history(chain_world, "checkout")


def test_tools_never_leak_hidden_truth(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    outputs = [get_alerts(chain_world), get_history(chain_world)]
    outputs += [describe(chain_world, s) for s in chain_world.services]
    text = "\n".join(outputs).lower()
    for secret in ["500", "10000", "10_000", "faulty", "degraded", "bad", "limit"]:
        assert secret not in text, f"leaked {secret!r}"
