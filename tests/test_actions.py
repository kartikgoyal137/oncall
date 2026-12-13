from oncall.sim.actions import deploy, edit_config, rollback


def test_edit_config_changes_value_and_records_event(chain_world):
    out = edit_config(chain_world, "payments", "timeout_ms", 20)
    assert out == "ok: payments timeout_ms: 2000 -> 20"
    assert chain_world.services["payments"].config["timeout_ms"] == 20
    (e,) = chain_world.events
    assert (e.t, e.kind, e.old, e.new) == (1, "config", 2000, 20)
    assert chain_world.clock == 1


def test_edit_config_accepts_numeric_strings(chain_world):
    assert edit_config(chain_world, "payments", "timeout_ms", "3000").startswith("ok")


def test_edit_config_rejects_bad_input_without_side_effects(chain_world):
    for args in [("payments", "nope", 1), ("payments", "timeout_ms", "fast"),
                 ("payments", "timeout_ms", True), ("ghost", "timeout_ms", 1)]:
        assert edit_config(chain_world, *args).startswith("error")
    assert chain_world.events == [] and chain_world.clock == 0


def test_noop_edit_records_nothing(chain_world):
    assert edit_config(chain_world, "payments", "timeout_ms", 2000).startswith("no change")
    assert chain_world.events == []


def test_rollback_only_to_previously_deployed_versions(chain_world):
    assert rollback(chain_world, "checkout", "v0").startswith("error: checkout never ran")
    deploy(chain_world, "checkout", "v2")
    assert rollback(chain_world, "checkout", "v1") == "ok: checkout deployed v2 -> v1"
    assert [e.t for e in chain_world.events] == [1, 2]
