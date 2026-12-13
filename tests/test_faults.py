import pytest

from oncall.sim.actions import edit_config, rollback
from oncall.sim.generator import GenConfig
from oncall.sim.health import Status, health
from oncall.sim.logs import get_logs
from oncall.sim.tasks import make_task

SEEDS = range(300)
CFGS = [GenConfig(faults=(f,), n_services=6, n_noise=5) for f in ("bad_config", "bad_deploy")]


def apply_true_fix(world, inc):
    if inc.kind == "bad_config":
        return edit_config(world, inc.root_service, inc.key, inc.good_value)
    return rollback(world, inc.root_service, inc.good_value)


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.faults[0])
def test_exactly_the_root_is_faulty(cfg):
    for s in SEEDS:
        world, inc = make_task(s, cfg)
        faulty = [n for n, st in health(world).items() if st == Status.FAULTY]
        assert faulty == [inc.root_service]


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.faults[0])
def test_true_fix_restores_everything(cfg):
    for s in SEEDS:
        world, inc = make_task(s, cfg)
        assert apply_true_fix(world, inc).startswith("ok")
        assert set(health(world).values()) == {Status.OK}


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.faults[0])
def test_root_cause_has_visible_symptom(cfg):
    for s in SEEDS:
        world, inc = make_task(s, cfg)
        assert "upstream" not in get_logs(world, inc.root_service).splitlines()[0]


def test_fault_is_not_always_the_newest_event():
    newest = 0
    for s in SEEDS:
        world, inc = make_task(s, CFGS[0])
        last = world.events[-1]
        newest += (last.service, last.new) == (inc.root_service, inc.bad_value)
    assert 0.05 < newest / len(SEEDS) < 0.5


def test_task_is_deterministic():
    assert make_task(11, CFGS[1]) == make_task(11, CFGS[1])


def test_real_physics_changes_only_the_fault_value():
    from dataclasses import replace
    for s in range(300):
        base = GenConfig(n_services=6, n_noise=5)
        w0, i0 = make_task(s, base)
        w1, i1 = make_task(s, replace(base, real_physics=True))
        assert (i0.kind, i0.root_service, i0.good_value) == (i1.kind, i1.root_service, i1.good_value)
        assert len(w0.events) == len(w1.events)
        if i1.kind == "bad_config":
            assert 5 <= i1.bad_value <= 25          # truly below the 30 ms backend latency
        else:
            assert i0 == i1
