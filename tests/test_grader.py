import pytest

from oncall.sim.actions import edit_config, rollback
from oncall.sim.generator import GenConfig
from oncall.sim.grader import grade
from oncall.sim.tasks import make_task

CFG = GenConfig(n_services=6, n_noise=5)
SEEDS = range(300)


def task(seed, fault="bad_config"):
    world, inc = make_task(seed, GenConfig(n_services=6, n_noise=5, faults=(fault,)))
    return world, inc, world.clock          # start_t = handoff moment


def true_fix(world, inc):
    if inc.kind == "bad_config":
        return edit_config(world, inc.root_service, inc.key, inc.good_value)
    return rollback(world, inc.root_service, inc.good_value)


def bystander(world, inc):
    return next(n for n in sorted(world.services) if n != inc.root_service)


def test_doing_nothing_scores_zero_on_every_seed():
    for s in SEEDS:
        world, inc = make_task(s, CFG)
        assert grade(world, inc, world.clock).score == 0.0


def test_oracle_scores_one_on_every_seed():
    for s in SEEDS:
        world, inc = make_task(s, CFG)
        start = world.clock
        true_fix(world, inc)
        g = grade(world, inc, start)
        assert (g.score, g.resolved, g.n_actions, g.collateral) == (1.0, True, 1, 0)


def test_any_valid_value_counts_not_just_the_old_one():
    world, inc, start = task(3)
    edit_config(world, inc.root_service, inc.key, 4321)
    assert grade(world, inc, start).score == 1.0


def test_pre_handoff_noise_is_not_collateral():
    world, inc, start = task(5)
    assert len(world.events) > 1             # noise + fault exist before handoff
    true_fix(world, inc)
    assert grade(world, inc, start).collateral == 0


@pytest.mark.parametrize("n_extra, expected", [(1, 0.9), (3, 0.7), (20, 0.5)])
def test_collateral_reduces_but_never_erases_success(n_extra, expected):
    world, inc, start = task(7)
    other = bystander(world, inc)
    base = world.services[other].config["timeout_ms"]
    for i in range(n_extra):                 # alternate two NEW valid values: never a no-op
        assert edit_config(world, other, "timeout_ms", base + 100 * (1 + i % 2)).startswith("ok")
    true_fix(world, inc)
    assert grade(world, inc, start).score == pytest.approx(expected)


def test_touching_only_bystanders_scores_zero():
    world, inc, start = task(9)
    edit_config(world, bystander(world, inc), "timeout_ms", 3000)
    g = grade(world, inc, start)
    assert (g.score, g.resolved, g.collateral) == (0.0, False, 1)


def test_bad_deploy_fixed_by_rollback():
    world, inc, start = task(4, fault="bad_deploy")
    assert grade(world, inc, start).score == 0.0
    assert rollback(world, inc.root_service, inc.good_value).startswith("ok")
    assert grade(world, inc, start).score == 1.0
