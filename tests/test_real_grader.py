"""Real grader: fresh probes after settling, plus spec checks. Mirrors the sim grader tests."""

import pytest

from oncall.real.grader import grade_real

pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`
from oncall.real.supervisor import Sandbox
from oncall.sim.generator import GenConfig

CFG = GenConfig(n_services=5, n_noise=3)


def true_fix(sb):
    inc = sb.incident
    if inc.kind == "bad_config":
        return sb.edit_config(inc.root_service, inc.key, inc.good_value)
    return sb.rollback(inc.root_service, inc.good_value)


def bystander(sb):
    return next(n for n in sorted(sb.world.services) if n != sb.incident.root_service)


def test_doing_nothing_scores_zero(tmp_path):
    with Sandbox(2, CFG, tmp_path) as sb:
        g = grade_real(sb)
        assert g.grade.score == 0.0 and not g.grade.all_ok
        assert g.probe_success[sb.incident.root_service] == 0.0


def test_true_fix_scores_one_immediately_despite_metrics_lag(tmp_path):
    for seed in (1, 2):                                   # one bad deploy, one bad config
        with Sandbox(seed, CFG, tmp_path / str(seed)) as sb:
            assert true_fix(sb).startswith("ok")
            g = grade_real(sb)                             # no waiting for the 10 s window
            assert (g.grade.score, g.grade.resolved, g.grade.collateral) == (1.0, True, 0), g


def test_touching_only_a_bystander_scores_zero(tmp_path):
    with Sandbox(2, CFG, tmp_path) as sb:
        b = bystander(sb)
        cur = sb.world.services[b].config["timeout_ms"]
        assert sb.edit_config(b, "timeout_ms", cur + 100).startswith("ok")
        g = grade_real(sb)
        assert (g.grade.score, g.grade.collateral) == (0.0, 1)


def test_fix_with_collateral_is_penalised(tmp_path):
    with Sandbox(2, CFG, tmp_path) as sb:
        b = bystander(sb)
        sb.edit_config(b, "timeout_ms", sb.world.services[b].config["timeout_ms"] + 100)
        true_fix(sb)
        assert grade_real(sb).grade.score == 0.9
