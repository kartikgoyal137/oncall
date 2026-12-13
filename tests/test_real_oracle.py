"""Validity on real infrastructure: the scripted solver fixes every seeded incident,
seen only through the real tools, and the real grader agrees."""

import time

import pytest

from oncall.real.grader import grade_real
from oncall.real.supervisor import Sandbox
from oncall.real.tools import RealTools
from oncall.sim.generator import GenConfig
from oncall.sim.oracle import solve

pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`

CFGS = {
    "small": GenConfig(n_services=5, n_noise=3),
    "big": GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5),
    "edge": GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5, alert_scope="edge"),
}


@pytest.mark.parametrize("name", CFGS)
def test_oracle_solves_real_incidents(name, tmp_path):
    for seed in (1000000, 1000001, 1000002):             # the held-out seeds the models are evaluated on
        with Sandbox(seed, CFGS[name], tmp_path / str(seed)) as sb:
            time.sleep(2)                                 # users generate the symptoms first
            solve(RealTools(sb).call, verify_polls=20, poll_interval_s=1.0)
            g = grade_real(sb).grade
            assert g.score == 1.0, (name, seed, sb.incident, g)
