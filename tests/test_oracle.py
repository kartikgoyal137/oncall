import pytest

from oncall.sim.agent_tools import AGENT_TOOLS, bind
from oncall.sim.generator import GenConfig
from oncall.sim.grader import grade
from oncall.sim.oracle import solve
from oncall.sim.tasks import make_task

CFGS = {
    "small": GenConfig(),
    "big-noisy": GenConfig(n_services=12, extra_edge_p=0.5, n_noise=15),
    "misleading": GenConfig(n_services=10, extra_edge_p=0.5, n_noise=10, log_noise=5, p_victim_timeout=0.7),
    "edge-alerts": GenConfig(n_services=12, extra_edge_p=0.5, n_noise=10, log_noise=5,
                             p_victim_timeout=0.7, alert_scope="edge"),
}


@pytest.mark.parametrize("name", CFGS)
def test_oracle_solves_every_seed_from_text_alone(name):
    steps = []
    for s in range(500):
        world, inc = make_task(s, CFGS[name])
        start = world.clock
        trace = solve(bind(world))
        assert grade(world, inc, start).score == 1.0, f"seed {s}"
        steps.append(len(trace))
    assert max(steps) <= 2 * CFGS[name].n_services + 5   # alerts, describe+metrics per service, logs, history, fix, verify


def test_agent_tool_list_is_explicit():
    assert "deploy" not in AGENT_TOOLS
    assert set(AGENT_TOOLS) == {"get_alerts", "get_logs", "describe", "get_history",
                                "get_metrics", "edit_config", "rollback"}


def test_unknown_tool_is_an_error_string():
    world, _ = make_task(0)
    assert bind(world)("rm_rf").startswith("error: unknown tool")
