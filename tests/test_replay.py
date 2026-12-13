"""The adapter's state model: (seed, cfg, action log) must reproduce the live world exactly."""

import json

from oncall.sim.agent_tools import bind
from oncall.sim.generator import GenConfig
from oncall.sim.grader import grade
from oncall.sim.oracle import solve
from oncall.sim.replay import cfg_to_dict, rebuild, run_tool

CFG = cfg_to_dict(GenConfig(n_services=8, n_noise=6))


def test_oracle_through_replay_scores_one():
    for seed in range(200):
        actions: list[dict] = []

        def call(tool, **args):
            # JSON round-trip on every call, like state crossing a process boundary
            nonlocal actions
            actions = json.loads(json.dumps(actions))
            return run_tool(seed, CFG, actions, tool, args)

        solve(call)
        world, inc, start = rebuild(seed, CFG, actions)
        assert grade(world, inc, start).score == 1.0
        assert len(actions) == 1                       # only the fix was recorded


def test_replayed_world_equals_live_world():
    for seed in range(100):
        live, _, _ = rebuild(seed, CFG, [])
        actions: list[dict] = []
        solve(lambda tool, **a: (bind(live)(tool, **a), run_tool(seed, CFG, actions, tool, a))[0])
        replayed, _, _ = rebuild(seed, CFG, actions)
        assert replayed == live


def test_failed_and_readonly_calls_are_not_recorded():
    actions: list[dict] = []
    run_tool(0, CFG, actions, "get_alerts", {})
    run_tool(0, CFG, actions, "edit_config", {"service": "ghost", "key": "timeout_ms", "value": 1})
    run_tool(0, CFG, actions, "rollback", {"service": "frontend", "version": "v0.0.0"})
    assert actions == []
