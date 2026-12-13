"""The real MCP tool server's startup and tools, without the framework: a broken
setup_task otherwise only shows up as a 10-minute 'tool server not serving' timeout."""

import asyncio

import pytest
import verifiers.v1 as vf

from oncall.sim.generator import GenConfig
from oncall.sim.replay import cfg_to_dict
from oncall_env.real_toolset import RealOnCallToolset
from oncall_env.taskset import OnCallData

pytestmark = pytest.mark.real   # starts real processes: run with `pytest -m real`


def test_setup_task_starts_a_sandbox_and_tools_work():
    cfg = cfg_to_dict(GenConfig(n_services=5, n_noise=3, real_physics=True))
    data = OnCallData(prompt="p", system_prompt="s", seed=1000001, cfg=cfg)   # what the framework passes
    ts = RealOnCallToolset(vf.ToolsetConfig())
    asyncio.run(ts.setup_task(data))
    try:
        assert "ALERT" in ts.get_alerts()
        assert ts.state.urls and set(ts.state.urls) == set(ts.sb.world.services)
    finally:
        ts.sb.stop()
