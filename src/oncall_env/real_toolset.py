"""Per-rollout MCP tool server backed by a REAL sandbox: python -m oncall_env.real_toolset

Unlike the sim toolset (which rebuilds the world on every call), real processes
cannot be replayed: the sandbox lives inside this server process for the whole
rollout. It starts in setup_task (before the agent's first turn) and its service
processes die with this process (PR_SET_PDEATHSIG), even if it is killed.
"""

import tempfile

import verifiers.v1 as vf

from oncall.real.supervisor import Sandbox
from oncall.real.tools import RealTools
from oncall.sim.replay import MUTATING, cfg_from_dict
from oncall_env.toolset import OnCallState

WARMUP_S = 2.0      # let simulated users generate symptoms before the agent looks


class RealOnCallToolset(vf.Toolset[vf.ToolsetConfig, OnCallState]):
    TOOL_PREFIX = None

    async def setup_task(self, task) -> None:
        # `task` is the rollout's TaskData (OnCallData), not the Task: fields are top level
        import asyncio
        self._dir = tempfile.TemporaryDirectory(prefix="oncall-real-")
        self.sb = Sandbox(task.seed, cfg_from_dict(task.cfg), self._dir.name, settle_s=task.settle_s).start()
        self.tools = RealTools(self.sb)
        await asyncio.sleep(WARMUP_S)

    def _run(self, tool: str, **args) -> str:
        out = self.tools.call(tool, **args)
        s = self.state
        # finalize runs in another process: it probes these URLs and replays the
        # actions to rebuild the spec (root fixed? collateral?)
        s.urls = {n: self.sb.url(n) for n in self.sb.world.services}
        if tool in MUTATING and out.startswith("ok"):
            s.actions.append({"tool": tool, "args": args})
        return out

    @vf.tool
    def get_alerts(self) -> str:
        """List currently firing alerts."""
        return self._run("get_alerts")

    @vf.tool
    def get_logs(self, service: str) -> str:
        """Recent log lines of one service."""
        return self._run("get_logs", service=service)

    @vf.tool
    def describe(self, service: str) -> str:
        """Deployed version, dependencies and live config of one service."""
        return self._run("describe", service=service)

    @vf.tool
    def get_history(self, service: str | None = None, limit: int = 10) -> str:
        """Recent changes (deploys, config edits), newest first. Optionally filter by service."""
        args = {"limit": limit} | ({"service": service} if service else {})
        return self._run("get_history", **args)

    @vf.tool
    def get_metrics(self, service: str) -> str:
        """Current error rate and p99 latency of one service."""
        return self._run("get_metrics", service=service)

    @vf.tool
    def edit_config(self, service: str, key: str, value: int) -> str:
        """Set an existing integer config key of a service."""
        return self._run("edit_config", service=service, key=key, value=value)

    @vf.tool
    def rollback(self, service: str, version: str) -> str:
        """Redeploy a version this service has run before."""
        return self._run("rollback", service=service, version=version)


if __name__ == "__main__":
    RealOnCallToolset.run()
