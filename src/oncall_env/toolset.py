"""MCP tool server for one rollout. Runs as its own process: `python -m oncall_env.toolset`.

Each tool: rebuild world from state -> run the sim tool -> record if it mutated.
The docstrings and type hints become the tool schema the model sees.
"""

import verifiers.v1 as vf

from oncall.sim.replay import run_tool


class OnCallState(vf.State):
    seed: int = 0
    cfg: dict = {}
    actions: list[dict] = []          # successful mutating calls, in order
    urls: dict = {}                   # real backend only: service -> URL, for grading probes


class OnCallToolset(vf.Toolset[vf.ToolsetConfig, OnCallState]):
    TOOL_PREFIX = None                # bare names: get_alerts, not oncall_toolset_get_alerts

    def _run(self, tool: str, **args) -> str:
        s = self.state
        return run_tool(s.seed, s.cfg, s.actions, tool, args)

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
    OnCallToolset.run()
