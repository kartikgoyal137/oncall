"""THE list of tools the agent gets. Anything not here is not an agent tool
(e.g. actions.deploy). Adapters must expose exactly this, nothing more.
"""

from functools import partial
from typing import Callable

from oncall.sim.actions import edit_config, rollback
from oncall.sim.logs import get_logs
from oncall.sim.tools import describe, get_alerts, get_history, get_metrics
from oncall.sim.world import World

AGENT_TOOLS: dict[str, Callable[..., str]] = {
    "get_alerts": get_alerts,
    "get_logs": get_logs,
    "describe": describe,
    "get_history": get_history,
    "get_metrics": get_metrics,
    "edit_config": edit_config,
    "rollback": rollback,
}


def bind(world: World) -> Callable[..., str]:
    """A `call(tool_name, **args) -> str` closed over one world: the agent's whole interface."""
    bound = {name: partial(fn, world) for name, fn in AGENT_TOOLS.items()}

    def call(name: str, **args) -> str:
        if name not in bound:
            return f"error: unknown tool {name!r}. tools: {', '.join(sorted(bound))}"
        return bound[name](**args)

    return call
