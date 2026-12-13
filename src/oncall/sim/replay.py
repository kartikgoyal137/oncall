"""Rebuild a rollout's world from (seed, cfg, action log).

Frameworks pass state between processes as JSON. Instead of serializing the
whole World, we store the recipe + the agent's successful mutating calls and
replay them. This works only because make_task is deterministic and failed
actions never mutate (step 5).
"""

from dataclasses import asdict

from oncall.sim.agent_tools import bind
from oncall.sim.faults import Incident
from oncall.sim.generator import GenConfig
from oncall.sim.tasks import make_task
from oncall.sim.world import World

MUTATING = {"edit_config", "rollback"}


def cfg_to_dict(cfg: GenConfig) -> dict:
    return asdict(cfg)


def cfg_from_dict(d: dict) -> GenConfig:
    return GenConfig(**{**d, "faults": tuple(d["faults"])})


def rebuild(seed: int, cfg: dict, actions: list[dict]) -> tuple[World, Incident, int]:
    """-> (world after the agent's actions, incident, start_t)."""
    world, incident = make_task(seed, cfg_from_dict(cfg))
    start_t = world.clock
    call = bind(world)
    for a in actions:
        out = call(a["tool"], **a["args"])
        if not out.startswith("ok"):
            raise RuntimeError(f"replay diverged at {a}: {out!r}")
    return world, incident, start_t


def run_tool(seed: int, cfg: dict, actions: list[dict], tool: str, args: dict) -> str:
    """Execute one agent tool call; appends to `actions` if it changed the world."""
    world, _, _ = rebuild(seed, cfg, actions)
    out = bind(world)(tool, **args)
    if tool in MUTATING and out.startswith("ok"):
        actions.append({"tool": tool, "args": args})
    return out
