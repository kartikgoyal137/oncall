"""The grader IS the reward. It reads the final world + the agent's audit trail,
never the transcript: what matters is what the agent did, not what it said.
"""

from dataclasses import dataclass

from oncall.sim.faults import Incident
from oncall.sim.health import Status, health, own_problems
from oncall.sim.world import Event, World

COLLATERAL_PENALTY = 0.1    # per change to a service that wasn't broken
MAX_PENALTY = 0.5           # a messy fix still beats no fix


@dataclass(frozen=True)
class Grade:
    score: float               # the reward
    resolved: bool             # gate: root fixed AND every service OK
    root_fixed: bool
    all_ok: bool
    n_actions: int             # agent changes (for logging/analysis, not reward)
    collateral: int            # agent changes to services other than the root


def agent_events(world: World, start_t: int) -> list[Event]:
    """Changes made after the agent took over (start_t = world.clock at handoff)."""
    return [e for e in world.events if e.t > start_t]


def grade(world: World, incident: Incident, start_t: int) -> Grade:
    root_fixed = not own_problems(world.services[incident.root_service])
    all_ok = set(health(world).values()) == {Status.OK}
    resolved = root_fixed and all_ok

    actions = agent_events(world, start_t)
    collateral = sum(e.service != incident.root_service for e in actions)

    score = 0.0
    if resolved:
        score = 1.0 - min(MAX_PENALTY, COLLATERAL_PENALTY * collateral)
    return Grade(score, resolved, root_fixed, all_ok, len(actions), collateral)
