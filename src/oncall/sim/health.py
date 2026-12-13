"""The health rule: the 'physics' that decides which services are broken."""

from dataclasses import dataclass
from enum import Enum

from oncall.sim.world import Service, World


class Status(str, Enum):
    OK = "ok"
    FAULTY = "faulty"      # broken by its own state: this is a root cause
    DEGRADED = "degraded"  # itself fine, but a dependency is failing: a victim


@dataclass(frozen=True)
class Problem:
    """One hidden reason a service is broken by itself. Never shown to the agent."""
    kind: str               # "config_low" | "config_high" | "bad_version"
    key: str | None = None  # config key, for config problems
    value: int | str | None = None


def own_problems(svc: Service) -> list[Problem]:
    """Why is this service broken *by itself*? Empty list = nothing wrong locally."""
    problems = []
    for key, value in sorted(svc.config.items()):
        lo, hi = svc.config_limits[key]
        if value < lo:
            problems.append(Problem("config_low", key, value))
        elif value > hi:
            problems.append(Problem("config_high", key, value))
    if svc.version in svc.bad_versions:
        problems.append(Problem("bad_version", value=svc.version))
    return problems


def health(world: World) -> dict[str, Status]:
    """Status of every service. Own faults win over inherited ones."""
    memo: dict[str, Status] = {}
    visiting: set[str] = set()

    def status(name: str) -> Status:
        if name in memo:
            return memo[name]
        if name in visiting:
            raise ValueError(f"dependency cycle through {name!r}")
        visiting.add(name)
        svc = world.services[name]
        if own_problems(svc):
            result = Status.FAULTY
        elif any(status(d) != Status.OK for d in svc.deps):
            result = Status.DEGRADED
        else:
            result = Status.OK
        visiting.discard(name)
        memo[name] = result
        return result

    return {name: status(name) for name in world.services}
