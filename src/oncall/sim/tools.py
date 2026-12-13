"""Observation tools: everything the agent can see. They read VISIBLE fields only.

Every tool returns a string, because the agent consumes text. Agent mistakes
(e.g. unknown service) come back as an error string, not an exception.
"""

import hashlib

from oncall.sim.health import Status, health
from oncall.sim.world import World
from oncall.sim.world import unknown_service_error as _unknown


def get_alerts(world: World) -> str:
    """Currently firing alerts. Root causes and victims look identical here, on purpose."""
    h = health(world)
    firing = sorted(name for name, s in h.items() if s != Status.OK)
    if world.alert_scope == "edge":
        # Real paging alerts on what customers feel: the edge, not every internal service.
        firing = [name for name in firing if name == "frontend"]
    if not firing:
        return "no alerts firing"
    return "\n".join(f"ALERT {name}: elevated 5xx error rate" for name in firing)


def describe(world: World, service: str) -> str:
    """Deployed version, dependencies and live config of one service."""
    if err := _unknown(world, service):
        return err
    svc = world.services[service]
    config = ", ".join(f"{k}={v}" for k, v in sorted(svc.config.items()))
    deps = ", ".join(svc.deps) or "(none)"
    return f"service: {svc.name}\nversion: {svc.version}\ndepends on: {deps}\nconfig: {config}"


def get_history(world: World, service: str | None = None, limit: int = 10) -> str:
    """Most recent changes (deploys, config edits), newest first."""
    if service is not None and (err := _unknown(world, service)):
        return err
    events = [e for e in world.events if service is None or e.service == service]
    events = sorted(events, key=lambda e: e.t, reverse=True)[:limit]
    if not events:
        return "no changes recorded"
    return "\n".join(f"t={e.t} {e.service} {e.kind}: {e.detail}" for e in events)


def _stable_unit(*parts: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from strings (same in every process)."""
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def get_metrics(world: World, service: str) -> str:
    """Current error rate and p99 latency of one service (the dashboard view).

    Root causes and victims draw from the same distribution: metrics say WHETHER a
    service is unhealthy, never WHY.
    """
    if err := _unknown(world, service):
        return err
    broken = health(world)[service] != Status.OK
    u, v = _stable_unit(service, str(broken), "err"), _stable_unit(service, str(broken), "lat")
    if broken:
        error_rate, p99 = 15 + 60 * u, 900 + 4000 * v
    else:
        error_rate, p99 = 0.1 + 0.9 * u, 60 + 300 * v
    return f"service: {service}\nerror_rate: {error_rate:.1f}%\np99_latency_ms: {p99:.0f}"
