"""Log generation: turns hidden problems into symptoms the agent can read.

Logs are EVIDENCE, not answers: they describe what a service experiences,
never why. Computed from current state on every call, never stored.
"""

from oncall.sim.health import Problem, Status, health, own_problems
from oncall.sim.world import Service, World, unknown_service_error

# What each hidden problem *looks like* from inside the service.
# Unknown (kind, key) raises: a fault without a symptom is an environment bug.
_SYMPTOMS = {
    ("config_low", "timeout_ms"):
        "ERROR request cancelled: deadline exceeded after {value}ms",
    ("config_high", "timeout_ms"):
        "ERROR 503 worker pool exhausted: requests held up to {value}ms",
    ("bad_version", None):
        "ERROR unhandled exception in request handler (build {value})",
}

_HEALTHY_LINE = "INFO 200 OK handled request"


def _symptom(p: Problem) -> str:
    template = _SYMPTOMS[(p.kind, p.key)]
    return template.format(value=p.value)


def render_logs(world: World, svc: Service) -> list[str]:
    h = health(world)
    real = [_symptom(p) for p in own_problems(svc)]
    failing = [d for d in sorted(svc.deps) if h[d] != Status.OK]
    if failing and svc.name in world.victim_timeout:
        # Realistic misdirection: the caller's own timeout fires while waiting on a
        # hung upstream. Same text as a bad-timeout root cause, but a normal value.
        real.append(f"ERROR request cancelled: deadline exceeded after {svc.config['timeout_ms']}ms")
    else:
        real += [f"ERROR upstream {d} returned 503" for d in failing]
    real = real or [_HEALTHY_LINE]
    noise = world.log_noise.get(svc.name, [])
    k = world.log_split.get(svc.name, 0)
    return noise[:k] + real + noise[k:]


def get_logs(world: World, service: str) -> str:
    """Recent log lines of one service."""
    if err := unknown_service_error(world, service):
        return err
    return "\n".join(render_logs(world, world.services[service]))
