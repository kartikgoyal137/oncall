"""Seeded world generator: same seed + same config -> byte-identical world.

Builds a HEALTHY world. Faults are injected separately (next step), so the
same generator serves every fault type.
"""

import hashlib
import random
from dataclasses import dataclass

from oncall.sim.actions import deploy, edit_config
from oncall.sim.world import Service, World

NAME_POOL = [
    "auth", "cart", "catalog", "checkout", "inventory", "ledger", "notifications",
    "orders", "payments", "pricing", "recommendations", "search", "sessions",
    "shipping", "users",
]
TIMEOUT_LIMITS = (500, 10_000)     # hidden physics, same for every service
TIMEOUT_HEALTHY = (1_000, 5_000)   # baseline values: well inside the limits


@dataclass(frozen=True)
class GenConfig:
    """Difficulty knobs. Stored with every task so results are reproducible."""
    n_services: int = 4            # including the "frontend" entry point
    extra_edge_p: float = 0.3      # chance of each extra dependency edge
    max_deps: int = 3
    n_noise: int = 4               # harmless past changes in history (0 = one-line history that names the fault; see README)
    faults: tuple[str, ...] = ("bad_config", "bad_deploy")
    log_noise: int = 0             # max harmless log lines per service
    p_victim_timeout: float = 0.0  # chance a service, when a victim, logs its own deadline
    alert_scope: str = "all"       # "edge": only frontend pages; internal health needs get_metrics
    real_physics: bool = False     # faults must truly break real running services (oncall.real)


# Harmless lines. Must never contain a real symptom's wording
# ("deadline exceeded", "worker pool exhausted", "(build ", "returned 503").
NOISE_TEMPLATES = [
    "WARN slow request: {ms}ms on /api/list",
    "ERROR client closed connection before response",
    "WARN retrying cache lookup (attempt 2)",
    "ERROR 404 not found: /favicon.ico",
    "WARN gc pause {gc}ms",
    "WARN upstream {dep} slow ({ms}ms), retry succeeded",
    "ERROR invalid auth token from client, rejected with 401",
]


def _version(rng: random.Random) -> str:
    return f"v1.{rng.randint(0, 20)}.{rng.randint(0, 9)}"


def bump_version(version: str, rng: random.Random) -> str:
    major, minor, patch = version.lstrip("v").split(".")
    return f"v{major}.{minor}.{int(patch) + rng.randint(1, 3)}"


def _healthy_timeout(rng: random.Random) -> int:
    return rng.randrange(TIMEOUT_HEALTHY[0], TIMEOUT_HEALTHY[1] + 1, 100)


def make_world(seed: int, cfg: GenConfig = GenConfig()) -> World:
    """A healthy world with cfg.n_noise harmless changes in history."""
    rng = random.Random(seed)       # local RNG: never touch the global one
    world = build_world(rng, cfg)
    add_noise(world, rng, cfg.n_noise)
    return world


def build_world(rng: random.Random, cfg: GenConfig) -> World:
    """Topology, versions and configs. Healthy, empty history."""
    if not 2 <= cfg.n_services <= len(NAME_POOL) + 1:
        raise ValueError(f"n_services must be in [2, {len(NAME_POOL) + 1}]")
    names = ["frontend"] + rng.sample(NAME_POOL, cfg.n_services - 1)

    # DAG by construction: service i may only call services after it in the list.
    deps: dict[str, list[str]] = {n: [] for n in names}
    for i, name in enumerate(names[1:], start=1):
        # guarantees reachability; one always has room: i callers, i-1 tree edges so far
        open_callers = [c for c in names[:i] if len(deps[c]) < cfg.max_deps]
        deps[rng.choice(open_callers)].append(name)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if b not in deps[a] and len(deps[a]) < cfg.max_deps and rng.random() < cfg.extra_edge_p:
                deps[a].append(b)

    world = World(services={
        n: Service(
            name=n,
            deps=sorted(deps[n]),
            version=_version(rng),
            config={"timeout_ms": _healthy_timeout(rng)},
            config_limits={"timeout_ms": TIMEOUT_LIMITS},
        )
        for n in names
    })

    if cfg.alert_scope not in ("all", "edge"):
        raise ValueError(f"alert_scope must be 'all' or 'edge', got {cfg.alert_scope!r}")
    world.alert_scope = cfg.alert_scope            # no randomness: doesn't shift the RNG stream

    if cfg.log_noise or cfg.p_victim_timeout:
        # A separate RNG, created only when these knobs are on: worlds with the
        # knobs off stay byte-identical to before, so old baselines stay comparable.
        # Seeded from the main RNG's *state* without drawing from it: drawing would
        # shift every later random choice (noise, fault) and change the incident.
        sub_seed = hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()
        _add_log_realism(world, random.Random(sub_seed), cfg)
    return world


def _add_log_realism(world: World, rng: random.Random, cfg: GenConfig) -> None:
    for name, svc in world.services.items():
        lines = []
        for _ in range(rng.randint(0, cfg.log_noise)):
            template = rng.choice(NOISE_TEMPLATES)
            if "{dep}" in template and not svc.deps:
                template = NOISE_TEMPLATES[0]
            lines.append(template.format(ms=rng.randrange(800, 3000, 10), gc=rng.randrange(50, 400, 10),
                                         dep=rng.choice(svc.deps) if svc.deps else ""))
        world.log_noise[name] = lines
        world.log_split[name] = rng.randint(0, len(lines))
        if rng.random() < cfg.p_victim_timeout:
            world.victim_timeout.add(name)


def add_noise(world: World, rng: random.Random, n: int, avoid: frozenset[str] = frozenset()) -> None:
    """n harmless changes, written through the same actions as everything else.

    `avoid`: services noise must not touch (e.g. a broken root cause, which a
    harmless-looking change would otherwise silently fix).
    """
    candidates = [name for name in world.services if name not in avoid]
    for _ in range(n):
        svc = world.services[rng.choice(candidates)]
        if rng.random() < 0.5:
            deploy(world, svc.name, bump_version(svc.version, rng))
        else:
            edit_config(world, svc.name, "timeout_ms", _healthy_timeout(rng))
