"""Fault injection. Each fault breaks ONE service through normal actions and
returns the hidden ground truth (Incident) that the grader and oracle use.
"""

import random
from dataclasses import dataclass

from oncall.sim.actions import deploy, edit_config
from oncall.sim.generator import bump_version
from oncall.sim.world import World


@dataclass(frozen=True)
class Incident:
    """Hidden ground truth. Never shown to the agent."""
    kind: str                  # fault type, e.g. "bad_config"
    root_service: str
    key: str | None            # config key, for config faults
    bad_value: int | str       # what the fault set
    good_value: int | str      # what it was before (one valid fix)


REAL_FAULT_TIMEOUT = (5, 25)   # real backend I/O takes 30-80 ms: only these values truly break


def bad_config_push(world: World, rng: random.Random, real_physics: bool = False) -> Incident:
    svc = world.services[rng.choice(sorted(world.services))]
    key = "timeout_ms"
    good = svc.config[key]
    lo, hi = svc.config_limits[key]
    # far outside the limits: the evidence must be unambiguous
    low = rng.random() < 0.5
    bad = rng.randint(5, lo // 5) if low else rng.randint(hi * 3, hi * 12)
    if real_physics:
        # Same draws as above (so the incident and all later randomness are unchanged);
        # only the value is mapped into the range that really breaks a running service.
        # A huge timeout breaks nothing in real software, so both sides map to "tiny".
        span_lo, span_hi = (5, lo // 5) if low else (hi * 3, hi * 12)
        a, b = REAL_FAULT_TIMEOUT
        bad = a + (bad - span_lo) * (b - a) // (span_hi - span_lo)
    edit_config(world, svc.name, key, bad)
    return Incident("bad_config", svc.name, key, bad, good)


def bad_deploy(world: World, rng: random.Random, real_physics: bool = False) -> Incident:
    svc = world.services[rng.choice(sorted(world.services))]
    good = svc.version
    bad = bump_version(good, rng)
    svc.bad_versions.add(bad)             # hidden physics: this build is broken
    deploy(world, svc.name, bad)
    return Incident("bad_deploy", svc.name, None, bad, good)


FAULTS = {"bad_config": bad_config_push, "bad_deploy": bad_deploy}
