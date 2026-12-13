"""A task = (seed, cfg) -> broken world + hidden incident. The dataset row is the recipe."""

import random

from oncall.sim.faults import FAULTS, Incident
from oncall.sim.generator import GenConfig, add_noise, build_world
from oncall.sim.world import World


def make_task(seed: int, cfg: GenConfig = GenConfig()) -> tuple[World, Incident]:
    rng = random.Random(seed)
    world = build_world(rng, cfg)
    n_before = rng.randint(0, cfg.n_noise)          # fault lands at a random spot in history
    add_noise(world, rng, n_before)
    incident = FAULTS[rng.choice(cfg.faults)](world, rng, real_physics=cfg.real_physics)
    add_noise(world, rng, cfg.n_noise - n_before, avoid=frozenset({incident.root_service}))
    return world, incident
