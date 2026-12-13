import pytest

from oncall.sim.generator import GenConfig, make_world
from oncall.sim.health import Status, health

SEEDS = range(300)
NOISY = GenConfig(n_services=8, n_noise=6)


def test_same_seed_same_world():
    assert make_world(7, NOISY) == make_world(7, NOISY)


def test_different_seeds_differ():
    assert len({repr(make_world(s, NOISY)) for s in range(50)}) == 50


@pytest.mark.parametrize("cfg", [GenConfig(), NOISY, GenConfig(n_services=16, extra_edge_p=0.8)])
def test_generated_worlds_are_healthy_acyclic_dags(cfg):
    for s in SEEDS:
        assert set(health(make_world(s, cfg)).values()) == {Status.OK}   # raises on cycle


def test_every_service_reachable_from_frontend():
    for s in SEEDS:
        w = make_world(s, NOISY)
        seen, stack = set(), ["frontend"]
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack += w.services[n].deps
        assert seen == set(w.services)


def test_deps_respect_max_and_noise_is_recorded():
    for s in SEEDS:
        w = make_world(s, NOISY)
        assert all(len(svc.deps) <= NOISY.max_deps for svc in w.services.values())
        assert len(w.events) <= NOISY.n_noise      # no-op edits record nothing


def test_bad_sizes_rejected():
    with pytest.raises(ValueError):
        make_world(0, GenConfig(n_services=1))


def test_deterministic_across_processes():
    """Catches hidden dependence on set/dict order under Python's hash randomization."""
    import os, subprocess, sys
    code = ("import hashlib; from oncall.sim.generator import make_world, GenConfig; "
            "print(hashlib.sha256(repr(make_world(42, GenConfig(n_services=8, n_noise=6))).encode()).hexdigest())")
    digests = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout
        for h in (1, 2, 3)
    }
    assert len(digests) == 1
