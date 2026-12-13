from oncall.sim.actions import edit_config, rollback
from oncall.sim.generator import GenConfig, make_world
from oncall.sim.health import Status, health
from oncall.sim.logs import get_logs
from oncall.sim.tasks import make_task

MISLEADING = GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5, log_noise=4, p_victim_timeout=0.5)
SYMPTOM_WORDS = ["deadline exceeded", "worker pool exhausted", "(build ", "returned 503"]


def test_knobs_off_means_clean_logs():
    w = make_world(1, GenConfig(n_services=8))
    assert w.log_noise == {} and w.victim_timeout == set()


def test_knobs_do_not_change_topology_history_or_fault():
    """Log realism uses its own RNG, so the same seed is the same incident with or without it."""
    base = GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5)
    for s in range(100):
        w0, i0 = make_task(s, base)
        w1, i1 = make_task(s, MISLEADING)
        assert i0 == i1 and w0.events == w1.events
        assert {n: (v.deps, v.version, v.config) for n, v in w0.services.items()} == \
               {n: (v.deps, v.version, v.config) for n, v in w1.services.items()}


def test_noise_never_contains_real_symptom_wording():
    for s in range(300):
        w, _ = make_task(s, MISLEADING)
        for lines in w.log_noise.values():
            for line in lines:
                assert not any(word in line for word in SYMPTOM_WORDS), line


def test_victim_timeout_looks_like_root_but_value_is_healthy():
    found = 0
    for s in range(300):
        w, inc = make_task(s, MISLEADING)
        h = health(w)
        for name in w.victim_timeout:
            if h[name] == Status.DEGRADED:
                logs = get_logs(w, name)
                assert "deadline exceeded" in logs and "returned 503" not in logs
                lo, hi = w.services[name].config_limits["timeout_ms"]
                assert lo <= w.services[name].config["timeout_ms"] <= hi   # nothing to fix here
                found += 1
    assert found > 50


def test_noise_persists_after_fix_but_symptoms_go():
    w, inc = make_task(3, MISLEADING)
    if inc.kind == "bad_config":
        edit_config(w, inc.root_service, inc.key, inc.good_value)
    else:
        rollback(w, inc.root_service, inc.good_value)
    for name in w.services:
        logs = get_logs(w, name)
        assert not any(word in logs for word in SYMPTOM_WORDS)
        for line in w.log_noise[name]:
            assert line in logs
