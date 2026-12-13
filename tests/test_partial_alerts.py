import re

from oncall.sim.generator import GenConfig
from oncall.sim.health import Status, health
from oncall.sim.tasks import make_task
from oncall.sim.tools import get_alerts, get_metrics

EDGE = GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5, alert_scope="edge")
RATE = re.compile(r"error_rate: ([\d.]+)%")


def rate(world, svc):
    return float(RATE.search(get_metrics(world, svc)).group(1))


def test_edge_scope_pages_only_frontend():
    for s in range(200):
        w, inc = make_task(s, EDGE)
        assert get_alerts(w) == "ALERT frontend: elevated 5xx error rate"


def test_alert_scope_does_not_change_the_incident():
    for s in range(100):
        assert make_task(s, EDGE)[1] == make_task(s, GenConfig(n_services=8, n_noise=6, extra_edge_p=0.5))[1]


def test_metrics_separate_healthy_from_unhealthy_with_a_wide_gap():
    for s in range(200):
        w, _ = make_task(s, EDGE)
        for name, status in health(w).items():
            r = rate(w, name)
            assert (r >= 15) if status != Status.OK else (r <= 1.0)   # printed with 1 decimal


def test_metrics_cannot_tell_root_from_victim():
    root_rates, victim_rates = [], []
    for s in range(300):
        w, inc = make_task(s, EDGE)
        for name, status in health(w).items():
            (root_rates if status == Status.FAULTY else victim_rates).append(rate(w, name)) \
                if status != Status.OK else None
    mean = lambda xs: sum(xs) / len(xs)
    assert abs(mean(root_rates) - mean(victim_rates)) < 6      # same distribution, ~45% each


def test_metrics_deterministic_and_unknown_service_errors():
    w, _ = make_task(1, EDGE)
    assert get_metrics(w, "frontend") == get_metrics(w, "frontend")
    assert get_metrics(w, "nope").startswith("error: unknown service")
