import pytest

from oncall.sim.logs import get_logs


def test_healthy_service_logs_ok(chain_world):
    assert get_logs(chain_world, "payments") == "INFO 200 OK handled request"


def test_root_cause_logs_own_symptom_victims_blame_upstream(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    assert "deadline exceeded after 20ms" in get_logs(chain_world, "payments")
    assert get_logs(chain_world, "checkout") == "ERROR upstream payments returned 503"
    assert get_logs(chain_world, "frontend") == "ERROR upstream checkout returned 503"


def test_bad_version_names_the_build(chain_world):
    chain_world.services["checkout"].version = "v2"
    assert "(build v2)" in get_logs(chain_world, "checkout")


def test_faulty_service_with_failing_dep_shows_both(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    chain_world.services["checkout"].version = "v2"
    lines = get_logs(chain_world, "checkout").splitlines()
    assert len(lines) == 2 and "unhandled exception" in lines[0] and "upstream payments" in lines[1]


def test_logs_recover_immediately_after_fix(chain_world):
    chain_world.services["payments"].config["timeout_ms"] = 20
    chain_world.services["payments"].config["timeout_ms"] = 2000
    assert get_logs(chain_world, "frontend") == "INFO 200 OK handled request"


def test_problem_without_symptom_fails_loudly(chain_world):
    svc = chain_world.services["payments"]
    svc.config["pool_size"], svc.config_limits["pool_size"] = 0, (1, 100)
    with pytest.raises(KeyError):
        get_logs(chain_world, "payments")
