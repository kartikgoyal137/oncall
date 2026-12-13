import pytest

from oncall.sim.world import Service, World


@pytest.fixture
def chain_world() -> World:
    """frontend -> checkout -> payments: the smallest world with a cascade."""
    def svc(name, deps):
        return Service(name=name, deps=deps, version="v1",
                       config={"timeout_ms": 2000},
                       config_limits={"timeout_ms": (500, 10_000)},
                       bad_versions={"v2"})
    return World(services={
        "frontend": svc("frontend", ["checkout"]),
        "checkout": svc("checkout", ["payments"]),
        "payments": svc("payments", []),
    })
