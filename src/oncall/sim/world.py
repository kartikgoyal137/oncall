"""The simulated production system. Pure data: no rules, no tools, no framework."""

from dataclasses import dataclass, field


@dataclass
class Service:
    name: str
    deps: list[str]                  # services this one calls
    version: str                     # currently deployed version
    config: dict[str, int]           # live config the agent can read/edit

    # --- hidden "physics": tools must never reveal these to the agent ---
    config_limits: dict[str, tuple[int, int]]   # valid [lo, hi] per config key
    bad_versions: set[str] = field(default_factory=set)


@dataclass
class Event:
    """One change in history (config edit or deploy). The agent can read these.

    Structured (old/new) so code can query it, e.g. "which versions were ever deployed?".
    """
    t: int                  # logical timestamp
    service: str
    kind: str               # "config" | "deploy"
    old: int | str
    new: int | str
    key: str | None = None  # config key, for config events

    @property
    def detail(self) -> str:
        prefix = f"{self.key}: " if self.key else ""
        return f"{prefix}{self.old} -> {self.new}"


@dataclass
class World:
    services: dict[str, Service]
    events: list[Event] = field(default_factory=list)
    clock: int = 0
    # --- log realism (M5). Empty = clean logs, the pre-M5 behaviour. ---
    log_noise: dict[str, list[str]] = field(default_factory=dict)   # harmless lines per service
    log_split: dict[str, int] = field(default_factory=dict)         # where real lines sit among noise
    victim_timeout: set[str] = field(default_factory=set)           # victims that log their own deadline
    alert_scope: str = "all"       # "all": every broken service pages; "edge": only user-facing ones


def unknown_service_error(world: World, name: str) -> str | None:
    """Error text for the agent if `name` isn't a service, else None."""
    if name not in world.services:
        return f"error: unknown service {name!r}. known: {', '.join(sorted(world.services))}"
    return None
