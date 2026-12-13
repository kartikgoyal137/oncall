"""Action tools: the only way anything changes the world.

Used by the agent AND by fault injection, so every change, good or bad,
leaves the same kind of audit trail in history.
"""

from oncall.sim.world import Event, World, unknown_service_error


def _record(world: World, **event_fields) -> Event:
    world.clock += 1
    event = Event(t=world.clock, **event_fields)
    world.events.append(event)
    return event


def _parse_int(value) -> int | None:
    if isinstance(value, bool):           # bool is a subclass of int in Python
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)                 # models often send numbers as strings
    return None


def edit_config(world: World, service: str, key: str, value) -> str:
    """Set an existing config key of a service to an integer value."""
    if err := unknown_service_error(world, service):
        return err
    svc = world.services[service]
    if key not in svc.config:
        return f"error: {service} has no config key {key!r}. keys: {', '.join(sorted(svc.config))}"
    new = _parse_int(value)
    if new is None:
        return f"error: value must be an integer, got {value!r}"
    old = svc.config[key]
    if new == old:
        return f"no change: {service} {key} is already {old}"
    svc.config[key] = new
    e = _record(world, service=service, kind="config", key=key, old=old, new=new)
    return f"ok: {service} {e.detail}"


def deployed_versions(world: World, service: str) -> set[str]:
    """Every version this service has ever run, according to history."""
    versions = {world.services[service].version}
    for e in world.events:
        if e.service == service and e.kind == "deploy":
            versions |= {e.old, e.new}
    return versions


def rollback(world: World, service: str, version: str) -> str:
    """Redeploy a version this service has run before."""
    if err := unknown_service_error(world, service):
        return err
    svc = world.services[service]
    if version == svc.version:
        return f"no change: {service} is already on {version}"
    allowed = deployed_versions(world, service)
    if version not in allowed:
        return f"error: {service} never ran {version!r}. known versions: {', '.join(sorted(allowed))}"
    old, svc.version = svc.version, version
    e = _record(world, service=service, kind="deploy", old=old, new=version)
    return f"ok: {service} deployed {e.detail}"


def deploy(world: World, service: str, version: str) -> str:
    """Ship a new version. Not an agent tool: used by fault injection and noise."""
    svc = world.services[service]
    old, svc.version = svc.version, version
    e = _record(world, service=service, kind="deploy", old=old, new=version)
    return f"ok: {service} deployed {e.detail}"
