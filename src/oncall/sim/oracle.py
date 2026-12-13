"""Scripted solver that sees ONLY tool text, exactly like a model.

If this can't solve a seed, the evidence for that seed is broken. It also
produces reference trajectories (future SFT data, step budgets).
"""

import re
import time
from typing import Callable

ALERT = re.compile(r"^ALERT (\S+):", re.M)
DEPS = re.compile(r"^depends on: (.*)$", re.M)
ERROR_RATE = re.compile(r"^error_rate: ([\d.]+)%$", re.M)
BUILD = re.compile(r"\(build (\S+)\)")
DEPLOY_TO = r"^t=\d+ {svc} deploy: (\S+) -> {ver}$"
CONFIG = re.compile(r"^t=\d+ \S+ config: (\S+): (-?\d+) -> -?\d+$", re.M)


class OracleFailed(Exception):
    pass


def solve(call: Callable[..., str], verify_polls: int = 1,
          poll_interval_s: float = 0.0) -> list[tuple[str, dict, str]]:
    """verify_polls / poll_interval_s: in the sim a fix shows instantly (1 poll). On real
    infrastructure, alerts lag behind a fix (sliding metrics window), so check repeatedly."""
    trace: list[tuple[str, dict, str]] = []

    def act(name: str, **args) -> str:
        out = call(name, **args)
        trace.append((name, args, out))
        return out

    alerts = ALERT.findall(act("get_alerts"))
    if not alerts:
        raise OracleFailed("no alerts")

    # Alerts may cover only the edge, and logs can lie; metrics + topology can't.
    # Walk the dependency graph from the paging services, mark who is unhealthy,
    # and pick the unhealthy service none of whose dependencies are unhealthy.
    deps_of: dict[str, set[str]] = {}
    unhealthy: set[str] = set()
    stack = list(alerts)
    while stack:
        svc = stack.pop()
        if svc in deps_of:
            continue
        deps_line = DEPS.search(act("describe", service=svc)).group(1)
        deps_of[svc] = set() if deps_line == "(none)" else set(deps_line.split(", "))
        rate = float(ERROR_RATE.search(act("get_metrics", service=svc)).group(1))
        if rate > 5.0:
            unhealthy.add(svc)
            stack += sorted(deps_of[svc])       # only broken services can hide a broken dependency
    roots = sorted(s for s in unhealthy if not deps_of[s] & unhealthy)
    if len(roots) != 1:
        raise OracleFailed(f"expected one root candidate, got {roots}")
    svc = roots[0]
    logs = act("get_logs", service=svc)

    history = act("get_history", service=svc, limit=50)
    if m := BUILD.search(logs):
        bad = m.group(1)
        prev = re.search(DEPLOY_TO.format(svc=re.escape(svc), ver=re.escape(bad)), history, re.M)
        if not prev:
            raise OracleFailed(f"no deploy of {bad} in history of {svc}")
        act("rollback", service=svc, version=prev.group(1))
    elif "deadline exceeded" in logs or "worker pool exhausted" in logs:
        m = CONFIG.search(history)          # newest config change on the root
        if not m:
            raise OracleFailed(f"no config change in history of {svc}")
        act("edit_config", service=svc, key=m.group(1), value=int(m.group(2)))
    else:
        raise OracleFailed(f"unrecognised symptom at {svc}: {logs!r}")

    for attempt in range(verify_polls):
        if act("get_alerts") == "no alerts firing":
            break
        if attempt < verify_polls - 1:
            time.sleep(poll_interval_s)
    else:
        raise OracleFailed("alerts still firing after fix")
    return trace
