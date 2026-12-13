"""Grade a real episode from what the system does NOW, plus the spec's audit trail.

The metrics window mixes in errors from before the fix, so it is not used here.
Instead: wait for every process to be up, then send fresh probe requests.

resolved = every service answers probes successfully (reality)
           AND the root's own problem is gone in the spec (a real fix, not luck)
score    = same formula as the sim: 1 - min(0.5, 0.1 * collateral) if resolved, else 0
"""

import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from oncall.real.supervisor import Sandbox
from oncall.sim.grader import COLLATERAL_PENALTY, MAX_PENALTY, Grade, agent_events
from oncall.sim.health import own_problems

PROBES_PER_SERVICE = 10
REQUIRED_SUCCESS = 1.0      # a healthy service never fails here: no flaky physics to absorb
SETTLE_TIMEOUT_S = 15


@dataclass(frozen=True)
class RealGrade:
    grade: Grade
    probe_success: dict[str, float]    # service -> fraction of probes that returned 200
    settled: bool


def _probe(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api", timeout=5) as r:
            return r.status == 200
    except (urllib.error.HTTPError, OSError):
        return False


def _all_up(urls: dict[str, str]) -> bool:
    for url in urls.values():
        try:
            urllib.request.urlopen(url + "/healthz", timeout=0.5).read()
        except OSError:
            return False
    return True


def grade_from_parts(world, incident, start_t: int, urls: dict[str, str]) -> RealGrade:
    """Reality from probing `urls`; root fix and collateral from the spec `world`.
    Works from another process: only needs the services' URLs and the replayed spec."""
    end = time.time() + SETTLE_TIMEOUT_S
    while not _all_up(urls) and time.time() < end:    # a restart still in progress is not failure
        time.sleep(0.2)
    settled = _all_up(urls)

    success = {}
    for name in sorted(urls):
        ok = sum(_probe(urls[name]) for _ in range(PROBES_PER_SERVICE))
        success[name] = ok / PROBES_PER_SERVICE
    works = settled and all(v >= REQUIRED_SUCCESS for v in success.values())

    root_fixed = not own_problems(world.services[incident.root_service])
    resolved = works and root_fixed
    actions = agent_events(world, start_t)
    collateral = sum(e.service != incident.root_service for e in actions)
    score = 1.0 - min(MAX_PENALTY, COLLATERAL_PENALTY * collateral) if resolved else 0.0
    return RealGrade(Grade(score, resolved, root_fixed, works, len(actions), collateral), success, settled)


def grade_real(sb: Sandbox) -> RealGrade:
    return grade_from_parts(sb.world, sb.incident, sb.start_t, {n: sb.url(n) for n in sb.world.services})
