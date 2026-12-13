"""The same 7 agent tools, backed by the real sandbox.

Output formats match oncall.sim exactly, so the model sees the interface it was
trained on. What changes is where the answers come from:
- get_alerts / get_metrics: the services' real /metrics endpoints
- get_logs: the tail of the real log files (stack traces and all)
- describe / get_history: the spec, the way a real deploy system would answer
- edit_config / rollback: change the spec, then really restart the process
"""

import json
import urllib.request
from typing import Callable

from oncall.real.supervisor import Sandbox
from oncall.sim import tools as sim_tools
from oncall.sim.world import unknown_service_error

ALERT_ERROR_RATE = 5.0      # percent; same threshold the oracle used for "unhealthy"
LOG_TAIL_LINES = 15         # enough for a symptom plus one stack trace


def _metrics(sb: Sandbox, service: str) -> dict:
    try:
        with urllib.request.urlopen(sb.url(service) + "/metrics", timeout=2) as r:
            return json.loads(r.read())
    except OSError:
        # mid-restart the process is briefly down: that is real, show it as unreachable
        return {"requests": 0, "error_rate": None, "p99_latency_ms": None}


class RealTools:
    def __init__(self, sb: Sandbox):
        self.sb = sb
        self.tools: dict[str, Callable[..., str]] = {
            "get_alerts": self.get_alerts,
            "get_logs": self.get_logs,
            "describe": self.describe,
            "get_history": self.get_history,
            "get_metrics": self.get_metrics,
            "edit_config": sb.edit_config,
            "rollback": sb.rollback,
        }

    def call(self, name: str, **args) -> str:
        """Same contract as oncall.sim.agent_tools.bind(world)."""
        if name not in self.tools:
            return f"error: unknown tool {name!r}. tools: {', '.join(sorted(self.tools))}"
        return self.tools[name](**args)

    def get_alerts(self) -> str:
        names = sorted(self.sb.world.services)
        if self.sb.world.alert_scope == "edge":
            names = ["frontend"]
        firing = []
        for name in names:
            m = _metrics(self.sb, name)
            if m["error_rate"] is not None and m["requests"] > 0 and m["error_rate"] > ALERT_ERROR_RATE:
                firing.append(name)
        if not firing:
            return "no alerts firing"
        return "\n".join(f"ALERT {name}: elevated 5xx error rate" for name in firing)

    def get_metrics(self, service: str) -> str:
        if err := unknown_service_error(self.sb.world, service):
            return err
        m = _metrics(self.sb, service)
        if m["error_rate"] is None:
            return f"service: {service}\nerror: metrics endpoint unreachable (service restarting?)"
        return f"service: {service}\nerror_rate: {m['error_rate']:.1f}%\np99_latency_ms: {m['p99_latency_ms']:.0f}"

    def get_logs(self, service: str) -> str:
        if err := unknown_service_error(self.sb.world, service):
            return err
        path = self.sb.log_file(service)
        lines = path.read_text().splitlines() if path.exists() else []
        return "\n".join(lines[-LOG_TAIL_LINES:]) or "(no log lines)"

    def describe(self, service: str) -> str:
        return sim_tools.describe(self.sb.world, service)

    def get_history(self, service: str | None = None, limit: int = 10) -> str:
        return sim_tools.get_history(self.sb.world, service, limit)
