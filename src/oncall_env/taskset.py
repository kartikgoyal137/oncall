"""verifiers v1 adapter: the ONLY place that maps the simulator onto verifiers."""

from dataclasses import asdict

import verifiers.v1 as vf

from oncall.sim.agent_tools import bind
from oncall.sim.generator import GenConfig
from oncall.sim.grader import grade
from oncall.sim.oracle import OracleFailed, solve
from oncall.sim.replay import cfg_from_dict, cfg_to_dict, rebuild
from oncall.sim.tasks import make_task
from oncall_env.toolset import OnCallState, OnCallToolset

SYSTEM_PROMPT = """You are the on-call engineer for a microservice system that is having an incident.
Use the tools to investigate and restore service. Change only what is necessary:
every change to production is a risk. Verify your fix before you finish.
When you are done, reply with a one-paragraph summary of the root cause and your fix."""

PROMPT = "You have been paged: users are seeing errors. Investigate and resolve the incident."


class OnCallData(vf.TaskData):
    seed: int
    cfg: dict
    settle_s: float = 0.0             # real backend: bake time after each change (0 = raw lag)


class OnCallTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()
    backend: str = "sim"              # "sim": simulated world; "real": real processes per rollout


class OnCallTask(vf.Task[OnCallData, OnCallState, OnCallTaskConfig]):
    @classmethod
    def toolsets(cls, config: OnCallTaskConfig) -> list[vf.Toolset]:
        if config.backend == "real":
            from oncall_env.real_toolset import RealOnCallToolset
            return [RealOnCallToolset(config.tools)]  # real sandbox lives in the tool server
        return [OnCallToolset(config.tools)]          # per-task: each rollout gets its own state

    async def setup(self, trace: vf.Trace) -> None:
        trace.state.seed, trace.state.cfg, trace.state.actions = self.data.seed, self.data.cfg, []

    async def finalize(self, trace: vf.Trace) -> None:
        world, incident, start_t = rebuild(trace.state.seed, trace.state.cfg, trace.state.actions)
        if self.config.backend == "real":
            # spec from replay (root fixed? collateral?), reality from fresh probes of the
            # still-running services (tool servers close only after finalize)
            from oncall.real.grader import grade_from_parts
            rg = grade_from_parts(world, incident, start_t, dict(trace.state.urls))
            trace.info["grade"] = asdict(rg.grade)
            trace.info["probe_success"] = rg.probe_success
        else:
            trace.info["grade"] = asdict(grade(world, incident, start_t))
        trace.info["incident"] = asdict(incident)     # saved for analysis; agent never sees it
        trace.info["actions"] = trace.state.actions

    @vf.reward(weight=1.0)
    async def incident_score(self, trace: vf.Trace) -> float:
        return trace.info["grade"]["score"]

    @vf.metric
    async def outcome(self, trace: vf.Trace) -> dict[str, float]:
        g = trace.info["grade"]
        return {k: float(g[k]) for k in ("resolved", "root_fixed", "n_actions", "collateral")}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free check: the text-only oracle solves this exact task."""
        if self.config.backend == "real":
            import tempfile
            import time
            from oncall.real.grader import grade_real
            from oncall.real.supervisor import Sandbox
            from oncall.real.tools import RealTools
            with tempfile.TemporaryDirectory() as d, Sandbox(self.data.seed, cfg_from_dict(self.data.cfg), d) as sb:
                time.sleep(2)
                try:
                    solve(RealTools(sb).call, verify_polls=20, poll_interval_s=1.0)
                except OracleFailed:
                    return False
                return grade_real(sb).grade.score == 1.0
        world, incident = make_task(self.data.seed, GenConfig(**{**self.data.cfg, "faults": tuple(self.data.cfg["faults"])}))
        start_t = world.clock
        try:
            solve(bind(world))
        except OracleFailed:
            return False
        return grade(world, incident, start_t).score == 1.0


class OnCallConfig(vf.TasksetConfig):
    num_tasks: int = 200
    seed_offset: int = 0              # e.g. 0 for train, 1_000_000 for held-out eval
    n_services: int = 4
    n_noise: int = 4                  # history noise: 0 leaves a one-line history that gives the answer
    extra_edge_p: float = 0.3
    faults: list[str] = ["bad_config", "bad_deploy"]
    log_noise: int = 0
    p_victim_timeout: float = 0.0
    alert_scope: str = "all"
    settle_s: float = 0.0             # real backend only: see oncall.real.supervisor.Sandbox
    task: OnCallTaskConfig = OnCallTaskConfig()


class OnCallTaskset(vf.Taskset[OnCallTask, OnCallConfig]):
    def load(self) -> list[OnCallTask]:
        c = self.config
        cfg = cfg_to_dict(GenConfig(n_services=c.n_services, n_noise=c.n_noise,
                                    extra_edge_p=c.extra_edge_p, faults=tuple(c.faults),
                                    log_noise=c.log_noise, p_victim_timeout=c.p_victim_timeout,
                                    alert_scope=c.alert_scope,
                                    real_physics=c.task.backend == "real"))
        return [
            OnCallTask(
                OnCallData(prompt=PROMPT, system_prompt=SYSTEM_PROMPT,
                           seed=c.seed_offset + i, cfg=cfg, settle_s=c.settle_s),
                c.task,
            )
            for i in range(c.num_tasks)
        ]


class OnCallEnvConfig(vf.EnvConfig):
    # null harness: the model gets ONLY our tools. A bash harness would hand it a shell.
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"}, max_turns=30)


class OnCallEnv(vf.Env[OnCallEnvConfig]):
    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        await agents.agent.run(task)
