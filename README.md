# On-Call: an incident-response RL environment

A verifiable, multi-turn tool-use environment for [verifiers v1](https://github.com/PrimeIntellect-ai/verifiers). The agent is paged about an outage in a procedurally generated microservice system, investigates with tools, and has to fix the root cause. Reward comes from the final state of the system, never from the transcript.

- **Procedural and seeded:** every task is a `(seed, config)` recipe, so any rollout can be reproduced exactly.
- **State-based grading:** success means the root cause's own problem is gone *and* every service is healthy. Changes to healthy services cost reward.
- **Validated:** a scripted solver that sees only tool output solves every seed, and `vf-validate` checks gold and no-op on every task.
- **Difficulty knobs** close specific shortcuts: history noise, log noise, victims that blame their own timeout, and edge-only alerts.

## The task

Each task is a small dependency graph of services (4 to 16) with one injected fault:

| Fault | Visible as | Fix |
|---|---|---|
| Bad config push | a timeout set far outside its valid range | `edit_config` |
| Bad deploy | a new build that throws | `rollback` |

Failures propagate to callers, so a broken service makes everything that depends on it fail too. The agent sees symptoms, not causes. Root causes and victims raise identical alerts.

### Tools

| Tool | Kind | Returns |
|---|---|---|
| `get_alerts()` | read | firing alerts |
| `get_logs(service)` | read | recent log lines (evidence, never the answer) |
| `describe(service)` | read | version, dependencies, live config |
| `get_history(service=None, limit=10)` | read | deploys and config edits, newest first |
| `get_metrics(service)` | read | error rate and p99 latency (whether a service is sick, never why) |
| `edit_config(service, key, value)` | write | change an existing integer config key |
| `rollback(service, version)` | write | redeploy a version that service has run before |

The environment uses the `null` harness by default, so the model gets only these tools and no shell.

### Reward

```
resolved = root cause fixed AND every service healthy
reward   = 1.0 - min(0.5, 0.1 * collateral)   if resolved, else 0
```

`collateral` counts the agent's changes to services that were not broken. Metrics logged per rollout: `resolved`, `root_fixed`, `n_actions`, `collateral`.

## Quickstart

```bash
prime env install kirito/oncall-env
uv run vf-validate oncall_env -n 20 --runtime.type subprocess        # model-free gold / no-op check
uv run vf-run oncall_env -m <model> -n 30 -r 4 \
  --client.base-url <openai-compatible-url> --env.agent.runtime.type subprocess
```

## Configuration

Set taskset options with `--env.taskset.<name>` (CLI) or `env.taskset.<name>` (TOML).

| Option | Default | Effect |
|---|---|---|
| `num_tasks` | 200 | tasks in the set |
| `seed_offset` | 0 | first seed; use disjoint ranges for train and eval |
| `n_services` | 4 | services in the graph (2 to 16) |
| `n_noise` | **4** | harmless changes in history around the fault |
| `extra_edge_p` | 0.3 | density of extra dependency edges |
| `faults` | both | `["bad_config", "bad_deploy"]` |
| `log_noise` | 0 | max harmless log lines per service |
| `p_victim_timeout` | 0.0 | chance a victim logs its own deadline instead of blaming its upstream |
| `alert_scope` | `"all"` | `"edge"`: only `frontend` alerts; internal health needs `get_metrics` |
| `task.backend` | `"sim"` | `"real"`: real service processes per rollout (experimental, see below) |

**Use history noise.** With `n_noise = 0` the change history has exactly one entry: the fault and the value to revert to, so `get_history()` solves the task without diagnosis. Version 0.1.0 defaults to `n_noise = 4` for this reason.

### Presets

| Preset | Flags |
|---|---|
| easy | `--env.taskset.n-noise 4` (defaults) |
| hard | `--env.taskset.n-services 8 --env.taskset.n-noise 6 --env.taskset.extra-edge-p 0.5` |
| misleading | hard + `--env.taskset.log-noise 4 --env.taskset.p-victim-timeout 0.5` |
| misleading + edge | misleading + `--env.taskset.alert-scope edge` |

## Results

Qwen3-4B-Instruct-2507 with LoRA (rank 32), GRPO via prime-rl, 40 steps on easy tasks, then 15 more on edge-alert tasks. Held-out seeds start at 1,000,000. The trained adapter is on Hugging Face (see the model card for details).

| Setting | Base | After training |
|---|---|---|
| Easy, held-out (30 tasks × 4) | 22% | 99% (step 40) |
| Misleading logs, never trained on | 6% | 85% (step 40) |
| Misleading + edge alerts, matched eval | 52% (step 40) | 75% (step 55) |

**Caveats.** All "easy" results above used `n_noise = 0`, the old default. To reproduce them, pass `--env.taskset.n-noise 0`. That setting contains the history shortcut described above. The base model had the same shortcut available and failed mainly because it described fixes instead of calling a tool. The held-out seeds were also used to choose checkpoints, so treat these numbers as validation results. Each run used a single training seed.

## Real backend (experimental)

`--env.taskset.task.backend real` runs each rollout against real processes: one HTTP service per node, real deadlines, real log files, real metrics, and fixes applied as process restarts. The tools and output formats are unchanged. The services are small programs in this package, not production software.

Known limitations of this backend in 0.1.0:
- Log and alert wording deliberately matches the simulator, and `describe`/`get_history` come from the simulator's spec.
- Metrics live in process memory and reset when a service restarts, which hides most post-fix lag.
- Dependencies are called serially once per path, so large dense graphs can exceed timeouts the spec treats as valid.
- The grader requires every probe to succeed, which can fail correct fixes under heavy CPU contention.

Treat results from this backend as indicative, not as evidence of sim-to-real transfer.

## Repository

The package contains two modules. `oncall` is the simulator and the real backend, with no framework imports. `oncall_env` is the verifiers adapter. Training and evaluation configs live in the source repository (`train/`, `modal/`).

## License

Copyright (c) 2026 Kartik Goyal. Released under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- **Noncommercial use only.** Research, education, personal study and hobby use are permitted; commercial use is not. For a commercial licence, contact the author.
- **Credit is required.** Any copy or modified version you share must keep the `LICENSE` file, including its `Required Notice:` line naming the author. If you use this environment in published work, please cite it as: Kartik Goyal, *On-Call*, https://github.com/kartikgoyal137/oncall.

Versions up to 0.1.1 were released under Apache-2.0 and remain available under those terms.
