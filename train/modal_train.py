"""M6 GRPO training on Modal, fully detached.

Launch (laptop can be turned off afterwards):
    modal run --detach train/modal_train.py::main --experiment edge
Watch:     modal app logs oncall-grpo
Results:   modal volume get oncall-runs outputs/ ./runs/

Flow (all remote): pipeline() -> train(pilot, 3 steps) -> if it passes -> train(full, 40 steps).
"""

import os
import subprocess
import time

import modal

PRIME_RL_COMMIT = "494e7ee"   # pinned: training code must not change under a run
HOURS = 60 * 60
VENV = "/opt/prime-rl/.venv"


def venv_env() -> dict:
    """Activate prime-rl's venv for child processes: its launcher spawns helpers by bare name."""
    return {**os.environ, "VIRTUAL_ENV": VENV, "PATH": f"{VENV}/bin:{os.environ.get('PATH', '')}"}

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "build-essential", "curl", "libnuma-dev", "ninja-build")
    .pip_install("uv")
    .run_commands(
        # submodules are declared with SSH URLs; the builder has no SSH keys, so use HTTPS
        'git config --global url."https://github.com/".insteadOf "git@github.com:"',
        "git clone --recurse-submodules https://github.com/PrimeIntellect-ai/prime-rl /opt/prime-rl",
        f"cd /opt/prime-rl && git checkout {PRIME_RL_COMMIT} && git submodule update --init --recursive",
        "cd /opt/prime-rl && uv sync --all-extras",
    )
    # Our environment: copied in, installed into prime-rl's venv WITHOUT deps, so it
    # uses prime-rl's own verifiers/vllm versions instead of pulling different ones.
    .add_local_file("pyproject.toml", "/opt/oncall/pyproject.toml", copy=True)
    .add_local_file("README.md", "/opt/oncall/README.md", copy=True)
    .add_local_dir("src", "/opt/oncall/src", copy=True)
    .run_commands("uv pip install --python /opt/prime-rl/.venv/bin/python --no-deps -e /opt/oncall")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/root/.cache/huggingface"})
    # last: attached at container start, so editing the config needs no image rebuild
    .add_local_file("train/grpo_easy.toml", "/opt/oncall/train/grpo_easy.toml")
    .add_local_file("train/grpo_edge.toml", "/opt/oncall/train/grpo_edge.toml")
)

# Experiments: config + optional fork point. A fork loads another run's checkpoint (LoRA
# weights + optimizer) into a fresh run with a new config; --max-steps is the ABSOLUTE step.
FIRST_RUN = "/runs/outputs/full-20261211-2142"
EXPERIMENTS = {
    "easy": {"config": "grpo_easy.toml", "fork": None, "start": 0, "pilot_steps": 3},
    "edge": {"config": "grpo_edge.toml", "fork": f"{FIRST_RUN}/checkpoints/step_40", "start": 40, "pilot_steps": 2},
}

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
runs = modal.Volume.from_name("oncall-runs", create_if_missing=True)
app = modal.App("oncall-grpo")


@app.function(
    image=image,
    gpu="L40S:2",                  # GPU 0: vLLM inference, GPU 1: LoRA trainer
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs},
    timeout=8 * HOURS,
)
def train(run_name: str, config: str, extra_args: list[str], max_minutes: int) -> int:
    cmd = [
        "/opt/prime-rl/.venv/bin/rl", "@", f"/opt/oncall/train/{config}",
        "--output-dir", "/runs/outputs", "--run.name", run_name,
        "--no-monitors.prime",     # no Prime platform account; metrics stay in run logs
        *extra_args,
    ]
    print("launching:", " ".join(cmd), flush=True)
    start = time.time()
    try:
        # Hard cap: a hung run (e.g. a crashed engine the launcher never reaps) must not bill
        # until the 8h function timeout. Killing the process lets the container exit.
        code = subprocess.run(cmd, cwd="/opt/prime-rl", env=venv_env(), timeout=max_minutes * 60).returncode
    except subprocess.TimeoutExpired:
        code = 124
        print(f"{run_name}: KILLED after {max_minutes} min (hard timeout)", flush=True)
    print(f"{run_name}: exit {code} after {(time.time() - start) / 60:.1f} min", flush=True)
    runs.commit()
    return code


@app.function(image=image, volumes={"/runs": runs}, timeout=24 * HOURS)   # CPU conductor: ~free while waiting
def pipeline(experiment: str) -> str:
    exp = EXPERIMENTS[experiment]
    stamp = time.strftime("%Y%m%d-%H%M")
    fork = ["--resume.dir", exp["fork"]] if exp["fork"] else []
    pilot_name, full_name = f"{experiment}-pilot-{stamp}", f"{experiment}-full-{stamp}"
    pilot = train.remote(pilot_name, exp["config"], [
        *fork,
        "--max-steps", str(exp["start"] + exp["pilot_steps"]),
        "--orchestrator.batch-size", "32",          # 4 tasks x 8
        "--orchestrator.eval.interval", str(exp["pilot_steps"]),
    ], max_minutes=60)
    if pilot != 0:
        return f"pilot FAILED (exit {pilot}); full run NOT started. Logs: /runs/outputs/{pilot_name}/logs"
    full = train.remote(full_name, exp["config"], fork, max_minutes=6 * 60)
    return f"pilot ok; full run exit {full}. Outputs: /runs/outputs/{full_name}"


@app.function(image=image, timeout=30 * 60)   # CPU only: catches config/env errors before paying for GPUs
def check(config: str) -> str:
    """Dry-run the full config + load our taskset and validate a few tasks, inside the training image."""
    out = []
    for cmd in (
        ["/opt/prime-rl/.venv/bin/rl", "@", f"/opt/oncall/train/{config}", "--dry-run",
         "--output-dir", "/tmp", "--run.name", "check", "--no-monitors.prime"],
        ["/opt/prime-rl/.venv/bin/vf-validate", "oncall_env", "-n", "5", "--runtime.type", "subprocess"],
    ):
        r = subprocess.run(cmd, cwd="/opt/prime-rl", capture_output=True, text=True, env=venv_env())
        out.append(f"$ {' '.join(cmd[:3])} ... -> exit {r.returncode}\n{(r.stdout + r.stderr)[-2500:]}")
    return "\n\n".join(out)


@app.local_entrypoint()
def preflight(experiment: str = "easy"):
    print(check.remote(EXPERIMENTS[experiment]["config"]))


@app.local_entrypoint()
def main(experiment: str = "easy"):
    call = pipeline.spawn(experiment)            # returns immediately; the work lives on Modal
    print(f"spawned pipeline: {call.object_id}\nlogs: modal app logs oncall-grpo")
