"""Out-of-distribution eval of trained adapters, fully detached on Modal.

    modal run --detach modal/eval_ood.py::main
Results: /runs/evals/<model>--<config>/ (traces) and /runs/evals/summary.txt

Both models go through the SAME vLLM server and the SAME vf-run settings, so the
adapter is the only difference between them.
"""

import os
import subprocess

import modal

URL = "https://kartikcodes137--oncall-vllm-vllm.us-east.modal.direct"
HELDOUT = ["--env.taskset.seed-offset", "1000000"]            # same 30 seeds as every baseline
HARD = ["--env.taskset.n-services", "8", "--env.taskset.n-noise", "6", "--env.taskset.extra-edge-p", "0.5",
        "--env.taskset.log-noise", "4", "--env.taskset.p-victim-timeout", "0.5"]
CONFIGS = {
    "easy": ["--env.taskset.n-noise", "0"],   # pinned: reported "easy" numbers used no history noise
    "misleading": HARD,
    "misleading-edge": HARD + ["--env.taskset.alert-scope", "edge"],
    # real backend: 8 services + history noise + edge-only alerts (real logs bring their own noise)
    "big-edge": ["--env.taskset.n-services", "8", "--env.taskset.n-noise", "6", "--env.taskset.extra-edge-p", "0.5",
                 "--env.taskset.alert-scope", "edge"],
}
MODELS = {"base": "Qwen/Qwen3-4B-Instruct-2507", "step40": "oncall-step40", "step55": "oncall-step55"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .uv_pip_install("verifiers==0.5.1")
    .add_local_file("pyproject.toml", "/opt/oncall/pyproject.toml", copy=True)
    .add_local_file("README.md", "/opt/oncall/README.md", copy=True)
    .add_local_dir("src", "/opt/oncall/src", copy=True)
    .run_commands("uv pip install --system --no-deps -e /opt/oncall")
    .add_local_file("scripts/analyze.py", "/opt/oncall/scripts/analyze.py")
    .add_local_dir("prompts", "/opt/oncall/prompts")
)
runs = modal.Volume.from_name("oncall-runs")
app = modal.App("oncall-eval")


@app.function(image=image, secrets=[modal.Secret.from_name("oncall-vllm")],
              volumes={"/runs": runs}, timeout=3 * 60 * 60,
              cpu=8, memory=8192)     # real backend: each concurrent rollout runs 4-8 service processes
def evaluate(model_key: str, config: str, tag: str = "", max_turns: int = 0,
             prompt: str = "default", n_tasks: int = 30, backend: str = "sim", settle_s: float = 0.0) -> str:
    out = (f"/runs/evals/{tag + '/' if tag else ''}{model_key}--{config}"
           + ("" if prompt == "default" else f"--{prompt}")
           + ("" if backend == "sim" else f"--{backend}-settle{settle_s:g}"))
    # wait out the server's cold start (proxy answers 503 until a replica is up)
    subprocess.run(["sh", "-c", f'for i in $(seq 1 90); do [ "$(curl -s -o /dev/null -w %{{http_code}} '
                    f'-H "Authorization: Bearer $VLLM_API_KEY" {URL}/v1/models)" = 200 ] && exit 0; sleep 10; done; exit 1'],
                   check=True)
    cmd = ["vf-run", "oncall_env", "-m", MODELS[model_key], "-n", str(n_tasks), "-r", "4", "-c", "8",
           "--client.base-url", f"{URL}/v1", "--client.api-key-var", "VLLM_API_KEY",
           "--env.agent.runtime.type", "subprocess", "-o", out, *HELDOUT, *CONFIGS[config],
           *(["--env.agent.max-turns", str(max_turns)] if max_turns else []),
           # "default" = the environment's own system prompt; otherwise a file from prompts/
           *([] if prompt == "default" else ["--env.taskset.system-prompt", f"/opt/oncall/prompts/{prompt}.txt"]),
           # real backend: each rollout runs a real sandbox; settle_s = bake time after changes
           *([] if backend == "sim" else ["--env.taskset.task.backend", backend, "--env.taskset.settle-s", str(settle_s)])]
    subprocess.run(cmd, check=True, cwd="/tmp", env=os.environ)
    run_dir = next(os.scandir(out)).path
    summary = subprocess.run(["python", "/opt/oncall/scripts/analyze.py", run_dir],
                             capture_output=True, text=True).stdout
    runs.commit()
    return f"### {model_key} / {config} / prompt={prompt} / backend={backend} settle={settle_s:g}\n{summary}"


@app.function(image=image, volumes={"/runs": runs}, timeout=4 * 60 * 60)
def all_evals(models: list[str], configs: list[str], tag: str = "", max_turns: int = 0,
              prompts: list[str] = ["default"], n_tasks: int = 30, backend: str = "sim",
              settles: list[float] = [0.0]) -> str:
    jobs = [(m, c, tag, max_turns, p, n_tasks, backend, st)
            for c in configs for m in models for p in prompts for st in settles]
    results = list(evaluate.starmap(jobs, return_exceptions=True))
    text = "\n".join(r if isinstance(r, str) else f"### {j} FAILED: {r!r}" for j, r in zip(jobs, results))
    folder = f"/runs/evals/{tag}" if tag else "/runs/evals"
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/summary.txt", "w") as f:
        f.write(text)
    runs.commit()
    return text


@app.local_entrypoint()
def main(models: str = "base,step40", configs: str = "easy,misleading,misleading-edge",
         tag: str = "", max_turns: int = 0, prompts: str = "default", n_tasks: int = 30,
         backend: str = "sim", settles: str = "0"):
    call = all_evals.spawn(models.split(","), configs.split(","), tag, max_turns, prompts.split(","), n_tasks,
                           backend, [float(x) for x in settles.split(",")])
    where = f"evals/{tag}/summary.txt" if tag else "evals/summary.txt"
    print(f"spawned eval sweep: {call.object_id}\nsummary will be at oncall-runs:/{where}")
