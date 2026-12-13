"""vLLM OpenAI-compatible server for the On-Call baselines (and later, RL rollouts).

Deploy:  modal deploy modal/vllm_server.py
URL:     printed on deploy; client uses <url>/v1 with the key in .env (ONCALL_VLLM_KEY).
"""

import subprocess

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Trained LoRA adapters served next to the base model (name -> path on the oncall-runs volume).
# These are the raw PEFT adapters prime-rl broadcast to its own vLLM during training.
ADAPTERS = {
    "oncall-step40": "/runs/outputs/full-20261211-2142/broadcasts/step_40",
    "oncall-step55": "/runs/outputs/edge-full-20261212-0448/broadcasts/step_55",   # + edge-alert training
}
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
runs = modal.Volume.from_name("oncall-runs", create_if_missing=True)

app = modal.App("oncall-vllm")


@app.server(
    image=image,
    gpu="L4",                           # 24GB: 4B model in bf16 (~8GB) + KV cache; cheapest fit
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, "/runs": runs},
    secrets=[modal.Secret.from_name("oncall-vllm")],   # VLLM_API_KEY
    port=PORT,
    startup_timeout=15 * MINUTES,
    scaledown_window=3 * MINUTES,       # scale to zero soon after a run: idle time is billed
    target_concurrency=16,              # less KV cache than L40S: fewer parallel sequences
    unauthenticated=True,               # Modal proxy open; vLLM itself checks VLLM_API_KEY
)
class VLLM:
    @modal.enter()
    def start(self):
        self.proc = subprocess.Popen([
            "vllm", "serve", MODEL,
            "--served-model-name", MODEL,
            "--host", "0.0.0.0", "--port", str(PORT),
            "--max-model-len", "32768",
            "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
            "--enable-prefix-caching",      # rollouts share the system prompt + tool schemas
            "--enable-lora", "--max-lora-rank", "32", "--max-loras", str(len(ADAPTERS)),
            "--lora-modules", *[f"{name}={path}" for name, path in ADAPTERS.items()],
        ])                                  # vLLM reads VLLM_API_KEY from env and requires it

    @modal.exit()
    def stop(self):
        self.proc.terminate()
