#!/usr/bin/env bash
# Run oncall_env against the Modal vLLM server. Usage: scripts/modal_run.sh [vf-run args...]
# Needs ONCALL_VLLM_URL and ONCALL_VLLM_KEY in env or ./.env.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${ONCALL_VLLM_URL:?deploy modal/vllm_server.py and put its URL in .env as ONCALL_VLLM_URL}"
: "${ONCALL_VLLM_KEY:?missing ONCALL_VLLM_KEY in .env}"
# Cold start: Modal's proxy returns 503 until a container is up (~1-5 min). Wait for vLLM.
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 10 -H "Authorization: Bearer $ONCALL_VLLM_KEY" "${ONCALL_VLLM_URL%/}/v1/models")
  [ "$code" = 200 ] && break
  [ "$i" = 1 ] && echo "waiting for vLLM on Modal (cold start)..." >&2
  sleep 10
done
[ "$code" = 200 ] || { echo "vLLM not ready after 15 min (last status $code)" >&2; exit 1; }
exec uv run vf-run oncall_env -m Qwen/Qwen3-4B-Instruct-2507 \
  --client.base-url "${ONCALL_VLLM_URL%/}/v1" \
  --client.api-key-var ONCALL_VLLM_KEY \
  --env.agent.runtime.type subprocess \
  "$@"
