#!/usr/bin/env bash
# Run oncall_env against an OpenRouter model. Usage: scripts/or_run.sh <model> [vf-run args...]
# Key comes from $OPENROUTER_API_KEY or ./.env (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${OPENROUTER_API_KEY:-}" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY or put it in oncall/.env}"
model="$1"; shift
exec uv run vf-run oncall_env -m "$model" \
  --client.base-url https://openrouter.ai/api/v1 \
  --client.api-key-var OPENROUTER_API_KEY \
  --env.agent.runtime.type subprocess \
  "$@"
