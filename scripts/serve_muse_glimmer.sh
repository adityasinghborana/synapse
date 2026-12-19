#!/bin/zsh
# Launches Muse Glimmer 1.5 (30B DENSE, meta-models/Muse-Glimmer-1.5-30B) on an
# OpenAI- and Anthropic-compatible local server, for Axon benchmarking.
#
# Muse Glimmer is a dense 52-layer transformer with NO routed experts, so (unlike
# the Qwen4 hybrid) there is no --expert-memory knob: the whole model is resident
# or spilled as one unit. It carries a vision tower (a muse-glimmer mmproj), so
# this script does NOT pass --language-only by default; set LANGUAGE_ONLY=1 for
# text-only serving.
#
# Env overrides:
#   MODEL          HF repo or local dir (default: meta-models/Muse-Glimmer-1.5-30B)
#   MODEL_DIR      local directory to serve instead of fetching from the Hub
#   SERVED_NAME    name exposed in the API (default: muse-glimmer-30b)
#   DRAFT          DFlash2 draft repo/dir; leave unset to use the family's draft
#   CTX            max context tokens (default: 32768; the model's native is 1048576)
#   MEM            Metal memory budget (default: auto = engine memory planner)
#   KV_FORMAT      int8 | bf16 (default: int8)
#   PORT           bind port (default: 8080)
#   LANGUAGE_ONLY  1 to skip the vision tower (default: 0)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B}"
SERVED_NAME="${SERVED_NAME:-muse-glimmer-30b}"
CTX="${CTX:-32768}"
MEM="${MEM:-auto}"
KV_FORMAT="${KV_FORMAT:-int8}"
PORT="${PORT:-8080}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-0}"
EXTRA_ARGS=("${@}")

ARGS=(
  --model "$MODEL"
  --served-model-name "$SERVED_NAME"
  --announce-served-name
  --kv-format "$KV_FORMAT"
  --max-context "$CTX"
  --max-memory "$MEM"
  --max-concurrent-requests 1
  --host 127.0.0.1
  --port "$PORT"
)

if [[ -n "${MODEL_DIR:-}" ]]; then
  ARGS+=(--model-dir "$MODEL_DIR" --offline)
fi
if [[ -n "${DRAFT:-}" ]]; then
  ARGS+=(--draft-model "$DRAFT")
fi
if [[ "$LANGUAGE_ONLY" == "1" ]]; then
  ARGS+=(--language-only)
fi

exec "${PYTHON:-.venv/bin/python}" install/launcher.py serve "${ARGS[@]}" "${EXTRA_ARGS[@]}"
