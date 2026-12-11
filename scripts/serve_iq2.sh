#!/bin/zsh
# Launches Qwen4-35B-A3B UD-IQ2_M with the validated config.
# Flags locked in by the field trials (see PLAN.md):
#   --max-memory 17G   Fits cleanly under 24 GB with desktop apps open while
#                      holding all 12.5 GiB of routed experts resident.
#   --language-only    REQUIRED: multimodal mode wastes 191 MiB/request on the
#                      vision arena and causes TTFT spikes.
#   --kv-format nvfp4  KV compression, validated in the Dec-11 sessions.
#   --ple-memory auto  LOCKED by the A/B: every spare byte goes to experts.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_M}"
DRAFT="${DRAFT:-incoai/Qwen4-35B-A3B-DFlash2}"
CTX="${CTX:-32768}"
PORT="${PORT:-8080}"
MEM="${MEM:-17G}"
CONCURRENCY="${CONCURRENCY:-1}"
CACHE_DISK="${CACHE_DISK:-0}"
EXTRA_ARGS=("${@}")

exec ./splash serve \
  --model "$MODEL" \
  --draft-model "$DRAFT" \
  --language-only \
  --max-memory "$MEM" \
  --kv-format nvfp4 \
  --max-context "$CTX" \
  --max-concurrent-requests "$CONCURRENCY" \
  --max-cache-disk "$CACHE_DISK" \
  --port "$PORT" \
  "${EXTRA_ARGS[@]}"
