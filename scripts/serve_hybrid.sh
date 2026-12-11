#!/bin/zsh
# Launches the winning hybrid Qwen4-35B-A3B (UD-IQ2_M non-experts + blk.0..3 UD-Q4_K_M)
# on an OpenAI- and Anthropic-compatible local server for Axon.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR="${MODEL_DIR:-../hybrid-models/iq2nonexp-q4early4}"
MODEL="${MODEL:-unsloth/Qwen4-35B-A3B-GGUF:Hybrid-IQ2NonExpQ4Early4}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-hybrid}"
DRAFT="${DRAFT:-$(ls -d ~/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/* | head -n 1)}"
CTX="${CTX:-1048576}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MEM="${MEM:-17200M}"
EXPERT_MEM="${EXPERT_MEM:-auto}"
KV_FORMAT="${KV_FORMAT:-nvfp4}"
STATE_FORMAT="${STATE_FORMAT:-bf16}"
CONCURRENCY="${CONCURRENCY:-1}"
CACHE_DISK="${CACHE_DISK:-auto}"
EXTRA_ARGS=("${@}")

exec ./splash serve \
  --model "$MODEL" \
  --model-dir "$MODEL_DIR" \
  --draft-model "$DRAFT" \
  --served-model-name "$SERVED_NAME" \
  --announce-served-name \
  --language-only \
  --offline \
  --host "$BIND_HOST" \
  --port "$PORT" \
  --max-memory "$MEM" \
  --expert-memory "$EXPERT_MEM" \
  --kv-format "$KV_FORMAT" \
  --state-format "$STATE_FORMAT" \
  --max-context "$CTX" \
  --max-concurrent-requests "$CONCURRENCY" \
  --max-cache-disk "$CACHE_DISK" \
  "${EXTRA_ARGS[@]}"
