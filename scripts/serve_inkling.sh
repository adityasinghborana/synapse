#!/bin/zsh
set -euo pipefail

model="mlx-community/Inkling-2-Mini-oQ3e-mtp"
draft="${DRAFT:-incoai/Inkling-2-Mini-DFlash2}"
model_args=(--model "$model")

if [[ -n "${MODEL_DIR:-}" ]]; then
  if [[ ! -r "$MODEL_DIR/config.json" ]]; then
    print -u2 -- "Inkling 2 Mini checkpoint missing at $MODEL_DIR. Set MODEL_DIR to the local oQ3e checkpoint."
    exit 1
  fi
  if [[ ! -r "$draft/config.json" ]]; then
    print -u2 -- "With MODEL_DIR set, set DRAFT to the local Inkling 2 Mini DFlash2 checkpoint directory."
    exit 1
  fi
  model_args+=(--model-dir "$MODEL_DIR" --offline)
fi

exec "${0:A:h}/../splash" serve \
  "${model_args[@]}" \
  --draft-model "$draft" \
  --weights original \
  --kv-format bf16 \
  --max-context "${CTX:-8K}" \
  --max-memory "${MEM:-18G}" \
  --max-concurrent-requests 1 \
  --max-cache-disk 0 \
  --host "${BIND_HOST:-127.0.0.1}" \
  --port "${PORT:-8081}" \
  "$@"
