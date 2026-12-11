#!/bin/zsh
# Benchmark driver: starts splash serve, runs a fixed prompt suite, collects
# tok/s + TTFT, stops the server, writes a JSON result.
#
# Usage: ./scripts/bench.sh <label> [model] [ctx]
#   label  - name for this run (used in output filename)
#   model  - default unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_M
#   ctx    - default 32768
#
# Output: results/<label>-<timestamp>.json
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL="${1:?usage: bench.sh <label> [model] [ctx] [extra_serve_args...]}"
MODEL="${2:-unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_M}"
CTX="${3:-32768}"
EXTRA_SERVE=("${@:4}")
PORT="${PORT:-8080}"
DRAFT="${DRAFT:-incoai/Qwen4-35B-A3B-DFlash2}"
RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"
TS=$(date +%Y%m%d-%H%M%S)
OUT="$RESULTS_DIR/${LABEL}-${TS}.json"

echo "== bench: label=$LABEL model=$MODEL ctx=$CTX port=$PORT extra=(${EXTRA_SERVE[*]}) =="

# 1. Start server in background
LOG="/tmp/splash-bench-${LABEL}-${TS}.log"
MODEL="$MODEL" CTX="$CTX" DRAFT="$DRAFT" ./scripts/serve_iq2.sh --port "$PORT" --no-webui "${EXTRA_SERVE[@]}" > "$LOG" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT

# 2. Wait for readiness (poll /ready until backend is loaded and warmed up)
echo "   waiting for server..."
for i in {1..180}; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server exited early; see $LOG"
    tail -n 30 "$LOG" || true
    exit 1
  fi
  if curl -sf "http://localhost:${PORT}/ready" > /dev/null 2>&1; then break; fi
  sleep 1
done
curl -sf "http://localhost:${PORT}/ready" > /dev/null 2>&1 || { echo "server failed to become ready; see $LOG"; tail -n 30 "$LOG" || true; exit 1; }

# 3. Fixed prompt suite (agent-style: code, tool-call, reasoning, long-context)
PROMPTS=(
  "Write a Python function that merges two sorted lists."
  "You are a coding assistant. Given this error traceback, explain the cause:\nTraceback (most recent call last):\n  File \"app.py\", line 42, in handle_request\n    result = cache[key]\nKeyError: 'session_9'\n"
  "Call the get_weather tool for Tokyo.\n\nAvailable tools: get_weather(city: str), search_files(pattern: str, path: str)"
  "Explain the difference between TCP and UDP in exactly three sentences."
  "Summarize the following in one sentence: The Apollo program was NASA's human spaceflight initiative to land humans on the Moon, culminating in Apollo 11 in 1969."
)

declare -a TOKPS WALLS DECODE_TOKPS TTFT_MS
for i in {1..${#PROMPTS[@]}}; do
  PROMPT="${PROMPTS[$i]}"
  PAYLOAD=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":256,"temperature":0,"stream":False}))' "$PROMPT")
  START=$(python3 -c 'import time; print(time.time())')
  RESP=$(curl -sf "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD")
  END=$(python3 -c 'import time; print(time.time())')
  METRICS=$(printf '%s' "$RESP" | python3 -c "
import json, sys
d = json.load(sys.stdin)
elapsed = max(0.001, $END - $START)
tokens = d.get('usage', {}).get('completion_tokens', 0)
t = d.get('timings', {})
decode_tps = float(t.get('predicted_per_second', 0.0) or 0.0)
prompt_ms = float(t.get('prompt_ms', 0.0) or 0.0)
wall_tps = tokens / elapsed
print(f'{round(wall_tps, 1)} {round(elapsed, 2)} {round(decode_tps, 1)} {round(prompt_ms, 1)} {tokens}')
")
  read -r TOKPS_VAL ELAPSED DECODE_VAL TTFT_VAL TOKENS <<< "$METRICS"
  TOKPS+=("$TOKPS_VAL")
  WALLS+=("$ELAPSED")
  DECODE_TOKPS+=("$DECODE_VAL")
  TTFT_MS+=("$TTFT_VAL")
  echo "   prompt $i: ${TOKENS} tokens in ${ELAPSED}s => wall ${TOKPS_VAL} tok/s (decode ${DECODE_VAL} tok/s, TTFT ${TTFT_VAL} ms)"
done

# Snapshot /status before teardown
curl -sf "http://localhost:${PORT}/status" > "${OUT%.json}.status.json" || true

# 4. Aggregate & 5. Write JSON
python3 - "$LABEL" "$MODEL" "$CTX" "$TS" "$OUT" "$LOG" "${(j:,:)TOKPS}" "${(j:,:)DECODE_TOKPS}" "${(j:,:)TTFT_MS}" "${(j:,:)WALLS}" <<'EOF'
import json, sys
label, model, ctx, ts, out, log, tokps_s, decode_s, ttft_s, walls_s = sys.argv[1:]
tokps = [float(x) for x in tokps_s.split(",") if x]
decode = [float(x) for x in decode_s.split(",") if x]
ttft = [float(x) for x in ttft_s.split(",") if x]
walls = [float(x) for x in walls_s.split(",") if x]
avg_tps = round(sum(tokps) / len(tokps), 1)
max_tps = round(max(tokps), 1)
avg_dec = round(sum(decode) / len(decode), 1)
max_dec = round(max(decode), 1)
avg_ttft = round(sum(ttft) / len(ttft), 1)
result = {
    "label": label,
    "model": model,
    "ctx": int(ctx),
    "timestamp": ts,
    "avg_tok_s": avg_tps,
    "max_tok_s": max_tps,
    "avg_decode_tok_s": avg_dec,
    "max_decode_tok_s": max_dec,
    "avg_ttft_ms": avg_ttft,
    "per_prompt_tok_s": tokps,
    "per_prompt_decode_tok_s": decode,
    "per_prompt_ttft_ms": ttft,
    "per_prompt_wall_s": walls,
    "server_log": log,
}
with open(out, "w") as f:
    json.dump(result, f, indent=2)
print(f"wrote {out}")
print(f"== done: wall avg {avg_tps} tok/s (max {max_tps}), decode avg {avg_dec} tok/s (max {max_dec}), TTFT avg {avg_ttft} ms ==")
EOF
