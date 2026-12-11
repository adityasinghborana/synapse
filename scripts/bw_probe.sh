#!/bin/zsh
# Measures this Mac's GPU memory read bandwidth and prints the exact
# kClasses row to insert into runtime/metal/DeviceCapabilities.hpp.
#
# Methodology matches Splash's calibration constants: plain read of a
# 256 MiB private buffer, GPU held alone, best of N reps.
#
# BEFORE RUNNING: stop any splash generation (the probe steals GPU time
# from a running workload and vice versa). Plugged-in power recommended.
#
# Usage: ./scripts/bw_probe.sh [reps]
set -euo pipefail
cd "$(dirname "$0")/.."

REPS="${1:-5}"
echo "== GPU memory bandwidth probe (${REPS} reps, 256 MiB buffer) =="
echo "   Make sure NO generation is running, then press Enter..."
read -r

OUT=$(swift scripts/bw_probe.swift --reps "$REPS")
echo "$OUT"

BEST=$(echo "$OUT" | python3 -c 'import json,sys; print(json.load(sys.stdin)["best_bytes_per_second"])')
# Snap to the nearest 1.05^n grid point, the convention Splash's table uses.
ROW=$(python3 - "$BEST" <<'EOF'
import sys
best = float(sys.argv[1])
# Nearest 1.05^n from Splash's observed anchors (109.55 GB/s base).
import math
n = round(math.log(best / 109.553136383e9) / math.log(1.05))
snapped = 109.553136383e9 * (1.05 ** n)
num = f"{int(snapped):,}".replace(",", "'")
print(f"{{GpuClass::Apple9, 16, {num}}}")
EOF
)
echo
echo "== Insert this row into kClasses in runtime/metal/DeviceCapabilities.hpp =="
echo "   (sorted by family then core count: after the Apple9-10 row)"
echo "   $ROW"
echo
echo "Then run: python3 scripts/patch_calibration.py \"$BEST\""