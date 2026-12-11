#!/bin/zsh
# Watches SSD read traffic during decode. Prints rolling stats every 2s and
# exits on Ctrl-C with totals, so you can pair the number with tok/s.
#
# Usage: ./scripts/ssd_watch.sh [interval_seconds]
set -u
INTERVAL="${1:-2}"
DISK="${DISK:-disk0}"
echo "== SSD read watch ($DISK, ${INTERVAL}s samples) — Ctrl-C to stop =="
printf "%-10s %-10s %-10s %s\n" TIME KB/t TPS MB/s
TOTAL_MB=0; SAMPLES=0
summarize() {
  echo
  echo "== TOTALS =="
  python3 -c "total=$TOTAL_MB; n=$SAMPLES; iv=$INTERVAL; print('samples:', n, ' avg MB/s:', round(total/n/iv, 1) if n else 'n/a')"
  exit 0
}
trap summarize INT
while true; do
  LINE=$(iostat -w "$INTERVAL" -c 1 2>/dev/null | awk -v d="$DISK" '
    NR<=2 {next}
    { for(i=1;i<=NF;i++) if ($i==d) {col=i; break} }
    col { print $col, $(col+1), $(col+2) }' | head -1)
  KBT=$(echo "$LINE" | awk '{print $1}')
  TPS=$(echo "$LINE" | awk '{print $2}')
  MB=$(echo "$LINE" | awk '{print $3}')
  printf "%-10s %-10s %-10s %s\n" "$(date +%H:%M:%S)" "$KBT" "$TPS" "$MB"
  TOTAL_MB=$(python3 -c "print($TOTAL_MB + float('${MB:-0}'))")
  SAMPLES=$((SAMPLES+1))
done
