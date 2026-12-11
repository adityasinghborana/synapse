#!/usr/bin/env python3
"""Compares benchmark result JSONs produced by scripts/bench.sh.

Usage:
    python3 scripts/ab_compare.py results/*.json

Prints a side-by-side table of avg/max tok/s per label, and flags regressions
when comparing two runs of the same label.
"""
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:] if p.endswith(".json") and not p.endswith(".status.json")]
    if len(paths) < 2:
        print("usage: ab_compare.py results/a.json results/b.json [...]")
        return 1

    runs = [(p, load(p)) for p in paths]
    runs.sort(key=lambda t: t[1].get("timestamp", ""))

    hdr = f"{'label':<24} {'model':<44} {'ctx':>6} {'avg':>7} {'max':>7}  ts"
    print(hdr)
    print("-" * len(hdr))
    prev = {}
    for path, r in runs:
        label = r.get("label", "?")
        model = r.get("model", "?")
        ctx = r.get("ctx", 0)
        avg = r.get("avg_tok_s", 0)
        mx = r.get("max_tok_s", 0)
        ts = r.get("timestamp", "?")
        line = f"{label:<24} {model:<44} {ctx:>6} {avg:>7} {mx:>7}  {ts}"
        if label in prev:
            delta = avg - prev[label]
            pct = (delta / prev[label] * 100) if prev[label] else 0
            arrow = "+" if delta >= 0 else ""
            line += f"  ({arrow}{delta:.1f} tok/s, {arrow}{pct:.1f}%)"
        print(line)
        prev[label] = avg
    return 0


if __name__ == "__main__":
    sys.exit(main())
