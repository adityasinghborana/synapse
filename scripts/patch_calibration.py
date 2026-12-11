#!/usr/bin/env python3
"""Inserts a measured Apple9-16-core row into the kClasses calibration table.

Usage: python3 scripts/patch_calibration.py <bytes_per_second>

Snaps the value to the nearest 1.05^n grid point (Splash's convention),
inserts the row in sorted order, and preserves the static_assert ordering.
Run scripts/bw_probe.sh first to measure.
"""
import re
import sys
from pathlib import Path

HEADER = Path(__file__).resolve().parent.parent / "runtime/metal/DeviceCapabilities.hpp"


def snap_to_grid(bps: float) -> int:
    import math
    base = 109.553136383e9  # Splash's 10-core M4 anchor
    n = round(math.log(bps / base) / math.log(1.05))
    return int(base * (1.05 ** n))


def fmt(bps: int) -> str:
    return f"{bps:,}".replace(",", "'")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    bps = snap_to_grid(float(sys.argv[1]))
    row = f"{{GpuClass::Apple9, 16, {fmt(bps)}}}"

    src = HEADER.read_text()
    if "GpuClass::Apple9, 16," in src:
        # Replace existing measured row.
        src = re.sub(r"\{GpuClass::Apple9, 16, [\d']+\}", row, src)
        print(f"Updated Apple9-16 row to {row}")
    else:
        # Insert after the Apple9-10 row, keeping sorted order.
        anchor = "{GpuClass::Apple9, 10, 109'553'136'383},"
        if anchor not in src:
            print("ERROR: anchor row not found; table format changed?", file=sys.stderr)
            return 1
        src = src.replace(anchor, anchor + " " + row + ",", 1)
        print(f"Inserted {row} after the Apple9-10 row")

    # Drop the placeholder marker if present.
    src = src.replace(
        "        // PLACEHOLDER: patched by scripts/patch_calibration.py once bw_probe.sh measures this Mac.\n",
        "")
    HEADER.write_text(src)
    print(f"Patched {HEADER.relative_to(HEADER.parents[1])}")
    print("Rebuild with: make -j8")
    return 0


if __name__ == "__main__":
    sys.exit(main())