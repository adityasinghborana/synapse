#!/usr/bin/env python3
"""Builds a heterogeneous Q4_K_M + IQ2_M split GGUF model directory.

Keeps all non-expert tensors (Q8_0 attention, shared experts, GDN, embeddings,
output head, router, norms) and the symlinked 11 GiB PLE shard from UD-Q4_K_M,
while selecting per-layer routed expert tensors (blk.L.ffn_{gate,up,down}_exps)
from either UD-Q4_K_M (--q4-layers) or UD-IQ2_M (remaining layers).

Usage:
    python3 scripts/build_hybrid_gguf.py --out-dir ../hybrid-models/q4nonexp-iq2m --q4-layers none
    python3 scripts/build_hybrid_gguf.py --out-dir ../hybrid-models/q4edge6-iq2m --q4-layers 0,1,36,37,38,39
"""
from __future__ import annotations

import argparse
import glob
import os
import struct
import sys
from pathlib import Path

GGUF_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}


def align_up(n: int, align: int = 32) -> int:
    return (n + align - 1) & ~(align - 1)


def read_str(f) -> bytes:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def skip_val(f, vt: int) -> None:
    if vt in (0, 1, 7):
        f.read(1)
    elif vt in (2, 3):
        f.read(2)
    elif vt in (4, 5, 6):
        f.read(4)
    elif vt in (10, 11, 12):
        f.read(8)
    elif vt == 8:
        read_str(f)
    elif vt == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            skip_val(f, et)
    else:
        raise ValueError(f"unsupported GGUF value type {vt}")


def parse_gguf(path: Path):
    with open(path, "rb") as f:
        magic, ver, n_tens, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        for _ in range(n_kv):
            _ = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(f, vt)
        kv_end = f.tell()
        tensors = []
        for _ in range(n_tens):
            name_b = read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            tt, off = struct.unpack("<IQ", f.read(12))
            tname, bs, bb = GGUF_TYPES[tt]
            elems = 1
            for d in dims:
                elems *= d
            nbytes = (elems // bs) * bb
            tensors.append({
                "name_b": name_b,
                "name": name_b.decode("utf-8"),
                "dims": dims,
                "tt": tt,
                "tname": tname,
                "off": off,
                "nbytes": nbytes,
            })
        data_start = align_up(f.tell(), 32)
    return ver, n_tens, n_kv, kv_end, data_start, tensors


def parse_layers(spec: str) -> set[int]:
    if not spec or spec.lower() == "none":
        return set()
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def default_snapshot(variant: str) -> Path:
    matches = sorted(glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/{variant}"
    )))
    if not matches:
        raise FileNotFoundError(f"cached {variant} not found")
    return Path(matches[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--q4-dir", type=Path, default=None)
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--nonexp-from", choices=("q4", "q2"), default="q4",
                    help="Which source provides non-expert tensors and GGUF KV header")
    ap.add_argument("--q4-layers", default="none", help="Expert layers kept at Q4_K_M, e.g. 'none' or '0,1,36-39'")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    q4_dir = args.q4_dir or default_snapshot("UD-Q4_K_M")
    q2_dir = args.q2_dir or default_snapshot("UD-IQ2_M")
    q4_layers = parse_layers(args.q4_layers)

    q4_s1 = sorted(q4_dir.glob("*-00001-of-*.gguf"))[0].resolve()
    q4_s2 = sorted(q4_dir.glob("*-00002-of-*.gguf"))[0].resolve()
    q2_s1 = sorted(q2_dir.glob("*-00001-of-*.gguf"))[0].resolve()

    ver, n_tens, n_kv, kv_end4, d4, t4_list = parse_gguf(q4_s1)
    _, _, _, kv_end2, d2, t2_list = parse_gguf(q2_s1)
    t2_map = {t["name"]: t for t in t2_list}
    if [t["name"] for t in t4_list] != [t["name"] for t in t2_list]:
        raise RuntimeError("Tensor lists do not match between Q4 and Q2 shards")

    # Decide source for every tensor and compute new offsets.
    plan = []
    cur_off = 0
    q4_exp_bytes = 0
    q2_exp_bytes = 0
    non_exp_bytes = 0
    for t4 in t4_list:
        name = t4["name"]
        if ".ffn_" in name and "_exps." in name:
            blk = int(name.split(".")[1])
            use_q2 = blk not in q4_layers
            src = t2_map[name] if use_q2 else t4
            if use_q2:
                q2_exp_bytes += src["nbytes"]
            else:
                q4_exp_bytes += src["nbytes"]
        else:
            use_q2 = args.nonexp_from == "q2"
            src = t2_map[name] if use_q2 else t4
            non_exp_bytes += src["nbytes"]
        plan.append((src, use_q2, cur_off))
        cur_off = align_up(cur_off + src["nbytes"], 32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_s1 = args.out_dir / "Qwen4-35B-A3B-Hybrid-00001-of-00002.gguf"
    out_s2 = args.out_dir / "Qwen4-35B-A3B-Hybrid-00002-of-00002.gguf"
    if out_s2.exists() or out_s2.is_symlink():
        out_s2.unlink()
    out_s2.symlink_to(q4_s2)

    # Build header + KV + updated tensor info table.
    with open(q4_s1, "rb") as f4, open(q2_s1, "rb") as f2, open(out_s1, "wb") as out:
        out.write(f2.read(kv_end2) if args.nonexp_from == "q2" else f4.read(kv_end4))
        for src, _, new_off in plan:
            nb = src["name_b"]
            out.write(struct.pack("<Q", len(nb)))
            out.write(nb)
            dims = src["dims"]
            out.write(struct.pack("<I", len(dims)))
            out.write(struct.pack(f"<{len(dims)}Q", *dims))
            out.write(struct.pack("<IQ", src["tt"], new_off))
        pad = align_up(out.tell(), 32) - out.tell()
        if pad:
            out.write(b"\x00" * pad)

        buf_size = 16 * 1024 * 1024
        for src, use_q2, new_off in plan:
            fsrc = f2 if use_q2 else f4
            base = d2 if use_q2 else d4
            fsrc.seek(base + src["off"])
            rem = src["nbytes"]
            while rem > 0:
                chunk = fsrc.read(min(buf_size, rem))
                if not chunk:
                    raise EOFError(f"unexpected EOF reading {src['name']}")
                out.write(chunk)
                rem -= len(chunk)
            pad = align_up(src["nbytes"], 32) - src["nbytes"]
            if pad:
                out.write(b"\x00" * pad)

    print(f"Wrote {out_s1} ({out_s1.stat().st_size / (1<<30):.2f} GiB) + symlink {out_s2.name}")
    print(f"  non_exp ({args.nonexp_from}): {non_exp_bytes / (1<<20):.1f} MiB")
    print(f"  experts q4 ({len(q4_layers)} layers): {q4_exp_bytes / (1<<20):.1f} MiB")
    print(f"  experts q2 ({40 - len(q4_layers)} layers): {q2_exp_bytes / (1<<20):.1f} MiB")
    print(f"  total experts: {(q4_exp_bytes + q2_exp_bytes) / (1<<20):.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
