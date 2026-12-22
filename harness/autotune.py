#!/usr/bin/env python3
"""Compile-time template parameter sweeper for SGEMM k7/k8."""
import argparse
import itertools
import json
from pathlib import Path

SEARCH_SPACE = {
    "BM": [64, 128],
    "BN": [64, 128],
    "BK": [8, 16],
    "WM": [32, 64],
    "WN": [32, 64],
    "TM": [4, 8],
    "TN": [4, 8],
    "STAGES": [1, 2],
}

def is_valid_config(cfg: dict, max_smem_bytes: int = 49152) -> bool:
    if cfg["BM"] % cfg["WM"] != 0 or cfg["BN"] % cfg["WN"] != 0:
        return False
    warps = (cfg["BM"] // cfg["WM"]) * (cfg["BN"] // cfg["WN"])
    threads = warps * 32
    if threads < 64 or threads > 1024 or (threads % 32) != 0:
        return False
    if cfg["WM"] % cfg["TM"] != 0 or cfg["WN"] % cfg["TN"] != 0:
        return False
    smem = cfg["STAGES"] * ((cfg["BM"] + 4) * cfg["BK"] + cfg["BK"] * cfg["BN"]) * 4
    if smem > max_smem_bytes:
        return False
    return True

def generate_candidates(arch: str, max_smem: int = 49152) -> list[dict]:
    keys = list(SEARCH_SPACE.keys())
    valid = []
    for vals in itertools.product(*(SEARCH_SPACE[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        if arch == "sm_75" and cfg["STAGES"] > 2:
            continue
        if is_valid_config(cfg, max_smem):
            valid.append(cfg)
    return valid

def main():
    parser = argparse.ArgumentParser(description="Prune & export GEMM autotune configs.")
    parser.add_argument("--arch", default="sm_75")
    parser.add_argument("--max-smem", type=int, default=49152)
    parser.add_argument("--out", default="configs/sm_75_candidates.json")
    args = parser.parse_args()

    candidates = generate_candidates(args.arch, args.max_smem)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"arch": args.arch, "count": len(candidates), "candidates": candidates}, indent=2))
    print(f"Generated {len(candidates)} valid tile configs for {args.arch} -> {out_path}")

if __name__ == "__main__":
    main()
