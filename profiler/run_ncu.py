#!/usr/bin/env python3
"""Automated Nsight Compute (ncu) metric extractor."""
import argparse
import csv
import io
import json
import shutil
import subprocess
from pathlib import Path

METRICS = [
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_registers",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
]

def run_ncu(binary: str, extra_args: list[str]) -> list[dict]:
    if not shutil.which("ncu"):
        raise RuntimeError("Nsight Compute CLI ('ncu') not found in PATH.")
    cmd = ["ncu", "--csv", "--metrics", ",".join(METRICS), binary, *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    reader = csv.DictReader(io.StringIO(proc.stdout))
    return list(reader)

def main():
    parser = argparse.ArgumentParser(description="Collect Nsight Compute hardware counters.")
    parser.add_argument("--binary", default="./build/bench_runner")
    parser.add_argument("--out", default="results/ncu_metrics.json")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    rows = run_ncu(ns.binary, ns.args)
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} Nsight Compute records to {ns.out}")

if __name__ == "__main__":
    main()
