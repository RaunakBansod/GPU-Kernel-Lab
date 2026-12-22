#!/usr/bin/env python3
"""Compute empirical Roofline metrics and bottleneck classification."""
import argparse
import json
from pathlib import Path

def classify_bottleneck(ai: float, peak_tflops: float, peak_gbs: float, achieved_gflops: float) -> dict:
    ridge_point = (peak_tflops * 1000.0) / peak_gbs
    roof_gflops = min(peak_tflops * 1000.0, ai * peak_gbs)
    efficiency_pct = (achieved_gflops / roof_gflops) * 100.0 if roof_gflops > 0 else 0.0
    if efficiency_pct < 45.0:
        label = "latency/occupancy-bound"
    elif ai < ridge_point:
        label = "memory-bound"
    else:
        label = "compute-bound"
    return {
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "roof_gflops": round(roof_gflops, 2),
        "roof_efficiency_pct": round(efficiency_pct, 1),
        "bottleneck": label,
    }

def main():
    parser = argparse.ArgumentParser(description="Annotate a telemetry JSON manifest with Roofline metrics.")
    parser.add_argument("manifest", help="Path to results JSON file")
    args = parser.parse_args()
    p = Path(args.manifest)
    data = json.loads(p.read_text(encoding="utf-8"))
    dev = data["device"]
    for entry in data["benchmarks"]:
        peak = dev["peak_fp16_tc_tflops"] if entry["dtype"] == "fp16" else dev["peak_fp32_tflops"]
        ai = entry["performance"]["arithmetic_intensity"]
        gf = entry["performance"]["gflops"]
        entry["roofline"] = classify_bottleneck(ai, peak, dev["peak_dram_gbs"], gf)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated Roofline annotations in {p}")

if __name__ == "__main__":
    main()
