# GPU-Kernel-Lab

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-38bdf8?style=for-the-badge&logo=github)](https://raunakbansod.github.io/GPU-Kernel-Lab/)
[![CI & Deploy](https://github.com/RaunakBansod/GPU-Kernel-Lab/actions/workflows/ci-deploy.yml/badge.svg)](https://github.com/RaunakBansod/GPU-Kernel-Lab/actions/workflows/ci-deploy.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

**Live Interactive Roofline & WebGPU Compute Lab:** [https://raunakbansod.github.io/GPU-Kernel-Lab/](https://raunakbansod.github.io/GPU-Kernel-Lab/)

`GPU-Kernel-Lab` is a systems-engineered GPU kernel optimization suite, autotuning framework, Nsight Compute (`ncu`) Roofline telemetry pipeline, and live browser WebGPU compute lab—advancing step-by-step from naive memory-bound kernels to warp-tiled SGEMM, shared-memory Tensor Core WMMA, fused Online Softmax / RMSNorm, and multi-warp tiled FlashAttention.

## System Architecture

```mermaid
flowchart TB
    subgraph Kernels["1. Kernel & Shader Layer"]
        CUDA["CUDA C++ Templates (SGEMM k1-k8, HGEMM k9 WMMA, Softmax/RMSNorm, FlashAttn)"]
        WGSL["WebGPU WGSL Shaders (MatMul Naive->Tiled->4x4 RegBlock, Online Softmax)"]
        REF["Reference Oracles (cuBLASLt, CUB, PyTorch SDPA, FP64 CPU)"]
    end

    subgraph Control["2. Autotuner & Verification Harness"]
        TUNE["Tile Config Sweeper (BM, BN, BK, WM, WN, TM, TN)"]
        VER["Numerical Correctness & Edge-Shape Harness"]
        BENCH["L2-Flushed CUDA Event Benchmarker"]
    end

    subgraph Telemetry["3. Profiling & Roofline Pipeline"]
        PTX["ptxas Parser (Registers, Shared Mem, Spills)"]
        NCU["Nsight Compute CLI Extractor (Occupancy, DRAM/L2, Warp Stalls)"]
        ROOF["Empirical Roofline & Bottleneck Classifier"]
    end

    subgraph UI["4. Live WebGPU Lab & Telemetry Dashboard"]
        JSON["Versioned Telemetry Manifests (results/<sm_arch>/*.json)"]
        WEBGPU["Browser WebGPU Engine (GPU Timestamp Queries)"]
        DASH["Interactive Log-Log Roofline & Bottleneck Explorer"]
    end

    CUDA --> TUNE --> BENCH
    CUDA --> VER
    REF --> VER
    BENCH --> PTX --> ROOF
    BENCH --> NCU --> ROOF
    ROOF --> JSON --> DASH
    WGSL --> WEBGPU --> DASH
```

## Kernel Optimization Ladder

| Family | Progression | Key Microarchitecture Techniques |
| :--- | :--- | :--- |
| **Reduction** | `v0` → `v4` | Sequential addressing, first-add on load, `__shfl_down_sync` warp tail, grid-stride `float4` |
| **SGEMM (FP32)** | `k1` → `k8` | Coalescing, 32×32 smem tiling, 1D/2D register blocking, alignment-safe `float4` + transposed `As` (+4 bank-conflict pad), warp tiling + CTA L2 swizzling, `cp.async` double-buffering, `beta == 0` zero-read epilogue |
| **HGEMM (FP16 TC)** | `k9` | Shared-memory tiled `nvcuda::wmma` (16×16×16, bank-conflict-free padded `As`/`Bs`, boundary staging epilogue) |
| **Norm & Softmax** | `v0` → `v2` | Single-pass warp-shuffle Online Softmax & Fused Residual + RMSNorm with alignment-safe `float4` + scalar tail |
| **FlashAttention** | `f1` / `f2` | Multi-warp (128-thread) tiled SRAM attention, 4-thread butterfly `D` reduction (4× lower register pressure), padded shared memory, causal block-skipping |
| **WebGPU (WGSL)** | `naive` → `4×4 reg` + Softmax | Bounds-safe `if/else` tiling, 4×4 register blocking, GPU `timestamp-query` nanosecond profiling, strict VRAM cleanup |

## Repository Layout

```text
GPU-Kernel-Lab/
├── CMakeLists.txt                     # Multi-arch CUDA build (sm_75, sm_80, sm_86, sm_89, sm_90)
├── kernels/                           # CUDA C++ kernel headers (common, reduction, gemm, norm_softmax, attention)
├── harness/                           # bench_runner.cu + autotune.py parameter sweeper
├── profiler/                          # parse_ptxas.py, run_ncu.py, roofline.py
├── web/                               # Live WebGPU Compute Lab & Roofline Dashboard (GitHub Pages)
├── runners/                           # Dockerfile.cuda + Colab/Kaggle T4 notebook generator
├── results/sm_75/                     # Structured telemetry manifests (measured vs. target provenance)
├── .github/workflows/ci-deploy.yml    # Automated validation & GitHub Pages deployment
├── CONTRIBUTING.md
└── LICENSE                            # MIT License
```

## Quick Start

### 1. CUDA Build, `ptxas` Resource Parse & Benchmark
```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j 2>&1 | tee build/ptxas.log
python3 profiler/parse_ptxas.py build/ptxas.log --out results/sm_75/ptxas.json
./build/bench_runner --size 4096
```

### 2. Autotuner & Roofline Annotation
```bash
python3 harness/autotune.py --arch sm_75 --out configs/sm_75_candidates.json
python3 profiler/roofline.py results/sm_75/t4_baseline.json
```

### 3. Run Locally in Browser (WebGPU)
```bash
python3 -m http.server 8765
# Open http://localhost:8765/web/ in Chrome or Edge
```

### 4. No Local NVIDIA GPU?
Run `python3 runners/generate_notebooks.py` and open `runners/notebooks/gpu_kernel_lab_t4.ipynb` in Google Colab or Kaggle (Tesla T4 runtime).

## License
Released under the [MIT License](LICENSE). Copyright © 2026 Raunak Bansod.
