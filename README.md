# GPU-Kernel-Lab

Step-by-step GPU kernel optimization, autotuning, Nsight Compute Roofline profiling, and interactive browser WebGPU compute benchmarking.

## Kernel Suite
- **Reduction (`v0`–`v4`)**: Interleaved -> sequential -> first-add -> warp-shuffle tail -> grid-stride `float4`.
- **SGEMM / HGEMM (`k1`–`k9`)**: Naive -> coalesced -> 32x32 shared-memory tile -> 1D/2D register blocking -> `float4` + transposed `As` -> warp tiling + CTA swizzling -> `cp.async` double buffering -> FP16 WMMA Tensor Core.
- **Fused Transformer Primitives**: Single-pass `float4` Online Softmax, Fused Residual + RMSNorm, and Tiled SRAM FlashAttention (`f1`/`f2` causal).
- **WebGPU Compute Lab (`web/`)**: Live WGSL MatMul (`naive` -> `tiled` -> `4x4 reg-blocked`) and Online Softmax with GPU timestamp queries, CPU FP64 verification, and an interactive Roofline + bottleneck dashboard.

## Quick Start

### CUDA Build & Benchmark
```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j 2>&1 | tee build/ptxas.log
python3 profiler/parse_ptxas.py build/ptxas.log --out results/sm_75/ptxas.json
./build/bench_runner --size 4096
```

### Autotuner & Roofline Pipeline
```bash
python3 harness/autotune.py --arch sm_75 --out configs/sm_75_candidates.json
python3 profiler/roofline.py results/sm_75/t4_baseline.json
```

### Browser WebGPU Lab & Dashboard
```bash
python3 -m http.server 8765
# Open http://localhost:8765/web/
```

## GitHub Pages Deployment
Push to `main` and enable **Settings -> Pages -> Source: GitHub Actions**. `.github/workflows/ci-deploy.yml` validates the Python tooling and deploys `web/` + `results/` automatically.
