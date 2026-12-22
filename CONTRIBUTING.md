# Contributing to GPU-Kernel-Lab

## Adding a Kernel Optimization Step
1. Add your kernel header under `kernels/<family>/` following the versioned naming convention (`kN_*`, `vN_*`, `fN_*`).
2. Ensure non-power-of-2 shapes and unaligned strides pass numerical verification (`verify_arrays`) without `cudaErrorMisalignedAddress` or `NaN` propagation when `beta == 0.0f`.
3. Register the kernel in `harness/bench_runner.cu` and verify with `--l2-flush`.
4. Capture `ptxas` register/smem logs and Nsight Compute (`ncu`) metrics via `profiler/parse_ptxas.py` and `profiler/run_ncu.py`, then tag measured entries with `"provenance": "measured"` in `results/<sm_arch>/`.
