#pragma once
#include <cuda_runtime.h>
#include <string>
#include "cuda_utils.cuh"

struct DeviceSpecs {
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int l2_cache_bytes = 0;
    double peak_dram_gbs = 0.0;
    double peak_fp32_tflops = 0.0;
    double peak_fp16_tc_tflops = 0.0;
};

inline DeviceSpecs query_device_specs(int device = 0) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));
    int mem_clock_khz = 0;
    int clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));

    DeviceSpecs s;
    s.name = p.name;
    s.major = p.major;
    s.minor = p.minor;
    s.sm_count = p.multiProcessorCount;
    s.l2_cache_bytes = p.l2CacheSize;

    // Effective DRAM bandwidth: 2 (DDR) * mem_clock * (bus_width / 8)
    s.peak_dram_gbs = 2.0 * (static_cast<double>(mem_clock_khz) * 1e3) *
                      (static_cast<double>(p.memoryBusWidth) / 8.0) / 1e9;

    // Architecture-accurate FP32 cores/SM and FP16 Tensor Core (FP32 accumulate) multipliers
    int fp32_cores_per_sm = 64;
    double tc_fp16_mult = 8.0;
    if (p.major == 7 && p.minor == 5) {          // Turing (T4, RTX 20xx)
        fp32_cores_per_sm = 64;
        tc_fp16_mult = 8.0;
    } else if (p.major == 8 && p.minor == 0) {   // Ampere GA100 (A100)
        fp32_cores_per_sm = 64;
        tc_fp16_mult = 16.0;
    } else if (p.major == 8 && p.minor == 6) {   // Ampere GA10x (RTX 30xx / A10)
        fp32_cores_per_sm = 128;
        tc_fp16_mult = 4.0;
    } else if (p.major == 8 && p.minor == 9) {   // Ada Lovelace (L4, RTX 40xx)
        fp32_cores_per_sm = 128;
        tc_fp16_mult = 4.0;
    } else if (p.major >= 9) {                   // Hopper (H100) and newer
        fp32_cores_per_sm = 128;
        tc_fp16_mult = 16.0;
    }

    s.peak_fp32_tflops = static_cast<double>(p.multiProcessorCount) * fp32_cores_per_sm *
                         2.0 * (static_cast<double>(clock_khz) * 1e3) / 1e12;
    s.peak_fp16_tc_tflops = s.peak_fp32_tflops * tc_fp16_mult;
    return s;
}
