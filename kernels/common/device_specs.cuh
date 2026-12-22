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

    DeviceSpecs s;
    s.name = p.name;
    s.major = p.major;
    s.minor = p.minor;
    s.sm_count = p.multiProcessorCount;
    s.l2_cache_bytes = p.l2CacheSize;

    int fp32_cores_per_sm = 64;
    double tc_fp16_mult = 8.0;
    double default_clock_ghz = 1.59;
    double default_mem_ghz = 5.0;

    if (p.major == 7 && p.minor == 5) {          // Turing (T4)
        fp32_cores_per_sm = 64;  tc_fp16_mult = 8.0;  default_clock_ghz = 1.59; default_mem_ghz = 5.0;
    } else if (p.major == 8 && p.minor == 0) {   // Ampere GA100 (A100)
        fp32_cores_per_sm = 64;  tc_fp16_mult = 16.0; default_clock_ghz = 1.41; default_mem_ghz = 1.215;
    } else if (p.major == 8 && p.minor == 6) {   // Ampere GA10x
        fp32_cores_per_sm = 128; tc_fp16_mult = 4.0;  default_clock_ghz = 1.70; default_mem_ghz = 9.5;
    } else if (p.major == 8 && p.minor == 9) {   // Ada Lovelace (L4 / RTX 40xx)
        fp32_cores_per_sm = 128; tc_fp16_mult = 4.0;  default_clock_ghz = 2.04; default_mem_ghz = 6.25;
    } else if (p.major >= 9) {                   // Hopper (H100)
        fp32_cores_per_sm = 128; tc_fp16_mult = 16.0; default_clock_ghz = 1.83; default_mem_ghz = 2.62;
    }

#if CUDART_VERSION < 13000
    int mem_clock_khz = 0, clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
    double clock_ghz = static_cast<double>(clock_khz) * 1e-6;
    double mem_ghz = static_cast<double>(mem_clock_khz) * 1e-6;
#else
    double clock_ghz = default_clock_ghz;
    double mem_ghz = default_mem_ghz;
#endif

    s.peak_dram_gbs = 2.0 * mem_ghz * (static_cast<double>(p.memoryBusWidth) / 8.0);
    s.peak_fp32_tflops = static_cast<double>(p.multiProcessorCount) * fp32_cores_per_sm * 2.0 * clock_ghz / 1e3;
    s.peak_fp16_tc_tflops = s.peak_fp32_tflops * tc_fp16_mult;
    return s;
}
