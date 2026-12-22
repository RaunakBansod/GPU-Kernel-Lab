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
    // DDR effective bandwidth: 2 * mem_clock * (bus_width / 8)
    s.peak_dram_gbs = 2.0 * (static_cast<double>(mem_clock_khz) * 1e3) *
                      (static_cast<double>(p.memoryBusWidth) / 8.0) / 1e9;

    int fp32_cores_per_sm = (p.major == 7) ? 64 : (p.major == 8 && p.minor == 0) ? 64 : 128;
    s.peak_fp32_tflops = static_cast<double>(p.multiProcessorCount) * fp32_cores_per_sm *
                         2.0 * (static_cast<double>(clock_khz) * 1e3) / 1e12;
    s.peak_fp16_tc_tflops = s.peak_fp32_tflops * ((p.major >= 8) ? 8.0 : 8.0);
    return s;
}
