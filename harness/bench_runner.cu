#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "common/cuda_utils.cuh"
#include "common/device_specs.cuh"
#include "common/verify.cuh"
#include "reduction/reduction.cuh"
#include "gemm/sgemm_k1_to_k5.cuh"
#include "gemm/sgemm_k6_vec_transpose.cuh"
#include "gemm/sgemm_k7_warp_tiling.cuh"
#include "gemm/sgemm_k8_async_pipe.cuh"
#include "gemm/hgemm_k9_tensorcore.cuh"
#include "norm_softmax/online_softmax.cuh"
#include "norm_softmax/fused_rmsnorm.cuh"
#include "attention/flash_attention.cuh"

int main(int argc, char** argv) {
    int M = 2048, N = 2048, K = 2048;
    bool l2_flush = true;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) { M = N = K = std::stoi(argv[++i]); }
        else if (arg == "--no-l2-flush") { l2_flush = false; }
        else if (arg == "--json" && i + 1 < argc) { json_path = argv[++i]; }
    }

    DeviceSpecs dev = query_device_specs();
    printf("Device: %s (sm_%d%d, %d SMs, %.1f GB/s, %.1f FP32 TFLOP/s)\n",
           dev.name.c_str(), dev.major, dev.minor, dev.sm_count,
           dev.peak_dram_gbs, dev.peak_fp32_tflops);

    L2Flusher flusher;
    L2Flusher* flush_ptr = l2_flush ? &flusher : nullptr;

    // Allocate GEMM buffers
    size_t szA = size_t(M) * K, szB = size_t(K) * N, szC = size_t(M) * N;
    std::vector<float> hA(szA), hB(szB), hC(szC), hRef(szC);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hA) v = dist(rng);
    for (auto& v : hB) v = dist(rng);

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, szA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, szB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, szC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, szC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), szA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), szB * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    float alpha = 1.0f, beta = 0.0f;

    auto run_cublas = [&]() {
        // Row-major C = A * B => Col-major C^T = B^T * A^T
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                 &alpha, dB, N, dA, K, &beta, dRef, N));
    };
    TimingStats cublas_t = benchmark_kernel(run_cublas, 10, 30, flush_ptr);
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, szC * sizeof(float), cudaMemcpyDeviceToHost));
    double flops = 2.0 * M * N * K;
    double cublas_gflops = flops / (cublas_t.median_ms * 1e6);
    printf("[cuBLAS]       median=%.3f ms  GFLOP/s=%.1f  (100.0%%)\n", cublas_t.median_ms, cublas_gflops);

    auto run_sgemm_step = [&](const char* name, std::function<void()> launcher) {
        CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
        launcher();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
        VerifyResult vr = verify_arrays(hC.data(), hRef.data(), szC, 1e-3, 1e-3);
        TimingStats t = benchmark_kernel(launcher, 5, 25, flush_ptr);
        double gf = flops / (t.median_ms * 1e6);
        printf("[%-12s] median=%.3f ms  GFLOP/s=%.1f  (%.1f%% cuBLAS)  verify=%s (max_rel=%.2e)\n",
               name, t.median_ms, gf, 100.0 * gf / cublas_gflops,
               vr.passed ? "PASS" : "FAIL", vr.max_rel_err);
    };

    run_sgemm_step("k2_coalesced", [&]() {
        dim3 b(32, 32), g((N + 31) / 32, (M + 31) / 32);
        kernels::gemm::sgemm_k2_coalesced<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
    });
    run_sgemm_step("k3_smem_tile", [&]() {
        dim3 b(32, 32), g((N + 31) / 32, (M + 31) / 32);
        kernels::gemm::sgemm_k3_smem_tile<32><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
    });
    run_sgemm_step("k6_vec_trans", [&]() {
        dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
        kernels::gemm::sgemm_k6_vec_transpose<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
    });
    run_sgemm_step("k7_warp_tile", [&]() {
        dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
        kernels::gemm::sgemm_k7_warp_tiling<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
    });
    run_sgemm_step("k8_async_pip", [&]() {
        dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
        kernels::gemm::sgemm_k8_async_pipe<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
    });

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
    return 0;
}
