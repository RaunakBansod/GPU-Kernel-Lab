#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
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

struct BenchRecord {
    std::string family, version, dtype, shape, reference;
    bool passed;
    double max_rel_err;
    float median_ms, p95_ms;
    double gflops, dram_gbs, pct_ref, ai;
};

static void write_json_manifest(const std::string& path, const DeviceSpecs& dev,
                                bool l2_flush, const std::vector<BenchRecord>& recs) {
    std::ofstream out(path);
    out << std::fixed << std::setprecision(4);
    out << "{\n  \"run_id\": \"live_sm" << dev.major << dev.minor << "\",\n";
    out << "  \"backend\": \"cuda\",\n";
    out << "  \"device\": {\n"
        << "    \"name\": \"" << dev.name << "\",\n"
        << "    \"arch\": \"sm_" << dev.major << dev.minor << "\",\n"
        << "    \"sm_count\": " << dev.sm_count << ",\n"
        << "    \"peak_dram_gbs\": " << dev.peak_dram_gbs << ",\n"
        << "    \"peak_fp32_tflops\": " << dev.peak_fp32_tflops << ",\n"
        << "    \"peak_fp16_tc_tflops\": " << dev.peak_fp16_tc_tflops << "\n  },\n";
    out << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        out << "    {\n"
            << "      \"family\": \"" << r.family << "\", \"version\": \"" << r.version
            << "\", \"dtype\": \"" << r.dtype << "\", \"provenance\": \"measured\", \"shape\": \"" << r.shape << "\",\n"
            << "      \"verification\": {\"passed\": " << (r.passed ? "true" : "false")
            << ", \"max_rel_err\": " << std::scientific << r.max_rel_err << std::fixed
            << ", \"reference\": \"" << r.reference << "\"},\n"
            << "      \"timing\": {\"median_ms\": " << r.median_ms << ", \"p95_ms\": " << r.p95_ms
            << ", \"l2_flushed\": " << (l2_flush ? "true" : "false") << "},\n"
            << "      \"performance\": {\"gflops\": " << r.gflops << ", \"dram_gbs\": " << r.dram_gbs
            << ", \"pct_of_reference\": " << r.pct_ref << ", \"arithmetic_intensity\": " << r.ai << "},\n"
            << "      \"resources\": {\"registers_per_thread\": 0, \"shared_mem_bytes\": 0, \"spills_bytes\": 0, \"achieved_occupancy_pct\": 0.0, \"top_stall_reason\": \"run_ncu\"}\n"
            << "    }" << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    printf("Wrote telemetry manifest -> %s (%zu records)\n", path.c_str(), recs.size());
}

int main(int argc, char** argv) {
    int M = 2048, N = 2048, K = 2048;
    std::string family = "all";
    bool l2_flush = true;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) { M = N = K = std::stoi(argv[++i]); }
        else if (arg == "--family" && i + 1 < argc) { family = argv[++i]; }
        else if (arg == "--no-l2-flush") { l2_flush = false; }
        else if (arg == "--json" && i + 1 < argc) { json_path = argv[++i]; }
    }

    DeviceSpecs dev = query_device_specs();
    printf("Device: %s (sm_%d%d, %d SMs, %.1f GB/s, %.1f FP32 TFLOP/s)\n",
           dev.name.c_str(), dev.major, dev.minor, dev.sm_count,
           dev.peak_dram_gbs, dev.peak_fp32_tflops);

    L2Flusher flusher;
    L2Flusher* flush_ptr = l2_flush ? &flusher : nullptr;
    std::vector<BenchRecord> records;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto want = [&](const char* f) { return family == "all" || family == f; };

    // 0. Reduction (v0, v4) verified against CPU FP64 sum
    if (want("reduction")) {
        const int n = 1 << 25; // 32M floats (128 MiB)
        std::vector<float> hx(n);
        double ref_sum = 0.0;
        for (int i = 0; i < n; ++i) { hx[i] = dist(rng); ref_sum += static_cast<double>(hx[i]); }
        float *dx, *dpart, *dfinal;
        int blocks_v0 = (n + 255) / 256;
        int blocks_v4 = dev.sm_count * 8;
        CUDA_CHECK(cudaMalloc(&dx, size_t(n) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dpart, size_t(blocks_v0) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dfinal, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), size_t(n) * sizeof(float), cudaMemcpyHostToDevice));

        auto run_red = [&](const char* ver, std::function<void()> fn, int n_blocks) {
            fn(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hpart(n_blocks);
            CUDA_CHECK(cudaMemcpy(hpart.data(), dpart, size_t(n_blocks) * sizeof(float), cudaMemcpyDeviceToHost));
            double gpu_sum = 0.0;
            for (float v : hpart) gpu_sum += static_cast<double>(v);
            float gpu_f = static_cast<float>(gpu_sum), ref_f = static_cast<float>(ref_sum);
            VerifyResult vr = verify_arrays(&gpu_f, &ref_f, 1, 1e-3, 1e-2);
            TimingStats t = benchmark_kernel(fn, 5, 25, flush_ptr);
            double bytes = double(n) * sizeof(float);
            double gbs = bytes / (t.median_ms * 1e6);
            printf("[%-14s] median=%.3f ms  DRAM=%.1f GB/s (%.1f%% peak) verify=%s\n",
                   ver, t.median_ms, gbs, 100.0 * gbs / dev.peak_dram_gbs, vr.passed ? "PASS" : "FAIL");
            records.push_back({"reduction", ver, "fp32", "32M floats", "CPU_FP64", vr.passed, vr.max_rel_err,
                               t.median_ms, t.p95_ms, double(n) / (t.median_ms * 1e6), gbs,
                               100.0 * gbs / dev.peak_dram_gbs, 0.25});
        };

        run_red("v0_interleaved", [&]() {
            kernels::reduction::reduce_v0_interleaved<<<blocks_v0, 256, 256 * sizeof(float)>>>(dx, dpart, n);
        }, blocks_v0);
        run_red("v4_vec4_stride", [&]() {
            kernels::reduction::reduce_v4_grid_stride_vec4<<<blocks_v4, 256>>>(dx, dpart, n);
        }, blocks_v4);

        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dpart)); CUDA_CHECK(cudaFree(dfinal));
    }

    // 1. SGEMM (k1..k8) vs cuBLAS
    if (want("sgemm")) {
        size_t szA = size_t(M) * K, szB = size_t(K) * N, szC = size_t(M) * N;
        std::vector<float> hA(szA), hB(szB), hC(szC), hRef(szC);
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
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                     &alpha, dB, N, dA, K, &beta, dRef, N));
        };
        TimingStats cublas_t = benchmark_kernel(run_cublas, 10, 30, flush_ptr);
        CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, szC * sizeof(float), cudaMemcpyDeviceToHost));
        double flops = 2.0 * M * N * K;
        double bytes = 4.0 * (double(szA) + szB + szC);
        double cublas_gf = flops / (cublas_t.median_ms * 1e6);
        std::string shp = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        printf("[cuBLAS        ] median=%.3f ms  GFLOP/s=%.1f\n", cublas_t.median_ms, cublas_gf);

        auto run_s = [&](const char* ver, std::function<void()> fn) {
            CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
            fn(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
            VerifyResult vr = verify_arrays(hC.data(), hRef.data(), szC, 1e-3, 1e-3);
            TimingStats t = benchmark_kernel(fn, 5, 25, flush_ptr);
            double gf = flops / (t.median_ms * 1e6);
            double gbs = bytes / (t.median_ms * 1e6);
            printf("[%-14s] median=%.3f ms  GFLOP/s=%.1f (%.1f%%) verify=%s\n",
                   ver, t.median_ms, gf, 100.0 * gf / cublas_gf, vr.passed ? "PASS" : "FAIL");
            records.push_back({"sgemm", ver, "fp32", shp, "cuBLAS", vr.passed, vr.max_rel_err,
                               t.median_ms, t.p95_ms, gf, gbs, 100.0 * gf / cublas_gf, flops / bytes});
        };

        run_s("k1_naive", [&]() {
            dim3 b(32, 32), g((M + 31) / 32, (N + 31) / 32);
            kernels::gemm::sgemm_k1_naive<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k2_coalesced", [&]() {
            dim3 b(32, 32), g((N + 31) / 32, (M + 31) / 32);
            kernels::gemm::sgemm_k2_coalesced<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k3_smem_tile", [&]() {
            dim3 b(32, 32), g((N + 31) / 32, (M + 31) / 32);
            kernels::gemm::sgemm_k3_smem_tile<32><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k4_reg_1d", [&]() {
            dim3 b(512), g((N + 63) / 64, (M + 63) / 64);
            kernels::gemm::sgemm_k4_reg_1d<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k5_reg_2d", [&]() {
            dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
            kernels::gemm::sgemm_k5_reg_2d<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k6_vec_trans", [&]() {
            dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
            kernels::gemm::sgemm_k6_vec_transpose<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k7_warp_tile", [&]() {
            dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
            kernels::gemm::sgemm_k7_warp_tiling<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });
        run_s("k8_async_pip", [&]() {
            dim3 b(256), g((N + 127) / 128, (M + 127) / 128);
            kernels::gemm::sgemm_k8_async_pipe<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC);
        });

        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
    }

    // 2. HGEMM Tensor Core (k9) vs cuBLAS FP16
    if (want("hgemm")) {
        size_t szA = size_t(M) * K, szB = size_t(K) * N, szC = size_t(M) * N;
        std::vector<half> hA(szA), hB(szB);
        std::vector<float> hC(szC), hRef(szC);
        for (size_t i = 0; i < szA; ++i) hA[i] = __float2half(dist(rng));
        for (size_t i = 0; i < szB; ++i) hB[i] = __float2half(dist(rng));
        half *dA, *dB; float *dC, *dRef;
        CUDA_CHECK(cudaMalloc(&dA, szA * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dB, szB * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dC, szC * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRef, szC * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), szA * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), szB * sizeof(half), cudaMemcpyHostToDevice));

        cublasHandle_t handle;
        CUBLAS_CHECK(cublasCreate(&handle));
        float alpha = 1.0f, beta = 0.0f;
        auto run_ref = [&]() {
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                      dB, CUDA_R_16F, N, dA, CUDA_R_16F, K, &beta,
                                      dRef, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        TimingStats rt = benchmark_kernel(run_ref, 5, 20, flush_ptr);
        CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, szC * sizeof(float), cudaMemcpyDeviceToHost));
        auto run_k9 = [&]() {
            dim3 b(256), g((N + 63) / 64, (M + 63) / 64);
            kernels::gemm::hgemm_k9_tensorcore_wmma<<<g, b>>>(M, N, K, dA, dB, dC);
        };
        run_k9(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
        VerifyResult vr = verify_arrays(hC.data(), hRef.data(), szC, 2e-2, 2e-2);
        TimingStats t = benchmark_kernel(run_k9, 5, 25, flush_ptr);
        double flops = 2.0 * M * N * K;
        double bytes = 2.0 * (double(szA) + szB) + 4.0 * szC;
        double gf = flops / (t.median_ms * 1e6), ref_gf = flops / (rt.median_ms * 1e6);
        printf("[k9_tensorcore ] median=%.3f ms  GFLOP/s=%.1f (%.1f%%) verify=%s\n",
               t.median_ms, gf, 100.0 * gf / ref_gf, vr.passed ? "PASS" : "FAIL");
        records.push_back({"hgemm", "k9_tensorcore_wmma", "fp16",
                           std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K),
                           "cuBLAS_FP16", vr.passed, vr.max_rel_err, t.median_ms, t.p95_ms,
                           gf, bytes / (t.median_ms * 1e6), 100.0 * gf / ref_gf, flops / bytes});
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
    }

    // 3. Online Softmax (v2) & Fused RMSNorm with real CPU FP64 verification
    if (want("softmax") || want("rmsnorm")) {
        int rows = 4096, cols = 4096, check_rows = 8;
        size_t n = size_t(rows) * cols;
        std::vector<float> hx(n), hres(n), hw(cols, 1.0f), hout(size_t(check_rows) * cols), href(size_t(check_rows) * cols);
        for (auto& v : hx) v = dist(rng);
        for (auto& v : hres) v = dist(rng);
        float *dx, *dres, *dw, *dout;
        CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dres, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, cols * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dres, hres.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

        if (want("softmax")) {
            auto fn = [&]() { kernels::norm_softmax::softmax_v2_vec4_online<<<rows, 256>>>(dx, dout, rows, cols); };
            fn(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < check_rows; ++r) {
                double m = -1e300;
                for (int c = 0; c < cols; ++c) m = std::max(m, double(hx[r * cols + c]));
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += std::exp(double(hx[r * cols + c]) - m);
                for (int c = 0; c < cols; ++c) href[r * cols + c] = float(std::exp(double(hx[r * cols + c]) - m) / s);
            }
            VerifyResult vr = verify_arrays(hout.data(), href.data(), hout.size(), 1e-4, 1e-6);
            TimingStats t = benchmark_kernel(fn, 5, 25, flush_ptr);
            double bytes = 2.0 * n * sizeof(float), gbs = bytes / (t.median_ms * 1e6);
            printf("[softmax_v2    ] median=%.3f ms  DRAM=%.1f GB/s  verify=%s\n",
                   t.median_ms, gbs, vr.passed ? "PASS" : "FAIL");
            records.push_back({"softmax", "v2_vec4_online", "fp32", "4096x4096", "CPU_FP64",
                               vr.passed, vr.max_rel_err, t.median_ms, t.p95_ms, (5.0 * n) / (t.median_ms * 1e6),
                               gbs, 100.0 * gbs / dev.peak_dram_gbs, 0.625});
        }
        if (want("rmsnorm")) {
            float eps = 1e-5f;
            auto fn = [&]() { kernels::norm_softmax::fused_rmsnorm_vec4<<<rows, 256>>>(dx, dres, dw, dout, rows, cols, eps); };
            fn(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < check_rows; ++r) {
                double ss = 0.0;
                for (int c = 0; c < cols; ++c) { double v = double(hx[r * cols + c]) + hres[r * cols + c]; ss += v * v; }
                double inv = 1.0 / std::sqrt(ss / cols + eps);
                for (int c = 0; c < cols; ++c) href[r * cols + c] = float((double(hx[r * cols + c]) + hres[r * cols + c]) * inv * hw[c]);
            }
            VerifyResult vr = verify_arrays(hout.data(), href.data(), hout.size(), 1e-4, 1e-5);
            TimingStats t = benchmark_kernel(fn, 5, 25, flush_ptr);
            double bytes = 3.0 * n * sizeof(float), gbs = bytes / (t.median_ms * 1e6);
            printf("[fused_rmsnorm ] median=%.3f ms  DRAM=%.1f GB/s  verify=%s\n",
                   t.median_ms, gbs, vr.passed ? "PASS" : "FAIL");
            records.push_back({"rmsnorm", "fused_rmsnorm_vec4", "fp32", "4096x4096", "CPU_FP64",
                               vr.passed, vr.max_rel_err, t.median_ms, t.p95_ms, (6.0 * n) / (t.median_ms * 1e6),
                               gbs, 100.0 * gbs / dev.peak_dram_gbs, 0.5});
        }
        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dres)); CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dout));
    }

    // 4. FlashAttention (f2 causal) with real CPU FP64 spot-check verification
    if (want("flash_attention")) {
        int seq = 2048, D = 64, check_q = 32;
        size_t n = size_t(seq) * D;
        std::vector<float> hq(n), hk(n), hv(n), ho(size_t(check_q) * D), href(size_t(check_q) * D, 0.0f);
        for (auto& v : hq) v = dist(rng);
        for (auto& v : hk) v = dist(rng);
        for (auto& v : hv) v = dist(rng);
        float *dq, *dk, *dv, *do_buf;
        CUDA_CHECK(cudaMalloc(&dq, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dv, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&do_buf, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, hk.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, hv.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto fn = [&]() {
            kernels::attention::flash_attention_tiled<32, 32, 64, true><<<(seq + 31) / 32, 128>>>(dq, dk, dv, do_buf, seq, scale);
        };
        fn(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ho.data(), do_buf, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // CPU FP64 causal attention reference for first check_q rows
        for (int q = 0; q < check_q; ++q) {
            std::vector<double> sc(q + 1);
            double m = -1e300;
            for (int k = 0; k <= q; ++k) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += double(hq[q * D + d]) * hk[k * D + d];
                sc[k] = dot * scale;
                m = std::max(m, sc[k]);
            }
            double sum = 0.0;
            for (int k = 0; k <= q; ++k) { sc[k] = std::exp(sc[k] - m); sum += sc[k]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int k = 0; k <= q; ++k) acc += (sc[k] / sum) * hv[k * D + d];
                href[q * D + d] = float(acc);
            }
        }
        VerifyResult vr = verify_arrays(ho.data(), href.data(), ho.size(), 1e-4, 1e-4);
        TimingStats t = benchmark_kernel(fn, 5, 25, flush_ptr);
        double flops = 2.0 * seq * seq * D;
        double bytes = 4.0 * n * sizeof(float);
        double gf = flops / (t.median_ms * 1e6);
        printf("[flash_attn_f2 ] median=%.3f ms  GFLOP/s=%.1f  verify=%s\n",
               t.median_ms, gf, vr.passed ? "PASS" : "FAIL");
        records.push_back({"flash_attention", "f2_tiled_causal", "fp32", "N=2048, D=64", "CPU_FP64",
                           vr.passed, vr.max_rel_err, t.median_ms, t.p95_ms, gf, bytes / (t.median_ms * 1e6),
                           100.0 * gf / (dev.peak_fp32_tflops * 1000.0), flops / bytes});
        CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv)); CUDA_CHECK(cudaFree(do_buf));
    }

    if (!json_path.empty()) {
        write_json_manifest(json_path, dev, l2_flush, records);
    }
    return 0;
}
