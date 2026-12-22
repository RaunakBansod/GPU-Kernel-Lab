#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st = (call);                                            \
        if (st != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n", __FILE__,   \
                    __LINE__, static_cast<int>(st));                           \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct TimingStats {
    float median_ms = 0.0f;
    float p95_ms = 0.0f;
    float min_ms = 0.0f;
};

class L2Flusher {
public:
    explicit L2Flusher(int device = 0) {
        int l2_bytes = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
        size_bytes_ = static_cast<size_t>(std::max(l2_bytes, 4 * 1024 * 1024)) * 2;
        CUDA_CHECK(cudaMalloc(&buf_, size_bytes_));
    }
    ~L2Flusher() {
        if (buf_) cudaFree(buf_);
    }
    void flush(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaMemsetAsync(buf_, 0, size_bytes_, stream));
    }

private:
    void* buf_ = nullptr;
    size_t size_bytes_ = 0;
};

inline TimingStats benchmark_kernel(const std::function<void()>& fn,
                                    int warmup = 10,
                                    int runs = 50,
                                    L2Flusher* flusher = nullptr) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times(runs);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < runs; ++i) {
        if (flusher) flusher->flush();
        CUDA_CHECK(cudaEventRecord(start));
        fn();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(times.begin(), times.end());
    TimingStats stats;
    stats.min_ms = times.front();
    stats.median_ms = times[runs / 2];
    stats.p95_ms = times[std::min(runs - 1, static_cast<int>(runs * 0.95))];
    return stats;
}
