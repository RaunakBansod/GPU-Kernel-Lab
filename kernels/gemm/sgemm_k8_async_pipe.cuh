#pragma once
#include <cuda_runtime.h>

namespace kernels::gemm {

__device__ __forceinline__ void cp_async_f4(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<float4*>(smem_ptr) = *reinterpret_cast<const float4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_prev() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// k8: Double-buffered shared memory pipeline (cp.async on sm_80+, register-staged fallback on sm_75)
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void __launch_bounds__(256, 2)
sgemm_k8_async_pipe(int M, int N, int K, float alpha,
                    const float* __restrict__ A,
                    const float* __restrict__ B,
                    float beta, float* __restrict__ C) {
    __shared__ float As[2][BM][BK + 4];
    __shared__ float Bs[2][BK][BN];

    const int tid = threadIdx.x;
    const int t_col = tid % (BN / TN);
    const int t_row = tid / (BN / TN);
    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    const int a_row = tid / (BK / 4);
    const int a_col4 = (tid % (BK / 4)) * 4;
    const int b_row = tid / (BN / 4);
    const int b_col4 = (tid % (BN / 4)) * 4;

    auto load_tile = [&](int stage, int bk) {
        if (c_row + a_row < M && bk + a_col4 + 3 < K) {
            cp_async_f4(&As[stage][a_row][a_col4], &A[(c_row + a_row) * K + bk + a_col4]);
        } else {
            for (int j = 0; j < 4; ++j)
                As[stage][a_row][a_col4 + j] = (c_row + a_row < M && bk + a_col4 + j < K)
                                                   ? A[(c_row + a_row) * K + bk + a_col4 + j] : 0.0f;
        }
        if (bk + b_row < K && c_col + b_col4 + 3 < N) {
            cp_async_f4(&Bs[stage][b_row][b_col4], &B[(bk + b_row) * N + c_col + b_col4]);
        } else {
            for (int j = 0; j < 4; ++j)
                Bs[stage][b_row][b_col4 + j] = (bk + b_row < K && c_col + b_col4 + j < N)
                                                   ? B[(bk + b_row) * N + c_col + b_col4 + j] : 0.0f;
        }
        cp_async_commit();
    };

    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    int num_tiles = (K + BK - 1) / BK;
    if (num_tiles == 0) return;

    load_tile(0, 0);
    for (int t = 0; t < num_tiles; ++t) {
        int cur = t & 1;
        int nxt = cur ^ 1;
        if (t + 1 < num_tiles) {
            load_tile(nxt, (t + 1) * BK);
            cp_async_wait_prev();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) reg_a[m] = As[cur][t_row * TM + m][k];
            *reinterpret_cast<float4*>(&reg_b[0]) = *reinterpret_cast<const float4*>(&Bs[cur][k][t_col * TN + 0]);
            *reinterpret_cast<float4*>(&reg_b[4]) = *reinterpret_cast<const float4*>(&Bs[cur][k][t_col * TN + 4]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] = fmaf(reg_a[m], reg_b[n], acc[m][n]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = c_row + t_row * TM + m;
        if (gr >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int gc = c_col + t_col * TN + n;
            if (gc < N) C[gr * N + gc] = alpha * acc[m][n] + beta * C[gr * N + gc];
        }
    }
}

} // namespace kernels::gemm
