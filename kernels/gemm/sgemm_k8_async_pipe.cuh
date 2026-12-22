#pragma once
#include <cuda_runtime.h>
#include "sgemm_k6_vec_transpose.cuh"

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

// k8: Double-buffered transposed As + Bs pipeline (cp.async on sm_80+, register-staged overlap on sm_75)
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void __launch_bounds__(256, 2)
sgemm_k8_async_pipe(int M, int N, int K, float alpha,
                    const float* __restrict__ A,
                    const float* __restrict__ B,
                    float beta, float* __restrict__ C) {
    constexpr int AS_STRIDE = BM + 4;
    __shared__ float As[2][BK][AS_STRIDE];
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

    const bool a_vec_ok = ((K & 3) == 0) && is_aligned_16(A);
    const bool b_vec_ok = ((N & 3) == 0) && is_aligned_16(B);
    const bool c_vec_ok = ((N & 3) == 0) && is_aligned_16(C);

    auto fetch_a = [&](int bk) -> float4 {
        if (a_vec_ok && c_row + a_row < M && bk + a_col4 + 3 < K) {
            return *reinterpret_cast<const float4*>(&A[(c_row + a_row) * K + bk + a_col4]);
        }
        float4 v{};
        float* vp = &v.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            vp[j] = (c_row + a_row < M && bk + a_col4 + j < K) ? A[(c_row + a_row) * K + bk + a_col4 + j] : 0.0f;
        return v;
    };

    auto store_a_transposed = [&](int stage, float4 v) {
        As[stage][a_col4 + 0][a_row] = v.x;
        As[stage][a_col4 + 1][a_row] = v.y;
        As[stage][a_col4 + 2][a_row] = v.z;
        As[stage][a_col4 + 3][a_row] = v.w;
    };

    auto load_b = [&](int stage, int bk) {
        if (b_vec_ok && bk + b_row < K && c_col + b_col4 + 3 < N) {
            cp_async_f4(&Bs[stage][b_row][b_col4], &B[(bk + b_row) * N + c_col + b_col4]);
        } else {
            #pragma unroll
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

    store_a_transposed(0, fetch_a(0));
    load_b(0, 0);
    cp_async_wait_all();
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int cur = t & 1;
        int nxt = cur ^ 1;
        float4 next_a{};
        if (t + 1 < num_tiles) {
            next_a = fetch_a((t + 1) * BK);
            load_b(nxt, (t + 1) * BK);
        }

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&reg_a[0]) = *reinterpret_cast<const float4*>(&As[cur][k][t_row * TM + 0]);
            *reinterpret_cast<float4*>(&reg_a[4]) = *reinterpret_cast<const float4*>(&As[cur][k][t_row * TM + 4]);
            *reinterpret_cast<float4*>(&reg_b[0]) = *reinterpret_cast<const float4*>(&Bs[cur][k][t_col * TN + 0]);
            *reinterpret_cast<float4*>(&reg_b[4]) = *reinterpret_cast<const float4*>(&Bs[cur][k][t_col * TN + 4]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] = fmaf(reg_a[m], reg_b[n], acc[m][n]);
            }
        }

        if (t + 1 < num_tiles) {
            store_a_transposed(nxt, next_a);
            cp_async_wait_all();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = c_row + t_row * TM + m;
        if (gr >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n += 4) {
            int gc = c_col + t_col * TN + n;
            if (c_vec_ok && gc + 3 < N) {
                float4 c_new;
                if (beta == 0.0f) {
                    c_new = {alpha * acc[m][n + 0], alpha * acc[m][n + 1],
                             alpha * acc[m][n + 2], alpha * acc[m][n + 3]};
                } else {
                    float4 c_old = *reinterpret_cast<const float4*>(&C[gr * N + gc]);
                    c_new = {alpha * acc[m][n + 0] + beta * c_old.x,
                             alpha * acc[m][n + 1] + beta * c_old.y,
                             alpha * acc[m][n + 2] + beta * c_old.z,
                             alpha * acc[m][n + 3] + beta * c_old.w};
                }
                *reinterpret_cast<float4*>(&C[gr * N + gc]) = c_new;
            } else {
                for (int j = 0; j < 4 && gc + j < N; ++j) {
                    C[gr * N + gc + j] = (beta == 0.0f)
                                             ? (alpha * acc[m][n + j])
                                             : (alpha * acc[m][n + j] + beta * C[gr * N + gc + j]);
                }
            }
        }
    }
}

} // namespace kernels::gemm
