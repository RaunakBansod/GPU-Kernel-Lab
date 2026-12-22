#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace kernels::gemm {

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// k6: float4 128-bit global loads (alignment-safe) + transposed As (+4 padding) + beta==0 fast store
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void __launch_bounds__(256, 2)
sgemm_k6_vec_transpose(int M, int N, int K, float alpha,
                       const float* __restrict__ A,
                       const float* __restrict__ B,
                       float beta, float* __restrict__ C) {
    constexpr int AS_STRIDE = BM + 4;
    __shared__ float As[BK][AS_STRIDE];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int t_col = tid % (BN / TN);
    const int t_row = tid / (BN / TN);
    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    const int a_row = tid / (BK / 4);
    const int a_col4 = (tid % (BK / 4)) * 4;
    const int b_row = tid / (BN / 4);
    const int b_col4 = (tid % (BN / 4)) * 4;

    const bool a_vec_ok = ((K & 3) == 0) && is_aligned_16(A);
    const bool b_vec_ok = ((N & 3) == 0) && is_aligned_16(B);
    const bool c_vec_ok = ((N & 3) == 0) && is_aligned_16(C);

    for (int bk = 0; bk < K; bk += BK) {
        if (a_vec_ok && c_row + a_row < M && bk + a_col4 + 3 < K) {
            float4 v = *reinterpret_cast<const float4*>(&A[(c_row + a_row) * K + bk + a_col4]);
            As[a_col4 + 0][a_row] = v.x;
            As[a_col4 + 1][a_row] = v.y;
            As[a_col4 + 2][a_row] = v.z;
            As[a_col4 + 3][a_row] = v.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                As[a_col4 + j][a_row] = (c_row + a_row < M && bk + a_col4 + j < K)
                                            ? A[(c_row + a_row) * K + bk + a_col4 + j] : 0.0f;
            }
        }

        if (b_vec_ok && bk + b_row < K && c_col + b_col4 + 3 < N) {
            *reinterpret_cast<float4*>(&Bs[b_row][b_col4]) =
                *reinterpret_cast<const float4*>(&B[(bk + b_row) * N + c_col + b_col4]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Bs[b_row][b_col4 + j] = (bk + b_row < K && c_col + b_col4 + j < N)
                                            ? B[(bk + b_row) * N + c_col + b_col4 + j] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&reg_a[0]) = *reinterpret_cast<const float4*>(&As[k][t_row * TM + 0]);
            *reinterpret_cast<float4*>(&reg_a[4]) = *reinterpret_cast<const float4*>(&As[k][t_row * TM + 4]);
            *reinterpret_cast<float4*>(&reg_b[0]) = *reinterpret_cast<const float4*>(&Bs[k][t_col * TN + 0]);
            *reinterpret_cast<float4*>(&reg_b[4]) = *reinterpret_cast<const float4*>(&Bs[k][t_col * TN + 4]);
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
