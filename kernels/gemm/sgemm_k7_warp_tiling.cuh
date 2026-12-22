#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "sgemm_k6_vec_transpose.cuh"

namespace kernels::gemm {

// k7: Warp-level tiling + CTA swizzling + alignment-safe float4 + beta==0 fast store
template <int BM = 128, int BN = 128, int BK = 16,
          int WM = 64, int WN = 32, int TM = 8, int TN = 4,
          int SWIZZLE_LOG2 = 3>
__global__ void __launch_bounds__(256, 2)
sgemm_k7_warp_tiling(int M, int N, int K, float alpha,
                     const float* __restrict__ A,
                     const float* __restrict__ B,
                     float beta, float* __restrict__ C) {
    const int linear_cta = blockIdx.y * gridDim.x + blockIdx.x;
    const int group_cols = 1 << SWIZZLE_LOG2;
    const int group_size = gridDim.y * group_cols;
    const int group_id = linear_cta / group_size;
    const int first_col = group_id * group_cols;
    const int rem_cols = min(gridDim.x - first_col, group_cols);
    const int cta_y = (linear_cta % group_size) / rem_cols;
    const int cta_x = first_col + (linear_cta % group_size) % rem_cols;

    const int c_row = cta_y * BM;
    const int c_col = cta_x * BN;

    constexpr int AS_STRIDE = BM + 4;
    __shared__ float As[BK][AS_STRIDE];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    constexpr int WARPS_N = BN / WN;
    const int warp_row = warp_id / WARPS_N;
    const int warp_col = warp_id % WARPS_N;

    constexpr int WSUB_M = WM / 8;
    constexpr int WSUB_N = WN / 4;
    constexpr int ITER_M = WSUB_M / TM;
    constexpr int ITER_N = WSUB_N / TN;

    const int lane_row = lane_id / 4;
    const int lane_col = lane_id % 4;

    float acc[ITER_M * TM][ITER_N * TN] = {{0.0f}};
    float reg_a[ITER_M * TM];
    float reg_b[ITER_N * TN];

    const bool a_vec_ok = ((K & 3) == 0) && is_aligned_16(A);
    const bool b_vec_ok = ((N & 3) == 0) && is_aligned_16(B);
    const bool c_vec_ok = ((N & 3) == 0) && is_aligned_16(C);

    constexpr int NUM_THREADS = 256;
    for (int bk = 0; bk < K; bk += BK) {
        for (int idx = tid; idx < (BM * BK) / 4; idx += NUM_THREADS) {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;
            if (a_vec_ok && c_row + r < M && bk + c4 + 3 < K) {
                float4 v = *reinterpret_cast<const float4*>(&A[(c_row + r) * K + bk + c4]);
                As[c4 + 0][r] = v.x;
                As[c4 + 1][r] = v.y;
                As[c4 + 2][r] = v.z;
                As[c4 + 3][r] = v.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    As[c4 + j][r] = (c_row + r < M && bk + c4 + j < K)
                                        ? A[(c_row + r) * K + bk + c4 + j] : 0.0f;
                }
            }
        }
        for (int idx = tid; idx < (BK * BN) / 4; idx += NUM_THREADS) {
            int r = idx / (BN / 4);
            int c4 = (idx % (BN / 4)) * 4;
            if (b_vec_ok && bk + r < K && c_col + c4 + 3 < N) {
                *reinterpret_cast<float4*>(&Bs[r][c4]) =
                    *reinterpret_cast<const float4*>(&B[(bk + r) * N + c_col + c4]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    Bs[r][c4 + j] = (bk + r < K && c_col + c4 + j < N)
                                        ? B[(bk + r) * N + c_col + c4 + j] : 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int im = 0; im < ITER_M; ++im) {
                int base_m = warp_row * WM + im * (8 * TM) + lane_row * TM;
                #pragma unroll
                for (int m = 0; m < TM; m += 4) {
                    *reinterpret_cast<float4*>(&reg_a[im * TM + m]) =
                        *reinterpret_cast<const float4*>(&As[k][base_m + m]);
                }
            }
            #pragma unroll
            for (int in = 0; in < ITER_N; ++in) {
                int base_n = warp_col * WN + in * (4 * TN) + lane_col * TN;
                #pragma unroll
                for (int n = 0; n < TN; n += 4) {
                    *reinterpret_cast<float4*>(&reg_b[in * TN + n]) =
                        *reinterpret_cast<const float4*>(&Bs[k][base_n + n]);
                }
            }
            #pragma unroll
            for (int m = 0; m < ITER_M * TM; ++m) {
                #pragma unroll
                for (int n = 0; n < ITER_N * TN; ++n) {
                    acc[m][n] = fmaf(reg_a[m], reg_b[n], acc[m][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < ITER_M; ++im) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            int gr = c_row + warp_row * WM + im * (8 * TM) + lane_row * TM + m;
            if (gr >= M) continue;
            #pragma unroll
            for (int in = 0; in < ITER_N; ++in) {
                int gc = c_col + warp_col * WN + in * (4 * TN) + lane_col * TN;
                if (c_vec_ok && gc + 3 < N) {
                    float4 c_new;
                    if (beta == 0.0f) {
                        c_new = {alpha * acc[im * TM + m][in * TN + 0],
                                 alpha * acc[im * TM + m][in * TN + 1],
                                 alpha * acc[im * TM + m][in * TN + 2],
                                 alpha * acc[im * TM + m][in * TN + 3]};
                    } else {
                        float4 c_old = *reinterpret_cast<const float4*>(&C[gr * N + gc]);
                        c_new = {alpha * acc[im * TM + m][in * TN + 0] + beta * c_old.x,
                                 alpha * acc[im * TM + m][in * TN + 1] + beta * c_old.y,
                                 alpha * acc[im * TM + m][in * TN + 2] + beta * c_old.z,
                                 alpha * acc[im * TM + m][in * TN + 3] + beta * c_old.w};
                    }
                    *reinterpret_cast<float4*>(&C[gr * N + gc]) = c_new;
                } else {
                    for (int n = 0; n < TN && gc + n < N; ++n) {
                        C[gr * N + gc + n] = (beta == 0.0f)
                                                 ? (alpha * acc[im * TM + m][in * TN + n])
                                                 : (alpha * acc[im * TM + m][in * TN + n] + beta * C[gr * N + gc + n]);
                    }
                }
            }
        }
    }
}

} // namespace kernels::gemm
