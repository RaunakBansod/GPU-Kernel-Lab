#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace kernels::attention {

// f1 / f2: Multi-warp Tiled SRAM FlashAttention
// Launch with 128 threads (4 warps): BR=32 query rows, 4 cooperating threads per query row across D.
// Cuts per-thread o_acc registers by 4x (D/4 = 16 regs) and eliminates 32-way bank conflicts via +4 padding.
template <int BR = 32, int BC = 32, int D = 64, bool CAUSAL = false>
__global__ void __launch_bounds__(128, 2)
flash_attention_tiled(const float* __restrict__ Q,
                      const float* __restrict__ K,
                      const float* __restrict__ V,
                      float* __restrict__ O,
                      int N, float scale) {
    static_assert(D % 4 == 0, "Head dimension D must be divisible by 4");
    constexpr int D_SUB = D / 4;
    constexpr int PAD = 4;
    __shared__ float sQ[BR][D + PAD];
    __shared__ float sK[BC][D + PAD];
    __shared__ float sV[BC][D + PAD];

    const int q_block = blockIdx.x;
    const int tid = threadIdx.x;          // 0..127
    const int row_local = tid >> 2;       // 0..31 (query row in tile)
    const int sub_lane = tid & 3;         // 0..3  (4-thread group along D)
    const int d_base = sub_lane * D_SUB;
    const int q_row = q_block * BR + row_local;

    for (int idx = tid; idx < BR * D; idx += 128) {
        int r = idx / D, d = idx % D;
        int gr = q_block * BR + r;
        sQ[r][d] = (gr < N) ? Q[gr * D + d] : 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[D_SUB];
    #pragma unroll
    for (int d = 0; d < D_SUB; ++d) o_acc[d] = 0.0f;

    const int num_kv_blocks = (N + BC - 1) / BC;
    const int max_kv_block = CAUSAL ? min(num_kv_blocks, q_block + 1) : num_kv_blocks;

    for (int kv_block = 0; kv_block < max_kv_block; ++kv_block) {
        for (int idx = tid; idx < BC * D; idx += 128) {
            int r = idx / D, d = idx % D;
            int kr = kv_block * BC + r;
            sK[r][d] = (kr < N) ? K[kr * D + d] : 0.0f;
            sV[r][d] = (kr < N) ? V[kr * D + d] : 0.0f;
        }
        __syncthreads();

        if (q_row < N) {
            float scores[BC];
            float m_ij = -INFINITY;
            for (int j = 0; j < BC; ++j) {
                int k_idx = kv_block * BC + j;
                if (k_idx >= N || (CAUSAL && k_idx > q_row)) {
                    scores[j] = -INFINITY;
                } else {
                    float partial = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D_SUB; ++d) {
                        partial = fmaf(sQ[row_local][d_base + d], sK[j][d_base + d], partial);
                    }
                    // 4-thread butterfly reduction within warp (group width = 4)
                    partial += __shfl_xor_sync(0xffffffff, partial, 1, 4);
                    partial += __shfl_xor_sync(0xffffffff, partial, 2, 4);
                    float s = partial * scale;
                    scores[j] = s;
                    m_ij = fmaxf(m_ij, s);
                }
            }

            float m_new = fmaxf(m_i, m_ij);
            float alpha = (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            float l_ij = 0.0f;
            for (int j = 0; j < BC; ++j) {
                scores[j] = (scores[j] == -INFINITY) ? 0.0f : expf(scores[j] - m_new);
                l_ij += scores[j];
            }
            float l_new = alpha * l_i + l_ij;

            #pragma unroll
            for (int d = 0; d < D_SUB; ++d) {
                float pv = 0.0f;
                for (int j = 0; j < BC; ++j) pv = fmaf(scores[j], sV[j][d_base + d], pv);
                o_acc[d] = alpha * o_acc[d] + pv;
            }
            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (q_row < N) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
        #pragma unroll
        for (int d = 0; d < D_SUB; ++d) {
            O[q_row * D + d_base + d] = o_acc[d] * inv_l;
        }
    }
}

} // namespace kernels::attention
