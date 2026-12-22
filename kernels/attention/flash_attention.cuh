#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace kernels::attention {

// f1 / f2: Tiled SRAM FlashAttention with online softmax rescaling & optional causal block skipping
template <int BR = 32, int BC = 32, int D = 64, bool CAUSAL = false>
__global__ void flash_attention_tiled(const float* __restrict__ Q,
                                      const float* __restrict__ K,
                                      const float* __restrict__ V,
                                      float* __restrict__ O,
                                      int N, float scale) {
    __shared__ float sQ[BR][D];
    __shared__ float sK[BC][D];
    __shared__ float sV[BC][D];

    const int q_block = blockIdx.x;
    const int tid = threadIdx.x; // BR threads (1 thread per query row in tile)
    const int q_row = q_block * BR + tid;

    for (int d = 0; d < D; ++d) {
        sQ[tid][d] = (q_row < N) ? Q[q_row * D + d] : 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_acc[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) o_acc[d] = 0.0f;

    const int num_kv_blocks = (N + BC - 1) / BC;
    const int max_kv_block = CAUSAL ? min(num_kv_blocks, q_block + 1) : num_kv_blocks;

    for (int kv_block = 0; kv_block < max_kv_block; ++kv_block) {
        int kv_row = kv_block * BC + tid;
        for (int d = 0; d < D; ++d) {
            sK[tid][d] = (kv_row < N) ? K[kv_row * D + d] : 0.0f;
            sV[tid][d] = (kv_row < N) ? V[kv_row * D + d] : 0.0f;
        }
        __syncthreads();

        if (q_row < N) {
            float scores[BC];
            float m_ij = -FLT_MAX;
            for (int j = 0; j < BC; ++j) {
                int k_idx = kv_block * BC + j;
                if (k_idx >= N || (CAUSAL && k_idx > q_row)) {
                    scores[j] = -FLT_MAX;
                } else {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D; ++d) dot = fmaf(sQ[tid][d], sK[j][d], dot);
                    scores[j] = dot * scale;
                    m_ij = fmaxf(m_ij, scores[j]);
                }
            }

            float m_new = fmaxf(m_i, m_ij);
            float alpha = expf(m_i - m_new);
            float l_ij = 0.0f;
            for (int j = 0; j < BC; ++j) {
                scores[j] = (scores[j] == -FLT_MAX) ? 0.0f : expf(scores[j] - m_new);
                l_ij += scores[j];
            }
            float l_new = alpha * l_i + l_ij;

            #pragma unroll
            for (int d = 0; d < D; ++d) {
                float pv = 0.0f;
                for (int j = 0; j < BC; ++j) pv = fmaf(scores[j], sV[j][d], pv);
                o_acc[d] = alpha * o_acc[d] + pv;
            }
            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (q_row < N) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
        for (int d = 0; d < D; ++d) O[q_row * D + d] = o_acc[d] * inv_l;
    }
}

} // namespace kernels::attention
