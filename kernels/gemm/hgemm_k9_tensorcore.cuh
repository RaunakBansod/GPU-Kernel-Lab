#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cstddef>

namespace kernels::gemm {

// k9: Shared-memory tiled FP16 Tensor Core GEMM (FP32 accumulate) via WMMA 16x16x16
// Uses raw alignas(16) shared-memory aliasing (C++17 safe for __half) to cut smem to 17.4 KB/CTA.
__global__ void __launch_bounds__(256, 2)
hgemm_k9_tensorcore_wmma(int M, int N, int K,
                         const half* __restrict__ A,
                         const half* __restrict__ B,
                         float* __restrict__ C) {
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 16;
    constexpr int PAD = 8;
    constexpr int AS_STRIDE = BK + PAD;
    constexpr int BS_STRIDE = BN + PAD;
    constexpr int CS_STRIDE = BN + 4;

    constexpr size_t AB_BYTES = (size_t(BM) * AS_STRIDE + size_t(BK) * BS_STRIDE) * sizeof(half);
    constexpr size_t CS_BYTES = size_t(BM) * CS_STRIDE * sizeof(float);
    constexpr size_t SMEM_BYTES = (AB_BYTES > CS_BYTES) ? AB_BYTES : CS_BYTES;

    __shared__ alignas(16) unsigned char smem_raw[SMEM_BYTES];
    half* As = reinterpret_cast<half*>(smem_raw);
    half* Bs = As + BM * AS_STRIDE;
    float* Cs = reinterpret_cast<float*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;

    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const half zero_h = __float2half(0.0f);

    for (int bk = 0; bk < K; bk += BK) {
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK, c = idx % BK;
            As[r * AS_STRIDE + c] = (c_row + r < M && bk + c < K) ? A[(c_row + r) * K + bk + c] : zero_h;
        }
        for (int idx = tid; idx < BK * BN; idx += 256) {
            int r = idx / BN, c = idx % BN;
            Bs[r * BS_STRIDE + c] = (bk + r < K && c_col + c < N) ? B[(bk + r) * N + c_col + c] : zero_h;
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, As + (warp_m * 16) * AS_STRIDE, AS_STRIDE);
        wmma::load_matrix_sync(b_frag[0], Bs + warp_n * 32 + 0, BS_STRIDE);
        wmma::load_matrix_sync(b_frag[1], Bs + warp_n * 32 + 16, BS_STRIDE);
        wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]);
        wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]);
        __syncthreads();
    }

    if (c_row + BM <= M && c_col + BN <= N) {
        wmma::store_matrix_sync(C + (c_row + warp_m * 16) * N + c_col + warp_n * 32 + 0,
                                c_frag[0], N, wmma::mem_row_major);
        wmma::store_matrix_sync(C + (c_row + warp_m * 16) * N + c_col + warp_n * 32 + 16,
                                c_frag[1], N, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(Cs + (warp_m * 16) * CS_STRIDE + warp_n * 32 + 0,
                                c_frag[0], CS_STRIDE, wmma::mem_row_major);
        wmma::store_matrix_sync(Cs + (warp_m * 16) * CS_STRIDE + warp_n * 32 + 16,
                                c_frag[1], CS_STRIDE, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 256) {
            int r = idx / BN, c = idx % BN;
            if (c_row + r < M && c_col + c < N) C[(c_row + r) * N + c_col + c] = Cs[r * CS_STRIDE + c];
        }
    }
}

} // namespace kernels::gemm
