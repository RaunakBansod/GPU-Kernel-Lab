#pragma once
#include <cuda_fp16.h>
#include <mma.h>

namespace kernels::gemm {

// k9: FP16 Tensor Core GEMM (FP32 accumulate) via WMMA 16x16x16 with 64x64 CTA tile
__global__ void hgemm_k9_tensorcore_wmma(int M, int N, int K,
                                         const half* __restrict__ A,
                                         const half* __restrict__ B,
                                         float* __restrict__ C) {
    using namespace nvcuda;
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 16;

    // 4x2 warps per block = 8 warps = 256 threads -> covers 64x32 output tile
    int warp_id = threadIdx.x >> 5;
    int warp_m = warp_id / 2;
    int warp_n = warp_id % 2;

    int tile_row = blockIdx.y * 64 + warp_m * WMMA_M;
    int tile_col = blockIdx.x * 32 + warp_n * WMMA_N;
    if (tile_row >= M || tile_col >= N) return;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += WMMA_K) {
        if (k + WMMA_K <= K && tile_row + WMMA_M <= M && tile_col + WMMA_N <= N) {
            wmma::load_matrix_sync(a_frag, A + tile_row * K + k, K);
            wmma::load_matrix_sync(b_frag, B + k * N + tile_col, N);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }
    if (tile_row + WMMA_M <= M && tile_col + WMMA_N <= N) {
        wmma::store_matrix_sync(C + tile_row * N + tile_col, c_frag, N, wmma::mem_row_major);
    }
}

} // namespace kernels::gemm
