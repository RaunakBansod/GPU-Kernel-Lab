#pragma once
#include <cuda_fp16.h>
#include <mma.h>

namespace kernels::gemm {

// k9: Shared-memory tiled FP16 Tensor Core GEMM (FP32 accumulate) via WMMA 16x16x16
// CTA tile: 64x64 output using 8 warps (256 threads), each warp owns a 16x32 sub-tile (2 WMMA tiles along N)
__global__ void __launch_bounds__(256, 2)
hgemm_k9_tensorcore_wmma(int M, int N, int K,
                         const half* __restrict__ A,
                         const half* __restrict__ B,
                         float* __restrict__ C) {
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 16;
    constexpr int PAD = 8; // 16-byte alignment + avoids shared-memory bank conflicts
    __shared__ half As[BM][BK + PAD];
    __shared__ half Bs[BK][BN + PAD];
    __shared__ float Cs[BM][BN + 4]; // Staging for safe non-multiple-of-16 boundary epilogue

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / 2; // 0..3 -> 4 * 16 = 64
    const int warp_n = warp_id % 2; // 0..1 -> 2 * 32 = 64

    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const half zero_h = __float2half(0.0f);

    for (int bk = 0; bk < K; bk += BK) {
        // Cooperatively load BM x BK of A into shared memory (zero-padded for edge shapes)
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK, c = idx % BK;
            As[r][c] = (c_row + r < M && bk + c < K) ? A[(c_row + r) * K + bk + c] : zero_h;
        }
        // Cooperatively load BK x BN of B into shared memory
        for (int idx = tid; idx < BK * BN; idx += 256) {
            int r = idx / BN, c = idx % BN;
            Bs[r][c] = (bk + r < K && c_col + c < N) ? B[(bk + r) * N + c_col + c] : zero_h;
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, &As[warp_m * 16][0], BK + PAD);
        wmma::load_matrix_sync(b_frag[0], &Bs[0][warp_n * 32 + 0], BN + PAD);
        wmma::load_matrix_sync(b_frag[1], &Bs[0][warp_n * 32 + 16], BN + PAD);
        wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]);
        wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]);
        __syncthreads();
    }

    // Fast direct store if full 64x64 tile is in bounds; otherwise stage through Cs
    if (c_row + BM <= M && c_col + BN <= N) {
        wmma::store_matrix_sync(C + (c_row + warp_m * 16) * N + c_col + warp_n * 32 + 0,
                                c_frag[0], N, wmma::mem_row_major);
        wmma::store_matrix_sync(C + (c_row + warp_m * 16) * N + c_col + warp_n * 32 + 16,
                                c_frag[1], N, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(&Cs[warp_m * 16][warp_n * 32 + 0], c_frag[0], BN + 4, wmma::mem_row_major);
        wmma::store_matrix_sync(&Cs[warp_m * 16][warp_n * 32 + 16], c_frag[1], BN + 4, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 256) {
            int r = idx / BN, c = idx % BN;
            if (c_row + r < M && c_col + c < N) C[(c_row + r) * N + c_col + c] = Cs[r][c];
        }
    }
}

} // namespace kernels::gemm
