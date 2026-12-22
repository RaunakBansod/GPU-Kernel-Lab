#pragma once
#include <cuda_runtime.h>

namespace kernels::gemm {

// k1: Naive (uncoalesced row-major walk)
__global__ void sgemm_k1_naive(int M, int N, int K, float alpha,
                               const float* __restrict__ A,
                               const float* __restrict__ B,
                               float beta, float* __restrict__ C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

// k2: Coalesced global memory loads for B and stores for C
__global__ void sgemm_k2_coalesced(int M, int N, int K, float alpha,
                                   const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float beta, float* __restrict__ C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

// k3: 32x32 Shared Memory Tiling
template <int TILE = 32>
__global__ void sgemm_k3_smem_tile(int M, int N, int K, float alpha,
                                   const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float beta, float* __restrict__ C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = alpha * acc + beta * C[row * N + col];
}

// k4: 1D Register Blocking (TM outputs per thread)
template <int BM = 64, int BN = 64, int BK = 8, int TM = 8>
__global__ void sgemm_k4_reg_1d(int M, int N, int K, float alpha,
                                const float* __restrict__ A,
                                const float* __restrict__ B,
                                float beta, float* __restrict__ C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int tid = threadIdx.x;
    const int t_row = tid / BN;
    const int t_col = tid % BN;
    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    float acc[TM] = {0.0f};
    const int a_row = tid / BK;
    const int a_col = tid % BK;
    const int b_row = tid / BN;
    const int b_col = tid % BN;

    for (int bk = 0; bk < K; bk += BK) {
        int gr_a = c_row + a_row, gc_a = bk + a_col;
        As[a_row * BK + a_col] = (gr_a < M && gc_a < K) ? A[gr_a * K + gc_a] : 0.0f;
        int gr_b = bk + b_row, gc_b = c_col + b_col;
        Bs[b_row * BN + b_col] = (gr_b < K && gc_b < N) ? B[gr_b * N + gc_b] : 0.0f;
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            float b_val = Bs[k * BN + t_col];
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                acc[r] = fmaf(As[(t_row * TM + r) * BK + k], b_val, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        int gr = c_row + t_row * TM + r;
        int gc = c_col + t_col;
        if (gr < M && gc < N) C[gr * N + gc] = alpha * acc[r] + beta * C[gr * N + gc];
    }
}

// k5: 2D Register Blocking (TM x TN outer product per thread)
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_k5_reg_2d(int M, int N, int K, float alpha,
                                const float* __restrict__ A,
                                const float* __restrict__ B,
                                float beta, float* __restrict__ C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int tid = threadIdx.x;
    const int num_threads = (BM / TM) * (BN / TN);
    const int t_col = tid % (BN / TN);
    const int t_row = tid / (BN / TN);
    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    for (int bk = 0; bk < K; bk += BK) {
        for (int idx = tid; idx < BM * BK; idx += num_threads) {
            int r = idx / BK, c = idx % BK;
            As[idx] = (c_row + r < M && bk + c < K) ? A[(c_row + r) * K + (bk + c)] : 0.0f;
        }
        for (int idx = tid; idx < BK * BN; idx += num_threads) {
            int r = idx / BN, c = idx % BN;
            Bs[idx] = (bk + r < K && c_col + c < N) ? B[(bk + r) * N + (c_col + c)] : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) reg_a[m] = As[(t_row * TM + m) * BK + k];
            #pragma unroll
            for (int n = 0; n < TN; ++n) reg_b[n] = Bs[k * BN + t_col * TN + n];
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
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int gr = c_row + t_row * TM + m;
            int gc = c_col + t_col * TN + n;
            if (gr < M && gc < N) C[gr * N + gc] = alpha * acc[m][n] + beta * C[gr * N + gc];
        }
    }
}

} // namespace kernels::gemm
