#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace kernels::norm_softmax {

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float safe_exp_diff(float a, float b) {
    return (a == -INFINITY) ? 0.0f : expf(a - b);
}

// v0: 3-pass naive row-wise softmax
__global__ void softmax_v0_naive(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = in + r * cols;
    float* y = out + r * cols;
    float m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = fmaxf(m, x[c]);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += expf(x[c] - m);
    float inv_s = 1.0f / s;
    for (int c = 0; c < cols; ++c) y[c] = expf(x[c] - m) * inv_s;
}

// v1: Block-parallel online softmax using warp shuffles
__global__ void softmax_v1_online_warp(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* x = in + r * cols;
    float* y = out + r * cols;

    float local_m = -INFINITY;
    float local_d = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[c];
        float new_m = fmaxf(local_m, v);
        local_d = local_d * safe_exp_diff(local_m, new_m) + expf(v - new_m);
        local_m = new_m;
    }

    __shared__ float s_m[32], s_d[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    float wm = warp_reduce_max(local_m);
    if (lane == 0) s_m[wid] = wm;
    __syncthreads();
    float block_m = (threadIdx.x < num_warps) ? s_m[lane] : -INFINITY;
    if (wid == 0) {
        block_m = warp_reduce_max(block_m);
        if (lane == 0) s_m[0] = block_m;
    }
    __syncthreads();
    block_m = s_m[0];

    float wd = warp_reduce_sum(local_d * safe_exp_diff(local_m, block_m));
    if (lane == 0) s_d[wid] = wd;
    __syncthreads();
    float block_d = (threadIdx.x < num_warps) ? s_d[lane] : 0.0f;
    if (wid == 0) {
        block_d = warp_reduce_sum(block_d);
        if (lane == 0) s_d[0] = block_d;
    }
    __syncthreads();
    float inv_d = 1.0f / s_d[0];

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        y[c] = expf(x[c] - block_m) * inv_d;
    }
}

// v2: Vectorized float4 online softmax (alignment-safe with scalar tail)
__global__ void softmax_v2_vec4_online(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* x = in + r * cols;
    float* y = out + r * cols;

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
    const int cols4 = vec_ok ? (cols / 4) : 0;
    const int tail_start = cols4 * 4;

    float local_m = -INFINITY;
    float local_d = 0.0f;

    if (vec_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 v = x4[i];
            float vm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            float new_m = fmaxf(local_m, vm);
            local_d = local_d * safe_exp_diff(local_m, new_m) +
                      expf(v.x - new_m) + expf(v.y - new_m) + expf(v.z - new_m) + expf(v.w - new_m);
            local_m = new_m;
        }
    }
    for (int c = tail_start + threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[c];
        float new_m = fmaxf(local_m, v);
        local_d = local_d * safe_exp_diff(local_m, new_m) + expf(v - new_m);
        local_m = new_m;
    }

    __shared__ float s_m[32], s_d[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    float wm = warp_reduce_max(local_m);
    if (lane == 0) s_m[wid] = wm;
    __syncthreads();
    float block_m = (threadIdx.x < num_warps) ? s_m[lane] : -INFINITY;
    if (wid == 0) {
        block_m = warp_reduce_max(block_m);
        if (lane == 0) s_m[0] = block_m;
    }
    __syncthreads();
    block_m = s_m[0];

    float wd = warp_reduce_sum(local_d * safe_exp_diff(local_m, block_m));
    if (lane == 0) s_d[wid] = wd;
    __syncthreads();
    float block_d = (threadIdx.x < num_warps) ? s_d[lane] : 0.0f;
    if (wid == 0) {
        block_d = warp_reduce_sum(block_d);
        if (lane == 0) s_d[0] = block_d;
    }
    __syncthreads();
    float inv_d = 1.0f / s_d[0];

    if (vec_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 v = x4[i];
            y4[i] = {expf(v.x - block_m) * inv_d, expf(v.y - block_m) * inv_d,
                     expf(v.z - block_m) * inv_d, expf(v.w - block_m) * inv_d};
        }
    }
    for (int c = tail_start + threadIdx.x; c < cols; c += blockDim.x) {
        y[c] = expf(x[c] - block_m) * inv_d;
    }
}

} // namespace kernels::norm_softmax
