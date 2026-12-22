#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "online_softmax.cuh"

namespace kernels::norm_softmax {

// Fused Residual Add + RMSNorm with alignment-safe float4 vectorization + scalar tail
__global__ void fused_rmsnorm_vec4(const float* __restrict__ x,
                                   const float* __restrict__ residual,
                                   const float* __restrict__ weight,
                                   float* __restrict__ out,
                                   int rows, int cols, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    const float* rr = residual + r * cols;
    float* orow = out + r * cols;

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(rr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u);
    const int cols4 = vec_ok ? (cols / 4) : 0;
    const int tail_start = cols4 * 4;

    float ss = 0.0f;
    if (vec_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* res4 = reinterpret_cast<const float4*>(rr);
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 a = x4[i], b = res4[i];
            float v0 = a.x + b.x, v1 = a.y + b.y, v2 = a.z + b.z, v3 = a.w + b.w;
            ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
    }
    for (int c = tail_start + threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c] + rr[c];
        ss += v * v;
    }

    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    float ws = warp_reduce_sum(ss);
    if (lane == 0) s_sum[wid] = ws;
    __syncthreads();
    float total = (threadIdx.x < num_warps) ? s_sum[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    if (vec_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* res4 = reinterpret_cast<const float4*>(rr);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* o4 = reinterpret_cast<float4*>(orow);
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 a = x4[i], b = res4[i], w = w4[i];
            o4[i] = {(a.x + b.x) * inv_rms * w.x, (a.y + b.y) * inv_rms * w.y,
                     (a.z + b.z) * inv_rms * w.z, (a.w + b.w) * inv_rms * w.w};
        }
    }
    for (int c = tail_start + threadIdx.x; c < cols; c += blockDim.x) {
        orow[c] = (xr[c] + rr[c]) * inv_rms * weight[c];
    }
}

} // namespace kernels::norm_softmax
