#include "ops/launcher/vision_attention.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kHeadDim = 72;
constexpr int kHeads = 16;
constexpr int kVecs = kHeadDim / 4;
constexpr int kQueriesPerBlock = 128;
constexpr int kKeyTile = 32;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ void segment_of(int t, const std::int32_t* __restrict__ cu, int segments,
                                           int uniform_len, int& begin, int& end) {
    if (cu == nullptr) {
        begin = (t / uniform_len) * uniform_len;
        end = begin + uniform_len;
        return;
    }
    int lo = 0;
    int hi = segments;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    begin = cu[lo];
    end = cu[lo + 1];
}

__global__ __launch_bounds__(kQueriesPerBlock) void vision_attention_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, std::int64_t q_stride, std::int64_t k_stride,
    std::int64_t v_stride, std::uint16_t* __restrict__ out, int patches,
    const std::int32_t* __restrict__ cu, int segments, int uniform_len, float scale) {
    __shared__ float Ks[kKeyTile][kHeadDim];
    __shared__ float Vs[kKeyTile][kHeadDim];

    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * kQueriesPerBlock;
    const int tid = static_cast<int>(threadIdx.x);
    const int qi = q0 + tid;
    const bool active = qi < patches;

    int seg_b = 0;
    int seg_e = 0;
    if (active) { segment_of(qi, cu, segments, uniform_len, seg_b, seg_e); }

    int blk_b;
    int blk_e;
    {
        const int last = min(q0 + kQueriesPerBlock, patches) - 1;
        int b0;
        int e0;
        int b1;
        int e1;
        segment_of(q0, cu, segments, uniform_len, b0, e0);
        segment_of(last, cu, segments, uniform_len, b1, e1);
        blk_b = b0;
        blk_e = e1;
    }

    float qr[kHeadDim];
    float acc[kHeadDim];
#pragma unroll
    for (int d = 0; d < kHeadDim; ++d) {
        acc[d] = 0.0f;
        qr[d] = 0.0f;
    }
    if (active) {
        const std::uint16_t* qp = q + static_cast<std::int64_t>(qi) * q_stride + head * kHeadDim;
#pragma unroll
        for (int d = 0; d < kHeadDim; ++d) { qr[d] = bf16_to_float(qp[d]) * scale; }
    }
    float m = -INFINITY;
    float l = 0.0f;

    for (int tile = blk_b; tile < blk_e; tile += kKeyTile) {
        __syncthreads();
        for (int e = tid; e < kKeyTile * kHeadDim; e += kQueriesPerBlock) {
            const int j = e / kHeadDim;
            const int d = e - j * kHeadDim;
            const int key = tile + j;
            float kv = 0.0f;
            float vv = 0.0f;
            if (key < blk_e) {
                kv = bf16_to_float(k[static_cast<std::int64_t>(key) * k_stride + head * kHeadDim + d]);
                vv = bf16_to_float(v[static_cast<std::int64_t>(key) * v_stride + head * kHeadDim + d]);
            }
            Ks[j][d] = kv;
            Vs[j][d] = vv;
        }
        __syncthreads();

        if (active) {
            const int jb = max(tile, seg_b) - tile;
            const int je = min(tile + kKeyTile, seg_e) - tile;
            for (int j = jb; j < je; ++j) {
                const float4* kp = reinterpret_cast<const float4*>(&Ks[j][0]);
                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
#pragma unroll
                for (int c = 0; c < kVecs; ++c) {
                    const float4 kv = kp[c];
                    s0 = fmaf(qr[4 * c + 0], kv.x, s0);
                    s1 = fmaf(qr[4 * c + 1], kv.y, s1);
                    s2 = fmaf(qr[4 * c + 2], kv.z, s2);
                    s3 = fmaf(qr[4 * c + 3], kv.w, s3);
                }
                const float s = (s0 + s1) + (s2 + s3);
                if (s > m) {
                    const float a = __expf(m - s);
                    l *= a;
#pragma unroll
                    for (int d = 0; d < kHeadDim; ++d) { acc[d] *= a; }
                    m = s;
                }
                const float p = __expf(s - m);
                l += p;
                const float4* vp = reinterpret_cast<const float4*>(&Vs[j][0]);
#pragma unroll
                for (int c = 0; c < kVecs; ++c) {
                    const float4 vv = vp[c];
                    acc[4 * c + 0] = fmaf(p, vv.x, acc[4 * c + 0]);
                    acc[4 * c + 1] = fmaf(p, vv.y, acc[4 * c + 1]);
                    acc[4 * c + 2] = fmaf(p, vv.z, acc[4 * c + 2]);
                    acc[4 * c + 3] = fmaf(p, vv.w, acc[4 * c + 3]);
                }
            }
        }
    }

    if (active) {
        const float inv = 1.0f / l;
        std::uint16_t* op = out + (static_cast<std::int64_t>(qi) * kHeads + head) * kHeadDim;
#pragma unroll
        for (int d = 0; d < kHeadDim; ++d) { op[d] = float_to_bf16_rne(acc[d] * inv); }
    }
}

void launch(const Tensor& q, const Tensor& k, const Tensor& v, const std::int32_t* cu, int segments,
            int uniform_len, Tensor& out, GpuStream stream) {
    const int patches = q.ne[2];
    if (patches <= 0) { return; }
    constexpr std::int64_t elem = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const dim3 grid(static_cast<unsigned>((patches + kQueriesPerBlock - 1) / kQueriesPerBlock),
                    static_cast<unsigned>(kHeads));
    hipLaunchKernelGGL(vision_attention_kernel, grid, dim3(kQueriesPerBlock), 0, stream,
                       static_cast<const std::uint16_t*>(q.data),
                       static_cast<const std::uint16_t*>(k.data),
                       static_cast<const std::uint16_t*>(v.data), q.nb[2] / elem, k.nb[2] / elem,
                       v.nb[2] / elem, static_cast<std::uint16_t*>(out.data), patches, cu, segments,
                       uniform_len, scale);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

void vision_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& cu_seqlens, Tensor* ,
                             Tensor& out, GpuStream stream) {
    launch(q, k, v, static_cast<const std::int32_t*>(cu_seqlens.data),
           static_cast<int>(cu_seqlens.ne[0]) - 1, 0, out, stream);
}

void vision_attention_uniform_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                     std::int32_t segment_length, Tensor& out, GpuStream stream) {
    if (segment_length <= 0) {
        throw std::invalid_argument("vision_attention: uniform segment length must be positive");
    }
    launch(q, k, v, nullptr, 0, segment_length, out, stream);
}

}
