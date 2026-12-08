#include "ops/linear/w8/w8_dispatch.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__
float bf16_to_f32(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t f32_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__
float fp16_to_f32(std::uint16_t bits) {
    __half h;
    *reinterpret_cast<std::uint16_t*>(&h) = bits;
    return __half2float(h);
}

__global__
void w8_g32_gemv_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    std::uint16_t* __restrict__ out,
    int n,
    int k,
    int groups_per_row)
{
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;

    const int row =
        int(blockIdx.x) * 8 + wave;

    if (row >= n)
        return;

    float sum = 0.0f;

    for (int g=0; g<groups_per_row; ++g) {
        const int col = g*32 + lane;

        if (col < k) {
            const size_t idx =
                size_t(row)*groups_per_row*32 +
                size_t(g)*32 +
                lane;

            const std::int8_t q =
                static_cast<std::int8_t>(
                    qdata[idx]);

            const float s =
                fp16_to_f32(
                    scales[
                        size_t(row)*groups_per_row+g]);

            sum = fmaf(
                bf16_to_f32(x[col]),
                float(q)*s,
                sum);
        }
    }

    for (int d=16; d>0; d>>=1)
        sum += __shfl_down(sum,d,32);

    if (lane==0)
        out[row] =
            f32_to_bf16_rne(sum);
}

__launch_bounds__(q45_gemv::kBlock, 1) __global__ void w8_g32_gemv_t1_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales, std::uint16_t* __restrict__ out, int n, int k,
    int groups_per_row) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }

    const auto* row_q = reinterpret_cast<const std::int8_t*>(
        qdata + static_cast<std::size_t>(row) * static_cast<std::size_t>(groups_per_row) * 32);
    const auto* row_s = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(groups_per_row);
    const int k_chunks = k / 8;
    float acc = 0.0f;
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < k_chunks; chunk += q45_gemv::kBlock) {
        const int k0    = chunk * 8;
        const int group = k0 / 32;
        const float scale = fp16_to_f32(row_s[group]);
        const uint2 packed = *reinterpret_cast<const uint2*>(row_q + k0);
        const uint4 xv     = *reinterpret_cast<const uint4*>(x + k0);
        const float2 x0    = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.x)),
                                         bf16_to_f32(static_cast<std::uint16_t>(xv.x >> 16)));
        const float2 x1    = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.y)),
                                         bf16_to_f32(static_cast<std::uint16_t>(xv.y >> 16)));
        const float2 x2    = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.z)),
                                         bf16_to_f32(static_cast<std::uint16_t>(xv.z >> 16)));
        const float2 x3    = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.w)),
                                         bf16_to_f32(static_cast<std::uint16_t>(xv.w >> 16)));
        const float xs[8]  = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
        const std::uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::int8_t q =
                static_cast<std::int8_t>(static_cast<std::uint8_t>((words[i >> 2] >> (8 * (i & 3))) & 0xffU));
            acc = fmaf(static_cast<float>(q) * scale, xs[i], acc);
        }
    }

    __shared__ float warp_partial[q45_gemv::kNwarps];
    acc            = q45_gemv::reduce(acc, warp_partial);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && lane == 0) { out[row] = f32_to_bf16_rne(acc); }
}

template <int kTokens>
__launch_bounds__(q45_gemv::kBlock, 2) __global__ void w8_g32_gemv_batch_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales, std::uint16_t* __restrict__ out, int n, int k,
    int groups_per_row) {
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }

    const auto* row_q =
        reinterpret_cast<const std::int8_t*>(qdata + static_cast<std::size_t>(row) *
                                                         static_cast<std::size_t>(groups_per_row) *
                                                         32);
    const auto* row_s = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(groups_per_row);
    const int k_chunks = k / 8;
    float acc[kTokens] = {};
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < k_chunks; chunk += q45_gemv::kBlock) {
        const int k0          = chunk * 8;
        const int group       = k0 / 32;
        const float scale     = fp16_to_f32(row_s[group]);
        const uint2 packed    = *reinterpret_cast<const uint2*>(row_q + k0);
        const std::uint32_t words[2] = {packed.x, packed.y};
        float weights[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::int8_t q = static_cast<std::int8_t>(
                static_cast<std::uint8_t>((words[i >> 2] >> (8 * (i & 3))) & 0xffU));
            weights[i] = static_cast<float>(q) * scale;
        }
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(token) * k + k0);
            const float2 x0 = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.x)),
                                          bf16_to_f32(static_cast<std::uint16_t>(xv.x >> 16)));
            const float2 x1 = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.y)),
                                          bf16_to_f32(static_cast<std::uint16_t>(xv.y >> 16)));
            const float2 x2 = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.z)),
                                          bf16_to_f32(static_cast<std::uint16_t>(xv.z >> 16)));
            const float2 x3 = make_float2(bf16_to_f32(static_cast<std::uint16_t>(xv.w)),
                                          bf16_to_f32(static_cast<std::uint16_t>(xv.w >> 16)));
            acc[token]      = fmaf(weights[0], x0.x, acc[token]);
            acc[token]      = fmaf(weights[1], x0.y, acc[token]);
            acc[token]      = fmaf(weights[2], x1.x, acc[token]);
            acc[token]      = fmaf(weights[3], x1.y, acc[token]);
            acc[token]      = fmaf(weights[4], x2.x, acc[token]);
            acc[token]      = fmaf(weights[5], x2.y, acc[token]);
            acc[token]      = fmaf(weights[6], x3.x, acc[token]);
            acc[token]      = fmaf(weights[7], x3.y, acc[token]);
        }
    }

    __shared__ float warp_partial[kTokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        float v = q45_gemv::reduce(acc[token], warp_partial[token]);
        if (warp == 0 && lane == 0) {
            out[static_cast<std::int64_t>(token) * n + row] = f32_to_bf16_rne(v);
        }
        __syncthreads();
    }
}

__global__
void w8_g32_gemm_small_t_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    std::uint16_t* __restrict__ out,
    int n,
    int k,
    int groups_per_row)
{
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row  = int(blockIdx.x) * 8 + wave;
    const int token = int(blockIdx.y);
    if (row >= n)
        return;

    float sum = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {
        const int col = g * 32 + lane;
        if (col < k) {
            const size_t idx =
                size_t(row) * groups_per_row * 32 + size_t(g) * 32 + lane;
            const std::int8_t q = static_cast<std::int8_t>(qdata[idx]);
            const float s = fp16_to_f32(scales[size_t(row) * groups_per_row + g]);
            const float xv = bf16_to_f32(x[size_t(token) * k + col]);
            sum = fmaf(float(q) * s, xv, sum);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down(sum, offset, 32);
    if (lane == 0)
        out[size_t(token) * n + row] = f32_to_bf16_rne(sum);
}

}

void launch_w8_small_t(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    GpuStream stream)
{
    if (x.dtype != DType::BF16 ||
        out.dtype != DType::BF16)
        throw std::invalid_argument(
            "HIP W8 linear requires BF16 x/out");

    if (x.ne[1] < 1 || x.ne[1] > 65535 || out.ne[1] != x.ne[1])
        throw std::invalid_argument(
            "HIP W8 linear currently supports T=1..65535");

    if (w.qtype != QType::W8G32_F16S ||
        w.layout != QuantLayout::RowSplit ||
        w.group_size != 32 ||
        w.scale_dtype != DType::FP16)
        throw std::invalid_argument(
            "HIP W8 linear requires W8G32_F16S RowSplit FP16 scales");

    if (x.ne[0] != w.k ||
        out.ne[0] != w.n)
        throw std::invalid_argument(
            "HIP W8 linear shape mismatch");

    if (w.qdata == nullptr ||
        w.scales == nullptr)
        throw std::invalid_argument(
            "HIP W8 linear null weight planes");

    const int padded_k =
        w.padded_shape[1] > 0
            ? w.padded_shape[1]
            : ((w.k + 127)/128)*128;

    const int groups_per_row =
        padded_k / 32;

    if (x.ne[1] == 1 && (w.k % 8) == 0) {
        hipLaunchKernelGGL(w8_g32_gemv_t1_kernel, dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 2 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<2>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 3 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<3>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 4 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<4>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 5 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<5>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 6 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<6>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 7 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<7>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else if (x.ne[1] == 8 && (w.k % 8) == 0) {
        hipLaunchKernelGGL((w8_g32_gemv_batch_kernel<8>), dim3(w.n), dim3(q45_gemv::kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint16_t*>(w.scales),
                           static_cast<std::uint16_t*>(out.data), w.n, w.k, groups_per_row);
    } else {
        hipLaunchKernelGGL(
            w8_g32_gemm_small_t_kernel,
            dim3((w.n + 7)/8, x.ne[1]),
            dim3(256),
            0,
            stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint16_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data),
            w.n,
            w.k,
            groups_per_row);
    }

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

W8Launch select_w8_a16_launch(
    std::int32_t,
    std::int32_t,
    std::int32_t t)
{
    if (t >= 1 && t <= 65535)
        return launch_w8_small_t;

    throw std::invalid_argument(
        "HIP W8 linear: unsupported shape/T");
}

W8Launch select_w8_launch(
    std::int32_t n,
    std::int32_t k,
    std::int32_t t,
    LinearPolicy policy)
{
    if (policy != LinearPolicy::A16Only &&
        policy != LinearPolicy::AllowA8)
        throw std::invalid_argument(
            "HIP W8 linear: unsupported policy");

    return select_w8_a16_launch(n,k,t);
}

void w8_dispatch(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    LinearPolicy policy,
    GpuStream stream)
{
    select_w8_launch(
        w.n,w.k,x.ne[1],policy)(
            x,w,out,stream);
}

}
