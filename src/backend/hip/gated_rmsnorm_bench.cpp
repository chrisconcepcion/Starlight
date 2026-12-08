#include "core/device.h"
#include "core/tensor.h"
#include "starlight/ops/gated_rmsnorm.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int D = 128;
constexpr int HEADS = 48;

__device__ __forceinline__
float legacy_bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t legacy_float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x0040U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__
float legacy_silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__
void gated_rmsnorm_legacy_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ weight,
    const std::uint16_t* __restrict__ z,
    std::uint16_t* __restrict__ out,
    float eps)
{
    const int item = int(blockIdx.x);
    const int d = int(threadIdx.x);

    __shared__ float sum[D];

    const std::int64_t base =
        std::int64_t(item) * D;

    const float xv =
        legacy_bf16_to_float(x[base + d]);

    sum[d] = xv * xv;
    __syncthreads();

    for (int stride = D / 2;
         stride > 0;
         stride >>= 1) {
        if (d < stride)
            sum[d] += sum[d + stride];

        __syncthreads();
    }

    const float inv =
        rsqrtf(sum[0] / float(D) + eps);

    const float w =
        legacy_bf16_to_float(weight[d]);

    const float zv =
        legacy_bf16_to_float(z[base + d]);

    const float y =
        xv * inv * w * legacy_silu(zv);

    out[base + d] =
        legacy_float_to_bf16_rne(y);
}

template <typename F>
float run_bench(F&& func, hipStream_t stream) {
    constexpr int warmup = 50;
    constexpr int iters = 1000;
    for (int i = 0; i < warmup; ++i) func(stream);

    hipEvent_t start{}, stop{};
    STARLIGHT_GPU_CHECK(hipEventCreate(&start));
    STARLIGHT_GPU_CHECK(hipEventCreate(&stop));
    STARLIGHT_GPU_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) func(stream);
    STARLIGHT_GPU_CHECK(hipEventRecord(stop, stream));
    STARLIGHT_GPU_CHECK(hipEventSynchronize(stop));

    float ms = 0.0f;
    STARLIGHT_GPU_CHECK(hipEventElapsedTime(&ms, start, stop));
    STARLIGHT_GPU_CHECK(hipEventDestroy(start));
    STARLIGHT_GPU_CHECK(hipEventDestroy(stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

static uint16_t host_f32_to_bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x0040U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

}

int main() {
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));

    constexpr float eps = 1.0e-6f;

    int total_diffs = 0;
    int cases = 0;

    for (int t : {1, 2, 4, 8, 16, 64, 2048}) {
        const std::int64_t n =
            static_cast<std::int64_t>(D) * HEADS * t;

        std::vector<std::uint16_t> x(n);
        std::vector<std::uint16_t> z(n);
        std::vector<std::uint16_t> w(D);

        for (std::int64_t i = 0; i < n; ++i) {
            x[i] = host_f32_to_bf16(
                float((i * 7 + 3) % 41 - 20) * 0.037f);
            z[i] = host_f32_to_bf16(
                float((i * 11 + 5) % 37 - 18) * 0.083f);
        }

        for (int d = 0; d < D; ++d)
            w[d] = host_f32_to_bf16(
                0.65f + 0.006f * float(d % 43));

        std::uint16_t* dx = nullptr;
        std::uint16_t* dz = nullptr;
        std::uint16_t* dw = nullptr;
        std::uint16_t* dref = nullptr;
        std::uint16_t* dout = nullptr;

        STARLIGHT_GPU_CHECK(hipMalloc(&dx, n * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dz, n * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dw, D * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dref, n * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dout, n * 2));

        STARLIGHT_GPU_CHECK(hipMemcpy(
            dx, x.data(), n * 2, hipMemcpyHostToDevice));
        STARLIGHT_GPU_CHECK(hipMemcpy(
            dz, z.data(), n * 2, hipMemcpyHostToDevice));
        STARLIGHT_GPU_CHECK(hipMemcpy(
            dw, w.data(), D * 2, hipMemcpyHostToDevice));

        starlight::Tensor xt(dx, starlight::DType::BF16, {D, HEADS, t});
        starlight::Tensor zt(dz, starlight::DType::BF16, {D, HEADS, t});
        starlight::Tensor wt(dw, starlight::DType::BF16, {D});
        starlight::Tensor ot(dout, starlight::DType::BF16, {D, HEADS, t});

        const float t_legacy = run_bench(
            [&](hipStream_t s) {
                hipLaunchKernelGGL(
                    gated_rmsnorm_legacy_kernel,
                    dim3(HEADS * t),
                    dim3(D),
                    0,
                    s,
                    dx, dw, dz, dref, eps);
            },
            stream);

        const float t_wave = run_bench(
            [&](hipStream_t s) {
                starlight::ops::gated_rmsnorm(
                    xt, wt, zt, eps, ot, s);
            },
            stream);

        std::vector<std::uint16_t> ref(n);
        std::vector<std::uint16_t> got(n);

        STARLIGHT_GPU_CHECK(hipMemcpy(
            ref.data(), dref, n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(
            got.data(), dout, n * 2, hipMemcpyDeviceToHost));

        int diffs = 0;
        for (std::int64_t i = 0; i < n; ++i)
            if (ref[i] != got[i])
                ++diffs;

        total_diffs += diffs;
        ++cases;

        std::printf(
            "T=%4d: legacy=%.3f us  wave32=%.3f us  (%.2fx)  diffs=%d\n",
            t,
            t_legacy,
            t_wave,
            t_legacy / t_wave,
            diffs);

        STARLIGHT_GPU_CHECK(hipFree(dx));
        STARLIGHT_GPU_CHECK(hipFree(dz));
        STARLIGHT_GPU_CHECK(hipFree(dw));
        STARLIGHT_GPU_CHECK(hipFree(dref));
        STARLIGHT_GPU_CHECK(hipFree(dout));
    }

    std::printf(
        "%s gated_rmsnorm_bench cases=%d total_diffs=%d\n",
        total_diffs == 0 ? "PASS" : "FAIL",
        cases,
        total_diffs);

    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    return total_diffs ? 1 : 0;
}
