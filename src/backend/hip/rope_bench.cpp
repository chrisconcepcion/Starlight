#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/rope.h"

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

__global__
void rope_text_1d_kernel_ref(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ x,
    int head_dim,
    int heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int pairs = rotary_dim / 2;
    const std::int64_t total = static_cast<std::int64_t>(pairs) * heads * tokens;
    std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (; linear < total; linear += stride) {
        std::int64_t tmp = linear;
        const int pair = static_cast<int>(tmp % pairs);
        tmp /= pairs;
        const int head = static_cast<int>(tmp % heads);
        const int token = static_cast<int>(tmp / heads);

        const float exponent = -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim);
        const float freq = powf(theta, exponent);
        const int axis = axes == 3 ? pair % 3 : 0;
        const float angle = static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * freq;

        float s, c;
        sincosf(angle, &s, &c);

        const std::int64_t base = static_cast<std::int64_t>(token) * heads * head_dim + static_cast<std::int64_t>(head) * head_dim;
        const int i0 = pair;
        const int i1 = pair + pairs;
        const float a = static_cast<float>(x[base + i0]);
        const float b = static_cast<float>(x[base + i1]);

        x[base + i0] = hip_bfloat16(a * c - b * s);
        x[base + i1] = hip_bfloat16(b * c + a * s);
    }
}

__global__
void rope_text_qk_kernel_2d(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ q,
    hip_bfloat16* __restrict__ k,
    int head_dim,
    int q_heads,
    int k_heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int head_idx = blockIdx.x;
    const int token = blockIdx.y;
    const int pair = threadIdx.x;
    const int pairs = rotary_dim / 2;

    if (pair >= pairs) return;

    const float exponent = -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    const float freq = powf(theta, exponent);

    const int axis = axes == 3 ? pair % 3 : 0;
    const float angle = static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * freq;

    float s;
    float c;
    sincosf(angle, &s, &c);

    hip_bfloat16* ptr;
    if (head_idx < q_heads) {
        ptr = q + (static_cast<std::int64_t>(token) * q_heads + head_idx) * head_dim;
    } else {
        const int k_head = head_idx - q_heads;
        ptr = k + (static_cast<std::int64_t>(token) * k_heads + k_head) * head_dim;
    }

    const float a = static_cast<float>(ptr[pair]);
    const float b = static_cast<float>(ptr[pair + pairs]);

    ptr[pair] = hip_bfloat16(fmaf(a, c, -(b * s)));
    ptr[pair + pairs] = hip_bfloat16(fmaf(b, c, a * s));
}

float bench_baseline(
    const starlight::Tensor& pos,
    int rotary_dim,
    float theta,
    starlight::Tensor& q,
    starlight::Tensor& k,
    hipStream_t stream) {

    constexpr int warmup = 50;
    constexpr int iterations = 1000;

    for (int i = 0; i < warmup; ++i) {
        starlight::ops::rope(pos, rotary_dim, theta, q, k, stream);
    }

    hipEvent_t start{};
    hipEvent_t stop{};
    STARLIGHT_HIP_CHECK(hipEventCreate(&start));
    STARLIGHT_HIP_CHECK(hipEventCreate(&stop));

    STARLIGHT_HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        starlight::ops::rope(pos, rotary_dim, theta, q, k, stream);
    }
    STARLIGHT_HIP_CHECK(hipEventRecord(stop, stream));
    STARLIGHT_HIP_CHECK(hipEventSynchronize(stop));

    float ms = 0.0f;
    STARLIGHT_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    STARLIGHT_HIP_CHECK(hipEventDestroy(start));
    STARLIGHT_HIP_CHECK(hipEventDestroy(stop));

    return (ms * 1000.0f) / iterations;
}

float bench_fused_qk(
    const std::int32_t* positions,
    hip_bfloat16* q,
    hip_bfloat16* k,
    int head_dim,
    int q_heads,
    int k_heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes,
    hipStream_t stream) {

    constexpr int warmup = 50;
    constexpr int iterations = 1000;
    const int pairs = rotary_dim / 2;
    dim3 grid(q_heads + k_heads, tokens);
    dim3 block(pairs);

    for (int i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(rope_text_qk_kernel_2d, grid, block, 0, stream,
                           positions, q, k, head_dim, q_heads, k_heads, tokens,
                           rotary_dim, theta, axes);
    }

    hipEvent_t start{};
    hipEvent_t stop{};
    STARLIGHT_HIP_CHECK(hipEventCreate(&start));
    STARLIGHT_HIP_CHECK(hipEventCreate(&stop));

    STARLIGHT_HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        hipLaunchKernelGGL(rope_text_qk_kernel_2d, grid, block, 0, stream,
                           positions, q, k, head_dim, q_heads, k_heads, tokens,
                           rotary_dim, theta, axes);
    }
    STARLIGHT_HIP_CHECK(hipEventRecord(stop, stream));
    STARLIGHT_HIP_CHECK(hipEventSynchronize(stop));

    float ms = 0.0f;
    STARLIGHT_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    STARLIGHT_HIP_CHECK(hipEventDestroy(start));
    STARLIGHT_HIP_CHECK(hipEventDestroy(stop));

    return (ms * 1000.0f) / iterations;
}

}

int main() {
    using namespace starlight;
    using namespace starlight::hip_backend;

    constexpr int head_dim = 256;
    constexpr int rotary_dim = 64;
    constexpr int q_heads = 24;
    constexpr int k_heads = 4;
    constexpr int tokens = 8;
    constexpr float theta = 1.0e7f;

    const std::size_t qn = static_cast<std::size_t>(head_dim) * q_heads * tokens;
    const std::size_t kn = static_cast<std::size_t>(head_dim) * k_heads * tokens;

    std::vector<hip_bfloat16> hq(qn);
    std::vector<hip_bfloat16> hk(kn);
    std::vector<hip_bfloat16> q_baseline(qn);
    std::vector<hip_bfloat16> k_baseline(kn);
    std::vector<hip_bfloat16> q_fused(qn);
    std::vector<hip_bfloat16> k_fused(kn);
    std::vector<std::int32_t> pos(tokens);

    for (int t = 0; t < tokens; ++t) pos[t] = 1000 + t * 13;
    for (std::size_t i = 0; i < qn; ++i) hq[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0013f));
    for (std::size_t i = 0; i < kn; ++i) hk[i] = hip_bfloat16(std::cos(static_cast<float>(i) * 0.0021f));

    DeviceContext gpu(0);

    DeviceBuffer dq(0, qn * sizeof(hip_bfloat16));
    DeviceBuffer dk(0, kn * sizeof(hip_bfloat16));
    DeviceBuffer dp(0, tokens * sizeof(std::int32_t));

    dp.copy_from_host(pos.data(), tokens * sizeof(std::int32_t));
    Tensor tp(dp.p, DType::I32, {tokens});

    dq.copy_from_host(hq.data(), qn * sizeof(hip_bfloat16));
    dk.copy_from_host(hk.data(), kn * sizeof(hip_bfloat16));

    Tensor tq(dq.p, DType::BF16, {head_dim, q_heads, tokens});
    Tensor tk(dk.p, DType::BF16, {head_dim, k_heads, tokens});

    const std::int64_t work_q = static_cast<std::int64_t>(rotary_dim / 2) * q_heads * tokens;
    const std::int64_t work_k = static_cast<std::int64_t>(rotary_dim / 2) * k_heads * tokens;
    hipLaunchKernelGGL(rope_text_1d_kernel_ref, dim3((work_q + 255) / 256), dim3(256), 0, gpu.stream,
                       static_cast<const std::int32_t*>(dp.p),
                       static_cast<hip_bfloat16*>(dq.p),
                       head_dim, q_heads, tokens, rotary_dim, theta, 1);
    hipLaunchKernelGGL(rope_text_1d_kernel_ref, dim3((work_k + 255) / 256), dim3(256), 0, gpu.stream,
                       static_cast<const std::int32_t*>(dp.p),
                       static_cast<hip_bfloat16*>(dk.p),
                       head_dim, k_heads, tokens, rotary_dim, theta, 1);

    gpu.synchronize();
    dq.copy_to_host(q_baseline.data(), qn * sizeof(hip_bfloat16));
    dk.copy_to_host(k_baseline.data(), kn * sizeof(hip_bfloat16));

    dq.copy_from_host(hq.data(), qn * sizeof(hip_bfloat16));
    dk.copy_from_host(hk.data(), kn * sizeof(hip_bfloat16));
    dim3 grid(q_heads + k_heads, tokens);
    dim3 block(rotary_dim / 2);
    hipLaunchKernelGGL(rope_text_qk_kernel_2d, grid, block, 0, gpu.stream,
                       static_cast<const std::int32_t*>(dp.p),
                       static_cast<hip_bfloat16*>(dq.p),
                       static_cast<hip_bfloat16*>(dk.p),
                       head_dim, q_heads, k_heads, tokens, rotary_dim, theta, 1);
    gpu.synchronize();
    dq.copy_to_host(q_fused.data(), qn * sizeof(hip_bfloat16));
    dk.copy_to_host(k_fused.data(), kn * sizeof(hip_bfloat16));

    int q_diffs = 0;
    int k_diffs = 0;
    float max_q_err = 0.0f;
    float max_k_err = 0.0f;

    for (std::size_t i = 0; i < qn; ++i) {
        if (q_baseline[i] != q_fused[i]) {
            q_diffs++;
            max_q_err = std::max(max_q_err, std::fabs(static_cast<float>(q_baseline[i]) - static_cast<float>(q_fused[i])));
        }
    }
    for (std::size_t i = 0; i < kn; ++i) {
        if (k_baseline[i] != k_fused[i]) {
            k_diffs++;
            float diff = std::fabs(static_cast<float>(k_baseline[i]) - static_cast<float>(k_fused[i]));
            max_k_err = std::max(max_k_err, diff);
            int t = i / (k_heads * head_dim);
            int rem = i % (k_heads * head_dim);
            int h = rem / head_dim;
            int elem = rem % head_dim;
            std::printf("Diff at i=%zu (t=%d, h=%d, elem=%d): base=0x%04x (%f), fused=0x%04x (%f)\n",
                        i, t, h, elem,
                        k_baseline[i].data, static_cast<float>(k_baseline[i]),
                        k_fused[i].data, static_cast<float>(k_fused[i]));
        }
    }

    std::printf("Verification: q_diffs=%d (max_err=%.8f), k_diffs=%d (max_err=%.8f)\n",
                q_diffs, max_q_err, k_diffs, max_k_err);

    const float us_base = bench_baseline(tp, rotary_dim, theta, tq, tk, gpu.stream);
    const float us_fused = bench_fused_qk(
        static_cast<const std::int32_t*>(dp.p),
        static_cast<hip_bfloat16*>(dq.p),
        static_cast<hip_bfloat16*>(dk.p),
        head_dim, q_heads, k_heads, tokens, rotary_dim, theta, 1, gpu.stream);

    std::printf(
        "RoPE 27B Decode (T=%d, QH=%d, KH=%d, D=%d, R=%d)\n"
        "Baseline (2 launches): %.3f us\n"
        "Fused Q+K (1 launch):   %.3f us\n"
        "Speedup:                %.2fx (-%.1f%%)\n",
        tokens, q_heads, k_heads, head_dim, rotary_dim,
        us_base, us_fused, us_base / us_fused,
        (1.0f - us_fused / us_base) * 100.0f);

    if (q_diffs != 0 || k_diffs != 0) {
        std::fprintf(stderr, "FAIL: bit divergence detected!\n");
        return 1;
    }

    std::puts("PASS");
    return 0;
}
