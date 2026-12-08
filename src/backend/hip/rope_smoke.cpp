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

void cpu_rope_ref(
    std::vector<hip_bfloat16>& data,
    const std::vector<std::int32_t>& pos,
    int head_dim,
    int heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int pairs = rotary_dim / 2;

    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base =
                (static_cast<std::size_t>(t) * heads + h) * head_dim;

            for (int i = 0; i < pairs; ++i) {
                const float exponent =
                    -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim);
                const float freq = std::pow(theta, exponent);
                const int axis = axes == 3 ? i % 3 : 0;
                const float angle = static_cast<float>(pos[axis * tokens + t]) * freq;

                float s, c;
                sincosf(angle, &s, &c);

                const float a = static_cast<float>(data[base + i]);
                const float b = static_cast<float>(data[base + i + pairs]);

                data[base + i] = hip_bfloat16(fmaf(a, c, -(b * s)));
                data[base + i + pairs] = hip_bfloat16(fmaf(b, c, a * s));
            }
        }
    }
}

bool run_test_case(
    int case_id,
    int head_dim,
    int rotary_dim,
    int q_heads,
    int k_heads,
    int tokens,
    int axes,
    float theta,
    bool falsify,
    starlight::hip_backend::DeviceContext& gpu) {

    using namespace starlight;
    using namespace starlight::hip_backend;

    const std::size_t qn = static_cast<std::size_t>(head_dim) * q_heads * tokens;
    const std::size_t kn = static_cast<std::size_t>(head_dim) * k_heads * tokens;
    const std::size_t pos_n = static_cast<std::size_t>(tokens) * axes;

    std::vector<hip_bfloat16> hq(qn);
    std::vector<hip_bfloat16> hk(kn);
    std::vector<std::int32_t> pos(pos_n);

    for (int a = 0; a < axes; ++a) {
        for (int t = 0; t < tokens; ++t) {
            pos[a * tokens + t] = 1000 + a * 10000 + t * 13;
        }
    }

    for (std::size_t i = 0; i < qn; ++i) {
        hq[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0013f));
    }
    for (std::size_t i = 0; i < kn; ++i) {
        hk[i] = hip_bfloat16(std::cos(static_cast<float>(i) * 0.0021f));
    }

    std::vector<hip_bfloat16> qref = hq;
    std::vector<hip_bfloat16> kref = hk;

    cpu_rope_ref(qref, pos, head_dim, q_heads, tokens, rotary_dim, theta, axes);
    cpu_rope_ref(kref, pos, head_dim, k_heads, tokens, rotary_dim, theta, axes);

    if (falsify) {
        qref[0] = hip_bfloat16(static_cast<float>(qref[0]) + 10.0f);
    }

    DeviceBuffer dq(0, qn * sizeof(hip_bfloat16));
    DeviceBuffer dk(0, kn * sizeof(hip_bfloat16));
    DeviceBuffer dp(0, pos_n * sizeof(std::int32_t));

    dq.copy_from_host(hq.data(), qn * sizeof(hip_bfloat16));
    dk.copy_from_host(hk.data(), kn * sizeof(hip_bfloat16));
    dp.copy_from_host(pos.data(), pos_n * sizeof(std::int32_t));

    Tensor tq(dq.p, DType::BF16, {head_dim, q_heads, tokens});
    Tensor tk(dk.p, DType::BF16, {head_dim, k_heads, tokens});
    Tensor tp = axes == 1 ? Tensor(dp.p, DType::I32, {tokens})
                          : Tensor(dp.p, DType::I32, {tokens, axes});

    starlight::ops::rope(tp, rotary_dim, theta, tq, tk, gpu.stream);
    gpu.synchronize();

    dq.copy_to_host(hq.data(), qn * sizeof(hip_bfloat16));
    dk.copy_to_host(hk.data(), kn * sizeof(hip_bfloat16));

    float max_error = 0.0f;
    int diffs = 0;

    for (std::size_t i = 0; i < qn; ++i) {
        if (hq[i] != qref[i]) {
            diffs++;
            max_error = std::max(max_error, std::fabs(static_cast<float>(hq[i]) - static_cast<float>(qref[i])));
        }
    }
    for (std::size_t i = 0; i < kn; ++i) {
        if (hk[i] != kref[i]) {
            diffs++;
            max_error = std::max(max_error, std::fabs(static_cast<float>(hk[i]) - static_cast<float>(kref[i])));
        }
    }

    if (falsify) {
        return max_error > 0.05f;
    }

    const bool pass = max_error <= 0.01f;
    std::printf("  Case %d: D=%d R=%d QH=%d KH=%d T=%d axes=%d -> max_err=%.8f %s\n",
                case_id, head_dim, rotary_dim, q_heads, k_heads, tokens, axes,
                max_error, pass ? "PASS" : "FAIL");
    return pass;
}

}

int main() {
    using namespace starlight::hip_backend;
    DeviceContext gpu(0);

    std::puts("starlight-hip-rope-smoke (X-033 Fused Q+K RoPE Regression Suite):");

    int pass = 0;
    int total = 0;

    total++; if (run_test_case(total, 256, 64, 24, 4, 8, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 1, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 4, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 37, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 128, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 8, 3, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 1, 3, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 256, 64, 24, 4, 37, 3, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 128, 128, 8, 4, 7, 1, 1.0e7f, false, gpu)) pass++;
    total++; if (run_test_case(total, 128, 128, 8, 4, 1, 1, 1.0e7f, false, gpu)) pass++;

    total++;
    const bool falsifier_caught = run_test_case(total, 256, 64, 24, 4, 8, 1, 1.0e7f, true, gpu);
    if (falsifier_caught) {
        std::printf("  Case %d (Negative Falsifier): intentional corruption caught PASS\n", total);
        pass++;
    } else {
        std::printf("  Case %d (Negative Falsifier): FAIL (uncaught corruption)\n", total);
    }

    std::printf("\nResult: %d / %d test cases PASS\n", pass, total);
    if (pass != total) {
        std::fprintf(stderr, "FAIL: %d test cases failed!\n", total - pass);
        return 1;
    }
    std::puts("PASS");
    return 0;
}
