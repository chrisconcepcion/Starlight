#include "core/tensor.h"
#include "starlight/ops/gated_rmsnorm.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint32_t bf16_ordered(uint16_t x) {
    return (x & 0x8000u)
        ? uint32_t(0x8000u - (x & 0x7fffu))
        : uint32_t(0x8000u + x);
}

static uint32_t bf16_ulp_distance(uint16_t a, uint16_t b) {
    uint32_t oa = bf16_ordered(a);
    uint32_t ob = bf16_ordered(b);
    return oa > ob ? oa - ob : ob - oa;
}

static void gated_rmsnorm_reference(
    const std::vector<uint16_t>& x,
    const std::vector<uint16_t>& w,
    const std::vector<uint16_t>& z,
    float eps,
    int t,
    std::vector<uint16_t>& ref)
{
    constexpr int D = 128;
    constexpr int H = 48;
    const int n = D * H * t;

    for (int item = 0; item < H * t; ++item) {
        const int base = item * D;

        float lane[128];

        for (int d = 0; d < D; ++d) {
            float xv = bf16_to_f32(x[base + d]);
            lane[d] = xv * xv;
        }

        for (int stride = D / 2; stride > 0; stride >>= 1)
            for (int d = 0; d < stride; ++d)
                lane[d] += lane[d + stride];

        const float inv =
            1.0f / std::sqrt(lane[0] / float(D) + eps);

        for (int d = 0; d < D; ++d) {
            const float xv = bf16_to_f32(x[base + d]);
            const float zv = bf16_to_f32(z[base + d]);
            const float wf = bf16_to_f32(w[d]);

            const float silu =
                zv / (1.0f + std::exp(-zv));

            ref[base + d] =
                f32_to_bf16(
                    xv * inv * wf * silu);
        }
    }
}

struct CaseResult {
    bool pass;
    size_t bad_gt1ulp;
    size_t one_ulp;
    uint32_t max_ulp;
};

static CaseResult run_case(
    int t,
    float eps,
    bool corrupt_reference)
{
    constexpr int D = 128;
    constexpr int H = 48;
    const int n = D * H * t;

    std::vector<uint16_t> x(n);
    std::vector<uint16_t> z(n);
    std::vector<uint16_t> w(D);

    for (int i = 0; i < n; ++i) {
        x[i] = f32_to_bf16(
            float((i * 7 + 3) % 41 - 20) * 0.037f);
        z[i] = f32_to_bf16(
            float((i * 11 + 5) % 37 - 18) * 0.083f);
    }

    for (int d = 0; d < D; ++d)
        w[d] = f32_to_bf16(
            0.65f + 0.006f * float(d % 43));

    std::vector<uint16_t> ref(n);
    gated_rmsnorm_reference(x, w, z, eps, t, ref);

    if (corrupt_reference)
        ref[(t * 7 + 3) % n] ^= 0x0002U;

    uint16_t *dx = nullptr;
    uint16_t *dz = nullptr;
    uint16_t *dw = nullptr;
    uint16_t *dout = nullptr;

    hipMalloc(&dx, n * 2);
    hipMalloc(&dz, n * 2);
    hipMalloc(&dw, D * 2);
    hipMalloc(&dout, n * 2);

    hipMemcpy(dx, x.data(), n * 2, hipMemcpyHostToDevice);
    hipMemcpy(dz, z.data(), n * 2, hipMemcpyHostToDevice);
    hipMemcpy(dw, w.data(), D * 2, hipMemcpyHostToDevice);

    Tensor xt(dx, DType::BF16, {D, H, t});
    Tensor zt(dz, DType::BF16, {D, H, t});
    Tensor wt(dw, DType::BF16, {D});
    Tensor out(dout, DType::BF16, {D, H, t});

    starlight::ops::gated_rmsnorm(
        xt,
        wt,
        zt,
        eps,
        out,
        nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got(n);
    hipMemcpy(
        got.data(),
        dout,
        n * 2,
        hipMemcpyDeviceToHost);

    CaseResult r{true, 0, 0, 0};

    for (int i = 0; i < n; ++i) {
        const uint32_t ulp =
            bf16_ulp_distance(got[i], ref[i]);

        r.max_ulp = std::max(r.max_ulp, ulp);

        if (ulp == 1) {
            ++r.one_ulp;
        } else if (ulp > 1) {
            ++r.bad_gt1ulp;
        }
    }

    r.pass = r.bad_gt1ulp == 0;

    hipFree(dx);
    hipFree(dz);
    hipFree(dw);
    hipFree(dout);

    return r;
}

int main() {
    constexpr float eps = 1.0e-6f;

    int failures = 0;
    int cases = 0;

    for (int t : {1, 2, 4, 8, 16, 64, 2048}) {
        const CaseResult r = run_case(t, eps, false);
        ++cases;

        std::cout
            << (r.pass ? "PASS" : "FAIL")
            << " gated_rmsnorm [128,48," << t << "]"
            << " bad_gt1ulp=" << r.bad_gt1ulp
            << " one_ulp=" << r.one_ulp
            << " max_ulp=" << r.max_ulp
            << "\n";

        if (!r.pass)
            ++failures;
    }

    {
        const CaseResult r = run_case(8, eps, true);
        ++cases;

        const bool caught = !r.pass && r.bad_gt1ulp > 0;

        std::cout
            << (caught ? "PASS" : "FAIL")
            << " gated_rmsnorm falsifier [128,48,8]"
            << " detected_bad=" << r.bad_gt1ulp
            << "\n";

        if (!caught)
            ++failures;
    }

    std::cout
        << (failures == 0 ? "ALL PASS" : "FAILURES")
        << " gated_rmsnorm_smoke"
        << " cases=" << cases
        << " failures=" << failures
        << "\n";

    return failures ? 1 : 0;
}
