#include "core/tensor.h"
#include "starlight/ops/linear_add.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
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

static float fp16_at(const std::vector<uint16_t>& s, size_t i) {
    __half h;
    uint16_t b = s[i];
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

static int q5_at(const uint8_t* lo, const uint8_t* hi, int i) {
    uint8_t b = lo[i >> 1];
    unsigned l = (i & 1) ? (b >> 4) : (b & 15);
    unsigned h = (hi[i >> 3] >> (i & 7)) & 1;
    unsigned u = l | (h << 4);
    return (u & 16) ? int(u) - 32 : int(u);
}

int main() {
    constexpr int N = 5120;
    constexpr int K = 17408;
    constexpr int G = 64;
    constexpr int NG = K / G;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hx(size_t(K) * MAX_T);
    std::vector<uint16_t> hres(size_t(N) * MAX_T);

    for (int token = 0; token < MAX_T; ++token)
        for (int k = 0; k < K; ++k)
            hx[size_t(token) * K + k] = f32_to_bf16(
                float(int((k * 7 + token * 11 + 5) % 43) - 21) * 0.011f);

    for (int token = 0; token < MAX_T; ++token)
        for (int r = 0; r < N; ++r)
            hres[size_t(token) * N + r] = f32_to_bf16(
                float(int((r * 13 + token * 7 + 3) % 37) - 18) * 0.017f);

    std::vector<uint8_t> q5(size_t(N) * NG * 32);
    std::vector<uint8_t> q5h(size_t(N) * NG * 8);
    std::vector<uint16_t> scales(size_t(N) * NG);

    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < NG; ++g) {
            float sf =
                0.00055f *
                float(1 + ((r * 5 + g * 3) % 23));

            __half h = __float2half(sf);
            std::memcpy(
                &scales[size_t(r) * NG + g],
                &h, 2);

            uint8_t* lo =
                &q5[(size_t(r) * NG + g) * 32];

            uint8_t* hi =
                &q5h[(size_t(r) * NG + g) * 8];

            for (int j = 0; j < G; ++j) {
                int q =
                    ((r * 13 + g * 7 + j * 3) % 32) - 16;

                uint8_t u = uint8_t(q & 31);

                if (j & 1)
                    lo[j >> 1] |= uint8_t((u & 15) << 4);
                else
                    lo[j >> 1] |= uint8_t(u & 15);

                if (u & 16)
                    hi[j >> 3] |= uint8_t(1u << (j & 7));
            }
        }
    }

    std::vector<float> ref(N);

    for (int r = 0; r < N; ++r) {
        long double sum = bf16_to_f32(hres[r]);
        for (int k = 0; k < K; ++k) {
            const int g = k / G;
            sum += static_cast<long double>(bf16_to_f32(hx[k])) *
                   static_cast<long double>(q5_at(&q5[(size_t(r) * NG + g) * 32],
                                                  &q5h[(size_t(r) * NG + g) * 8], k % G)) *
                   static_cast<long double>(fp16_at(scales, size_t(r) * NG + g));
        }
        ref[r] = static_cast<float>(sum);
    }

    uint16_t *dx = nullptr, *dres = nullptr;
    uint16_t *dscales = nullptr;
    uint8_t *dq5 = nullptr, *dq5h = nullptr;

    hipMalloc(&dx, hx.size() * 2);
    hipMalloc(&dres, hres.size() * 2);
    hipMalloc(&dq5, q5.size());
    hipMalloc(&dq5h, q5h.size());
    hipMalloc(&dscales, scales.size() * 2);

    hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dres, hres.data(), hres.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dq5, q5.data(), q5.size(), hipMemcpyHostToDevice);
    hipMemcpy(dq5h, q5h.data(), q5h.size(), hipMemcpyHostToDevice);
    hipMemcpy(dscales, scales.data(), scales.size() * 2, hipMemcpyHostToDevice);

    Tensor x(dx, DType::BF16, {K,1});
    Tensor residual(dres, DType::BF16, {N,1});

    Weight w{};
    w.qtype = QType::Q5G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.group = w.group_size = 64;
    w.scale_dtype = DType::FP16;
    w.n = N;
    w.k = K;
    w.padded_shape[1] = K;
    w.qdata = dq5;
    w.qhigh = dq5h;
    w.scales = dscales;

    void* dws = nullptr;
    hipMalloc(&dws, 256);
    WorkspaceArena ws(DeviceSpan{dws, 256});

    starlight::ops::detail::q5_linear_add_dispatch(
        x,
        w,
        residual,
        ws,
        nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got(N);
    hipMemcpy(
        got.data(),
        dres,
        N * 2,
        hipMemcpyDeviceToHost);

    size_t bad = 0;

    for (int r = 0; r < N; ++r) {
        const float actual = bf16_to_f32(got[r]);
        const float abs_error = std::abs(actual - ref[r]);
        const float tolerance = std::max(0.125f, 0.015f * std::abs(ref[r]));
        if (!std::isfinite(actual) || abs_error > tolerance) {
            if (bad < 8)
                std::cerr
                    << "mismatch r=" << r
                    << " got=" << actual
                    << " ref=" << ref[r]
                    << " abs=" << abs_error
                    << "\n";
            ++bad;
        }
    }

    std::cout
        << (bad ? "FAIL" : "PASS")
        << " Q5 linear_add N=5120 K=17408 T=1"
        << " mismatches=" << bad
        << "\n";

    constexpr std::array<int, 10> sample_rows{{0, 1, 7, 31, 63, 64, 511, 2047, 4095, 5119}};
    auto run_native_case = [&](int tokens) {
        hipMemcpy(dres, hres.data(), size_t(N) * tokens * 2, hipMemcpyHostToDevice);
        Tensor case_x(dx, DType::BF16, {K,tokens});
        Tensor case_residual(dres, DType::BF16, {N,tokens});
        starlight::ops::detail::q5_linear_add_dispatch(case_x, w, case_residual, ws, nullptr);
        hipDeviceSynchronize();

        std::vector<uint16_t> case_got(size_t(N) * tokens);
        hipMemcpy(case_got.data(), dres, case_got.size() * 2, hipMemcpyDeviceToHost);
        size_t case_bad = 0;
        float max_abs = 0.0f;
        for (int token = 0; token < tokens; ++token) {
            for (int row : sample_rows) {
                long double sum = bf16_to_f32(hres[size_t(token) * N + row]);
                for (int k = 0; k < K; ++k) {
                    const int group = k / G;
                    sum += static_cast<long double>(
                               bf16_to_f32(hx[size_t(token) * K + k])) *
                           static_cast<long double>(q5_at(
                               &q5[(size_t(row) * NG + group) * 32],
                               &q5h[(size_t(row) * NG + group) * 8], k % G)) *
                           static_cast<long double>(
                               fp16_at(scales, size_t(row) * NG + group));
                }
                const float reference = static_cast<float>(sum);
                const float actual =
                    bf16_to_f32(case_got[size_t(token) * N + row]);
                const float error = std::abs(actual - reference);
                max_abs = std::max(max_abs, error);
                const float tolerance = std::max(0.125f, 0.015f * std::abs(reference));
                if (!std::isfinite(actual) || error > tolerance) {
                    if (case_bad < 8)
                        std::cerr << "mismatch T=" << tokens << " token=" << token
                                  << " row=" << row << " got=" << actual
                                  << " ref=" << reference << " abs=" << error << "\n";
                    ++case_bad;
                }
            }
        }
        std::cout << (case_bad ? "FAIL" : "PASS")
                  << " Q5 linear_add N=5120 K=17408 T=" << tokens
                  << " samples=" << sample_rows.size() * tokens
                  << " mismatches=" << case_bad << " max_abs=" << max_abs << "\n";
        bad += case_bad;
    };

    run_native_case(4);
    run_native_case(6);
    run_native_case(8);
    run_native_case(25);
    run_native_case(32);
    run_native_case(128);
    run_native_case(512);

    hipFree(dws);
    hipFree(dx);
    hipFree(dres);
    hipFree(dq5);
    hipFree(dq5h);
    hipFree(dscales);
    return bad ? 1 : 0;
}
