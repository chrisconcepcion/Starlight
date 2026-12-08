#include "core/tensor.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "core/device.h"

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

static float scale_at(const std::vector<uint16_t>& scales, size_t index) {
    __half h;
    const uint16_t bits = scales[index];
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

static int decode_q5(
    const uint8_t* low,
    const uint8_t* high,
    int lane)
{
    uint8_t b = low[lane >> 1];

    unsigned lo =
        (lane & 1) ? (b >> 4) : (b & 15);

    unsigned hi =
        (high[lane >> 3] >> (lane & 7)) & 1;

    unsigned u = lo | (hi << 4);

    return (u & 16) ? int(u) - 32 : int(u);
}

int main() {
    constexpr int N = 5120;
    constexpr int K = 6144;
    constexpr int G = 64;
    constexpr int NG = K / G;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hx(size_t(K) * MAX_T);
    std::vector<uint16_t> hres(size_t(N) * MAX_T);
    std::vector<uint8_t> low(size_t(N) * NG * 32);
    std::vector<uint8_t> high(size_t(N) * NG * 8);
    std::vector<uint16_t> scales(size_t(N) * NG);

    for (int token = 0; token < MAX_T; ++token)
        for (int k = 0; k < K; ++k) {
            float v = float((k * 7 + token * 11) % 31 - 15) * 0.021f;
            hx[size_t(token) * K + k] = f32_to_bf16(v);
        }

    for (int r = 0; r < N; ++r) {
        for (int token = 0; token < MAX_T; ++token) {
            float rv = float((r * 11 + token * 5) % 29 - 14) * 0.017f;
            hres[size_t(token) * N + r] = f32_to_bf16(rv);
        }

        for (int g = 0; g < NG; ++g) {
            float sf =
                0.00125f *
                float(1 + ((r * 5 + g * 3) % 17));

            __half hs = __float2half(sf);
            std::memcpy(
                &scales[size_t(r) * NG + g],
                &hs,
                2);

            for (int j = 0; j < G; ++j) {
                int q =
                    ((r * 13 + g * 7 + j * 5) % 32)
                    - 16;

                uint8_t u = uint8_t(q & 31);

                size_t base_low =
                    (size_t(r) * NG + g) * 32;

                size_t base_high =
                    (size_t(r) * NG + g) * 8;

                uint8_t& b =
                    low[base_low + (j >> 1)];

                if (j & 1)
                    b |= uint8_t((u & 15) << 4);
                else
                    b |= uint8_t(u & 15);

                if (u & 16)
                    high[base_high + (j >> 3)] |=
                        uint8_t(1u << (j & 7));
            }
        }
    }

    uint16_t *dx = nullptr, *dout = nullptr, *ds = nullptr;
    uint8_t *dlow = nullptr, *dhigh = nullptr;

    hipMalloc(&dx, hx.size() * 2);
    hipMalloc(&dout, hres.size() * 2);
    hipMalloc(&dlow, low.size());
    hipMalloc(&dhigh, high.size());
    hipMalloc(&ds, scales.size() * 2);

    hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dout, hres.data(), hres.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dlow, low.data(), low.size(), hipMemcpyHostToDevice);
    hipMemcpy(dhigh, high.data(), high.size(), hipMemcpyHostToDevice);
    hipMemcpy(ds, scales.data(), scales.size() * 2, hipMemcpyHostToDevice);

    Tensor x(dx, DType::BF16, {K,1});
    Tensor out(dout, DType::BF16, {N,1});

    Weight w{};
    w.qtype = QType::Q5G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.group = 64;
    w.group_size = 64;
    w.scale_dtype = DType::FP16;
    w.n = N;
    w.k = K;
    w.padded_shape[1] = K;
    w.qdata = dlow;
    w.qhigh = dhigh;
    w.scales = ds;

    void* dws = nullptr;
    hipMalloc(&dws, 1);
    WorkspaceArena ws{DeviceSpan{dws, 1}};

    starlight::ops::detail::q5_linear_add_dispatch(
        x, w, out, ws, nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got(N);
    hipMemcpy(
        got.data(),
        dout,
        got.size() * 2,
        hipMemcpyDeviceToHost);

    size_t bad = 0;
    float max_abs = 0.0f;

    for (int r = 0; r < N; ++r) {
        long double sum = bf16_to_f32(hres[r]);
        for (int k = 0; k < K; ++k) {
            const int g = k / G;
            const uint8_t* qlo = &low[(size_t(r) * NG + g) * 32];
            const uint8_t* qhi = &high[(size_t(r) * NG + g) * 8];
            __half hs;
            uint16_t sb = scales[size_t(r) * NG + g];
            std::memcpy(&hs, &sb, 2);
            sum += static_cast<long double>(bf16_to_f32(hx[k])) *
                   static_cast<long double>(decode_q5(qlo, qhi, k % G)) *
                   static_cast<long double>(__half2float(hs));
        }
        const float ref_f = static_cast<float>(sum);
        const float actual = bf16_to_f32(got[r]);
        const float err = std::abs(actual - ref_f);
        if (err > max_abs)
            max_abs = err;
        const float tolerance = std::max(0.03125f, 0.004f * std::abs(ref_f));
        if (!std::isfinite(actual) || err > tolerance) {
            if (bad < 8) {
                std::cerr
                    << "mismatch row=" << r
                    << " got=" << actual
                    << " ref=" << ref_f
                    << " abs=" << err
                    << "\n";
            }
            ++bad;
        }
    }

    std::cout
        << (bad ? "FAIL" : "PASS")
        << " Q5 linear_add N=5120 K=6144 T=1"
        << " mismatches=" << bad
        << " max_abs=" << max_abs
        << "\n";

    constexpr std::array<int, 10> sample_rows{{0, 1, 7, 31, 63, 64, 511, 2047, 4095, 5119}};
    auto run_native_case = [&](int tokens, WorkspaceArena& arena, const char* route) {
        hipMemcpy(dout, hres.data(), size_t(N) * tokens * 2, hipMemcpyHostToDevice);
        Tensor case_x(dx, DType::BF16, {K,tokens});
        Tensor case_out(dout, DType::BF16, {N,tokens});
        const auto used_before = arena.used();
        starlight::ops::detail::q5_linear_add_dispatch(case_x, w, case_out, arena, nullptr);
        if (arena.used() != used_before)
            throw std::runtime_error("Q5 linear_add leaked workspace across dispatch");
        hipDeviceSynchronize();

        std::vector<uint16_t> case_got(size_t(N) * tokens);
        hipMemcpy(case_got.data(), dout, case_got.size() * 2, hipMemcpyDeviceToHost);
        size_t case_bad = 0;
        float case_max_abs = 0.0f;
        for (int token = 0; token < tokens; ++token) {
            for (int row : sample_rows) {
                long double sum = bf16_to_f32(hres[size_t(token) * N + row]);
                for (int k = 0; k < K; ++k) {
                    const int group = k / G;
                    sum += static_cast<long double>(
                               bf16_to_f32(hx[size_t(token) * K + k])) *
                           static_cast<long double>(decode_q5(
                               &low[(size_t(row) * NG + group) * 32],
                               &high[(size_t(row) * NG + group) * 8], k % G)) *
                           static_cast<long double>(scale_at(
                               scales, size_t(row) * NG + group));
                }
                const float reference = static_cast<float>(sum);
                const float actual =
                    bf16_to_f32(case_got[size_t(token) * N + row]);
                const float error = std::abs(actual - reference);
                case_max_abs = std::max(case_max_abs, error);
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
                  << " Q5 linear_add route=" << route
                  << " N=5120 K=6144 T=" << tokens
                  << " samples=" << sample_rows.size() * tokens
                  << " mismatches=" << case_bad << " max_abs=" << case_max_abs << "\n";
        bad += case_bad;
    };

    for (int tokens : {4, 25, 32, 128, 512})
        run_native_case(tokens, ws, "fallback");

    const size_t scratch_bytes =
        starlight::ops::detail::q5_linear_add_capacity_workspace_bytes(
            N, K, K, 1, MAX_T);
    void* scratch = nullptr;
    if (hipMalloc(&scratch, scratch_bytes) != hipSuccess)
        throw std::runtime_error("hipMalloc served workspace failed");
    WorkspaceArena served_ws{DeviceSpan{scratch, scratch_bytes}};
    for (int tokens : {2, 4, 8, 16, 17, 128, 512})
        run_native_case(tokens, served_ws, "scratch");
    hipFree(scratch);

    hipFree(dx);
    hipFree(dout);
    hipFree(dlow);
    hipFree(dhigh);
    hipFree(ds);
    hipFree(dws);

    return bad ? 1 : 0;
}
