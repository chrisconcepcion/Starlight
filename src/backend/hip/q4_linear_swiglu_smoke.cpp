#include "core/tensor.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "core/device.h"
#include "starlight/ops/linear_scope.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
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

static int q4_at(const uint8_t* row, int i) {
    uint8_t b = row[i >> 1];
    unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

static float scale_at(
    const std::vector<uint16_t>& scales,
    size_t index)
{
    __half h;
    uint16_t bits = scales[index];
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

static float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

int main() {
    constexpr int K = 5120;
    constexpr int OUT = 17408;
    constexpr int N = 34816;
    constexpr int G = 64;
    constexpr int NG = K / G;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hx(size_t(K) * MAX_T);
    std::vector<uint8_t> codes(size_t(N) * NG * 32);
    std::vector<uint16_t> scales(size_t(N) * NG);

    for (int token = 0; token < MAX_T; ++token)
        for (int k = 0; k < K; ++k) {
            float v =
                float((k * 7 + token * 13 + 3) % 31 - 15) * 0.019f;
            hx[size_t(token) * K + k] = f32_to_bf16(v);
        }

    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < NG; ++g) {
            float sf =
                0.001f *
                float(1 + ((r * 3 + g * 5) % 19));

            __half hs = __float2half(sf);
            std::memcpy(
                &scales[size_t(r) * NG + g],
                &hs,
                2);

            uint8_t* group =
                &codes[
                    (size_t(r) * NG + g) * 32];

            for (int j = 0; j < G; ++j) {
                int q =
                    ((r * 11 + g * 7 + j * 5) % 16)
                    - 8;

                uint8_t u = uint8_t(q & 15);

                if (j & 1)
                    group[j >> 1] |= uint8_t(u << 4);
                else
                    group[j >> 1] |= u;
            }
        }
    }

    uint16_t *dx = nullptr, *dout = nullptr, *ds = nullptr;
    uint8_t* dcodes = nullptr;

    auto hip_check = [](hipError_t status, const char* operation) {
        if (status != hipSuccess)
            throw std::runtime_error(
                std::string(operation) + ": " + hipGetErrorString(status));
    };

    hip_check(hipMalloc(&dx, hx.size() * 2), "hipMalloc x");
    hip_check(hipMalloc(&dout, size_t(OUT) * MAX_T * 2), "hipMalloc out");
    hip_check(hipMalloc(&dcodes, codes.size()), "hipMalloc codes");
    hip_check(hipMalloc(&ds, scales.size() * 2), "hipMalloc scales");

    hip_check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
    hip_check(hipMemcpy(dcodes, codes.data(), codes.size(), hipMemcpyHostToDevice),
              "copy codes");
    hip_check(hipMemcpy(ds, scales.data(), scales.size() * 2, hipMemcpyHostToDevice),
              "copy scales");

    Tensor x(dx, DType::BF16, {K,1});
    Tensor out(dout, DType::BF16, {OUT,1});

    Weight w{};
    w.qtype = QType::Q4G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.group = 64;
    w.group_size = 64;
    w.scale_dtype = DType::FP16;
    w.n = N;
    w.k = K;
    w.padded_shape[1] = K;
    w.qdata = dcodes;
    w.scales = ds;

    void* dws = nullptr;
    hip_check(hipMalloc(&dws, 1), "hipMalloc workspace");
    WorkspaceArena ws{DeviceSpan{dws,1}};

    starlight::ops::detail::q4_linear_swiglu_dispatch(
        x, w, out, ws, nullptr);

    hip_check(hipDeviceSynchronize(), "T=1 synchronize");

    std::vector<uint16_t> got(OUT);
    hip_check(hipMemcpy(got.data(), dout, got.size() * 2, hipMemcpyDeviceToHost),
              "copy T=1 output");

    size_t bad = 0;
    float max_abs = 0.0f;

    for (int r = 0; r < OUT; ++r) {
        long double gate = 0.0L;
        long double up = 0.0L;
        for (int k = 0; k < K; ++k) {
            const int group = k / G;
            const int group_k = k % G;
            const float input = bf16_to_f32(hx[k]);
            gate += static_cast<long double>(input) *
                    static_cast<long double>(q4_at(&codes[(size_t(r) * NG + group) * 32], group_k)) *
                    static_cast<long double>(scale_at(scales, size_t(r) * NG + group));
            up += static_cast<long double>(input) *
                  static_cast<long double>(
                      q4_at(&codes[(size_t(r + OUT) * NG + group) * 32], group_k)) *
                  static_cast<long double>(scale_at(scales, size_t(r + OUT) * NG + group));
        }
        const float reference = silu(static_cast<float>(gate)) * static_cast<float>(up);
        const float actual = bf16_to_f32(got[r]);
        const float err = std::abs(actual - reference);
        if (err > max_abs)
            max_abs = err;
        const float tolerance = std::max(0.0625f, 0.01f * std::abs(reference));
        if (!std::isfinite(actual) || err > tolerance) {
            if (bad < 8) {
                std::cerr
                    << "mismatch row=" << r
                    << " got=" << actual
                    << " ref=" << reference
                    << " abs=" << err
                    << "\n";
            }
            ++bad;
        }
    }

    std::cout
        << (bad ? "FAIL" : "PASS")
        << " Q4 SwiGLU N=34816 K=5120 OUT=17408 T=1"
        << " mismatches=" << bad
        << " max_abs=" << max_abs
        << "\n";

    constexpr std::array<int, 18> sample_rows{{
        0, 1, 7, 8, 15, 16, 31, 32, 63,
        64, 511, 2047, 4095, 8191, 8703, 16383, 17399, 17407,
    }};

    auto run_native_case = [&](int tokens, WorkspaceArena& arena, const char* route) {
        const size_t output_count = size_t(OUT) * tokens;
        hip_check(hipMemset(dout, 0xff, output_count * 2), "clear native output");

        Tensor case_x(dx, DType::BF16, {K,tokens});
        Tensor case_out(dout, DType::BF16, {OUT,tokens});
        const auto used_before = arena.used();
        starlight::ops::detail::q4_linear_swiglu_dispatch(
            case_x, w, case_out, arena, nullptr);
        if (arena.used() != used_before)
            throw std::runtime_error("Q4 SwiGLU leaked workspace across dispatch");
        hip_check(hipDeviceSynchronize(), "native case synchronize");

        std::vector<uint16_t> case_got(output_count);
        hip_check(hipMemcpy(case_got.data(), dout, output_count * 2, hipMemcpyDeviceToHost),
                  "copy native output");

        size_t unwritten = 0;
        for (uint16_t value : case_got)
            unwritten += value == 0xffffU;

        size_t case_bad = 0;
        float case_max_abs = 0.0f;
        float case_max_rel = 0.0f;
        for (int token = 0; token < tokens; ++token) {
            for (int row : sample_rows) {
                long double gate = 0.0L;
                long double up = 0.0L;
                for (int k = 0; k < K; ++k) {
                    const int group = k / G;
                    const int group_k = k % G;
                    const float input = bf16_to_f32(hx[size_t(token) * K + k]);
                    const auto* gate_codes =
                        &codes[(size_t(row) * NG + group) * 32];
                    const auto* up_codes =
                        &codes[(size_t(row + OUT) * NG + group) * 32];
                    gate += static_cast<long double>(input) *
                            static_cast<long double>(q4_at(gate_codes, group_k)) *
                            static_cast<long double>(scale_at(scales, size_t(row) * NG + group));
                    up += static_cast<long double>(input) *
                          static_cast<long double>(q4_at(up_codes, group_k)) *
                          static_cast<long double>(
                              scale_at(scales, size_t(row + OUT) * NG + group));
                }

                const float gate_f = static_cast<float>(gate);
                const float up_f = static_cast<float>(up);
                const float reference = silu(gate_f) * up_f;
                const float actual =
                    bf16_to_f32(case_got[size_t(token) * OUT + row]);
                const float abs_error = std::abs(actual - reference);
                const float rel_error = abs_error / std::max(std::abs(reference), 0.25f);
                case_max_abs = std::max(case_max_abs, abs_error);
                case_max_rel = std::max(case_max_rel, rel_error);
                const float tolerance = std::max(0.0625f, 0.01f * std::abs(reference));
                if (!std::isfinite(actual) || abs_error > tolerance) {
                    if (case_bad < 8)
                        std::cerr << "mismatch T=" << tokens
                                  << " token=" << token
                                  << " row=" << row
                                  << " got=" << actual
                                  << " ref=" << reference
                                  << " abs=" << abs_error
                                  << " tolerance=" << tolerance << "\n";
                    ++case_bad;
                }
            }
        }

        const bool passed = case_bad == 0 && unwritten == 0;
        std::cout << (passed ? "PASS" : "FAIL")
                  << " Q4 SwiGLU route=" << route
                  << " N=34816 K=5120 OUT=17408 T=" << tokens
                  << " samples=" << sample_rows.size() * tokens
                  << " unwritten=" << unwritten
                  << " mismatches=" << case_bad
                  << " max_abs=" << case_max_abs
                  << " max_rel=" << case_max_rel << "\n";
        bad += case_bad + unwritten;
    };

    for (int tokens : {4, 6, 8, 25, 32, 128, 512})
        run_native_case(tokens, ws, "fallback");

    const size_t scratch_bytes =
        starlight::ops::detail::q4_linear_swiglu_capacity_workspace_bytes(
            N, OUT, K, K, 1, MAX_T);
    void* scratch = nullptr;
    hip_check(hipMalloc(&scratch, scratch_bytes), "hipMalloc served workspace");
    WorkspaceArena served_ws{DeviceSpan{scratch, scratch_bytes}};
    for (int tokens : {2, 4, 8, 16, 17, 128, 512})
        run_native_case(tokens, served_ws, "scratch");
    const bool prior_scope = ops::linear_throughput_scope_active();
    {
        const ops::LinearThroughputScope throughput_scope;
        for (int tokens : {17, 128, 512})
            run_native_case(tokens, served_ws, "scratch+throughput");
    }
    if (ops::linear_throughput_scope_active() != prior_scope) {
        std::cerr << "FAIL throughput scope leaked beyond prefill region\n";
        ++bad;
    }
    hip_check(hipFree(scratch), "hipFree served workspace");

    hip_check(hipFree(dx), "hipFree x");
    hip_check(hipFree(dout), "hipFree out");
    hip_check(hipFree(dcodes), "hipFree codes");
    hip_check(hipFree(ds), "hipFree scales");
    hip_check(hipFree(dws), "hipFree workspace");

    return bad ? 1 : 0;
}
