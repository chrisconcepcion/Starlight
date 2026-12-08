#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/linear.h"
#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/residual_add.h"
#include "core/tensor.h"
#include "starlight/ops/linear.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

std::uint16_t fp16_bits(float value) {
    _Float16 h =
        static_cast<_Float16>(value);

    std::uint16_t bits = 0;

    std::memcpy(
        &bits,
        &h,
        sizeof(bits));

    return bits;
}

float fp16_value(
    std::uint16_t bits) {

    _Float16 h{};

    std::memcpy(
        &h,
        &bits,
        sizeof(bits));

    return static_cast<float>(h);
}

std::uint8_t encode_q4(int q) {
    return static_cast<std::uint8_t>(
        q & 0x0f);
}

bool batch_shape_cell(int n, int k, int t_max) {
    using namespace starlight::hip_backend;
    const int groups = k / 64;
    const std::size_t bytes_per_row = static_cast<std::size_t>(groups) * 32;
    std::vector<std::uint8_t> q(static_cast<std::size_t>(n) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(n) * groups);
    std::uint32_t rng = 0x12345u + static_cast<std::uint32_t>(n * 31 + k);
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (auto& b : q) { b = static_cast<std::uint8_t>(next()); }
    for (auto& v : sc) { v = fp16_bits(0.002f + 0.0001f * static_cast<float>(next() % 13)); }
    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * t_max);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0031f) * 0.7f);
    }
    DeviceContext gpu(0);
    DeviceBuffer dq(0, q.size());
    DeviceBuffer ds(0, sc.size() * 2);
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer dy(0, static_cast<std::size_t>(n) * t_max * sizeof(hip_bfloat16));
    dq.copy_from_host(q.data(), q.size());
    ds.copy_from_host(sc.data(), sc.size() * 2);
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));
    std::vector<hip_bfloat16> y(static_cast<std::size_t>(n) * t_max);
    bool ok = true;
    for (int t = 1; t <= t_max; ++t) {
        ops::q4g64_gemv_batch(static_cast<const std::uint8_t*>(dq.p),
                              static_cast<const std::uint16_t*>(ds.p), dx.p, dy.p, n, k, t,
                              gpu.stream);
        gpu.synchronize();
        dy.copy_to_host(y.data(), y.size() * sizeof(hip_bfloat16));
        float worst = 0.0f;
        for (int row = 0; row < n; ++row) {
            if (row % 37 != 0 && row >= 16 && row < n - 16) { continue; }
            for (int tok = 0; tok < t; ++tok) {
                double acc = 0.0;
                for (int g = 0; g < groups; ++g) {
                    const double scale = fp16_value(sc[static_cast<std::size_t>(row) * groups + g]);
                    for (int i = 0; i < 64; ++i) {
                        const std::uint8_t pb = q[static_cast<std::size_t>(row) * bytes_per_row +
                                                  static_cast<std::size_t>(g) * 32 + (i >> 1)];
                        const int nib = (i & 1) ? (pb >> 4) : (pb & 0x0f);
                        const int qv = (nib & 8) ? nib - 16 : nib;
                        acc += qv * scale * static_cast<double>(static_cast<float>(
                                   x[static_cast<std::size_t>(tok) * k + g * 64 + i]));
                    }
                }
                const float got = static_cast<float>(y[static_cast<std::size_t>(tok) * n + row]);
                const float err = std::fabs(got - static_cast<float>(acc)) /
                                  std::max(1.0f, std::fabs(static_cast<float>(acc)));
                worst = std::max(worst, err);
            }
        }
        if (worst > 0.02f) {
            std::printf("  batch cell N=%d K=%d T=%d FAIL worst_err=%.5f\n", n, k, t, worst);
            ok = false;
        }
    }
    DeviceBuffer flush(0, 256u << 20);
    float best_us = 1e30f;
    for (int rep = 0; rep < 20; ++rep) {
        STARLIGHT_HIP_CHECK(hipMemsetAsync(flush.p, rep, 256u << 20, gpu.stream));
        hipEvent_t a{}, b{};
        STARLIGHT_HIP_CHECK(hipEventCreate(&a));
        STARLIGHT_HIP_CHECK(hipEventCreate(&b));
        STARLIGHT_HIP_CHECK(hipEventRecord(a, gpu.stream));
        ops::q4g64_gemv_batch(static_cast<const std::uint8_t*>(dq.p),
                              static_cast<const std::uint16_t*>(ds.p), dx.p, dy.p, n, k, t_max,
                              gpu.stream);
        STARLIGHT_HIP_CHECK(hipEventRecord(b, gpu.stream));
        STARLIGHT_HIP_CHECK(hipEventSynchronize(b));
        float ms = 0.0f;
        STARLIGHT_HIP_CHECK(hipEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, ms * 1000.0f);
        STARLIGHT_HIP_CHECK(hipEventDestroy(a));
        STARLIGHT_HIP_CHECK(hipEventDestroy(b));
    }
    const double bytes = static_cast<double>(n) * k * (0.5 + 2.0 / 64.0);
    std::printf("batch cell N=%-6d K=%-6d T=%d  %8.1f us  %7.1f GB/s  %s\n", n, k, t_max, best_us,
                bytes / (best_us * 1e-6) / 1e9, ok ? "ok" : "FAIL");
    return ok;
}

bool slice_identity_cell(int n, int k) {
    using namespace starlight::hip_backend;
    const int groups = k / 64;
    const std::size_t bytes_per_row = static_cast<std::size_t>(groups) * 32;
    std::vector<std::uint8_t> q(static_cast<std::size_t>(n) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(n) * groups);
    std::uint32_t rng = 0xabcdu + static_cast<std::uint32_t>(n * 17 + k);
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (auto& b : q) { b = static_cast<std::uint8_t>(next()); }
    for (auto& v : sc) { v = fp16_bits(0.002f + 0.0001f * static_cast<float>(next() % 13)); }
    constexpr int kTok = 48;
    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * kTok);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0023f) * 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.017f));
    }
    DeviceContext gpu(0);
    DeviceBuffer dq(0, q.size());
    DeviceBuffer ds(0, sc.size() * 2);
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer dy(0, static_cast<std::size_t>(n) * kTok * sizeof(hip_bfloat16));
    dq.copy_from_host(q.data(), q.size());
    ds.copy_from_host(sc.data(), sc.size() * 2);
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));
    const auto* pq = static_cast<const std::uint8_t*>(dq.p);
    const auto* ps = static_cast<const std::uint16_t*>(ds.p);
    auto run = [&](int tok0, int cur, std::vector<std::uint16_t>& out) {
        const auto* xs = static_cast<const std::uint8_t*>(dx.p) + static_cast<std::size_t>(tok0) * k * sizeof(hip_bfloat16);
        auto* ys = static_cast<std::uint8_t*>(dy.p) + static_cast<std::size_t>(tok0) * n * sizeof(hip_bfloat16);
        ops::q4g64_gemv_batch(pq, ps, xs, ys, n, k, cur, gpu.stream);
        gpu.synchronize();
        out.assign(static_cast<std::size_t>(cur) * n, 0);
        STARLIGHT_HIP_CHECK(hipMemcpy(out.data(), ys, out.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost));
    };
    bool ok = true;
    for (int base : {0, 16, 32}) {
        std::vector<std::uint16_t> one, a, b;
        run(base, 16, one);
        run(base, 8, a);
        run(base + 8, 8, b);
        std::size_t bad = 0;
        for (int tok = 0; tok < 16; ++tok) {
            const std::vector<std::uint16_t>& src = tok < 8 ? a : b;
            const int tl = tok < 8 ? tok : tok - 8;
            for (int r = 0; r < n; ++r) {
                bad += one[static_cast<std::size_t>(tok) * n + r] != src[static_cast<std::size_t>(tl) * n + r];
            }
        }
        std::printf("  slice identity N=%d K=%d base=%d: T16 vs 8+8 differing elements = %zu %s\n", n, k, base, bad, bad == 0 ? "ok" : "FAIL");
        ok = ok && bad == 0;
    }
    for (int t = 9; t <= 15; ++t) {
        std::vector<std::uint16_t> one, a, b;
        run(0, t, one);
        run(0, 8, a);
        run(8, t - 8, b);
        std::size_t bad = 0;
        for (int tok = 0; tok < t; ++tok) {
            const std::vector<std::uint16_t>& src = tok < 8 ? a : b;
            const int tl = tok < 8 ? tok : tok - 8;
            for (int r = 0; r < n; ++r) {
                bad += one[static_cast<std::size_t>(tok) * n + r] != src[static_cast<std::size_t>(tl) * n + r];
            }
        }
        if (bad != 0) { std::printf("  slice identity N=%d K=%d T=%d vs 8+%d: %zu differing elements FAIL\n", n, k, t, t - 8, bad); }
        ok = ok && bad == 0;
    }
    {
        std::vector<std::uint16_t> before, after;
        run(0, 16, before);
        hip_bfloat16 bumped = hip_bfloat16(static_cast<float>(x[static_cast<std::size_t>(11) * k + 3]) + 0.5f);
        STARLIGHT_HIP_CHECK(hipMemcpy(static_cast<std::uint8_t*>(dx.p) + (static_cast<std::size_t>(11) * k + 3) * sizeof(hip_bfloat16), &bumped, sizeof(bumped), hipMemcpyHostToDevice));
        run(0, 16, after);
        std::size_t changed = 0;
        for (int r = 0; r < n; ++r) { changed += before[static_cast<std::size_t>(11) * n + r] != after[static_cast<std::size_t>(11) * n + r]; }
        std::size_t other = 0;
        for (int tok = 0; tok < 16; ++tok) {
            if (tok == 11) { continue; }
            for (int r = 0; r < n; ++r) { other += before[static_cast<std::size_t>(tok) * n + r] != after[static_cast<std::size_t>(tok) * n + r]; }
        }
        std::printf("  falsifier: perturbing token 11 changed %zu of %d outputs of token 11 and %zu outputs of the other 15 tokens %s\n", changed, n, other,
                    (changed > 0 && other == 0) ? "ok (sees the change; columns independent)" : "FAIL");
        ok = ok && changed > 0 && other == 0;
    }
    {
        const int cap_ok = ops::q4g64_gemv_batch_max_tokens(pq, dx.p, n, k);
        const int cap_unaligned = ops::q4g64_gemv_batch_max_tokens(pq, static_cast<const std::uint8_t*>(dx.p) + 2, n, k);
        const int cap_badn = ops::q4g64_gemv_batch_max_tokens(pq, dx.p, 24, k);
        std::printf("  max_tokens: eligible=%d (want 16) unaligned-x=%d (want 8) N=24=%d (want 8) %s\n", cap_ok, cap_unaligned, cap_badn,
                    (cap_ok == 16 && cap_unaligned == 8 && cap_badn == 8) ? "ok" : "FAIL");
        ok = ok && cap_ok == 16 && cap_unaligned == 8 && cap_badn == 8;
        bool refused = false;
        try {
            ops::q4g64_gemv_batch(pq, ps, static_cast<const std::uint8_t*>(dx.p) + 2, dy.p, n, k, 9, gpu.stream);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        bool over = false;
        try {
            ops::q4g64_gemv_batch(pq, ps, dx.p, dy.p, n, k, 17, gpu.stream);
        } catch (const std::invalid_argument&) {
            over = true;
        }
        std::printf("  refusals: T=9 on an unaligned activation plane threw=%d (want 1), T=17 threw=%d (want 1) %s\n", refused ? 1 : 0, over ? 1 : 0,
                    (refused && over) ? "ok" : "FAIL");
        ok = ok && refused && over;
    }
    return ok;
}

bool linear_entry_cell(int n, int k) {
    using namespace starlight::hip_backend;
    using starlight::DType;
    using starlight::QType;
    using starlight::QuantLayout;
    using starlight::Tensor;
    using starlight::Weight;
    const int groups = k / 64;
    const std::size_t bytes_per_row = static_cast<std::size_t>(groups) * 32;
    std::vector<std::uint8_t> q(static_cast<std::size_t>(n) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(n) * groups);
    std::uint32_t rng = 0x5eed1u + static_cast<std::uint32_t>(n * 13 + k);
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (auto& b : q) { b = static_cast<std::uint8_t>(next()); }
    for (auto& v : sc) { v = fp16_bits(0.002f + 0.0001f * static_cast<float>(next() % 11)); }
    constexpr int kMaxT = 64;
    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * kMaxT);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0019f) * 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.031f));
    }
    DeviceContext gpu(0);
    DeviceBuffer dq(0, q.size());
    DeviceBuffer ds(0, sc.size() * 2);
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer dy(0, static_cast<std::size_t>(n) * kMaxT * sizeof(hip_bfloat16));
    DeviceBuffer dref(0, static_cast<std::size_t>(n) * kMaxT * sizeof(hip_bfloat16));
    dq.copy_from_host(q.data(), q.size());
    ds.copy_from_host(sc.data(), sc.size() * 2);
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));
    Weight w{};
    w.qtype = QType::Q4G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.n = n;
    w.k = k;
    w.group = 64;
    w.group_size = 64;
    w.ndim = 2;
    w.shape[0] = n;
    w.shape[1] = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.qdata = dq.p;
    w.scales = ds.p;
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = groups;
    w.scale_ne[1] = n;
    const auto* pq = static_cast<const std::uint8_t*>(dq.p);
    const auto* ps = static_cast<const std::uint16_t*>(ds.p);
    auto via_linear = [&](int t, std::vector<std::uint16_t>& out) {
        STARLIGHT_HIP_CHECK(hipMemsetAsync(dy.p, 0xA5, static_cast<std::size_t>(n) * kMaxT * sizeof(hip_bfloat16), gpu.stream));
        Tensor xt(dx.p, DType::BF16, {k, t});
        Tensor ot(dy.p, DType::BF16, {n, t});
        starlight::ops::linear(xt, w, ot, gpu.stream);
        gpu.synchronize();
        out.assign(static_cast<std::size_t>(t) * n, 0);
        STARLIGHT_HIP_CHECK(hipMemcpy(out.data(), dy.p, out.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost));
    };
    auto via_8slices = [&](int t, std::vector<std::uint16_t>& out) {
        STARLIGHT_HIP_CHECK(hipMemsetAsync(dref.p, 0x5A, static_cast<std::size_t>(n) * kMaxT * sizeof(hip_bfloat16), gpu.stream));
        for (int t0 = 0; t0 < t; t0 += 8) {
            const int cur = std::min(8, t - t0);
            const auto* xs = static_cast<const std::uint8_t*>(dx.p) + static_cast<std::size_t>(t0) * k * sizeof(hip_bfloat16);
            auto* ys = static_cast<std::uint8_t*>(dref.p) + static_cast<std::size_t>(t0) * n * sizeof(hip_bfloat16);
            starlight::hip_backend::ops::q4g64_gemv_batch(pq, ps, xs, ys, n, k, cur, gpu.stream);
        }
        gpu.synchronize();
        out.assign(static_cast<std::size_t>(t) * n, 0);
        STARLIGHT_HIP_CHECK(hipMemcpy(out.data(), dref.p, out.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost));
    };
    bool ok = true;
    int bad_widths = 0;
    int checked = 0;
    for (int t : {1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 64}) {
        std::vector<std::uint16_t> got, want;
        via_linear(t, got);
        via_8slices(t, want);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i) { bad += got[i] != want[i]; }
        ++checked;
        if (bad != 0) {
            ++bad_widths;
            std::printf("  linear entry N=%d K=%d T=%d: %zu of %zu elements differ from the 8-token-slice composition FAIL\n", n, k, t, bad, got.size());
        }
    }
    std::printf("  linear entry N=%d K=%d: %d widths (T=1..17, 24..33, 40..48, 64) driven through ops::linear, %d differ from the legacy 8-token composition %s\n", n, k,
                checked, bad_widths, bad_widths == 0 ? "ok" : "FAIL");
    ok = ok && bad_widths == 0;
    {
        std::vector<std::uint16_t> before, after;
        via_linear(64, before);
        const std::uint16_t bumped = fp16_bits(0.0057f);
        STARLIGHT_HIP_CHECK(hipMemcpy(static_cast<std::uint8_t*>(ds.p) + static_cast<std::size_t>(3) * groups * 2, &bumped, sizeof(bumped), hipMemcpyHostToDevice));
        via_linear(64, after);
        int tokens_changed = 0;
        for (int tok = 0; tok < 64; ++tok) { tokens_changed += before[static_cast<std::size_t>(tok) * n + 3] != after[static_cast<std::size_t>(tok) * n + 3]; }
        std::size_t other_rows = 0;
        for (int tok = 0; tok < 64; ++tok) {
            for (int r = 0; r < n; ++r) {
                if (r != 3) { other_rows += before[static_cast<std::size_t>(tok) * n + r] != after[static_cast<std::size_t>(tok) * n + r]; }
            }
        }
        std::printf("  falsifier: one scale word of row 3 changes the row-3 output of %d of 64 tokens and %zu outputs of other rows %s\n", tokens_changed, other_rows,
                    (tokens_changed > 32 && other_rows == 0) ? "ok" : "FAIL");
        ok = ok && tokens_changed > 32 && other_rows == 0;
    }
    return ok;
}

bool fused_attn_split_cell(int t_max) {
    using namespace starlight::hip_backend;
    constexpr int k = 5120;
    constexpr int q_rows = 6144;
    constexpr int k_rows = 1024;
    constexpr int gate_rows = 6144;
    constexpr int v_rows = 1024;
    constexpr int total_rows = 14336;
    constexpr int groups = k / 64;
    const std::size_t bytes_per_row = static_cast<std::size_t>(groups) * 32;

    std::vector<std::uint8_t> qdata(static_cast<std::size_t>(total_rows) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(total_rows) * groups);
    std::uint32_t rng = 0x987654u;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (auto& b : qdata) { b = static_cast<std::uint8_t>(next()); }
    for (auto& v : sc) { v = fp16_bits(0.002f + 0.0001f * static_cast<float>(next() % 13)); }
    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * t_max);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0031f) * 0.7f);
    }

    DeviceContext gpu(0);
    DeviceBuffer dq(0, qdata.size());
    DeviceBuffer ds(0, sc.size() * sizeof(std::uint16_t));
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer dy_q(0, static_cast<std::size_t>(q_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer dy_k(0, static_cast<std::size_t>(k_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer dy_gate(0, static_cast<std::size_t>(gate_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer dy_v(0, static_cast<std::size_t>(v_rows) * t_max * sizeof(hip_bfloat16));

    DeviceBuffer ref_q(0, static_cast<std::size_t>(q_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer ref_k(0, static_cast<std::size_t>(k_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer ref_gate(0, static_cast<std::size_t>(gate_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer ref_v(0, static_cast<std::size_t>(v_rows) * t_max * sizeof(hip_bfloat16));

    dq.copy_from_host(qdata.data(), qdata.size());
    ds.copy_from_host(sc.data(), sc.size() * sizeof(std::uint16_t));
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));

    bool ok = true;
    for (int t = 1; t <= t_max; ++t) {
        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);

        ops::q4g64_gemv_batch(q_ptr, sc_ptr, dx.p, ref_q.p, q_rows, k, t, gpu.stream);
        ops::q4g64_gemv_batch(q_ptr + static_cast<std::size_t>(q_rows) * bytes_per_row,
                              sc_ptr + static_cast<std::size_t>(q_rows) * groups,
                              dx.p, ref_k.p, k_rows, k, t, gpu.stream);
        ops::q4g64_gemv_batch(q_ptr + static_cast<std::size_t>(q_rows + k_rows) * bytes_per_row,
                              sc_ptr + static_cast<std::size_t>(q_rows + k_rows) * groups,
                              dx.p, ref_gate.p, gate_rows, k, t, gpu.stream);
        ops::q4g64_gemv_batch(q_ptr + static_cast<std::size_t>(q_rows + k_rows + gate_rows) * bytes_per_row,
                              sc_ptr + static_cast<std::size_t>(q_rows + k_rows + gate_rows) * groups,
                              dx.p, ref_v.p, v_rows, k, t, gpu.stream);

        ops::q4g64_gemv_batch_attn_split(q_ptr, sc_ptr, dx.p, dy_q.p, dy_k.p, dy_gate.p, dy_v.p, k, t, gpu.stream);
        gpu.synchronize();

        std::vector<std::uint16_t> got_q(q_rows * t), exp_q(q_rows * t);
        std::vector<std::uint16_t> got_k(k_rows * t), exp_k(k_rows * t);
        std::vector<std::uint16_t> got_gate(gate_rows * t), exp_gate(gate_rows * t);
        std::vector<std::uint16_t> got_v(v_rows * t), exp_v(v_rows * t);

        dy_q.copy_to_host(got_q.data(), got_q.size() * sizeof(std::uint16_t));
        ref_q.copy_to_host(exp_q.data(), exp_q.size() * sizeof(std::uint16_t));
        dy_k.copy_to_host(got_k.data(), got_k.size() * sizeof(std::uint16_t));
        ref_k.copy_to_host(exp_k.data(), exp_k.size() * sizeof(std::uint16_t));
        dy_gate.copy_to_host(got_gate.data(), got_gate.size() * sizeof(std::uint16_t));
        ref_gate.copy_to_host(exp_gate.data(), exp_gate.size() * sizeof(std::uint16_t));
        dy_v.copy_to_host(got_v.data(), got_v.size() * sizeof(std::uint16_t));
        ref_v.copy_to_host(exp_v.data(), exp_v.size() * sizeof(std::uint16_t));

        std::size_t diffs = 0;
        for (std::size_t i = 0; i < got_q.size(); ++i) { diffs += (got_q[i] != exp_q[i]); }
        for (std::size_t i = 0; i < got_k.size(); ++i) { diffs += (got_k[i] != exp_k[i]); }
        for (std::size_t i = 0; i < got_gate.size(); ++i) { diffs += (got_gate[i] != exp_gate[i]); }
        for (std::size_t i = 0; i < got_v.size(); ++i) { diffs += (got_v[i] != exp_v[i]); }

        std::printf("  q4g64_gemv_batch_attn_split T=%d: %zu diffs vs 4-slice reference %s\n", t, diffs, diffs == 0 ? "ok" : "FAIL");
        if (diffs != 0) { ok = false; }
    }
    {
        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);
        ops::q4g64_gemv_batch_attn_split(q_ptr, sc_ptr, dx.p, dy_q.p, dy_k.p, dy_gate.p, dy_v.p, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> before(q_rows);
        dy_q.copy_to_host(before.data(), before.size() * sizeof(std::uint16_t));
        const std::uint16_t bumped = fp16_bits(0.0089f);
        STARLIGHT_HIP_CHECK(hipMemcpy(ds.p, &bumped, sizeof(bumped), hipMemcpyHostToDevice));
        ops::q4g64_gemv_batch_attn_split(q_ptr, sc_ptr, dx.p, dy_q.p, dy_k.p, dy_gate.p, dy_v.p, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> after(q_rows);
        dy_q.copy_to_host(after.data(), after.size() * sizeof(std::uint16_t));
        const bool falsifier_ok = (before[0] != after[0]);
        std::printf("  attn_split falsifier: row 0 output changed=%d %s\n", falsifier_ok ? 1 : 0, falsifier_ok ? "ok" : "FAIL");
        ok = ok && falsifier_ok;
    }
    return ok;
}

bool fused_gdn_split_cell(int t_max) {
    using namespace starlight::hip_backend;
    constexpr int k = 5120;
    constexpr int qkv_rows = 10240;
    constexpr int z_rows = 6144;
    constexpr int total_rows = 16384;
    constexpr int groups = k / 64;
    const std::size_t bytes_per_row = static_cast<std::size_t>(groups) * 32;

    std::vector<std::uint8_t> qdata(static_cast<std::size_t>(total_rows) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(total_rows) * groups);
    std::uint32_t rng = 0x147258u;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (auto& b : qdata) { b = static_cast<std::uint8_t>(next()); }
    for (auto& v : sc) { v = fp16_bits(0.002f + 0.0001f * static_cast<float>(next() % 13)); }
    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * t_max);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = hip_bfloat16(std::sin(static_cast<float>(i) * 0.0031f) * 0.7f);
    }

    DeviceContext gpu(0);
    DeviceBuffer dq(0, qdata.size());
    DeviceBuffer ds(0, sc.size() * sizeof(std::uint16_t));
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer dy_qkv(0, static_cast<std::size_t>(qkv_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer dy_z(0, static_cast<std::size_t>(z_rows) * t_max * sizeof(hip_bfloat16));

    DeviceBuffer ref_qkv(0, static_cast<std::size_t>(qkv_rows) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer ref_z(0, static_cast<std::size_t>(z_rows) * t_max * sizeof(hip_bfloat16));

    dq.copy_from_host(qdata.data(), qdata.size());
    ds.copy_from_host(sc.data(), sc.size() * sizeof(std::uint16_t));
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));

    bool ok = true;
    for (int t = 1; t <= t_max; ++t) {
        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);

        ops::q4g64_gemv_batch(q_ptr, sc_ptr, dx.p, ref_qkv.p, qkv_rows, k, t, gpu.stream);
        ops::q4g64_gemv_batch(q_ptr + static_cast<std::size_t>(qkv_rows) * bytes_per_row,
                              sc_ptr + static_cast<std::size_t>(qkv_rows) * groups,
                              dx.p, ref_z.p, z_rows, k, t, gpu.stream);

        ops::q4g64_gemv_batch_gdn_split(q_ptr, sc_ptr, dx.p, dy_qkv.p, dy_z.p, k, t, gpu.stream);
        gpu.synchronize();

        std::vector<std::uint16_t> got_qkv(qkv_rows * t), exp_qkv(qkv_rows * t);
        std::vector<std::uint16_t> got_z(z_rows * t), exp_z(z_rows * t);

        dy_qkv.copy_to_host(got_qkv.data(), got_qkv.size() * sizeof(std::uint16_t));
        ref_qkv.copy_to_host(exp_qkv.data(), exp_qkv.size() * sizeof(std::uint16_t));
        dy_z.copy_to_host(got_z.data(), got_z.size() * sizeof(std::uint16_t));
        ref_z.copy_to_host(exp_z.data(), exp_z.size() * sizeof(std::uint16_t));

        std::size_t diffs = 0;
        for (std::size_t i = 0; i < got_qkv.size(); ++i) { diffs += (got_qkv[i] != exp_qkv[i]); }
        for (std::size_t i = 0; i < got_z.size(); ++i) { diffs += (got_z[i] != exp_z[i]); }

        std::printf("  q4g64_gemv_batch_gdn_split T=%d: %zu diffs vs 2-slice reference %s\n", t, diffs, diffs == 0 ? "ok" : "FAIL");
        if (diffs != 0) { ok = false; }
    }
    {
        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);
        ops::q4g64_gemv_batch_gdn_split(q_ptr, sc_ptr, dx.p, dy_qkv.p, dy_z.p, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> before(z_rows);
        dy_z.copy_to_host(before.data(), before.size() * sizeof(std::uint16_t));
        const std::uint16_t bumped = fp16_bits(0.0077f);
        STARLIGHT_HIP_CHECK(hipMemcpy(static_cast<std::uint8_t*>(ds.p) + static_cast<std::size_t>(qkv_rows) * groups * 2,
                                      &bumped, sizeof(bumped), hipMemcpyHostToDevice));
        ops::q4g64_gemv_batch_gdn_split(q_ptr, sc_ptr, dx.p, dy_qkv.p, dy_z.p, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> after(z_rows);
        dy_z.copy_to_host(after.data(), after.size() * sizeof(std::uint16_t));
        const bool falsifier_ok = (before[0] != after[0]);
        std::printf("  gdn_split falsifier: row 0 of z output changed=%d %s\n", falsifier_ok ? 1 : 0, falsifier_ok ? "ok" : "FAIL");
        ok = ok && falsifier_ok;
    }
    return ok;
}

bool test_fused_q4_linear_add() {
    using namespace starlight::hip_backend;
    using starlight::DType;
    using starlight::Tensor;
    std::printf("  testing fused Q4 linear + residual add (N=5120, K=6144) ...\n");
    constexpr int n = 5120;
    constexpr int k = 6144;
    constexpr int group = 64;
    constexpr int groups = k / group;
    constexpr int bytes_per_row = groups * 32;
    constexpr int t_max = 8;

    std::vector<std::uint8_t> qdata(static_cast<std::size_t>(n) * bytes_per_row);
    std::vector<std::uint16_t> sc(static_cast<std::size_t>(n) * groups);
    for (std::size_t i = 0; i < qdata.size(); ++i) { qdata[i] = static_cast<std::uint8_t>((i * 17 + 5) & 0xff); }
    for (std::size_t i = 0; i < sc.size(); ++i) { sc[i] = fp16_bits(0.0035f + 0.0001f * (i % 7)); }

    std::vector<hip_bfloat16> x(static_cast<std::size_t>(k) * t_max);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = hip_bfloat16(0.02f * ((i % 11) - 5)); }

    std::vector<hip_bfloat16> init_res(static_cast<std::size_t>(n) * t_max);
    for (std::size_t i = 0; i < init_res.size(); ++i) { init_res[i] = hip_bfloat16(0.05f * ((i % 13) - 6)); }

    DeviceContext gpu(0);
    DeviceBuffer dq(0, qdata.size());
    DeviceBuffer ds(0, sc.size() * sizeof(std::uint16_t));
    DeviceBuffer dx(0, x.size() * sizeof(hip_bfloat16));
    DeviceBuffer d_scratch(0, static_cast<std::size_t>(n) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer d_res_fused(0, static_cast<std::size_t>(n) * t_max * sizeof(hip_bfloat16));
    DeviceBuffer d_res_ref(0, static_cast<std::size_t>(n) * t_max * sizeof(hip_bfloat16));

    dq.copy_from_host(qdata.data(), qdata.size());
    ds.copy_from_host(sc.data(), sc.size() * sizeof(std::uint16_t));
    dx.copy_from_host(x.data(), x.size() * sizeof(hip_bfloat16));

    bool ok = true;
    for (int t = 1; t <= t_max; ++t) {
        d_res_fused.copy_from_host(init_res.data(), static_cast<std::size_t>(n) * t * sizeof(hip_bfloat16));
        d_res_ref.copy_from_host(init_res.data(), static_cast<std::size_t>(n) * t * sizeof(hip_bfloat16));

        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);

        ops::q4g64_gemv_batch(q_ptr, sc_ptr, dx.p, d_scratch.p, n, k, t, gpu.stream);
        Tensor t_scratch(d_scratch.p, DType::BF16, {n, t});
        Tensor t_res_ref(d_res_ref.p, DType::BF16, {n, t});
        starlight::ops::residual_add(t_scratch, t_res_ref, gpu.stream);

        ops::q4g64_gemv_batch_residual_add(q_ptr, sc_ptr, dx.p, d_res_fused.p, n, k, t, gpu.stream);
        gpu.synchronize();

        std::vector<std::uint16_t> got(n * t), exp(n * t);
        d_res_fused.copy_to_host(got.data(), got.size() * sizeof(std::uint16_t));
        d_res_ref.copy_to_host(exp.data(), exp.size() * sizeof(std::uint16_t));

        std::size_t diffs = 0;
        for (std::size_t i = 0; i < got.size(); ++i) { diffs += (got[i] != exp[i]); }
        std::printf("  q4g64_gemv_batch_residual_add T=%d: %zu diffs vs linear+residual_add reference %s\n", t, diffs, diffs == 0 ? "ok" : "FAIL");
        if (diffs != 0) { ok = false; }
    }
    {
        d_res_fused.copy_from_host(init_res.data(), static_cast<std::size_t>(n) * sizeof(hip_bfloat16));
        const auto* q_ptr = static_cast<const std::uint8_t*>(dq.p);
        const auto* sc_ptr = static_cast<const std::uint16_t*>(ds.p);
        ops::q4g64_gemv_batch_residual_add(q_ptr, sc_ptr, dx.p, d_res_fused.p, n, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> before(n);
        d_res_fused.copy_to_host(before.data(), before.size() * sizeof(std::uint16_t));

        const std::uint16_t bumped = fp16_bits(0.0099f);
        STARLIGHT_HIP_CHECK(hipMemcpy(ds.p, &bumped, sizeof(bumped), hipMemcpyHostToDevice));
        d_res_fused.copy_from_host(init_res.data(), static_cast<std::size_t>(n) * sizeof(hip_bfloat16));
        ops::q4g64_gemv_batch_residual_add(q_ptr, sc_ptr, dx.p, d_res_fused.p, n, k, 1, gpu.stream);
        gpu.synchronize();
        std::vector<std::uint16_t> after(n);
        d_res_fused.copy_to_host(after.data(), after.size() * sizeof(std::uint16_t));
        const bool falsifier_ok = (before[0] != after[0]);
        std::printf("  linear_add falsifier: row 0 output changed=%d %s\n", falsifier_ok ? 1 : 0, falsifier_ok ? "ok" : "FAIL");
        ok = ok && falsifier_ok;
    }
    return ok;
}

}

namespace starlight::ops::detail {
void w8_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy, hipStream_t) {
    throw std::logic_error("q4g64_gemv_smoke: a Q4G64 cell reached the W8 dispatcher");
}
}

int main() {
    using namespace starlight::hip_backend;

    constexpr int n = 4096;
    constexpr int k = 5120;

    constexpr int group = 64;
    constexpr int groups = k / group;
    constexpr int bytes_per_group = 32;
    constexpr int bytes_per_row =
        groups * bytes_per_group;

    const std::size_t qbytes =
        static_cast<std::size_t>(n) *
        bytes_per_row;

    const std::size_t scale_count =
        static_cast<std::size_t>(n) *
        groups;

    std::vector<std::uint8_t>
        qdata(qbytes, 0);

    std::vector<std::uint16_t>
        scales(scale_count);

    std::vector<hip_bfloat16>
        x(k);

    std::vector<hip_bfloat16>
        out(n);

    std::vector<float>
        reference(n);

    for (int col = 0;
         col < k;
         ++col) {

        x[col] =
            hip_bfloat16(
                std::sin(
                    static_cast<float>(col) *
                    0.0031f) *
                0.7f);
    }

    for (int row = 0;
         row < n;
         ++row) {

        double acc = 0.0;

        for (int g = 0;
             g < groups;
             ++g) {

            const float scale_src =
                0.002f +
                0.0001f *
                static_cast<float>(
                    (row + g) % 13);

            const std::uint16_t sbits =
                fp16_bits(scale_src);

            scales[
                static_cast<std::size_t>(row) *
                    groups +
                g] =
                sbits;

            const float scale =
                fp16_value(sbits);

            for (int i = 0;
                 i < group;
                 ++i) {

                const int q =
                    ((row * 7 +
                      g * 11 +
                      i * 3) & 15) -
                    8;

                const int col =
                    g * group + i;

                acc +=
                    static_cast<double>(q) *
                    static_cast<double>(scale) *
                    static_cast<double>(
                        static_cast<float>(
                            x[col]));

                const std::size_t byte_index =
                    static_cast<std::size_t>(row) *
                        bytes_per_row +
                    static_cast<std::size_t>(g) *
                        bytes_per_group +
                    (i >> 1);

                const std::uint8_t nib =
                    encode_q4(q);

                if ((i & 1) == 0)
                    qdata[byte_index] |= nib;
                else
                    qdata[byte_index] |=
                        static_cast<std::uint8_t>(
                            nib << 4);
            }
        }

        reference[row] =
            static_cast<float>(acc);
    }

    DeviceContext gpu(0);

    DeviceBuffer dq(
        0,
        qdata.size());

    DeviceBuffer ds(
        0,
        scales.size() *
            sizeof(std::uint16_t));

    DeviceBuffer dx(
        0,
        x.size() *
            sizeof(hip_bfloat16));

    DeviceBuffer dy(
        0,
        out.size() *
            sizeof(hip_bfloat16));

    dq.copy_from_host(
        qdata.data(),
        qdata.size());

    ds.copy_from_host(
        scales.data(),
        scales.size() *
            sizeof(std::uint16_t));

    dx.copy_from_host(
        x.data(),
        x.size() *
            sizeof(hip_bfloat16));

    ops::q4g64_gemv(
        static_cast<const std::uint8_t*>(
            dq.p),
        static_cast<const std::uint16_t*>(
            ds.p),
        dx.p,
        dy.p,
        n,
        k,
        gpu.stream);

    gpu.synchronize();

    dy.copy_to_host(
        out.data(),
        out.size() *
            sizeof(hip_bfloat16));

    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;

    for (int row = 0;
         row < n;
         ++row) {

        const float got =
            static_cast<float>(
                out[row]);

        const hip_bfloat16 ref_bf16(
            reference[row]);

        const float ref =
            static_cast<float>(
                ref_bf16);

        const float abs_error =
            std::fabs(
                got - ref);

        const float rel_error =
            abs_error /
            std::max(
                1.0e-6f,
                std::fabs(ref));

        max_abs_error =
            std::max(
                max_abs_error,
                abs_error);

        max_rel_error =
            std::max(
                max_rel_error,
                rel_error);
    }

    constexpr int batch_tokens = 8;
    std::vector<hip_bfloat16> xb(
        static_cast<std::size_t>(k) * batch_tokens);
    std::vector<hip_bfloat16> outb(
        static_cast<std::size_t>(n) * batch_tokens);
    std::vector<float> refb(
        static_cast<std::size_t>(n) * batch_tokens);
    for (int t = 0; t < batch_tokens; ++t) {
        for (int col = 0; col < k; ++col) {
            xb[static_cast<std::size_t>(t) * k + col] = hip_bfloat16(
                std::sin(static_cast<float>(col + t * 131) * 0.0031f) * 0.7f);
        }
    }
    for (int t = 0; t < batch_tokens; ++t) {
        for (int row = 0; row < n; ++row) {
            double bacc = 0.0;
            for (int g = 0; g < groups; ++g) {
                const float bscale = fp16_value(scales[static_cast<std::size_t>(row) * groups + g]);
                for (int i = 0; i < group; ++i) {
                    const std::size_t bidx = static_cast<std::size_t>(row) * bytes_per_row +
                        static_cast<std::size_t>(g) * bytes_per_group + (i >> 1);
                    const std::uint8_t pb = qdata[bidx];
                    const int nib = (i & 1) ? (pb >> 4) : (pb & 0x0f);
                    const int q = (nib & 0x08) ? nib - 16 : nib;
                    const int col = g * group + i;
                    bacc += static_cast<double>(q) * static_cast<double>(bscale) *
                        static_cast<double>(static_cast<float>(
                            xb[static_cast<std::size_t>(t) * k + col]));
                }
            }
            refb[static_cast<std::size_t>(t) * n + row] = static_cast<float>(bacc);
        }
    }

    DeviceBuffer dxb(0, xb.size() * sizeof(hip_bfloat16));
    DeviceBuffer dyb(0, outb.size() * sizeof(hip_bfloat16));
    dxb.copy_from_host(xb.data(), xb.size() * sizeof(hip_bfloat16));

    float max_batch_abs_error = 0.0f;
    float max_batch_rel_error = 0.0f;
    for (int t = 2; t <= batch_tokens; ++t) {
        ops::q4g64_gemv_batch(
            static_cast<const std::uint8_t*>(dq.p),
            static_cast<const std::uint16_t*>(ds.p),
            dxb.p,
            dyb.p,
            n,
            k,
            t,
            gpu.stream);
        gpu.synchronize();
        dyb.copy_to_host(outb.data(), outb.size() * sizeof(hip_bfloat16));
        for (int tok = 0; tok < t; ++tok) {
            for (int row = 0; row < n; ++row) {
                const float got = static_cast<float>(
                    outb[static_cast<std::size_t>(tok) * n + row]);
                const float ref = static_cast<float>(hip_bfloat16(
                    refb[static_cast<std::size_t>(tok) * n + row]));
                const float abs_error = std::fabs(got - ref);
                const float rel_error = abs_error / std::max(1.0e-6f, std::fabs(ref));
                max_batch_abs_error = std::max(max_batch_abs_error, abs_error);
                max_batch_rel_error = std::max(max_batch_rel_error, rel_error);
            }
        }
    }
    max_abs_error = std::max(max_abs_error, max_batch_abs_error);
    max_rel_error = std::max(max_rel_error, max_batch_rel_error);
    std::printf("batch_T2-8 max_abs_error=%.6f max_rel_error=%.6f\n",
                max_batch_abs_error, max_batch_rel_error);

    constexpr int warmup = 50;
    constexpr int iterations = 500;

    for (int i = 0;
         i < warmup;
         ++i) {

        ops::q4g64_gemv(
            static_cast<const std::uint8_t*>(
                dq.p),
            static_cast<const std::uint16_t*>(
                ds.p),
            dx.p,
            dy.p,
            n,
            k,
            gpu.stream);
    }

    gpu.synchronize();

    hipEvent_t start{};
    hipEvent_t stop{};

    STARLIGHT_HIP_CHECK(
        hipEventCreate(&start));

    STARLIGHT_HIP_CHECK(
        hipEventCreate(&stop));

    STARLIGHT_HIP_CHECK(
        hipEventRecord(
            start,
            gpu.stream));

    for (int i = 0;
         i < iterations;
         ++i) {

        ops::q4g64_gemv(
            static_cast<const std::uint8_t*>(
                dq.p),
            static_cast<const std::uint16_t*>(
                ds.p),
            dx.p,
            dy.p,
            n,
            k,
            gpu.stream);
    }

    STARLIGHT_HIP_CHECK(
        hipEventRecord(
            stop,
            gpu.stream));

    STARLIGHT_HIP_CHECK(
        hipEventSynchronize(stop));

    float ms = 0.0f;

    STARLIGHT_HIP_CHECK(
        hipEventElapsedTime(
            &ms,
            start,
            stop));

    const float us =
        ms * 1000.0f /
        iterations;

    const double weight_bytes =
        static_cast<double>(n) *
        k *
        (0.5 + 2.0 / 64.0);

    const double gbps =
        weight_bytes /
        (static_cast<double>(us) *
         1.0e-6) /
        1.0e9;

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(start));

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(stop));

    std::printf(
        "Starlight HIP Q4G64 GEMV gfx1201\n"
        "N=%d K=%d\n"
        "max_abs_error=%.6f\n"
        "max_rel_error=%.6f\n"
        "latency=%.3f us\n"
        "weight_bandwidth=%.2f GB/s\n",
        n,
        k,
        max_abs_error,
        max_rel_error,
        us,
        gbps);

    if (max_rel_error > 0.02f &&
        max_abs_error > 0.05f) {

        std::puts("FAIL");
        return 1;
    }

    bool cells_ok = true;
    try {
        for (const auto& nk : std::vector<std::pair<int, int>>{
                 {1024, 5120}, {1280, 5120}, {4096, 5120}, {5120, 4096},
                 {17408, 5120}, {5120, 17408}, {5120, 25600}, {256, 5120}}) {
            cells_ok = batch_shape_cell(nk.first, nk.second, 16) && cells_ok;
        }
        for (const auto& nk : std::vector<std::pair<int, int>>{{1024, 5120}, {1280, 5120}, {4096, 5120}}) {
            cells_ok = slice_identity_cell(nk.first, nk.second) && cells_ok;
        }
        for (const auto& nk : std::vector<std::pair<int, int>>{{1024, 5120}, {1280, 5120}, {5120, 4096}}) {
            std::printf("  linear entry N=%d K=%d: driving starlight::ops::linear at T=1..64 ...\n", nk.first, nk.second);
            std::fflush(stdout);
            cells_ok = linear_entry_cell(nk.first, nk.second) && cells_ok;
        }
        std::printf("  testing fused single-parent Q4 Attention input projection (N=14336, K=5120) ...\n");
        cells_ok = fused_attn_split_cell(8) && cells_ok;
        std::printf("  testing fused single-parent Q4 GDN input projection (N=16384, K=5120) ...\n");
        cells_ok = fused_gdn_split_cell(8) && cells_ok;
        cells_ok = test_fused_q4_linear_add() && cells_ok;
    } catch (const std::exception& ex) {
        std::printf("  cell raised: %s\n", ex.what());
        cells_ok = false;
    }
    if (!cells_ok) {
        std::puts("FAIL");
        return 1;
    }

    std::puts("PASS");
    return 0;
}
