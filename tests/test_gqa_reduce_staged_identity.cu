#include "ops/kernel/gqa_attention_decode.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace starlight::ops;
using Geo = Gqa27Geometry;
using u16 = std::uint16_t;

namespace {

u16 f2bf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if (std::isnan(f)) { return static_cast<u16>((u >> 16) | 0x40); }
    return static_cast<u16>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

bool same_bits(u16 a, u16 b) {
    const bool an = (a & 0x7fff) > 0x7f80, bn = (b & 0x7fff) > 0x7f80;
    return an || bn ? (an && bn) : a == b;
}

enum class Cls { Plain, EmptySplits, NanNegL, AllEmpty, HugeSpread, GarbageSkipped };
const char* cls_name(Cls c) {
    switch (c) {
        case Cls::Plain: return "plain";
        case Cls::EmptySplits: return "empty_splits";
        case Cls::NanNegL: return "nan_neg_l";
        case Cls::AllEmpty: return "all_empty";
        case Cls::HugeSpread: return "huge_spread";
        default: return "garbage_skipped";
    }
}

template <bool MB, bool MK, bool OFF, GqaSplitPolicy P>
struct Profile {
    static constexpr bool kMB = MB, kMK = MK, kOFF = OFF;
    static constexpr GqaSplitPolicy kP = P;
};

struct Counters {
    long cases = 0, failures = 0;
    long nonconstant = 0, zero_rows = 0;
    int max_active_seen = 0, min_active_seen = 1 << 30;
};

int host_active(int window, int cap, int tokens, GqaSplitPolicy policy) {
    if (window <= 0) { return cap; }
    int splits = 0;
    auto div_up = [](int a, int b) { return (a + b - 1) / b; };
    if (policy == GqaSplitPolicy::Wave) {
        splits = std::max(div_up(window, kGqaWaveKeysPerSplit), 4 * Geo::DecodeSplitScale);
    } else {
        int target = 480 / Geo::DecodeSplitScale;
        if (window <= 4096) { target = 64 / Geo::DecodeSplitScale; }
        else if (window <= 8198) { target = 128 / Geo::DecodeSplitScale; }
        else if (window <= 16390) { target = 256 / Geo::DecodeSplitScale; }
        splits = std::max(div_up(window, target), 4 * Geo::DecodeSplitScale);
        splits = std::min(splits, Geo::DecodeSplits);
    }
    (void)tokens;
    return std::min(splits, cap);
}

template <class Prof>
void run_profile(Counters& cnt, const char* pname) {
    constexpr bool MB = Prof::kMB, MK = Prof::kMK, OFF = Prof::kOFF;
    constexpr GqaSplitPolicy POL = Prof::kP;
    const int Ts[] = {1, 4, 8};
    const int caps[] = {1, 4, 35, 64, 85, 256};
    const int windows[] = {1, 63, 130, 4097, 10007, 40000};
    const Cls classes[] = {Cls::Plain, Cls::EmptySplits, Cls::NanNegL, Cls::AllEmpty, Cls::HugeSpread, Cls::GarbageSkipped};
    for (const int T : Ts) {
        for (const int cap : caps) {
            const int batch = MB ? 2 : 1;
            if (T * cap * batch > 1024) { continue; }
            const int col_begin = OFF ? 1 : 0;
            const int full_width = T + col_begin;
            const int columns = full_width * batch;
            const std::size_t stat_n = static_cast<std::size_t>(batch) * Geo::QHeads * T * cap;
            const std::size_t acc_n = stat_n * kGqaHeadDim;
            const std::size_t out_n = static_cast<std::size_t>(Geo::QHeads) * kGqaHeadDim * columns;
            std::mt19937 g(static_cast<std::uint32_t>(cap * 7 + T * 13 + 5));
            std::normal_distribution<float> n01(0.0f, 1.0f);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            std::vector<u16> acc_base(acc_n);
            for (auto& x : acc_base) { x = f2bf(n01(g)); }

            float *d_m = nullptr, *d_l = nullptr;
            u16* d_acc = nullptr;
            std::int32_t *d_pos = nullptr, *d_valid = nullptr;
            u16 *d_out_a = nullptr, *d_out_b = nullptr;
            CK(cudaMalloc(&d_m, stat_n * 4)); CK(cudaMalloc(&d_l, stat_n * 4)); CK(cudaMalloc(&d_acc, acc_n * 2));
            CK(cudaMalloc(&d_pos, static_cast<std::size_t>(full_width) * batch * 4)); CK(cudaMalloc(&d_valid, batch * 4));
            CK(cudaMalloc(&d_out_a, out_n * 2)); CK(cudaMalloc(&d_out_b, out_n * 2));
            CK(cudaMemcpy(d_acc, acc_base.data(), acc_n * 2, cudaMemcpyHostToDevice));

            for (const int window : windows) {
                for (const Cls cls : classes) {
                    std::vector<float> m(stat_n), l(stat_n);
                    for (std::size_t i = 0; i < stat_n; ++i) {
                        const float spread = (cls == Cls::HugeSpread) ? 60.0f : 3.0f;
                        m[i] = n01(g) * spread;
                        l[i] = 0.05f + 8.0f * u01(g);
                        const std::uint32_t r = g() % 16;
                        if (cls == Cls::EmptySplits && r < 5) { m[i] = -INFINITY; l[i] = 0.0f; }
                        if (cls == Cls::NanNegL && r == 0) { l[i] = NAN; }
                        if (cls == Cls::NanNegL && r == 1) { l[i] = -1.0f; }
                        if (cls == Cls::NanNegL && r == 2) { l[i] = 0.0f; }
                        if (cls == Cls::AllEmpty) { m[i] = -INFINITY; l[i] = 0.0f; }
                        if (cls == Cls::GarbageSkipped && r < 6) { l[i] = 0.0f; }
                    }
                    const bool poison = cls == Cls::GarbageSkipped;
                    if (poison) {
                        std::vector<u16> acc = acc_base;
                        for (std::size_t i = 0; i < stat_n; ++i) {
                            if (l[i] == 0.0f) { for (int d = 0; d < kGqaHeadDim; ++d) { acc[i * kGqaHeadDim + d] = (d & 1) ? 0x7f80 : 0x7fc0; } }
                        }
                        CK(cudaMemcpy(d_acc, acc.data(), acc_n * 2, cudaMemcpyHostToDevice));
                    }
                    std::vector<std::int32_t> pos(static_cast<std::size_t>(full_width) * batch);
                    for (int b = 0; b < batch; ++b) { for (int t = 0; t < full_width; ++t) { pos[static_cast<std::size_t>(b) * full_width + t] = window - 1 + t; } }
                    std::vector<std::int32_t> valid(batch);
                    for (int b = 0; b < batch; ++b) { valid[b] = static_cast<std::int32_t>(g() % (full_width + 1)); }
                    CK(cudaMemcpy(d_m, m.data(), stat_n * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_l, l.data(), stat_n * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_valid, valid.data(), valid.size() * 4, cudaMemcpyHostToDevice));

                    const dim3 grid(Geo::QHeads, 4, static_cast<unsigned>(T * batch));
                    auto run = [&](const char* pin, u16* d_out) {
                        if (pin) { ::setenv("STARLIGHT_GQA_SMALLT_REDUCE", pin, 1); } else { ::unsetenv("STARLIGHT_GQA_SMALLT_REDUCE"); }
                        CK(cudaMemset(d_out, 0xee, out_n * 2));
                        gqa_launch_small_t_reduce<Geo, 64, false, MB, MK, OFF, POL>(
                            grid, nullptr, reinterpret_cast<const __nv_bfloat16*>(d_acc), d_m, d_l, d_pos, MK ? d_valid : nullptr, T, full_width,
                            col_begin, batch, cap, reinterpret_cast<__nv_bfloat16*>(d_out));
                        CK(cudaGetLastError());
                        CK(cudaDeviceSynchronize());
                        ::unsetenv("STARLIGHT_GQA_SMALLT_REDUCE");
                    };
                    run("legacy", d_out_a);
                    run(nullptr, d_out_b);
                    std::vector<u16> ha(out_n), hb(out_n);
                    CK(cudaMemcpy(ha.data(), d_out_a, out_n * 2, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hb.data(), d_out_b, out_n * 2, cudaMemcpyDeviceToHost));
                    ++cnt.cases;
                    std::size_t first = out_n;
                    for (std::size_t i = 0; i < out_n; ++i) { if (!same_bits(ha[i], hb[i])) { first = i; break; } }
                    if (first != out_n) {
                        ++cnt.failures;
                        std::printf("  MISMATCH profile=%s T=%d cap=%d window=%d class=%s: element %zu legacy 0x%04x staged 0x%04x\n", pname, T, cap, window,
                                    cls_name(cls), first, ha[first], hb[first]);
                    }
                    bool nonconst = false, zero = false;
                    for (std::size_t i = 1; i < out_n; ++i) { nonconst = nonconst || ha[i] != ha[0]; }
                    for (std::size_t i = 0; i < out_n; i += kGqaHeadDim) { zero = zero || ((ha[i] & 0x7fff) == 0); }
                    cnt.nonconstant += nonconst ? 1 : 0;
                    cnt.zero_rows += zero ? 1 : 0;
                    const int act = host_active(window, cap, T, POL);
                    cnt.max_active_seen = std::max(cnt.max_active_seen, act);
                    cnt.min_active_seen = std::min(cnt.min_active_seen, act);
                    if (poison) { CK(cudaMemcpy(d_acc, acc_base.data(), acc_n * 2, cudaMemcpyHostToDevice)); }
                }
            }
            cudaFree(d_m); cudaFree(d_l); cudaFree(d_acc); cudaFree(d_pos); cudaFree(d_valid); cudaFree(d_out_a); cudaFree(d_out_b);
        }
    }
}

int leg_a() {
    int f = 0;
    auto want = [&](bool expect, const char* what, const char* pin, std::int32_t cap) {
        if (pin) { ::setenv("STARLIGHT_GQA_SMALLT_REDUCE", pin, 1); } else { ::unsetenv("STARLIGHT_GQA_SMALLT_REDUCE"); }
        const bool got = gqa_small_t_reduce_staged_ok(cap);
        ::unsetenv("STARLIGHT_GQA_SMALLT_REDUCE");
        if (got != expect) { std::printf("  FAIL policy %s: staged_ok(%d) = %d, want %d\n", what, cap, got, expect); ++f; }
    };
    want(true, "default cap 35", nullptr, 35);
    want(true, "default cap 1", nullptr, 1);
    want(true, "default cap 256 (ceiling)", nullptr, 256);
    want(false, "cap 257 -> legacy", nullptr, 257);
    want(false, "cap 0 -> legacy", nullptr, 0);
    want(false, "pin legacy", "legacy", 35);
    std::printf("%s leg A: launch-door policy\n", f == 0 ? "  [PASS]" : "  [FAIL]");
    return f;
}

}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    int failures = leg_a();
    Counters cnt;
    run_profile<Profile<false, false, false, GqaSplitPolicy::Default>>(cnt, "T1B1_default");
    run_profile<Profile<false, true, false, GqaSplitPolicy::Default>>(cnt, "masked_default");
    run_profile<Profile<false, false, true, GqaSplitPolicy::Default>>(cnt, "offset_default");
    run_profile<Profile<true, true, false, GqaSplitPolicy::Default>>(cnt, "multibatch_masked_default");
    run_profile<Profile<false, false, false, GqaSplitPolicy::Wave>>(cnt, "wave");
    run_profile<Profile<true, true, false, GqaSplitPolicy::Wave>>(cnt, "multibatch_masked_wave");
    failures += static_cast<int>(cnt.failures);
    std::printf("%s leg B: staged == legacy, bf16 bits identical, %ld comparisons (%ld failures)\n", cnt.failures == 0 ? "  [PASS]" : "  [FAIL]",
                cnt.cases, cnt.failures);
    int c = 0;
    if (cnt.nonconstant < cnt.cases / 2) { std::printf("  FAIL leg C: only %ld/%ld cases produce non-constant output\n", cnt.nonconstant, cnt.cases); ++c; }
    if (cnt.zero_rows < 50) { std::printf("  FAIL leg C: only %ld cases contain zero rows (all-empty / masked)\n", cnt.zero_rows); ++c; }
    if (cnt.max_active_seen < 64 || cnt.min_active_seen > 1) { std::printf("  FAIL leg C: active split counts reached only [%d, %d]\n", cnt.min_active_seen, cnt.max_active_seen); ++c; }
    std::printf("%s leg C: non-vacuity (non-constant %ld/%ld, zero-row cases %ld, active splits %d..%d)\n", c == 0 ? "  [PASS]" : "  [FAIL]",
                cnt.nonconstant, cnt.cases, cnt.zero_rows, cnt.min_active_seen, cnt.max_active_seen);
    failures += c;
    std::printf("%s gqa small-T split reducer identity (staged == legacy, bit for bit)\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
