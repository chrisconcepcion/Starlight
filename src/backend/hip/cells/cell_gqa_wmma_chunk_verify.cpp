#if !defined(CELL_PRE_ROUTE) && !defined(CELL_K27_NOHOOKS)
#define STARLIGHT_GQA_WIDE_MUTANT 1
#endif
#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

using namespace cell;
using namespace starlight;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

#ifdef CELL_PRE_ROUTE
#define CHUNK_ARG
#else
#define CHUNK_ARG , 0
#endif

namespace {

constexpr int kSplits = 64;

struct Cache {
    std::uint8_t *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
    int phys_pages = 0, logical_pages = 0;
    std::int32_t* bt = nullptr;
};

Cache make_cache(int window, Rng& r) {
    Cache c;
    c.logical_pages = (window + PAGE - 1) / PAGE;
    c.phys_pages = c.logical_pages + 3;
    const std::size_t plane = std::size_t(c.phys_pages) * PAGE * HD * kKvHeads;
    const std::size_t sc_n = std::size_t(c.phys_pages) * PAGE * kQuantGroups * kKvHeads;
    std::vector<std::uint8_t> codes(plane / 2);
    std::vector<__half> sc(sc_n);
    for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
    c.kq = dev_upload(codes);
    for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
    c.vq = dev_upload(codes);
    auto fill = [&](std::vector<__half>& h) {
        for (auto& x : h) {
            float s = 0.004f + 0.002f * r.uni();
            if ((r.next() % 37) == 0) { s *= 12.0f; }
            x = __float2half(s);
        }
    };
    fill(sc);
    c.ks = dev_upload(sc);
    fill(sc);
    c.vs = dev_upload(sc);
    std::vector<std::int32_t> bt(c.logical_pages);
    for (int i = 0; i < c.logical_pages; ++i) { bt[i] = (i * 7 + 3) % c.phys_pages; }
    c.bt = dev_upload(bt);
    return c;
}
void free_cache(Cache& c) { dfree(c.kq); dfree(c.vq); dfree(c.ks); dfree(c.vs); dfree(c.bt); }

PagedKVBatchLayerView view_of(const Cache& c) {
    PagedKVBatchLayerView v{};
    const std::int32_t phys = c.phys_pages;
    v.k_pages = Tensor(c.kq, DType::I4, {HD, PAGE, kKvHeads, phys});
    v.v_pages = Tensor(c.vq, DType::I4, {HD, PAGE, kKvHeads, phys});
    v.k_scale_pages = Tensor(c.ks, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
    v.v_scale_pages = Tensor(c.vs, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
    v.block_tables = Tensor(c.bt, DType::I32, {c.logical_pages, 1});
    v.head_dim = HD;
    v.num_kv_heads = kKvHeads;
    v.dtype = DType::I4;
    v.quant_group = kQuantGroup;
    return v;
}

struct Workspace {
    std::uint16_t* acc = nullptr;
    float *m = nullptr, *l = nullptr;
    std::size_t acc_n = 0, st_n = 0;
    explicit Workspace(int width) {
        acc_n = std::size_t(HD) * kQHeads * width * kSplits;
        st_n = std::size_t(kQHeads) * width * kSplits;
        CELL_HIP(hipMalloc(&acc, acc_n * 2));
        CELL_HIP(hipMalloc(&m, st_n * 4));
        CELL_HIP(hipMalloc(&l, st_n * 4));
    }
    void poison() {
        CELL_HIP(hipMemset(acc, 0x7B, acc_n * 2));
        CELL_HIP(hipMemset(m, 0x7B, st_n * 4));
        CELL_HIP(hipMemset(l, 0x7B, st_n * 4));
    }
    ~Workspace() { dfree(acc); dfree(m); dfree(l); }
};

struct Call {
    std::vector<std::uint16_t> q;
    std::vector<std::int32_t> pos;
    int width = 0;
    int valid = 0;
};

std::vector<std::uint16_t> dispatch(const Cache& c, const Call& call, float scale, int cap_keys, Workspace& ws,
                                    bool poison = true, std::vector<std::uint16_t>* reduce_legacy_out = nullptr) {
    const int width = call.width;
    auto* d_q = dev_upload(call.q);
    auto* d_pos = dev_upload(call.pos);
    std::vector<std::int32_t> tr(1, 0);
    auto* d_tr = dev_upload(tr);
    std::int32_t* d_valid = nullptr;
    Tensor valid_t{};
    if (call.valid > 0) {
        std::vector<std::int32_t> v(1, call.valid);
        d_valid = dev_upload(v);
        valid_t = Tensor(d_valid, DType::I32, {1});
    }
    std::uint16_t* d_out = nullptr;
    CELL_HIP(hipMalloc(&d_out, std::size_t(HD) * kQHeads * width * 2));
    CELL_HIP(hipMemset(d_out, 0xFF, std::size_t(HD) * kQHeads * width * 2));
    if (poison) { ws.poison(); }
    Tensor q(d_q, DType::BF16, {HD, kQHeads, width, 1});
    Tensor pos(d_pos, DType::I32, {width});
    Tensor tr_t(d_tr, DType::I32, {1});
    Tensor out(d_out, DType::BF16, {HD, kQHeads, width, 1});
    Tensor p_acc(ws.acc, DType::BF16, {HD, kQHeads, width, kSplits});
    Tensor p_m(ws.m, DType::FP32, {kQHeads, width, kSplits});
    Tensor p_l(ws.l, DType::FP32, {kQHeads, width, kSplits});
    starlight::ops::GqaExecutionEnvelope env{};
    env.min_visible_keys = 1;
    env.max_visible_keys = static_cast<std::uint32_t>(cap_keys);
    launch_small_t_split_kv(q, nullptr, nullptr, pos, valid_t, tr_t, scale, view_of(c), env, 0, width, p_acc, p_m, p_l, out, 0);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    auto host = dev_download(d_out, std::size_t(HD) * kQHeads * width);
#ifndef CELL_PRE_ROUTE
    if (reduce_legacy_out != nullptr) {
        std::uint16_t* d_out2 = nullptr;
        CELL_HIP(hipMalloc(&d_out2, std::size_t(HD) * kQHeads * width * 2));
        CELL_HIP(hipMemset(d_out2, 0xFF, std::size_t(HD) * kQHeads * width * 2));
        hipLaunchKernelGGL(gqa_small_t_reduce_bf16_kernel, dim3(kQHeads, HD / 64, static_cast<unsigned>(width)), dim3(256), 0, 0,
                           ws.acc, ws.m, ws.l, d_pos, static_cast<const std::int32_t*>(nullptr), width, width, 0, 1, kSplits, d_out2 CHUNK_ARG);
        CELL_HIP(hipGetLastError());
        CELL_HIP(hipDeviceSynchronize());
        *reduce_legacy_out = dev_download(d_out2, std::size_t(HD) * kQHeads * width);
        dfree(d_out2);
    }
#else
    (void)reduce_legacy_out;
#endif
    dfree(d_q); dfree(d_pos); dfree(d_tr); dfree(d_out);
    if (d_valid != nullptr) { dfree(d_valid); }
    return host;
}

std::vector<std::uint16_t> reference(const Cache& c, const Call& call, float scale, int cap_keys, Workspace& ws) {
    const int width = call.width;
    auto* d_q = dev_upload(call.q);
    auto* d_pos = dev_upload(call.pos);
    std::vector<std::int32_t> tr(1, 0);
    auto* d_tr = dev_upload(tr);
    std::int32_t* d_valid = nullptr;
    if (call.valid > 0) {
        std::vector<std::int32_t> v(1, call.valid);
        d_valid = dev_upload(v);
    }
    std::uint16_t* d_out = nullptr;
    CELL_HIP(hipMalloc(&d_out, std::size_t(HD) * kQHeads * width * 2));
    ws.poison();
    hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<2>), dim3(kQHeads, kSplits, 1), dim3(256), 0, 0, d_q, d_pos, d_tr, c.bt,
                       c.logical_pages, static_cast<const void*>(c.kq), static_cast<const void*>(c.vq), c.ks, c.vs, scale, width,
                       width, 0, cap_keys, kSplits, static_cast<const std::int32_t*>(d_valid), ws.acc, ws.m, ws.l);
    CELL_HIP(hipGetLastError());
    hipLaunchKernelGGL(gqa_small_t_reduce_bf16_kernel, dim3(kQHeads, HD / 64, static_cast<unsigned>(width)), dim3(256), 0, 0,
                       ws.acc, ws.m, ws.l, d_pos, static_cast<const std::int32_t*>(d_valid), width, width, 0, 1, kSplits, d_out CHUNK_ARG);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    auto host = dev_download(d_out, std::size_t(HD) * kQHeads * width);
    dfree(d_q); dfree(d_pos); dfree(d_tr); dfree(d_out);
    if (d_valid != nullptr) { dfree(d_valid); }
    return host;
}

struct Sub { Call call; bool skip = false; };
Sub slice(const Call& whole, int begin, int n) {
    Sub s;
    Call& c = s.call;
    c.width = n;
    c.q.assign(whole.q.begin() + std::size_t(HD) * kQHeads * begin, whole.q.begin() + std::size_t(HD) * kQHeads * (begin + n));
    c.pos.assign(whole.pos.begin() + begin, whole.pos.begin() + begin + n);
    if (whole.valid > 0) {
        const int remaining = whole.valid - begin;
        if (remaining <= 0) { s.skip = true; } else { c.valid = std::min(remaining, n); }
    }
    return s;
}

double norm_err(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    double mx = 0.0, ss = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
        mx = std::max(mx, std::fabs(x - y));
        ss += y * y;
    }
    const double rms = std::sqrt(ss / std::max<std::size_t>(1, a.size()));
    return rms > 0 ? mx / rms : mx;
}

double time_dispatch(std::vector<Cache>& layers, const Call& call, int cap_keys, Workspace& ws, int reps) {
    auto* d_q = dev_upload(call.q);
    auto* d_pos = dev_upload(call.pos);
    std::vector<std::int32_t> tr(1, 0);
    auto* d_tr = dev_upload(tr);
    std::uint16_t* d_out = nullptr;
    const int width = call.width;
    CELL_HIP(hipMalloc(&d_out, std::size_t(HD) * kQHeads * width * 2));
    Tensor q(d_q, DType::BF16, {HD, kQHeads, width, 1});
    Tensor pos(d_pos, DType::I32, {width});
    Tensor tr_t(d_tr, DType::I32, {1});
    Tensor out(d_out, DType::BF16, {HD, kQHeads, width, 1});
    Tensor p_acc(ws.acc, DType::BF16, {HD, kQHeads, width, kSplits});
    Tensor p_m(ws.m, DType::FP32, {kQHeads, width, kSplits});
    Tensor p_l(ws.l, DType::FP32, {kQHeads, width, kSplits});
    starlight::ops::GqaExecutionEnvelope env{};
    env.min_visible_keys = 1;
    env.max_visible_keys = static_cast<std::uint32_t>(cap_keys);
    Tensor empty{};
    auto run = [&](int li) {
        launch_small_t_split_kv(q, nullptr, nullptr, pos, empty, tr_t, 0.0625f, view_of(layers[li]), env, 0, width, p_acc, p_m, p_l, out, 0);
    };
    for (int i = 0; i < 48; ++i) { run(i % static_cast<int>(layers.size())); }
    CELL_HIP(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    CELL_HIP(hipEventRecord(e0));
    for (int i = 0; i < reps; ++i) { run(i % static_cast<int>(layers.size())); }
    CELL_HIP(hipEventRecord(e1));
    CELL_HIP(hipEventSynchronize(e1));
    float ms = 0;
    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
    dfree(d_q); dfree(d_pos); dfree(d_tr); dfree(d_out);
    return ms * 1e3 / reps;
}

#ifdef STARLIGHT_GQA_WIDE_MUTANT
void set_wide_mutant(int id) { CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_wide_mutant), &id, sizeof(int))); }
#endif

}

int main() {
    Rng r(0xc4a5ed09ull);
    std::printf("route: STARLIGHT_HIP_GQA_WMMA_CHUNK=%s\n", std::getenv("STARLIGHT_HIP_GQA_WMMA_CHUNK") ? std::getenv("STARLIGHT_HIP_GQA_WMMA_CHUNK") : "(unset=chunked ON)");

    const int windows[] = {60, 70, 100, 130, 192, 200, 321, 322, 323, 324, 325, 641, 1000, 4093, 4096, 4097, 4100, 8193, 8195, 10000, 12290};
    std::size_t cases = 0, inv_bad = 0, red_seen = 0, red_expected = 0, red_clean_bad = 0;
    for (int window : windows) {
        Cache c = make_cache(window, r);
        Workspace ws(8);
        for (int W = 5; W <= 8; ++W) {
            for (int gap = 0; gap < 2; ++gap) {
                for (int vmode = 0; vmode < 3; ++vmode) {
                    Call whole;
                    whole.width = W;
                    whole.q.resize(std::size_t(HD) * kQHeads * W);
                    for (auto& v : whole.q) { v = f32_to_bf16(r.pm1() * 1.5f); }
                    whole.pos.resize(W);
                    for (int t = 0; t < W; ++t) { whole.pos[t] = window - 1 - (W - 1 - t) * (gap ? 3 : 1); }
                    if (whole.pos[0] < 0) { continue; }
                    whole.valid = vmode == 0 ? 0 : (vmode == 1 ? W - 1 : W - 3);
                    for (int t = std::max(whole.valid, 1); whole.valid > 0 && t < W; ++t) { whole.pos[t] = whole.pos[whole.valid - 1]; }
                    const float scale = (cases % 2) ? 2.0f : 0.0625f;
                    std::vector<std::uint16_t> legacy_red;
                    auto A = dispatch(c, whole, scale, window, ws, true, &legacy_red);

                    std::vector<std::uint16_t> B(std::size_t(HD) * kQHeads * W, 0xFFFF);
                    std::vector<bool> covered(W, false);
                    for (int begin = 0; begin < W; begin += 4) {
                        const int n = std::min(4, W - begin);
                        Sub sub = slice(whole, begin, n);
                        if (sub.skip) { continue; }
                        auto part = dispatch(c, sub.call, scale, window, ws);
                        std::copy(part.begin(), part.end(), B.begin() + std::size_t(HD) * kQHeads * begin);
                        for (int t = begin; t < begin + n; ++t) { covered[t] = true; }
                    }
                    std::size_t bad = 0;
                    for (int t = 0; t < W; ++t) {
                        if (!covered[t]) { continue; }
                        const std::size_t off = std::size_t(HD) * kQHeads * t;
                        for (std::size_t i = 0; i < std::size_t(HD) * kQHeads; ++i) {
                            if (A[off + i] != B[off + i]) { ++bad; }
                        }
                    }
                    ++cases;
                    if (bad != 0) {
                        ++inv_bad;
                        std::printf("  INV-DIFF window=%d W=%d gap=%d vmode=%d : %zu elems\n", window, W, gap, vmode, bad);
                    }


#ifndef CELL_PRE_ROUTE
                    auto splits_of = [](int last_pos) { return std::min(64, std::max(4, (last_pos + 1 + 63) / 64)); };
                    bool straddle = false;
                    for (int begin = 0; begin < W; begin += 4) {
                        const int n = std::min(4, W - begin);
                        int vt = n;
                        if (whole.valid > 0) {
                            const int rem = whole.valid - begin;
                            vt = rem <= 0 ? 0 : std::min(rem, n);
                        }
                        if (vt == 0) { continue; }
                        if (splits_of(whole.pos[begin + vt - 1]) != splits_of(whole.pos[W - 1])) { straddle = true; }
                    }
                    bool differs = false;
                    for (int t = 0; t < W && !differs; ++t) {
                        if (!covered[t]) { continue; }
                        const std::size_t off = std::size_t(HD) * kQHeads * t;
                        for (std::size_t i = 0; i < std::size_t(HD) * kQHeads; ++i) {
                            if (A[off + i] != legacy_red[off + i]) { differs = true; break; }
                        }
                    }
                    if (straddle) {
                        ++red_expected;
                        if (differs) { ++red_seen; }
                        else if (std::getenv("CELL_DEBUG")) {
                            std::printf("  [dbg] straddle-but-equal window=%d W=%d gap=%d vmode=%d valid=%d pos0=%d posL=%d splitsL=%d\n", window, W, gap, vmode,
                                        whole.valid, whole.pos[0], whole.pos[W - 1], splits_of(whole.pos[W - 1]));
                        }
                    } else if (differs) { ++red_clean_bad; }
#endif
                }
            }
        }
        std::printf("  window=%-6d done (cases %zu, inv_bad %zu)\n", window, cases, inv_bad);
        free_cache(c);
    }
    check(inv_bad == 0, "C1 width-W dispatch == concatenated standalone <=4-token dispatches, byte-identical, every case");

    Rng r2(0xc2c2c2c2ull);
    double worst_small = 0.0, worst_wide = 0.0, sum_wide = 0.0;
    std::size_t n_wide = 0;
    double worst_w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, sum_w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::size_t n_w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int window : {200, 321, 4100, 10000}) {
        Cache c = make_cache(window, r2);
        Workspace ws(8);
        for (int W = 1; W <= 8; ++W) {
            for (int gap = 0; gap < 2; ++gap) {
                for (int vmode = 0; vmode < 3; ++vmode) {
                    Call whole;
                    whole.width = W;
                    whole.q.resize(std::size_t(HD) * kQHeads * W);
                    for (auto& v : whole.q) { v = f32_to_bf16(r2.pm1() * 1.5f); }
                    whole.pos.resize(W);
                    for (int t = 0; t < W; ++t) { whole.pos[t] = window - 1 - (W - 1 - t) * (gap ? 3 : 1); }
                    whole.valid = vmode == 0 ? 0 : (vmode == 1 ? W - 1 : W - 3);
                    if (whole.valid < 0) { whole.valid = 0; }
                    for (int t = std::max(whole.valid, 1); whole.valid > 0 && t < W; ++t) { whole.pos[t] = whole.pos[whole.valid - 1]; }
                    auto A = dispatch(c, whole, 0.0625f, window, ws);
                    auto R = reference(c, whole, 0.0625f, window, ws);
                    const double ne = norm_err(A, R);
                    worst_w[W] = std::max(worst_w[W], ne);
                    (W <= 4 ? worst_small : worst_wide) = std::max(W <= 4 ? worst_small : worst_wide, ne);
                    sum_w[W] += ne;
                    ++n_w[W];
                    if (W > 4) { sum_wide += ne; ++n_wide; }
                }
            }
        }
        free_cache(c);
    }
    std::printf("  C2 worst normalised error vs reference: widths 1..4 (shipped) %.5f   widths 5..8 (chunked route) %.5f\n",
                worst_small, worst_wide);
    std::printf("  C2 per width:");
    for (int W = 1; W <= 8; ++W) { std::printf("  W=%d %.5f", W, worst_w[W]); }
    std::printf("\n");
    double mean_w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int W = 1; W <= 8; ++W) { mean_w[W] = n_w[W] ? sum_w[W] / double(n_w[W]) : 0.0; }
    const double mean_ref = mean_w[4], mean_wide = n_wide ? sum_wide / double(n_wide) : 0.0;
    std::printf("  C2 mean per width:");
    for (int W = 1; W <= 8; ++W) { std::printf("  W=%d %.5f", W, mean_w[W]); }
    std::printf("\n  C2 mean over widths 5..8 = %.5f (%zu cases)   shipped yardstick (W=4 mean) = %.5f\n", mean_wide, n_wide, mean_ref);
    check(mean_wide <= std::max(1.5 * mean_ref, 0.004),
          "C2 widths 5..8 are as close to the independent reference as the widest shipped width (mean <= 1.5x the W=4 mean, floor 0.004)");
    check(worst_wide <= std::max(2.5 * worst_small, 0.02),
          "C2 no width-5..8 case is an outlier against the shipped widths' worst (<= 2.5x, floor 0.02)");
#ifndef CELL_PRE_ROUTE
    std::printf("  C3 stale-split witness: legacy reduce differed on %zu / %zu straddling cases, on %zu non-straddling cases\n",
                red_seen, red_expected, red_clean_bad);
    check(red_expected > 0 && red_seen == red_expected, "C3 the legacy (chunk-unaware) reduce reads stale split slots on EVERY straddling case (RED arm proven)");
    check(red_clean_bad == 0, "C3 and agrees with the chunk-aware reduce wherever the chunks do not straddle (no false alarms)");
#endif

    {
        std::size_t c6_cases = 0, c6_straddle = 0, c6_bad = 0;
        auto splits_of = [](int last_pos) { return std::min(64, std::max(4, (last_pos + 1 + 63) / 64)); };
        for (int window : {321, 322, 323, 324, 385, 641, 642, 1025}) {
            Cache c = make_cache(window, r);
            Workspace ws(8);
            for (int W = 2; W <= 4; ++W) {
                for (int gap = 0; gap < 2; ++gap) {
                    Call whole;
                    whole.width = W;
                    whole.q.resize(std::size_t(HD) * kQHeads * W);
                    for (auto& v : whole.q) { v = f32_to_bf16(r.pm1() * 1.5f); }
                    whole.pos.resize(W);
                    for (int t = 0; t < W; ++t) { whole.pos[t] = window - 1 - (W - 1 - t) * (gap ? 3 : 1); }
                    whole.valid = W - 1;
                    auto A = dispatch(c, whole, 0.0625f, window, ws);
                    Sub narrow = slice(whole, 0, W - 1);
                    narrow.call.valid = 0;
                    auto O = dispatch(c, narrow.call, 0.0625f, window, ws);
                    bool differs = false;
                    for (std::size_t i = 0; i < std::size_t(HD) * kQHeads * (W - 1); ++i) {
                        if (A[i] != O[i]) { differs = true; break; }
                    }
                    ++c6_cases;
                    if (splits_of(whole.pos[W - 2]) != splits_of(whole.pos[W - 1])) { ++c6_straddle; }
                    if (differs) {
                        ++c6_bad;
                        std::printf("  C6-DIFF window=%d W=%d gap=%d valid=%d\n", window, W, gap, whole.valid);
                    }
                }
            }
            free_cache(c);
        }
        std::printf("  C6 valid-truncation: %zu cases (%zu straddle a split boundary), %zu differ from the no-tail oracle\n",
                    c6_cases, c6_straddle, c6_bad);
        check(c6_straddle > 0, "C6 the case set really straddles split boundaries (guard on the cell's own design)");
        check(c6_bad == 0, "C6 a launch with an invalid tail reduces exactly the splits its valid tokens wrote (bit-equal to the no-tail dispatch)");
    }

#ifdef STARLIGHT_GQA_WIDE_MUTANT
    {
        static const char* const kMutantName[] = {
            "control (no mutant armed)",
            "state wiped for rows that sit a sweep out (alpha 0)",
            "unified sweep without the (start, limit) check",
            "unified sweep ends at the SHORTER window",
            "stale P left in rows that sit a sweep out",
            "second chunk's Q rows read the first chunk's tokens",
            "neutral partials not written",
            "softmax ignores which chunk a sweep serves (all rows update)",
            "m / l written for half the rows",
            "second chunk's causal positions read the first chunk's tokens",
        };
        const int windows7[] = {70, 100, 321, 4100, 8193, 10000};
        std::printf("K27 wide-kernel mutants (cell-only hooks inside the wide kernel; every one must break the byte-identity oracle):\n");
        for (int id = 0; id <= 9; ++id) {
            set_wide_mutant(id);
            std::size_t cases7 = 0, seen = 0;
            for (int window : windows7) {
                Cache c = make_cache(window, r);
                Workspace ws(8);
                for (int W : {5, 6, 8}) {
                    for (int vmode : {0, 2}) {
                        Call whole;
                        whole.width = W;
                        whole.q.resize(std::size_t(HD) * kQHeads * W);
                        for (auto& v : whole.q) { v = f32_to_bf16(r.pm1() * 1.5f); }
                        whole.pos.resize(W);
                        for (int t = 0; t < W; ++t) { whole.pos[t] = window - 1 - (W - 1 - t) * 3; }
                        if (whole.pos[0] < 0) { continue; }
                        whole.valid = vmode == 0 ? 0 : W - 3;
                        for (int t = std::max(whole.valid, 1); whole.valid > 0 && t < W; ++t) { whole.pos[t] = whole.pos[whole.valid - 1]; }
                        auto A = dispatch(c, whole, 0.0625f, window, ws);
                        std::vector<std::uint16_t> B(std::size_t(HD) * kQHeads * W, 0xFFFF);
                        std::vector<bool> covered(W, false);
                        for (int begin = 0; begin < W; begin += 4) {
                            const int n = std::min(4, W - begin);
                            Sub sub = slice(whole, begin, n);
                            if (sub.skip) { continue; }
                            auto part = dispatch(c, sub.call, 0.0625f, window, ws);
                            std::copy(part.begin(), part.end(), B.begin() + std::size_t(HD) * kQHeads * begin);
                            for (int t = begin; t < begin + n; ++t) { covered[t] = true; }
                        }
                        std::size_t bad = 0;
                        for (int t = 0; t < W; ++t) {
                            if (!covered[t]) { continue; }
                            const std::size_t off = std::size_t(HD) * kQHeads * t;
                            for (std::size_t i = 0; i < std::size_t(HD) * kQHeads; ++i) {
                                if (A[off + i] != B[off + i]) { ++bad; }
                            }
                        }
                        ++cases7;
                        if (bad != 0) { ++seen; }
                    }
                }
                free_cache(c);
            }
            set_wide_mutant(0);
            std::printf("  M%d %-62s differs in %zu / %zu cases\n", id, kMutantName[id], seen, cases7);
            char msg[160];
            if (id == 0) {
                std::snprintf(msg, sizeof msg, "C7 control: with no mutant armed the sweep is byte-identical (%zu cases)", cases7);
                check(seen == 0 && cases7 > 0, msg);
            } else {
                std::snprintf(msg, sizeof msg, "C7 mutant M%d (%s) is seen by the byte-identity oracle", id, kMutantName[id]);
                check(seen > 0, msg);
            }
        }
    }
#endif

    std::printf("falsifiers:\n");
    {
        const int window = 4100, W = 8;
        Cache c = make_cache(window, r);
        Workspace ws(8);
        Call whole;
        whole.width = W;
        whole.q.resize(std::size_t(HD) * kQHeads * W);
        for (auto& v : whole.q) { v = f32_to_bf16(r.pm1() * 1.5f); }
        whole.pos.resize(W);
        for (int t = 0; t < W; ++t) { whole.pos[t] = window - W + t; }
        auto A = dispatch(c, whole, 0.0625f, window, ws);
        auto A2 = dispatch(c, whole, 0.0625f, window, ws);
        check(diff_count(A, A2) == 0, "F0 repeat dispatch is byte-identical (deterministic)");
        auto flip = A;
        flip[12345] ^= 1u;
        check(diff_count(A, flip) == 1, "F1 comparator sees ONE flipped output bit");
        auto pert = dispatch(c, whole, 0.0626f, window, ws);
        check(diff_count(A, pert) > 0, "F2 perturbed score scale differs");
        Call shifted = whole;
        for (auto& p : shifted.pos) { p -= 1; }
        auto sh = dispatch(c, shifted, 0.0625f, window, ws);
        check(diff_count(A, sh) > 0, "F3 window shifted by one key differs");
        free_cache(c);
    }

    std::printf("timing (I4 KV, window 10000, 16 layers cycled; us per dispatch = partial(s) + reduce):\n");
    {
        const int window = 10000, kLayers = 16, reps = 160;
        std::vector<Cache> layers;
        for (int i = 0; i < kLayers; ++i) { layers.push_back(make_cache(window, r)); }
        Workspace ws(8);
        double t[9] = {0};
        for (int W = 1; W <= 8; ++W) {
            Call call;
            call.width = W;
            call.q.resize(std::size_t(HD) * kQHeads * W);
            for (auto& v : call.q) { v = f32_to_bf16(r.pm1()); }
            call.pos.resize(W);
            for (int x = 0; x < W; ++x) { call.pos[x] = window - W + x; }
            t[W] = time_dispatch(layers, call, window, ws, reps);
        }
        for (int W = 1; W <= 8; ++W) { std::printf("  W=%d  %8.1f us   (x%.2f of W=4)\n", W, t[W], t[W] / t[4]); }
        const double worst = std::max(std::max(t[5], t[6]), std::max(t[7], t[8])) / t[4];
        std::printf("  worst W in 5..8 / W=4 = %.2fx   (pre-route baseline measured ~4x at W=5,6 and ~20x at W=7,8)\n", worst);
        check(worst <= 3.0, "C4 widths 5..8 cost <= 3.0x the W=4 WMMA dispatch (RED on the pre-route behavior)");
        constexpr double kWideRatioMax = 1.70;
        std::printf("  C8 W=8 / W=4 = %.2fx   W=5 / W=4 = %.2fx   (K20 two-launch chain: ~2.0x; limit %.2fx)\n", t[8] / t[4], t[5] / t[4], kWideRatioMax);
#if defined(STARLIGHT_GQA_WIDE_MUTANT)
        std::printf("  [info] C8 is enforced by the production-text cell (starlight-hip-cell-gqa-wmma-chunk-prod), not by this hooked build\n");
#elif !defined(CELL_PRE_ROUTE)
        check(t[8] / t[4] <= kWideRatioMax, "C8 a W=8 verify costs <= 1.70x a W=4 dispatch (single-pass wide kernel; RED on STARLIGHT_HIP_GQA_WMMA_WIDE=0)");
#endif
        for (auto& c : layers) { free_cache(c); }
    }

    {
        hipFuncAttributes attr{};
        const void* k_ptr = reinterpret_cast<const void*>(gqa_small_t_partial_wmma_wide_kernel<2>);
        check(hipFuncGetAttributes(&attr, k_ptr) == hipSuccess, "C9 query kernel attributes for wide kernel");
        std::printf("  C9 wide kernel: %d regs, %zu B scratch per thread (target: 0 B)\n", attr.numRegs, attr.localSizeBytes);
        check(attr.localSizeBytes == 0, "C9 wide kernel must not spill to scratch memory (localSizeBytes == 0)");
    }
    return finish();
}
