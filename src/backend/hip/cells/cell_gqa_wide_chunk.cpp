#include "backend/hip/gqa_small_t.cpp"
#include "backend/hip/gqa_policy.cpp"
#include "cell_common.h"
#include "core/arena.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>

using namespace cell;
using namespace starlight;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int g_prompt_calls = 0;
void gqa_attention_prompt_launch(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, float,
                                 PagedKVBatchLayerView, Tensor&, GpuStream) {
    ++g_prompt_calls;
}
void gqa_attention_prompt_attention_launch(const Tensor&, const Tensor&, float, const PagedKVLayerView&, Tensor&, GpuStream) {
    ++g_prompt_calls;
}
void gqa_kv_append_launch(const Tensor&, const Tensor&, const Tensor&, PagedKVLayerView, GpuStream) { std::abort(); }
}

namespace {

const bool g_red_arm = std::getenv("STARLIGHT_K23_RED") != nullptr;

using starlight::ops::GqaExecutionEnvelope;
using Route = starlight::ops::detail::GqaAttentionRoute;
using ResolveFn = Route (*)(int, int, int, GqaExecutionEnvelope);

static_assert(PAGE == starlight::kPagedKVPageSize, "cell page size must match the engine's");

Route frozen_pre_k23(int q_heads, int width, int batch, GqaExecutionEnvelope env) {
    if (width >= 1 && width <= 8) { return Route::SmallT; }
    if (batch > 1) { return Route::ChunkedSmallT; }
    const std::uint32_t prompt_visible_keys = width <= 16 ? 512u : 1024u;
    if (q_heads == 16 && width <= 16 && env.max_visible_keys > prompt_visible_keys) { return Route::ChunkedSmallT; }
    return Route::Prompt;
}
Route spec(int q_heads, int width, int batch, GqaExecutionEnvelope env) {
#ifndef CELL_PRE_K23
    if (env.chunk_wide_verify && batch == 1 && width >= 9 && width <= 16) { return Route::ChunkedSmallT; }
#endif
    return frozen_pre_k23(q_heads, width, batch, env);
}
Route shipped(int q_heads, int width, int batch, GqaExecutionEnvelope env) {
    if (g_red_arm) { env.chunk_wide_verify = false; }
    return starlight::ops::detail::gqa_attention_resolve_route(q_heads, width, batch, env);
}
Route mut_off_by_one_16(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && b == 1 && w >= 9 && w <= 15) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_off_by_one_9(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && b == 1 && w >= 10 && w <= 16) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_flag_ignored(int h, int w, int b, GqaExecutionEnvelope e) {
    if (b == 1 && w >= 9 && w <= 16) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_wrong_heads(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && h == 16 && b == 1 && w >= 9 && w <= 16) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_range_32(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && b == 1 && w >= 9 && w <= 32) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_inverted(int h, int w, int b, GqaExecutionEnvelope e) {
    if (!e.chunk_wide_verify && b == 1 && w >= 9 && w <= 16) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_wrong_kind(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && b == 1 && w >= 9 && w <= 16) { return Route::SmallT; }
    return frozen_pre_k23(h, w, b, e);
}
Route mut_prompt_captured(int h, int w, int b, GqaExecutionEnvelope e) {
    if (e.chunk_wide_verify && b == 1 && w >= 5 && w <= 16) { return Route::ChunkedSmallT; }
    return frozen_pre_k23(h, w, b, e);
}

std::size_t grid_disagreements(ResolveFn fn, std::size_t* points_out = nullptr) {
    std::size_t bad = 0, points = 0;
    for (int heads : {16, 24}) {
        for (int width = 1; width <= 20; ++width) {
            for (int batch = 1; batch <= 3; ++batch) {
                for (int flag = 0; flag < 2; ++flag) {
                    for (std::uint32_t keys : {64u, 512u, 513u, 1024u, 1025u, 4096u, 65536u}) {
                        if (keys < static_cast<std::uint32_t>(width)) { continue; }
                        GqaExecutionEnvelope env{1, keys, flag != 0};
                        ++points;
                        if (fn(heads, width, batch, env) != spec(heads, width, batch, env)) { ++bad; }
                    }
                }
            }
        }
    }
    if (points_out != nullptr) { *points_out = points; }
    return bad;
}

constexpr int kSplits = 64;

struct Cache {
    std::uint8_t *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
    int phys_pages = 0, logical_pages = 0;
    std::int32_t* bt = nullptr;
    std::size_t plane_bytes = 0, scale_elems = 0;
};

Cache make_cache(int window, Rng& r) {
    Cache c;
    c.logical_pages = (window + PAGE - 1) / PAGE;
    c.phys_pages = c.logical_pages + 3;
    const std::size_t plane = std::size_t(c.phys_pages) * PAGE * HD * kKvHeads;
    c.plane_bytes = plane / 2;
    c.scale_elems = std::size_t(c.phys_pages) * PAGE * kQuantGroups * kKvHeads;
    std::vector<std::uint8_t> codes(c.plane_bytes);
    std::vector<__half> sc(c.scale_elems);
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
    int stride = 1;
    for (int cand : {7, 11, 13, 17, 19, 23, 29, 31}) {
        if (std::gcd(cand, c.phys_pages) == 1) { stride = cand; break; }
    }
    std::vector<std::int32_t> bt(c.logical_pages);
    for (int i = 0; i < c.logical_pages; ++i) { bt[i] = (i * stride + 3) % c.phys_pages; }
    {
        std::vector<char> seen(c.phys_pages, 0);
        for (int i = 0; i < c.logical_pages; ++i) {
            if (seen[bt[i]] != 0) { std::printf("FIXTURE BUG: block table aliases logical pages (window %d)\n", window); std::exit(2); }
            seen[bt[i]] = 1;
        }
    }
    c.bt = dev_upload(bt);
    return c;
}
Cache clone_cache(const Cache& s) {
    Cache c = s;
    CELL_HIP(hipMalloc(&c.kq, s.plane_bytes));
    CELL_HIP(hipMalloc(&c.vq, s.plane_bytes));
    CELL_HIP(hipMalloc(&c.ks, s.scale_elems * 2));
    CELL_HIP(hipMalloc(&c.vs, s.scale_elems * 2));
    CELL_HIP(hipMalloc(&c.bt, std::size_t(s.logical_pages) * 4));
    CELL_HIP(hipMemcpy(c.kq, s.kq, s.plane_bytes, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(c.vq, s.vq, s.plane_bytes, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(c.ks, s.ks, s.scale_elems * 2, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(c.vs, s.vs, s.scale_elems * 2, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(c.bt, s.bt, std::size_t(s.logical_pages) * 4, hipMemcpyDeviceToDevice));
    return c;
}
void free_cache(Cache& c) { dfree(c.kq); dfree(c.vq); dfree(c.ks); dfree(c.vs); dfree(c.bt); }
bool cache_equal(const Cache& a, const Cache& b) {
    return diff_count(dev_download(a.kq, a.plane_bytes), dev_download(b.kq, b.plane_bytes)) == 0 &&
           diff_count(dev_download(a.vq, a.plane_bytes), dev_download(b.vq, b.plane_bytes)) == 0 &&
           diff_count(dev_download(a.ks, a.scale_elems), dev_download(b.ks, b.scale_elems)) == 0 &&
           diff_count(dev_download(a.vs, a.scale_elems), dev_download(b.vs, b.scale_elems)) == 0;
}

PagedKVBatchLayerView view_of(const Cache& c) {
    PagedKVBatchLayerView v{};
    const std::int32_t phys = c.phys_pages;
    v.k_pages = Tensor(c.kq, DType::U8, {HD / 2, PAGE, kKvHeads, phys});
    v.v_pages = Tensor(c.vq, DType::U8, {HD / 2, PAGE, kKvHeads, phys});
    v.k_scale_pages = Tensor(c.ks, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
    v.v_scale_pages = Tensor(c.vs, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
    v.block_tables = Tensor(c.bt, DType::I32, {c.logical_pages, 1});
    v.head_dim = HD;
    v.num_kv_heads = kKvHeads;
    v.dtype = DType::I4;
    v.quant_group = kQuantGroup;
    return v;
}

struct Inputs {
    int W = 0, window = 0, valid = 0;
    std::vector<std::uint16_t> q, k, v;
    std::vector<std::int32_t> pos;
};

Inputs make_inputs(int window, int W, bool gap, int valid, Rng& r) {
    Inputs in;
    in.W = W;
    in.window = window;
    in.valid = valid;
    in.q.resize(std::size_t(HD) * kQHeads * W);
    in.k.resize(std::size_t(HD) * kKvHeads * W);
    in.v.resize(std::size_t(HD) * kKvHeads * W);
    for (auto& x : in.q) { x = f32_to_bf16(r.pm1() * 1.5f); }
    for (auto& x : in.k) { x = f32_to_bf16(r.pm1() * 1.5f); }
    for (auto& x : in.v) { x = f32_to_bf16(r.pm1()); }
    in.pos.resize(W);
    for (int t = 0; t < W; ++t) { in.pos[t] = window - 1 - (W - 1 - t) * (gap ? 3 : 1); }
    return in;
}

struct DevIn {
    std::uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
    std::int32_t* pos = nullptr;
    std::int32_t* rows = nullptr;
    int W = 0;
    explicit DevIn(const Inputs& in) : W(in.W) {
        q = dev_upload(in.q);
        k = dev_upload(in.k);
        v = dev_upload(in.v);
        pos = dev_upload(in.pos);
        rows = dev_upload(std::vector<std::int32_t>(1, 0));
        CELL_HIP(hipMalloc(&out, std::size_t(HD) * kQHeads * W * 2));
        CELL_HIP(hipMemset(out, 0xFF, std::size_t(HD) * kQHeads * W * 2));
    }
    ~DevIn() { dfree(q); dfree(k); dfree(v); dfree(pos); dfree(rows); dfree(out); }
    DevIn(const DevIn&) = delete;
    DevIn& operator=(const DevIn&) = delete;
};

struct CallResult {
    bool threw = false;
    std::string what;
    int prompt_calls = 0;
    std::size_t arena_peak = 0;
};

CallResult run_call(const Cache& c, const DevIn& d, int begin, int n, int valid, bool flag, long long arena_bytes) {
    CallResult res;
    Tensor q(d.q + std::size_t(HD) * kQHeads * begin, DType::BF16, {HD, kQHeads, n, 1});
    Tensor k(d.k + std::size_t(HD) * kKvHeads * begin, DType::BF16, {HD, kKvHeads, n, 1});
    Tensor v(d.v + std::size_t(HD) * kKvHeads * begin, DType::BF16, {HD, kKvHeads, n, 1});
    Tensor pos(d.pos + begin, DType::I32, {n, 1, 1, 1});
    Tensor rows(d.rows, DType::I32, {1, 1, 1, 1});
    Tensor out(d.out + std::size_t(HD) * kQHeads * begin, DType::BF16, {HD, kQHeads, n, 1});
    std::int32_t* d_valid = nullptr;
    Tensor valid_t{};
    if (valid > 0) {
        d_valid = dev_upload(std::vector<std::int32_t>(1, valid));
        valid_t = Tensor(d_valid, DType::I32, {1, 1, 1, 1});
    }
    GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(c.logical_pages * PAGE), flag && !g_red_arm};
    env.max_visible_keys = static_cast<std::uint32_t>(c.logical_pages * PAGE);
    const std::size_t cap = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, env, 1, n, n);
    const std::size_t bytes = arena_bytes < 0 ? cap : static_cast<std::size_t>(arena_bytes);
    void* d_ws = nullptr;
    CELL_HIP(hipMalloc(&d_ws, bytes == 0 ? 1 : bytes));
    {
        WorkspaceArena arena{DeviceSpan{d_ws, bytes == 0 ? 1 : bytes}};
        const int before = g_prompt_calls;
        try {
            starlight::ops::gqa_attention(q, k, v, pos, valid_t, rows, 0.0625f, view_of(c), env, arena, out, nullptr);
            CELL_HIP(hipGetLastError());
            CELL_HIP(hipDeviceSynchronize());
        } catch (const std::exception& e) {
            res.threw = true;
            res.what = e.what();
        }
        res.prompt_calls = g_prompt_calls - before;
        res.arena_peak = arena.peak_used();
    }
    dfree(d_ws);
    if (d_valid != nullptr) { dfree(d_valid); }
    return res;
}

std::vector<bool> run_sequential(const Cache& c, const DevIn& d, int valid, std::vector<std::pair<int, int>> parts) {
    std::vector<bool> covered(d.W, false);
    for (auto [begin, n] : parts) {
        int v = 0;
        if (valid > 0) {
            const int rem = valid - begin;
            if (rem <= 0) { continue; }
            v = std::min(rem, n);
        }
        const CallResult r = run_call(c, d, begin, n, v, false, -1);
        if (r.threw) { std::printf("  sequential part [%d,+%d) threw: %s\n", begin, n, r.what.c_str()); std::exit(2); }
        for (int t = begin; t < begin + n; ++t) { covered[t] = true; }
    }
    return covered;
}
std::vector<std::pair<int, int>> partition(int W, int step) {
    std::vector<std::pair<int, int>> p;
    for (int b = 0; b < W; b += step) { p.emplace_back(b, std::min(step, W - b)); }
    return p;
}

struct RefWs {
    std::uint16_t* acc = nullptr;
    float *m = nullptr, *l = nullptr;
    RefWs() {
        CELL_HIP(hipMalloc(&acc, std::size_t(HD) * kQHeads * 8 * kSplits * 2));
        CELL_HIP(hipMalloc(&m, std::size_t(kQHeads) * 8 * kSplits * 4));
        CELL_HIP(hipMalloc(&l, std::size_t(kQHeads) * 8 * kSplits * 4));
    }
    ~RefWs() { dfree(acc); dfree(m); dfree(l); }
};
std::vector<std::uint16_t> reference_chunk(const Cache& c, const Inputs& in, int begin, int n, int valid_chunk, RefWs& ws) {
    std::vector<std::uint16_t> q(in.q.begin() + std::size_t(HD) * kQHeads * begin, in.q.begin() + std::size_t(HD) * kQHeads * (begin + n));
    std::vector<std::int32_t> pos(in.pos.begin() + begin, in.pos.begin() + begin + n);
    auto* d_q = dev_upload(q);
    auto* d_pos = dev_upload(pos);
    auto* d_tr = dev_upload(std::vector<std::int32_t>(1, 0));
    std::int32_t* d_valid = valid_chunk > 0 ? dev_upload(std::vector<std::int32_t>(1, valid_chunk)) : nullptr;
    std::uint16_t* d_out = nullptr;
    CELL_HIP(hipMalloc(&d_out, std::size_t(HD) * kQHeads * n * 2));
    CELL_HIP(hipMemset(d_out, 0xFF, std::size_t(HD) * kQHeads * n * 2));
    CELL_HIP(hipMemset(ws.acc, 0x7B, std::size_t(HD) * kQHeads * 8 * kSplits * 2));
    CELL_HIP(hipMemset(ws.m, 0x7B, std::size_t(kQHeads) * 8 * kSplits * 4));
    CELL_HIP(hipMemset(ws.l, 0x7B, std::size_t(kQHeads) * 8 * kSplits * 4));
    hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<2>), dim3(kQHeads, kSplits, 1), dim3(256), 0, 0, d_q, d_pos, d_tr, c.bt,
                       c.logical_pages, static_cast<const void*>(c.kq), static_cast<const void*>(c.vq), c.ks, c.vs, 0.0625f, n, n, 0,
                       c.logical_pages * PAGE, kSplits, static_cast<const std::int32_t*>(d_valid), ws.acc, ws.m, ws.l);
    CELL_HIP(hipGetLastError());
    hipLaunchKernelGGL(gqa_small_t_reduce_bf16_kernel, dim3(kQHeads, HD / 64, static_cast<unsigned>(n)), dim3(256), 0, 0, ws.acc, ws.m,
                       ws.l, d_pos, static_cast<const std::int32_t*>(d_valid), n, n, 0, 1, kSplits, d_out, 0);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    auto host = dev_download(d_out, std::size_t(HD) * kQHeads * n);
    dfree(d_q); dfree(d_pos); dfree(d_tr); dfree(d_out);
    if (d_valid != nullptr) { dfree(d_valid); }
    return host;
}
double norm_err(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    double mx = 0.0, ss = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) { return INFINITY; }
        mx = std::max(mx, std::fabs(x - y));
        ss += y * y;
    }
    const double rms = std::sqrt(ss / std::max<std::size_t>(1, a.size()));
    return rms > 0 ? mx / rms : mx;
}

std::vector<std::uint16_t> download_out(const DevIn& d) { return dev_download(d.out, std::size_t(HD) * kQHeads * d.W); }
void poison_out(const DevIn& d) { CELL_HIP(hipMemset(d.out, 0xFF, std::size_t(HD) * kQHeads * d.W * 2)); }

std::size_t out_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b, const std::vector<bool>& cols) {
    std::size_t bad = 0;
    for (std::size_t t = 0; t < cols.size(); ++t) {
        if (!cols[t]) { continue; }
        const std::size_t off = std::size_t(HD) * kQHeads * t;
        for (std::size_t i = 0; i < std::size_t(HD) * kQHeads; ++i) { bad += (a[off + i] != b[off + i]) ? 1 : 0; }
    }
    return bad;
}

void native_wide_identity() {
    int device = 0;
    hipDeviceProp_t props{};
    CELL_HIP(hipGetDevice(&device));
    CELL_HIP(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx11", 5) != 0) {
        std::printf("NATIVE-WIDE: not applicable to %s (original checks unchanged)\n", props.gcnArchName);
        return;
    }
    struct Bits {
        std::vector<std::uint16_t> acc;
        std::vector<std::uint32_t> m, l;
    };
    const auto different = [](const Bits& a, const Bits& b) {
        return diff_count(a.acc, b.acc) + diff_count(a.m, b.m) + diff_count(a.l, b.l);
    };
    constexpr std::size_t acc_n = std::size_t(HD) * kQHeads * 8 * kSplits;
    constexpr std::size_t stat_n = std::size_t(kQHeads) * 8 * kSplits;
    const auto read = [&](const RefWs& w) {
        return Bits{dev_download(w.acc, acc_n),
                    dev_download(reinterpret_cast<const std::uint32_t*>(w.m), stat_n),
                    dev_download(reinterpret_cast<const std::uint32_t*>(w.l), stat_n)};
    };
    Rng rng(0x4b274e11ull);
    RefWs legacy, qk, both;
    std::size_t cases = 0, qk_bad = 0, both_bad = 0;
    for (int window : {70, 100, 193, 200, 321, 322, 323, 324, 325, 641, 1000, 4097, 4100, 10000}) {
        Cache cache = make_cache(window, rng);
        for (int width = 5; width <= 8; ++width) {
            std::vector<int> valid_cases{0, 1, 4, width - 1, width};
            std::sort(valid_cases.begin(), valid_cases.end());
            valid_cases.erase(std::unique(valid_cases.begin(), valid_cases.end()), valid_cases.end());
            for (bool gap : {false, true}) {
                for (int valid : valid_cases) {
                    const Inputs in = make_inputs(window, width, gap, valid, rng);
                    DevIn d(in);
                    std::int32_t* d_valid = valid > 0 ? dev_upload(std::vector<std::int32_t>{valid}) : nullptr;
                    const auto run = [&](auto kernel, RefWs& ws) {
                        CELL_HIP(hipMemset(ws.acc, 0x7b, acc_n * sizeof(std::uint16_t)));
                        CELL_HIP(hipMemset(ws.m, 0x7b, stat_n * sizeof(float)));
                        CELL_HIP(hipMemset(ws.l, 0x7b, stat_n * sizeof(float)));
                        hipLaunchKernelGGL(kernel, dim3(kKvHeads, kSplits, 1), dim3(kWideThreads), 0, 0,
                            d.q, d.pos, d.rows, cache.bt, cache.logical_pages,
                            static_cast<const void*>(cache.kq), static_cast<const void*>(cache.vq),
                            cache.ks, cache.vs, 0.0625f, width, width, 0, cache.logical_pages * PAGE,
                            kSplits, static_cast<const std::int32_t*>(d_valid), ws.acc, ws.m, ws.l);
                        CELL_HIP(hipGetLastError());
                        CELL_HIP(hipDeviceSynchronize());
                    };
                    run(gqa_small_t_partial_wmma_wide_kernel<2>, legacy);
                    run(gqa_small_t_partial_wmma_wide_kernel<2, true, false>, qk);
                    run(gqa_small_t_partial_wmma_wide_kernel<2, true, true>, both);
                    const Bits expected = read(legacy);
                    const std::size_t dq = different(expected, read(qk));
                    const std::size_t db = different(expected, read(both));
                    ++cases;
                    qk_bad += dq != 0;
                    both_bad += db != 0;
                    if (dq != 0 || db != 0) {
                        std::printf("NATIVE-WIDE DIFF window=%d W=%d gap=%d valid=%d: QK %zu / QK+PV %zu bits-elements\n",
                                    window, width, gap ? 1 : 0, valid, dq, db);
                    }
                    if (cases == 1) {
                        Bits mutant = expected;
                        mutant.acc[0] ^= 1u;
                        check(different(expected, mutant) == 1, "NATIVE comparator rejects one changed BF16 partial bit");
                        mutant = expected;
                        mutant.m[0] ^= 1u;
                        check(different(expected, mutant) == 1, "NATIVE comparator rejects one changed FP32 max bit");
                        mutant = expected;
                        mutant.l[0] ^= 1u;
                        check(different(expected, mutant) == 1, "NATIVE comparator rejects one changed FP32 denominator bit");
                    }
                    if (d_valid != nullptr) { dfree(d_valid); }
                }
            }
        }
        free_cache(cache);
    }
    std::printf("NATIVE-WIDE: %zu cases, QK bad %zu / QK+PV bad %zu; literal partial bits, no tolerance\n", cases, qk_bad, both_bad);
    check(cases > 0 && qk_bad == 0, "NATIVE QK-only == old wide kernel, every BF16/FP32 partial bit");
    check(cases > 0 && both_bad == 0, "NATIVE QK+PV == old wide kernel, every BF16/FP32 partial bit");
}

}

int main() {
    Rng r(0x4b23a7c1ull);
    int dev = 0;
    CELL_HIP(hipGetDevice(&dev));
    std::printf("  arm: %s\n", g_red_arm ? "STARLIGHT_K23_RED (chunk_wide_verify forced clear = pre-K23 behaviour: the RED capture)" : "shipped");

    {
        std::size_t points = 0;
        const std::size_t bad_shipped = grid_disagreements(shipped, &points);
        std::printf("R1 route-table grid: %zu points, shipped disagrees with the K23 spec on %zu\n", points, bad_shipped);
        check(bad_shipped == 0, "R1 shipped resolver == K23 spec on the whole grid (flag clear == the frozen pre-K23 table)");
        struct Mut { const char* name; ResolveFn fn; };
        const Mut muts[] = {{"width 16 left on prompt", mut_off_by_one_16}, {"width 9 left on prompt", mut_off_by_one_9},
                            {"flag ignored (default table moves)", mut_flag_ignored}, {"q_heads == 16 only (24-head target uncovered)", mut_wrong_heads},
                            {"range widened to 32 (prompt chunks captured)", mut_range_32}, {"flag inverted", mut_inverted},
                            {"SmallT for 9..16 (wider than its 8-token domain)", mut_wrong_kind}, {"flag steals widths 5..8", mut_prompt_captured}};
        int caught = 0;
        for (const Mut& m : muts) {
            const std::size_t bad = grid_disagreements(m.fn);
            std::printf("  mutant [%s]: caught on %zu grid points\n", m.name, bad);
            if (bad > 0) { ++caught; }
        }
        check(caught == static_cast<int>(sizeof(muts) / sizeof(muts[0])), "R1 every resolver mutant is caught by the grid (8/8)");
    }

    {
        const GqaExecutionEnvelope on{1, 65536, !g_red_arm}, off{1, 65536, false};
        const std::size_t small8 = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, off, 1, 8, 8);
        std::size_t bad_on = 0, bad_off = 0, plan_interval = 0;
        for (int W = 9; W <= 16; ++W) {
            if (starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, on, 1, W, W) != small8) { ++bad_on; }
            if (starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, off, 1, W, W) != 0) { ++bad_off; }
        }
        plan_interval = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, on, 1, 16, 16);
        std::printf("R2 capacity: width-8 small-T %zu B; flag set, width 16: %zu B; flag clear, width 16: %zu B\n", small8, plan_interval,
                    starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, off, 1, 16, 16));
        check(small8 > 0, "R2 the width-8 small-T chunk needs workspace (guard on the cell's own premise)");
        check(bad_on == 0, "R2 flag set: widths 9..16 budget exactly one 8-token chunk (== the width-8 query)");
        check(bad_off == 0, "R2 flag clear: widths 9..16 budget 0 bytes (the prompt route allocates none) — the historical plan");
    }

    const int windows[] = {70, 100, 200, 321, 322, 323, 324, 325, 641, 1000, 4097, 4100, 10000};
    std::size_t cases = 0, inv_bad = 0, cache_bad = 0, prompt_on_bad = 0, prompt_off_bad = 0, arena_bad = 0, threw_bad = 0;
    std::size_t partition_diff = 0, partition_cases = 0;
    double worst_small = 0.0, worst_wide = 0.0;
    std::string worst_small_at, worst_wide_at;
    RefWs refws;
    for (int window : windows) {
        Cache base = make_cache(window, r);
        for (int W = 1; W <= 16; ++W) {
            for (int gap = 0; gap < 2; ++gap) {
                for (int vmode = 0; vmode < 2; ++vmode) {
                    if (vmode == 1 && W < 10) { continue; }
                    const int valid = vmode == 0 ? 0 : W - 1;
                    Inputs in = make_inputs(window, W, gap != 0, valid, r);
                    if (in.pos[0] < 0) { continue; }
                    Cache cA = clone_cache(base), cB = clone_cache(base);
                    DevIn dA(in), dB(in);
                    ++cases;
                    if (W <= 8) {
                        const CallResult ra = run_call(cA, dA, 0, W, valid, true, -1);
                        if (ra.threw || ra.prompt_calls != 0) { ++prompt_on_bad; }
                        if (valid == 0) {
                            const auto got = download_out(dA);
                            const auto ref = reference_chunk(cA, in, 0, W, 0, refws);
                            const double e = norm_err(got, ref);
                            if (e > worst_small) { worst_small = e; worst_small_at = "window=" + std::to_string(window) + " W=" + std::to_string(W) + " gap=" + std::to_string(gap); }
                        }
                        free_cache(cA); free_cache(cB);
                        continue;
                    }
                    const CallResult ra = run_call(cA, dA, 0, W, valid, true, -1);
                    if (ra.threw) { ++threw_bad; std::printf("  THREW window=%d W=%d gap=%d vmode=%d: %s\n", window, W, gap, vmode, ra.what.c_str()); }
                    if (ra.prompt_calls != 0) { ++prompt_on_bad; }
                    {
                        const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(cA.logical_pages * PAGE), !g_red_arm};
                        const std::size_t cap = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, env, 1, W, W);
                        if (ra.arena_peak > cap) { ++arena_bad; }
                    }
                    const std::vector<bool> covered = run_sequential(cB, dB, valid, partition(W, 8));
                    const auto A = download_out(dA), B = download_out(dB);
                    const std::size_t bad = out_diff(A, B, covered);
                    if (bad != 0) {
                        ++inv_bad;
                        std::printf("  INV-DIFF window=%d W=%d gap=%d valid=%d : %zu elems\n", window, W, gap, valid, bad);
                    }
                    if (!cache_equal(cA, cB)) { ++cache_bad; std::printf("  CACHE-DIFF window=%d W=%d gap=%d valid=%d\n", window, W, gap, valid); }

                    if (valid == 0 && window != 70) {
                        for (int begin = 0; begin < W; begin += 8) {
                            const int n = std::min(8, W - begin);
                            std::vector<std::uint16_t> got(A.begin() + std::size_t(HD) * kQHeads * begin, A.begin() + std::size_t(HD) * kQHeads * (begin + n));
                            const auto ref = reference_chunk(cA, in, begin, n, 0, refws);
                            const double e = norm_err(got, ref);
                            if (e > worst_wide) { worst_wide = e; worst_wide_at = "window=" + std::to_string(window) + " W=" + std::to_string(W) + " begin=" + std::to_string(begin) + " gap=" + std::to_string(gap); }
                        }
                    }

                    {
                        Cache cC = clone_cache(base);
                        DevIn dC(in);
                        const CallResult rc = run_call(cC, dC, 0, W, valid, false, 0);
                        if (rc.threw || rc.prompt_calls != 1) { ++prompt_off_bad; std::printf("  PROMPT-WITNESS window=%d W=%d: calls=%d threw=%d\n", window, W, rc.prompt_calls, rc.threw ? 1 : 0); }
                        free_cache(cC);
                    }

                    if (valid == 0 && gap == 0) {
                        Cache cD = clone_cache(base);
                        DevIn dD(in);
                        const GqaExecutionEnvelope env_off{1, static_cast<std::uint32_t>(cD.logical_pages * PAGE), false};
                        const std::size_t cap_off = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::I4, env_off, 1, W, W);
                        const CallResult rd = run_call(cD, dD, 0, W, 0, true, static_cast<long long>(cap_off));
                        if (!rd.threw) { ++arena_bad; std::printf("  ARENA-RED-ARM did not throw window=%d W=%d (cap_off=%zu)\n", window, W, cap_off); }
                        free_cache(cD);
                    }

                    if (W == 16 && valid == 0 && gap == 0 && (window == 70 || window == 100 || window == 4097 || window == 4100)) {
                        Cache cE = clone_cache(base);
                        DevIn dE(in);
                        const std::vector<bool> cov = run_sequential(cE, dE, 0, {{0, 5}, {5, 5}, {10, 6}});
                        const auto E = download_out(dE);
                        ++partition_cases;
                        if (out_diff(A, E, cov) > 0) { ++partition_diff; }
                        free_cache(cE);
                    }
                    free_cache(cA);
                    free_cache(cB);
                }
            }
        }
        std::printf("  window=%-6d done (cases %zu, inv_bad %zu, cache_bad %zu)\n", window, cases, inv_bad, cache_bad);
        free_cache(base);
    }
    check(threw_bad == 0, "D0 no chunk-route call throws with an arena of exactly the plan-time capacity");
    check(inv_bad == 0, "D1 width-W (9..16, flag set) == the sequential <=8-token wrapper dispatches, byte-identical on every valid column");
    check(cache_bad == 0, "D1 and leaves the KV pages byte-identical to the sequential composition");
    check(prompt_on_bad == 0, "D2 flag set (and any width <= 8): zero prompt-route launches");
    check(prompt_off_bad == 0, "D2 flag clear: every width 9..16 takes the prompt route exactly once (RED arm of the route decision)");
    check(arena_bad == 0, "D3 plan-time capacity bounds the arena peak; a plan that forgot the flag (flag-clear capacity) THROWS on the chunk route");
    std::printf("D4 worst normalised error vs reference: widths 1..8 (shipped small-T) %.5f   widths 9..16 chunks (8 + remainder) %.5f\n", worst_small, worst_wide);
    std::printf("D4 worst cases: shipped [%s]  chunk [%s]\n", worst_small_at.c_str(), worst_wide_at.c_str());
    const double d4_tol = std::max(3.0 * worst_small, 0.2);
    check(worst_small > 0.0 && worst_wide <= d4_tol,
          "D4 chunk-route outputs match the independent reference (<= max(3x the shipped widths 1..8 noise, 0.2) — gross-error gate)");
    std::printf("falsifiers:\n");
    std::printf("  F partition witness: 5|5|6 vs 8|8 differs on %zu / %zu straddling cases\n", partition_diff, partition_cases);
    check(partition_cases > 0 && partition_diff > 0, "F1 a different partition of the same 16 tokens DIFFERS on straddling windows (identity is a property of the partition)");
    {
        const int window = 4100, W = 16;
        Cache base = make_cache(window, r);
        Inputs in = make_inputs(window, W, false, 0, r);
        Cache c1 = clone_cache(base), c2 = clone_cache(base), c3 = clone_cache(base);
        DevIn d1(in), d2(in), d3(in);
        run_call(c1, d1, 0, W, 0, true, -1);
        run_call(c2, d2, 0, W, 0, true, -1);
        const auto A1 = download_out(d1), A2 = download_out(d2);
        check(diff_count(A1, A2) == 0, "F0 repeat dispatch is byte-identical (deterministic)");
        auto flip = A1;
        flip[12345] ^= 1u;
        check(diff_count(A1, flip) == 1, "F2 comparator sees ONE flipped output bit");
        Inputs shifted = in;
        for (auto& p : shifted.pos) { p -= 1; }
        DevIn d4(shifted);
        run_call(c3, d4, 0, W, 0, true, -1);
        check(diff_count(A1, download_out(d4)) > 0, "F3 window shifted by one key differs");
        const auto Afull = A1;
        std::vector<std::uint16_t> got0(Afull.begin(), Afull.begin() + std::size_t(HD) * kQHeads * 8);
        const double swapped = norm_err(got0, reference_chunk(c1, in, 8, 8, 0, refws));
        std::printf("  F4 chunk-0 output vs chunk-1 reference: normalised error %.4f (gate %.4f)\n", swapped, d4_tol);
        check(swapped > d4_tol, "F4 the D4 gate rejects a misplaced chunk (gross-error detector can go red)");
        free_cache(c1); free_cache(c2); free_cache(c3); free_cache(base);
    }
    native_wide_identity();
    return finish();
}
