#include "backend/hip/gqa_small_t.cpp"
#include "backend/hip/gqa_policy.cpp"
#include "cell_common.h"
#include "core/arena.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <string>

using namespace cell;
using namespace starlight;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
void gqa_attention_prompt_launch(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, float,
                                 PagedKVBatchLayerView, Tensor&, GpuStream) {
    std::abort();
}
void gqa_attention_prompt_attention_launch(const Tensor&, const Tensor&, float, const PagedKVLayerView&, Tensor&, GpuStream) { std::abort(); }
void gqa_kv_append_launch(const Tensor&, const Tensor&, const Tensor&, PagedKVLayerView, GpuStream) { std::abort(); }
}

namespace {

using starlight::ops::GqaExecutionEnvelope;

static_assert(PAGE == starlight::kPagedKVPageSize, "cell page size must match the engine's");

enum class Kv { I4, I8, BF16 };
const char* kv_name(Kv k) { return k == Kv::I4 ? "I4" : (k == Kv::I8 ? "I8" : "BF16"); }
DType kv_dtype(Kv k) { return k == Kv::I4 ? DType::I4 : (k == Kv::I8 ? DType::I8 : DType::BF16); }

struct Cache {
    Kv kind = Kv::I4;
    void *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
    int phys_pages = 0, logical_pages = 0;
    std::int32_t* bt = nullptr;
    std::size_t plane_bytes = 0, scale_elems = 0;
};

Cache make_cache(Kv kind, int slots, Rng& r) {
    Cache c;
    c.kind = kind;
    c.logical_pages = (slots + PAGE - 1) / PAGE + 1;
    c.phys_pages = c.logical_pages + 3;
    const std::size_t elems = std::size_t(c.phys_pages) * PAGE * HD * kKvHeads;
    c.plane_bytes = kind == Kv::I4 ? elems / 2 : (kind == Kv::I8 ? elems : elems * 2);
    if (kind == Kv::BF16) {
        std::vector<std::uint16_t> plane(elems);
        for (auto& x : plane) { x = f32_to_bf16(r.pm1() * 1.5f); }
        c.kq = dev_upload(plane);
        for (auto& x : plane) { x = f32_to_bf16(r.pm1()); }
        c.vq = dev_upload(plane);
    } else {
        std::vector<std::uint8_t> codes(c.plane_bytes);
        for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
        c.kq = dev_upload(codes);
        for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
        c.vq = dev_upload(codes);
        c.scale_elems = std::size_t(c.phys_pages) * PAGE * kQuantGroups * kKvHeads;
        std::vector<__half> sc(c.scale_elems);
        auto fill = [&](std::vector<__half>& h) {
            for (auto& x : h) { x = __float2half(0.004f + 0.002f * r.uni()); }
        };
        fill(sc);
        c.ks = dev_upload(sc);
        fill(sc);
        c.vs = dev_upload(sc);
    }
    int stride = 1;
    for (int cand : {7, 11, 13, 17, 19, 23, 29, 31}) {
        if (std::gcd(cand, c.phys_pages) == 1) { stride = cand; break; }
    }
    std::vector<std::int32_t> bt(c.logical_pages);
    std::vector<char> seen(c.phys_pages, 0);
    for (int i = 0; i < c.logical_pages; ++i) {
        bt[i] = (i * stride + 3) % c.phys_pages;
        if (seen[bt[i]] != 0) { std::printf("FIXTURE BUG: block table aliases logical pages\n"); std::exit(2); }
        seen[bt[i]] = 1;
    }
    c.bt = dev_upload(bt);
    return c;
}
Cache clone_cache(const Cache& s) {
    Cache c = s;
    CELL_HIP(hipMalloc(&c.kq, s.plane_bytes));
    CELL_HIP(hipMalloc(&c.vq, s.plane_bytes));
    CELL_HIP(hipMemcpy(c.kq, s.kq, s.plane_bytes, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(c.vq, s.vq, s.plane_bytes, hipMemcpyDeviceToDevice));
    if (s.kind != Kv::BF16) {
        CELL_HIP(hipMalloc(&c.ks, s.scale_elems * 2));
        CELL_HIP(hipMalloc(&c.vs, s.scale_elems * 2));
        CELL_HIP(hipMemcpy(c.ks, s.ks, s.scale_elems * 2, hipMemcpyDeviceToDevice));
        CELL_HIP(hipMemcpy(c.vs, s.vs, s.scale_elems * 2, hipMemcpyDeviceToDevice));
    }
    CELL_HIP(hipMalloc(&c.bt, std::size_t(s.logical_pages) * 4));
    CELL_HIP(hipMemcpy(c.bt, s.bt, std::size_t(s.logical_pages) * 4, hipMemcpyDeviceToDevice));
    return c;
}
void free_cache(Cache& c) { dfree(c.kq); dfree(c.vq); dfree(c.ks); dfree(c.vs); dfree(c.bt); }

std::size_t cache_diff(const Cache& a, const Cache& b) {
    std::size_t n = diff_count(dev_download(static_cast<const std::uint8_t*>(a.kq), a.plane_bytes),
                               dev_download(static_cast<const std::uint8_t*>(b.kq), b.plane_bytes)) +
                    diff_count(dev_download(static_cast<const std::uint8_t*>(a.vq), a.plane_bytes),
                               dev_download(static_cast<const std::uint8_t*>(b.vq), b.plane_bytes));
    if (a.kind != Kv::BF16) {
        n += diff_count(dev_download(a.ks, a.scale_elems), dev_download(b.ks, b.scale_elems)) +
             diff_count(dev_download(a.vs, a.scale_elems), dev_download(b.vs, b.scale_elems));
    }
    return n;
}

PagedKVBatchLayerView view_of(const Cache& c) {
    PagedKVBatchLayerView v{};
    const std::int32_t phys = c.phys_pages;
    const DType code = c.kind == Kv::I4 ? DType::U8 : (c.kind == Kv::I8 ? DType::I8 : DType::BF16);
    const std::int32_t code_hd = c.kind == Kv::I4 ? HD / 2 : HD;
    v.k_pages = Tensor(c.kq, code, {code_hd, PAGE, kKvHeads, phys});
    v.v_pages = Tensor(c.vq, code, {code_hd, PAGE, kKvHeads, phys});
    if (c.kind != Kv::BF16) {
        v.k_scale_pages = Tensor(c.ks, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
        v.v_scale_pages = Tensor(c.vs, DType::FP16, {kQuantGroups, PAGE, kKvHeads, phys});
        v.quant_group = kQuantGroup;
    } else {
        v.quant_group = 0;
    }
    v.block_tables = Tensor(c.bt, DType::I32, {c.logical_pages, 1});
    v.head_dim = HD;
    v.num_kv_heads = kKvHeads;
    v.dtype = kv_dtype(c.kind);
    return v;
}

struct Inputs {
    int W = 0;
    std::vector<std::uint16_t> q, k, v;
    std::vector<std::int32_t> pos;
};

Inputs make_inputs(int W, Rng& r) {
    Inputs in;
    in.W = W;
    in.q.resize(std::size_t(HD) * kQHeads * W);
    in.k.resize(std::size_t(HD) * kKvHeads * W);
    in.v.resize(std::size_t(HD) * kKvHeads * W);
    for (auto& x : in.q) { x = f32_to_bf16(r.pm1() * 1.5f); }
    for (auto& x : in.k) { x = f32_to_bf16(r.pm1() * 1.5f); }
    for (auto& x : in.v) { x = f32_to_bf16(r.pm1()); }
    in.pos.assign(W, 0);
    return in;
}
Inputs prefix(const Inputs& in, int n) {
    Inputs p;
    p.W = n;
    p.q.assign(in.q.begin(), in.q.begin() + std::size_t(HD) * kQHeads * n);
    p.k.assign(in.k.begin(), in.k.begin() + std::size_t(HD) * kKvHeads * n);
    p.v.assign(in.v.begin(), in.v.begin() + std::size_t(HD) * kKvHeads * n);
    p.pos.assign(in.pos.begin(), in.pos.begin() + n);
    return p;
}

struct DevIn {
    std::uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
    std::int32_t *pos = nullptr, *rows = nullptr;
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

std::vector<std::uint16_t> run_call(const Cache& c, const Inputs& in, int valid, bool wide_flag, int keep) {
    DevIn d(in);
    const int n = in.W;
    Tensor q(d.q, DType::BF16, {HD, kQHeads, n, 1});
    Tensor k(d.k, DType::BF16, {HD, kKvHeads, n, 1});
    Tensor v(d.v, DType::BF16, {HD, kKvHeads, n, 1});
    Tensor pos(d.pos, DType::I32, {n, 1, 1, 1});
    Tensor rows(d.rows, DType::I32, {1, 1, 1, 1});
    Tensor out(d.out, DType::BF16, {HD, kQHeads, n, 1});
    std::int32_t* d_valid = nullptr;
    Tensor valid_t{};
    if (valid > 0) {
        d_valid = dev_upload(std::vector<std::int32_t>(1, valid));
        valid_t = Tensor(d_valid, DType::I32, {1, 1, 1, 1});
    }
    GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(c.logical_pages * PAGE), wide_flag};
    env.max_visible_keys = static_cast<std::uint32_t>(c.logical_pages * PAGE);
    const std::size_t cap = starlight::ops::gqa_attention_workspace_capacity_bytes(kQHeads, kv_dtype(c.kind), env, 1, n, n);
    void* d_ws = nullptr;
    CELL_HIP(hipMalloc(&d_ws, cap == 0 ? 1 : cap));
    {
        WorkspaceArena arena{DeviceSpan{d_ws, cap == 0 ? 1 : cap}};
        try {
            starlight::ops::gqa_attention(q, k, v, pos, valid_t, rows, 0.0625f, view_of(c), env, arena, out, nullptr);
            CELL_HIP(hipGetLastError());
            CELL_HIP(hipDeviceSynchronize());
        } catch (const std::exception& e) {
            std::printf("  wrapper call threw: %s\n", e.what());
            std::exit(2);
        }
    }
    auto host = dev_download(d.out, std::size_t(HD) * kQHeads * keep);
    dfree(d_ws);
    if (d_valid != nullptr) { dfree(d_valid); }
    return host;
}

#ifndef CELL_PRE_FIX
void direct_append(const Cache& c, const DevIn& d, int W, const std::int32_t* valid_ptr) {
    const int logical_pages = c.logical_pages;
    if (c.kind == Kv::I4) {
        hipLaunchKernelGGL(append_prompt_kv_i4_kernel, dim3(kQuantGroups, kKvHeads, W), dim3(kQuantGroup), 0, nullptr, d.k, d.v, d.pos,
                           d.rows, c.bt, logical_pages, static_cast<std::uint8_t*>(c.kq), static_cast<std::uint8_t*>(c.vq), c.ks, c.vs,
                           kKvHeads, 0, W, valid_ptr);
    } else if (c.kind == Kv::I8) {
        hipLaunchKernelGGL(append_prompt_kv_i8_kernel, dim3(kQuantGroups, kKvHeads, W), dim3(kQuantGroup), 0, nullptr, d.k, d.v, d.pos,
                           d.rows, c.bt, logical_pages, static_cast<std::int8_t*>(c.kq), static_cast<std::int8_t*>(c.vq), c.ks, c.vs,
                           kKvHeads, 0, W, valid_ptr);
    } else {
        const std::int64_t elems = std::int64_t(W) * HD * kKvHeads;
        hipLaunchKernelGGL(append_prompt_kv_kernel, dim3(static_cast<unsigned>((elems + 255) / 256)), dim3(256), 0, nullptr, d.k, d.v,
                           d.pos, d.rows, c.bt, logical_pages, static_cast<std::uint16_t*>(c.kq), static_cast<std::uint16_t*>(c.vq), kKvHeads,
                           0, W, valid_ptr);
    }
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
}
#endif

void set_positions(Inputs& in, int base, int V, bool alias) {
    for (int j = 0; j < in.W; ++j) { in.pos[j] = j < V ? base + j : (alias ? base + V - 1 : base + j); }
}

struct Tally {
    std::size_t cases = 0, cache_bad = 0, out_bad = 0, repeat_bad = 0;
    std::size_t padded_won = 0;
    std::string first_bad;
};

void run_case(Tally& t, const Cache& base, int W, int V, int base_pos, bool alias, bool wide_flag, int repeats, Rng& r) {
    Inputs in = make_inputs(W, r);
    set_positions(in, base_pos, V, alias);
    Cache ref = clone_cache(base);
    const Inputs ref_in = prefix(in, V);
    const auto ref_out = run_call(ref, ref_in, 0, wide_flag, V);
    std::vector<std::uint16_t> first_out;
    for (int rep = 0; rep < repeats; ++rep) {
        Cache test = clone_cache(base);
        const auto out = run_call(test, in, V, wide_flag, V);
        const std::size_t cd = cache_diff(test, ref);
        ++t.cases;
        if (cd != 0) {
            ++t.cache_bad;
            if (alias) { ++t.padded_won; }
            if (t.first_bad.empty()) {
                t.first_bad = std::string(kv_name(base.kind)) + " W=" + std::to_string(W) + " V=" + std::to_string(V) +
                              " base=" + std::to_string(base_pos) + (alias ? " aliased" : " dump") + ": " + std::to_string(cd) +
                              " cache bytes differ from the unpadded reference";
            }
        }
        if (diff_count(out, ref_out) != 0) { ++t.out_bad; }
        if (rep == 0) { first_out = out; }
        else if (diff_count(out, first_out) != 0) { ++t.repeat_bad; }
        free_cache(test);
    }
    free_cache(ref);
}

}

int main() {
    Rng r(26);
    std::printf("K26 KV append honours valid_columns (GQA small-T / chunked wrapper path, B=1)\n");

    const int bases[] = {61, 62, 126, 190};
    for (Kv kind : {Kv::I4, Kv::I8, Kv::BF16}) {
        Tally a1, a2, a3;
        for (int base_pos : bases) {
            Cache base = make_cache(kind, base_pos + 24, r);
            for (int W : {4, 8}) {
                for (int V = 1; V < W; ++V) {
                    run_case(a1, base, W, V, base_pos, true, false, 6, r);
                    run_case(a2, base, W, V, base_pos, false, false, 2, r);
                }
                run_case(a3, base, W, W, base_pos, false, false, 2, r);
            }
            free_cache(base);
        }
        std::printf("[%s] A1 aliased: %zu runs, cache != reference in %zu (padded writer won the race), outputs != reference %zu, repeat-unstable %zu\n",
                    kv_name(kind), a1.cases, a1.cache_bad, a1.out_bad, a1.repeat_bad);
        std::printf("[%s] A2 dump slots: %zu runs, cache != reference in %zu, outputs != reference %zu\n", kv_name(kind), a2.cases,
                    a2.cache_bad, a2.out_bad);
        std::printf("[%s] A3 V==W: %zu runs, cache != reference in %zu\n", kv_name(kind), a3.cases, a3.cache_bad);
        if (!a1.first_bad.empty()) { std::printf("    first A1 failure: %s\n", a1.first_bad.c_str()); }
        if (!a2.first_bad.empty()) { std::printf("    first A2 failure: %s\n", a2.first_bad.c_str()); }
        const std::string tag = std::string("[") + kv_name(kind) + "] ";
        check(a1.cache_bad == 0, (tag + "A1 aliased padded tail: the KV cache equals the unpadded reference on every repeat").c_str());
        check(a1.out_bad == 0 && a1.repeat_bad == 0, (tag + "A1 outputs of the valid columns equal the reference and are repeat-stable").c_str());
        check(a2.cache_bad == 0, (tag + "A2 padded columns at unused slots leave those slots untouched (deterministic class probe)").c_str());
        check(a2.out_bad == 0, (tag + "A2 valid-column outputs equal the reference").c_str());
        check(a3.cache_bad == 0, (tag + "A3 with no padding (V == W) every column is appended").c_str());

        {
            Cache base = make_cache(kind, 190 + 24, r);
            Inputs in = make_inputs(4, r);
            set_positions(in, 126, 4, false);
            Cache c0 = clone_cache(base), c1 = clone_cache(base);
            const auto o0 = run_call(c0, in, 0, false, 4);
            const auto o1 = run_call(c1, in, 4, false, 4);
            check(cache_diff(c0, c1) == 0 && diff_count(o0, o1) == 0,
                  (tag + "A3b valid_columns absent == valid_columns = W (cache + output byte-identical)").c_str());
            free_cache(c0); free_cache(c1); free_cache(base);
        }
    }

    for (Kv kind : {Kv::I4, Kv::I8, Kv::BF16}) {
        Tally a4a, a4d;
        for (int base_pos : {61, 126}) {
            Cache base = make_cache(kind, base_pos + 32, r);
            for (int V : {9, 10, 11}) {
                run_case(a4a, base, 12, V, base_pos, true, true, 4, r);
                run_case(a4d, base, 12, V, base_pos, false, true, 2, r);
            }
            free_cache(base);
        }
        std::printf("[%s] A4 wide W=12: aliased %zu runs cache!=ref %zu out!=ref %zu | dump %zu runs cache!=ref %zu\n", kv_name(kind),
                    a4a.cases, a4a.cache_bad, a4a.out_bad, a4d.cases, a4d.cache_bad);
        const std::string tag = std::string("[") + kv_name(kind) + "] ";
        check(a4a.cache_bad == 0 && a4a.out_bad == 0 && a4a.repeat_bad == 0,
              (tag + "A4 wide aliased: the mask uses the GLOBAL column index (boundary inside the second chunk)").c_str());
        check(a4d.cache_bad == 0, (tag + "A4 wide dump slots: padded slots untouched across the chunk boundary").c_str());
    }

#ifndef CELL_PRE_FIX
    std::printf("falsifiers:\n");
    for (Kv kind : {Kv::I4, Kv::I8, Kv::BF16}) {
        const int W = 4, V = 3, base_pos = 126;
        Cache base = make_cache(kind, base_pos + 24, r);
        Inputs in = make_inputs(W, r);
        set_positions(in, base_pos, V, false);
        Cache ref = clone_cache(base);
        run_call(ref, prefix(in, V), 0, false, V);
        auto exact = [&](int valid_value, std::size_t& diff_out) {
            Cache c = clone_cache(base);
            DevIn d(in);
            std::int32_t* dv = dev_upload(std::vector<std::int32_t>(1, valid_value));
            direct_append(c, d, W, valid_value < 0 ? nullptr : dv);
            diff_out = cache_diff(c, ref);
            dfree(dv);
            free_cache(c);
        };
        std::size_t d_exact = 0, d_under = 0, d_over = 0, d_none = 0;
        exact(V, d_exact);
        exact(V + 1, d_under);
        exact(V - 1, d_over);
        exact(-1, d_none);
        std::printf("  [%s] direct append vs reference: valid=V -> %zu bytes differ | V+1 -> %zu | V-1 -> %zu | unmasked -> %zu\n",
                    kv_name(kind), d_exact, d_under, d_over, d_none);
        const std::string tag = std::string("[") + kv_name(kind) + "] ";
        check(d_exact == 0, (tag + "F0 the direct append at the exact boundary equals the wrapper's append (the probe is the shipped kernel)").c_str());
        check(d_none != 0, (tag + "F1 the comparator sees an UNMASKED append of the padded columns (the pre-fix behaviour)").c_str());
        check(d_under != 0, (tag + "F2 the comparator sees an under-masked boundary (valid + 1)").c_str());
        check(d_over != 0, (tag + "F3 the comparator sees an over-masked boundary (valid - 1: last valid column skipped)").c_str());
        free_cache(ref); free_cache(base);
    }
#endif
    return finish();
}
