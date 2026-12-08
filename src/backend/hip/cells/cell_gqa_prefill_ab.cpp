#ifndef K14_PRE_CAPTURE
#define STARLIGHT_GQA_PREFILL_MUTANT 1
#endif
#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {

struct Cache {
    void *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
    int phys_pages = 0, logical_pages = 0;
    std::int32_t* bt = nullptr;
};

struct Poison {
    bool value_plane;
    int key, head, group;
    std::uint16_t bits;
};
const std::vector<Poison> kSparsePoison = {
    {true, 945, 0, 0, 0x7C00},
    {true, 955, 1, 1, 0x7E01},
    {true, 965, 2, 2, 0xFC00},
    {false, 975, 3, 3, 0x7E01},
    {false, 985, 0, 0, 0x7C00},
    {false, 990, 1, 1, 0xFC00},
};

template <int kMode>
Cache make_cache(int window, Rng& r, bool poison_scales = false, const std::vector<Poison>* sparse = nullptr) {
    Cache c;
    c.logical_pages = (window + PAGE - 1) / PAGE;
    c.phys_pages = c.logical_pages + 3;
    const std::size_t plane = std::size_t(c.phys_pages) * PAGE * HD * kKvHeads;
    const std::size_t sc_n = std::size_t(c.phys_pages) * PAGE * kQuantGroups * kKvHeads;
    if (kMode == 0) {
        std::vector<std::uint16_t> v(plane);
        for (auto& x : v) { x = f32_to_bf16(r.pm1() * 1.5f); }
        c.kq = dev_upload(v);
        for (auto& x : v) { x = f32_to_bf16(r.pm1() * 1.5f); }
        c.vq = dev_upload(v);
    } else {
        std::vector<std::uint8_t> codes(kMode == 2 ? plane / 2 : plane);
        for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
        c.kq = dev_upload(codes);
        for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
        c.vq = dev_upload(codes);
        std::vector<__half> sc(sc_n);
        auto fill = [&](std::vector<__half>& h) {
            std::size_t idx = 0;
            for (auto& x : h) {
                float s = 0.004f + 0.002f * r.uni();
                if ((r.next() % 37) == 0) { s *= 12.0f; }
                x = __float2half(s);
                if (poison_scales) {
                    std::uint16_t bits = 0;
                    if (idx % 97 == 5) { bits = 0x7C00; }
                    else if (idx % 131 == 7) { bits = 0x7E01; }
                    else if (idx % 173 == 11) { bits = 0xFC00; }
                    if (bits != 0) { std::memcpy(&x, &bits, sizeof(bits)); }
                }
                ++idx;
            }
        };
        auto apply_sparse = [&](bool value_plane) {
            if (sparse == nullptr) { return; }
            for (const Poison& p : *sparse) {
                if (p.value_plane != value_plane) { continue; }
                const int phys = ((p.key / PAGE) * 7 + 3) % c.phys_pages;
                const std::size_t idx = static_cast<std::size_t>(p.group) +
                    static_cast<std::size_t>(kQuantGroups) *
                        (static_cast<std::size_t>(p.key % PAGE) +
                         static_cast<std::size_t>(PAGE) * (static_cast<std::size_t>(p.head) + static_cast<std::size_t>(kKvHeads) * phys));
                std::memcpy(&sc[idx], &p.bits, sizeof(p.bits));
            }
        };
        fill(sc);
        apply_sparse(false);
        c.ks = dev_upload(sc);
        fill(sc);
        apply_sparse(true);
        c.vs = dev_upload(sc);
    }
    std::vector<std::int32_t> bt(c.logical_pages);
    for (int i = 0; i < c.logical_pages; ++i) { bt[i] = (i * 7 + 3) % c.phys_pages; }
    c.bt = dev_upload(bt);
    return c;
}
void free_cache(Cache& c) { dfree(c.kq); dfree(c.vq); dfree(c.ks); dfree(c.vs); dfree(c.bt); }

struct Out {
    std::vector<std::uint16_t> out;
    std::vector<float> acc, ml;
};

template <int kMode, typename K>
Out run_kernel(K kernel, const Cache& c, const std::uint16_t* d_q, const std::int32_t* d_pos, const std::int32_t* d_tr,
               int tokens_total, int column_begin, int width, int n_split, float scale, int grid_multiplier = 1) {
    const std::size_t out_n = std::size_t(tokens_total) * kQHeads * HD;
    const std::size_t acc_n = std::size_t(n_split) * width * kQHeads * HD;
    const std::size_t ml_n = std::size_t(n_split) * width * kQHeads * 2;
    std::uint16_t* d_out = nullptr;
    float *d_acc = nullptr, *d_ml = nullptr;
    CELL_HIP(hipMalloc(&d_out, out_n * 2));
    CELL_HIP(hipMemset(d_out, 0xA5, out_n * 2));
    if (n_split > 1) {
        CELL_HIP(hipMalloc(&d_acc, acc_n * 4));
        CELL_HIP(hipMalloc(&d_ml, ml_n * 4));
        CELL_HIP(hipMemset(d_acc, 0xA5, acc_n * 4));
        CELL_HIP(hipMemset(d_ml, 0xA5, ml_n * 4));
    }
    const dim3 grid(static_cast<unsigned>((width + 15) / 16), static_cast<unsigned>(4 * grid_multiplier),
                    static_cast<unsigned>(n_split));
    hipLaunchKernelGGL(kernel, grid, dim3(256), 0, 0, d_q, d_pos, d_tr, c.bt, c.logical_pages,
                       static_cast<const void*>(c.kq), static_cast<const void*>(c.vq), c.ks, c.vs, 24, 4, scale, d_out,
                       tokens_total, column_begin, width, n_split, d_acc, d_ml);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    Out o;
    o.out = dev_download(d_out, out_n);
    if (n_split > 1) {
        o.acc = dev_download(d_acc, acc_n);
        o.ml = dev_download(d_ml, ml_n);
    }
    dfree(d_out); dfree(d_acc); dfree(d_ml);
    return o;
}

std::size_t diff_out(const Out& a, const Out& b) {
    return diff_count(a.out, b.out) + diff_count(a.acc, b.acc) + diff_count(a.ml, b.ml);
}

template <typename T>
std::uint32_t f32_bits_of(const T& v) {
    if constexpr (sizeof(T) == 2) {
        std::uint16_t u;
        std::memcpy(&u, &v, 2);
        return static_cast<std::uint32_t>(u) << 16;
    } else {
        std::uint32_t u;
        std::memcpy(&u, &v, 4);
        return u;
    }
}
int value_class(std::uint32_t b) {
    if (((b >> 23) & 0xffu) != 0xffu) { return 0; }
    if ((b & 0x7fffffu) != 0u) { return 3; }
    return (b >> 31) ? 2 : 1;
}
template <typename T>
void explain_buffer(const char* what, const std::vector<T>& a, const std::vector<T>& b, std::size_t (&hist)[4][4]) {
    if (a.size() != b.size()) {
        std::printf("      %s: SIZE differs (%zu vs %zu)\n", what, a.size(), b.size());
        return;
    }
    std::size_t n = 0;
    int shown = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) == 0) { continue; }
        ++n;
        const std::uint32_t xa = f32_bits_of(a[i]), xb = f32_bits_of(b[i]);
        ++hist[value_class(xa)][value_class(xb)];
        if (shown < 4) {
            ++shown;
            std::printf("      %s[%zu]: legacy 0x%08x vs kernel 0x%08x\n", what, i, xa, xb);
        }
    }
    if (n != 0) { std::printf("      %s: %zu differing of %zu\n", what, n, a.size()); }
}
template <typename T>
std::size_t diff_count_nan_canon(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) { return a.size() + b.size(); }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) == 0) { continue; }
        if (value_class(f32_bits_of(a[i])) == 3 && value_class(f32_bits_of(b[i])) == 3) { continue; }
        ++n;
    }
    return n;
}
std::size_t diff_out_nan_canon(const Out& a, const Out& b) {
    return diff_count_nan_canon(a.out, b.out) + diff_count_nan_canon(a.acc, b.acc) + diff_count_nan_canon(a.ml, b.ml);
}
template <typename T>
std::uint64_t fold_hash_nan_canon_buffer(std::uint64_t h, const std::vector<T>& v) {
    for (const T& x : v) {
        T canon = x;
        if (value_class(f32_bits_of(x)) == 3) {
            if constexpr (sizeof(T) == 2) { canon = static_cast<T>(0x7fc0); }
            else { const std::uint32_t q = 0x7fc00000u; std::memcpy(&canon, &q, 4); }
        }
        const auto* b = reinterpret_cast<const unsigned char*>(&canon);
        for (std::size_t i = 0; i < sizeof(T); ++i) { h = (h ^ b[i]) * 1099511628211ull; }
    }
    return h;
}
std::uint64_t fold_hash_nan_canon(std::uint64_t h, const Out& o) {
    h = fold_hash_nan_canon_buffer(h, o.out);
    h = fold_hash_nan_canon_buffer(h, o.acc);
    return fold_hash_nan_canon_buffer(h, o.ml);
}

void explain_diff(const char* name, const Out& a, const Out& b) {
    static const char* const kCls[4] = {"finite", "+Inf", "-Inf", "NaN"};
    std::size_t hist[4][4] = {};
    std::printf("    element-level diff, legacy vs %s:\n", name);
    explain_buffer("out", a.out, b.out, hist);
    explain_buffer("acc", a.acc, b.acc, hist);
    explain_buffer("ml", a.ml, b.ml, hist);
    std::printf("      class moves (legacy -> kernel):");
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (hist[i][j] != 0) { std::printf(" %s->%s %zu;", kCls[i], kCls[j], hist[i][j]); }
        }
    }
    std::printf("\n");
}

std::uint64_t fold_hash(std::uint64_t h, const Out& o) {
    auto eat = [&h](const void* p, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
    };
    eat(o.out.data(), o.out.size() * sizeof(o.out[0]));
    eat(o.acc.data(), o.acc.size() * sizeof(o.acc[0]));
    eat(o.ml.data(), o.ml.size() * sizeof(o.ml[0]));
    return h;
}

#if defined(STARLIGHT_GFX1100)
constexpr std::uint64_t kPinnedSweepHash = 0x2781ea51ed171600ull;
constexpr std::uint64_t kPinnedNonFiniteHash = 0xdd2a0847fd574c07ull;
constexpr std::uint64_t kPinnedLongWindowHash = 0xcbcc1a4939b7a2c1ull;
constexpr std::uint64_t kPinnedSparsePoisonHash = 0xcb460114b06f1504ull;
#else
constexpr std::uint64_t kPinnedSweepHash = 0x2745add574b43ca6ull;
constexpr std::uint64_t kPinnedNonFiniteHash = 0x25b0f5becc35914dull;
constexpr std::uint64_t kPinnedLongWindowHash = 0xc3be3835b8f41aa0ull;
constexpr std::uint64_t kPinnedSparsePoisonHash = 0xd2851c97461d917eull;
#endif

using PrefillKernel = void (*)(const std::uint16_t*, const std::int32_t*, const std::int32_t*, const std::int32_t*, int,
                               const void*, const void*, const __half*, const __half*, int, int, float, std::uint16_t*, int,
                               int, int, int, float*, float*);
struct AbVariant {
    const char* name;
    PrefillKernel fn;
    int grid_multiplier = 1;
};
#ifndef K14_PRE_CAPTURE
const std::vector<AbVariant> kI4Variants = {
    {"swizzled LDS", gqa_prefill_grouped_wmma_kernel_v2<2, true>},
    {"swz + head-major PV", gqa_prefill_grouped_wmma_kernel_v2<2, true, true>},
    {"swz + DPP", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true>},
    {"swz + hm + DPP", gqa_prefill_grouped_wmma_kernel_v2<2, true, true, true>},
    {"swz + hm + DPP + branch-free Q", gqa_prefill_grouped_wmma_kernel_v2<2, true, true, true, true>},
    {"swz + DPP + branch-free Q", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, true>},
    {"swz + DPP + pitch 264", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, true>},
    {"swz + DPP + staging remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, false, true>},
    {"swz + DPP + pitch 264 + remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, true, true>},
    {"swz + DPP + qbf + pitch 264 + remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, true, true, true>},
    {"v3 (served)", gqa_prefill_grouped_wmma_kernel_v3<>},
    {"v3 native gfx11 QK", gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true>},
    {"v3 native gfx11 QK+PV", gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true>},
    {"v3 native gfx11 head-major PV", gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true, true>},
    {"v3 native gfx11 3-head CTA", gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true, false, 3>, 2},
    {"v3 + Q loaded at the top of the block", gqa_prefill_grouped_wmma_kernel_v3<true>},
    {"v3 + balanced 3-pass QK partition", gqa_prefill_grouped_wmma_kernel_v3<false, 1>},
};
#else
const std::vector<AbVariant> kI4Variants = {};
#endif

struct Totals {
    std::size_t cases = 0, bad = 0, nonfinite_out = 0;
    std::uint64_t hash_legacy = 1469598103934665603ull, hash_v2 = 1469598103934665603ull;
    std::vector<std::size_t> bad_var = std::vector<std::size_t>(kI4Variants.size(), 0);
    bool nan_canon = false;
    std::size_t nan_payload_only = 0;
    std::uint64_t chash_legacy = 1469598103934665603ull, chash_v2 = 1469598103934665603ull;
    std::size_t cls[4] = {0, 0, 0, 0};
};

struct Geometry {
    int window, width, n_split, column_begin, variant;
    float scale;
};

template <int kMode>
bool run_case(Totals& t, const Cache& c, Rng& r, const Geometry& g, const char* tag, bool verbose) {
    const int tokens_total = g.column_begin + g.width;
    std::vector<std::uint16_t> q(std::size_t(tokens_total) * kQHeads * HD);
    for (auto& v : q) { v = f32_to_bf16(r.pm1() * 1.5f); }
    std::vector<std::int32_t> pos(tokens_total, 3);
    for (int i = 0; i < g.width; ++i) {
        int p;
        if (g.variant == 1) { p = g.window - 1 - 2 * (g.width - 1 - i); }
        else { p = g.window - g.width + i; }
        pos[g.column_begin + i] = p;
    }
    if (pos[g.column_begin] < 0) { return false; }
    auto* d_q = dev_upload(q);
    auto* d_pos = dev_upload(pos);
    std::vector<std::int32_t> tr(1, 0);
    auto* d_tr = dev_upload(tr);

    const Out a = run_kernel<kMode>(gqa_prefill_grouped_wmma_kernel<kMode>, c, d_q, d_pos, d_tr, tokens_total,
                                    g.column_begin, g.width, g.n_split, g.scale);
#ifdef K14_PRE_CAPTURE
    const Out b = a;
#else
    const Out b = run_kernel<kMode>(gqa_prefill_grouped_wmma_kernel_v2<kMode>, c, d_q, d_pos, d_tr, tokens_total,
                                    g.column_begin, g.width, g.n_split, g.scale);
#endif
    auto differ = [&t](const Out& x, const Out& y) { return t.nan_canon ? diff_out_nan_canon(x, y) : diff_out(x, y); };
    std::size_t bad = differ(a, b);
    t.nan_payload_only += diff_out(a, b) - bad;
    if (bad != 0) {
        std::printf("  %s window=%d width=%d split=%d scale=%g: MISMATCH in the base v2 kernel\n", tag, g.window, g.width, g.n_split,
                    g.scale);
        explain_diff("v2 (K14a base)", a, b);
    }
    std::vector<std::size_t> bad_var(kI4Variants.size(), 0);
#ifndef K14_PRE_CAPTURE
    if constexpr (kMode == 2) {
        for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
            const Out c3 = run_kernel<kMode>(kI4Variants[vi].fn, c, d_q, d_pos, d_tr, tokens_total, g.column_begin, g.width,
                                             g.n_split, g.scale, kI4Variants[vi].grid_multiplier);
            bad_var[vi] = differ(a, c3);
            if (bad_var[vi] != 0 && (vi == 0 || std::strcmp(kI4Variants[vi].name, "v3 (served)") == 0)) {
                std::printf("  %s window=%d width=%d split=%d scale=%g: MISMATCH in variant [%zu] %s\n", tag, g.window, g.width,
                            g.n_split, g.scale, vi, kI4Variants[vi].name);
                explain_diff(kI4Variants[vi].name, a, c3);
            }
        }
    }
#endif
    ++t.cases;
    for (const std::uint16_t v : a.out) { t.nonfinite_out += (v & 0x7F80u) == 0x7F80u; }
    t.bad += bad != 0;
    bool any_bad = bad != 0;
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        t.bad_var[vi] += bad_var[vi] != 0;
        any_bad = any_bad || bad_var[vi] != 0;
    }
    t.hash_legacy = fold_hash(t.hash_legacy, a);
    t.hash_v2 = fold_hash(t.hash_v2, b);
    t.chash_legacy = fold_hash_nan_canon(t.chash_legacy, a);
    t.chash_v2 = fold_hash_nan_canon(t.chash_v2, b);
    if (g.n_split == 1) {
        for (const std::uint16_t v : a.out) { ++t.cls[value_class(static_cast<std::uint32_t>(v) << 16)]; }
    }
    for (const float v : a.acc) { ++t.cls[value_class(f32_bits_of(v))]; }
    for (const float v : a.ml) { ++t.cls[value_class(f32_bits_of(v))]; }
    if (any_bad || verbose) {
        std::printf("  %s window=%d width=%d split=%d colbeg=%d variant=%d scale=%g : v2 %s (%zu)", tag, g.window, g.width,
                    g.n_split, g.column_begin, g.variant, g.scale, bad ? "MISMATCH" : "identical", bad);
        for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
            std::printf(", [%zu] %s (%zu)", vi, bad_var[vi] ? "MISMATCH" : "identical", bad_var[vi]);
        }
        if (t.nan_canon) { std::printf("  [NaN payload/sign-only raw differences, v2: %zu]", diff_out(a, b) - bad); }
        std::printf("\n");
    }
    dfree(d_q); dfree(d_pos); dfree(d_tr);
    return true;
}

}

int main() {
    Rng r(0x14b17ull);
    Totals t;
    std::printf("A/B sweep (legacy vs v2 prefill kernels, byte-for-byte):\n");

    const int windows[] = {70, 200, 1000, 4097, 10000};
    const int widths[] = {1, 15, 17, 64, 100};
    const int splits[] = {1, 3, 4};
    const float scales[] = {0.0625f, 2.0f};
    for (int window : windows) {
        Cache c = make_cache<2>(window, r);
        std::size_t before = t.cases;
        for (int width : widths) {
            if (width > window) { continue; }
            for (int n_split : splits) {
                for (float scale : scales) {
                    for (int variant = 0; variant < 3; ++variant) {
                        Geometry g{window, width, n_split, variant == 2 ? 17 : 0, variant, scale};
                        if (variant == 1 && window < 2 * width) { continue; }
                        run_case<2>(t, c, r, g, "I4", false);
                    }
                }
            }
        }
        std::printf("I4 window=%-6d cases=%zu\n", window, t.cases - before);
        free_cache(c);
    }
    {
        Cache c = make_cache<2>(10000, r);
        for (int n_split : {1, 4}) {
            for (float scale : scales) {
                Geometry g{10000, 1024, n_split, 0, 0, scale};
                run_case<2>(t, c, r, g, "I4-served", true);
            }
        }
        free_cache(c);
    }
    {
        Cache c8 = make_cache<1>(4097, r);
        Cache c0 = make_cache<0>(4097, r);
        for (int width : {17, 100}) {
            for (int n_split : {1, 4}) {
                for (float scale : scales) {
                    Geometry g{4097, width, n_split, 0, 0, scale};
                    run_case<1>(t, c8, r, g, "I8", false);
                    run_case<0>(t, c0, r, g, "BF16", false);
                }
            }
        }
        free_cache(c8);
        free_cache(c0);
    }
    Totals tn;
    tn.nan_canon = true;
    {
        Cache cp = make_cache<2>(1000, r, true);
        for (int n_split : {1, 4}) {
            for (float scale : scales) {
                Geometry g{1000, 64, n_split, 0, 0, scale};
                run_case<2>(tn, cp, r, g, "I4-nonfinite-scale", true);
            }
        }
        free_cache(cp);
    }
    Totals tl;
    for (int window : {40960, 81920}) {
        Cache cl = make_cache<2>(window, r);
        for (int n_split : {1, 4}) {
            Geometry g{window, 1024, n_split, 0, 0, 2.0f};
            run_case<2>(tl, cl, r, g, "I4-long-window", true);
        }
        free_cache(cl);
    }
    Totals ts;
    {
        Cache cs = make_cache<2>(1000, r, false, &kSparsePoison);
        for (int n_split : {1, 4}) {
            for (float scale : scales) {
                Geometry g{1000, 64, n_split, 0, 0, scale};
                run_case<2>(ts, cs, r, g, "I4-sparse-poison", true);
            }
        }
        free_cache(cs);
    }
    std::printf("A/B total: %zu cases, %zu mismatching (v2)", t.cases, t.bad);
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        std::printf(", %zu (%s)", t.bad_var[vi], kI4Variants[vi].name);
    }
    std::printf("\n");
    check(t.cases >= 400, "sweep covers >= 400 cases");
    check(t.bad == 0, "v2 == legacy byte-for-byte on every case (out / fp32 partials)");
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        char what[160];
        std::snprintf(what, sizeof(what), "%s v2 == legacy byte-for-byte on every I4 case", kI4Variants[vi].name);
        check(t.bad_var[vi] == 0, what);
    }
    check(t.hash_legacy == t.hash_v2, "FNV hash of the v2 result stream == legacy result stream");
    std::printf("legacy sweep hash = 0x%016llx   v2 sweep hash = 0x%016llx\n",
                static_cast<unsigned long long>(t.hash_legacy), static_cast<unsigned long long>(t.hash_v2));
    if (kPinnedSweepHash != 0) {
        check(t.hash_legacy == kPinnedSweepHash, "legacy sweep hash == the PRE-K14 pinned golden");
    } else {
        std::printf("  [info] golden not pinned yet\n");
    }
    std::printf("non-finite-scale cases: %zu, %zu mismatching (v2), legacy outputs with Inf/NaN: %zu", tn.cases, tn.bad, tn.nonfinite_out);
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        std::printf(", %zu (%s)", tn.bad_var[vi], kI4Variants[vi].name);
    }
    std::printf("\n");
    check(tn.cases == 4, "non-finite-scale sweep ran its 4 cases");
    check(tn.nonfinite_out > 0, "non-finite scales reached the kernel (the legacy result carries Inf/NaN: the cold generic arm ran)");
    std::printf("non-finite stream, legacy result census (elements the kernels wrote): finite %zu, +Inf %zu, -Inf %zu, NaN %zu;"
                " NaN payload/sign-only raw differences waved through (base v2): %zu\n",
                tn.cls[0], tn.cls[1], tn.cls[2], tn.cls[3], tn.nan_payload_only);
    check(tn.cls[3] > 0, "non-finite stream: the legacy results carry NaN (the poisoned-scale arm really ran)");
    check(tn.bad == 0, "non-finite scales: v2 == legacy (bit-identical, or NaN in both: payload/sign unspecified)");
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        char what[160];
        std::snprintf(what, sizeof(what), "non-finite scales: %s == legacy (bit-identical, or NaN in both)", kI4Variants[vi].name);
        check(tn.bad_var[vi] == 0, what);
    }
    check(tn.chash_legacy == tn.chash_v2, "non-finite scales: NaN-canonical FNV hash of the v2 result stream == legacy result stream");
    std::printf("non-finite legacy hash = 0x%016llx (raw bytes, pinned)   NaN-canonical legacy = 0x%016llx, v2 = 0x%016llx\n",
                static_cast<unsigned long long>(tn.hash_legacy), static_cast<unsigned long long>(tn.chash_legacy),
                static_cast<unsigned long long>(tn.chash_v2));
    if (kPinnedNonFiniteHash != 0) {
        check(tn.hash_legacy == kPinnedNonFiniteHash, "non-finite legacy hash == the PRE-K14 pinned golden");
    } else {
        std::printf("  [info] non-finite golden not pinned yet\n");
    }

    std::printf("sparse-poison cases: %zu, %zu mismatching (v2)", ts.cases, ts.bad);
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        std::printf(", %zu (%s)", ts.bad_var[vi], kI4Variants[vi].name);
    }
    std::printf("\n");
    std::printf("sparse-poison stream, legacy result census (elements the kernels wrote): finite %zu, +Inf %zu, -Inf %zu, NaN %zu\n",
                ts.cls[0], ts.cls[1], ts.cls[2], ts.cls[3]);
    check(ts.cases == 4, "sparse-poison sweep ran its 4 cases (split 1 and 4, two softmax scales)");
    check(ts.cls[0] > 0 && ts.cls[1] > 0 && ts.cls[2] > 0 && ts.cls[3] > 0,
          "sparse-poison stream is not degenerate: the legacy results carry finite, +Inf, -Inf AND NaN elements");
    check(ts.bad == 0, "sparse poison: v2 == legacy byte-for-byte (finite, +Inf, -Inf and NaN payloads alike)");
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        char what[160];
        std::snprintf(what, sizeof(what), "sparse poison: %s == legacy byte-for-byte", kI4Variants[vi].name);
        check(ts.bad_var[vi] == 0, what);
    }
    check(ts.hash_legacy == ts.hash_v2, "sparse poison: FNV hash of the v2 result stream == legacy result stream (raw bytes)");
    std::printf("sparse-poison legacy hash = 0x%016llx   v2 hash = 0x%016llx\n", static_cast<unsigned long long>(ts.hash_legacy),
                static_cast<unsigned long long>(ts.hash_v2));
    if (kPinnedSparsePoisonHash != 0) {
        check(ts.hash_legacy == kPinnedSparsePoisonHash, "sparse-poison legacy hash == the PRE-K14 pinned golden");
    } else {
        std::printf("  [info] sparse-poison golden not pinned yet\n");
    }

    std::printf("long-window cases: %zu, %zu mismatching (v2)", tl.cases, tl.bad);
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        std::printf(", %zu (%s)", tl.bad_var[vi], kI4Variants[vi].name);
    }
    std::printf("\n");
    check(tl.cases == 4, "long-window sweep ran its 4 cases (windows 40960 / 81920, split 1 and 4)");
    check(tl.bad == 0, "long windows: v2 == legacy byte-for-byte");
    for (std::size_t vi = 0; vi < kI4Variants.size(); ++vi) {
        char what[160];
        std::snprintf(what, sizeof(what), "long windows: %s == legacy byte-for-byte", kI4Variants[vi].name);
        check(tl.bad_var[vi] == 0, what);
    }
    check(tl.hash_legacy == tl.hash_v2, "long windows: FNV hash of the v2 result stream == legacy result stream");
    std::printf("long-window legacy hash = 0x%016llx\n", static_cast<unsigned long long>(tl.hash_legacy));
    if (kPinnedLongWindowHash != 0) {
        check(tl.hash_legacy == kPinnedLongWindowHash, "long-window legacy hash == the PRE-K14 pinned golden");
    } else {
        std::printf("  [info] long-window golden not pinned yet\n");
    }

#ifdef K14_PRE_CAPTURE
    std::printf("K14_PRE_CAPTURE: legacy sweep hash above is the PRE-K14 golden (falsifiers compiled out)\n");
    return finish();
#else
    std::printf("falsifiers (each must be SEEN):\n");
    {
        Cache c = make_cache<2>(4097, r);
        const int width = 100;
        std::vector<std::uint16_t> q(std::size_t(width) * kQHeads * HD);
        for (auto& v : q) { v = f32_to_bf16(r.pm1() * 1.5f); }
        std::vector<std::int32_t> pos(width);
        for (int i = 0; i < width; ++i) { pos[i] = 4097 - width + i; }
        std::vector<std::int32_t> pos_shift(width);
        for (int i = 0; i < width; ++i) { pos_shift[i] = 4096 - width + i; }
        std::vector<std::int32_t> tr(1, 0);
        auto* d_q = dev_upload(q);
        auto* d_pos = dev_upload(pos);
        auto* d_pos_shift = dev_upload(pos_shift);
        auto* d_tr = dev_upload(tr);
        const Out legacy = run_kernel<2>(gqa_prefill_grouped_wmma_kernel<2>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        const Out v2 = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, v2) == 0, "baseline cell (mutant 0): v2 == legacy");
        const Out swz = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2, true>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, swz) == 0, "baseline cell (mutant 0): swizzled v2 == legacy");

        Out flipped = v2;
        flipped.out[12345] ^= 0x0001;
        check(diff_out(legacy, flipped) == 1, "W1: one flipped bit in a downloaded result is seen as exactly 1 differing element");

        const Out v2_scale = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f * 1.0016f);
        check(diff_out(legacy, v2_scale) > 0, "W2: v2 with a perturbed score scale differs from legacy");

        const Out v2_shift = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2>, c, d_q, d_pos_shift, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, v2_shift) > 0, "W3: v2 on a window shifted by one key differs from legacy on the unshifted window");

        for (int variant = 0; variant < 3; ++variant) {
            for (int mut = 1; mut <= 5; ++mut) {
                if (variant == 1 && mut > 3) { continue; }
                CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_prefill_mutant), &mut, sizeof(int)));
                const Out m = variant == 0
                    ? run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2, true>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f)
                    : variant == 1
                    ? run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f)
                    : run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v3<>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
                const std::size_t d = diff_out(legacy, m);
                const char* vname = variant == 0 ? "bpermute" : variant == 1 ? "DPP" : "v3";
                std::printf("  %s mutant %d: %zu of %zu output elements differ from legacy\n", vname, mut, d, m.out.size());
                char what[200];
                std::snprintf(what, sizeof(what), "M%d (%s softmax): %s must go RED", mut, vname,
                              mut == 1 ? "in-lane sum order reversed" :
                              mut == 2 ? "lane-local partial sums combined across lanes" :
                              mut == 3 ? "truncating bf16 instead of RNE" :
                              mut == 4 ? "probability-row chunk swizzle with the wrong mask" :
                                         "V^T fragment read from the neighbouring row");
                check(d > 0, what);
            }
        }
        const int zero = 0;
        CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_prefill_mutant), &zero, sizeof(int)));
        const Out back = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2, true>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, back) == 0, "mutant selector back to 0: served kernel == legacy again (the hook leaves no residue)");
        const Out back_dpp = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, back_dpp) == 0, "mutant selector back to 0: DPP kernel == legacy again");
        const Out back_v3 = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v3<>, c, d_q, d_pos, d_tr, width, 0, width, 4, 2.0f);
        check(diff_out(legacy, back_v3) == 0, "mutant selector back to 0: v3 kernel == legacy again");
        dfree(d_q); dfree(d_pos); dfree(d_pos_shift); dfree(d_tr);
        free_cache(c);
    }
    {
        const std::uint64_t kSeed = 0x5ba45eull;
        std::vector<std::uint16_t> q(std::size_t(64) * kQHeads * HD);
        Rng rq(0x71ull);
        for (auto& v : q) { v = f32_to_bf16(rq.pm1() * 1.5f); }
        std::vector<std::int32_t> pos(64);
        for (int i = 0; i < 64; ++i) { pos[i] = 1000 - 64 + i; }
        std::vector<std::int32_t> tr(1, 0);
        auto* d_q = dev_upload(q);
        auto* d_pos = dev_upload(pos);
        auto* d_tr = dev_upload(tr);
        Rng r0(kSeed);
        Cache c0 = make_cache<2>(1000, r0, false, &kSparsePoison);
        const Out legacy = run_kernel<2>(gqa_prefill_grouped_wmma_kernel<2>, c0, d_q, d_pos, d_tr, 64, 0, 64, 4, 0.0625f);
        const Out v3_intact = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v3<>, c0, d_q, d_pos, d_tr, 64, 0, 64, 4, 0.0625f);
        check(diff_out(legacy, v3_intact) == 0, "S0: baseline (no replaced scale): v3 == legacy byte-for-byte on the sparse-poison cache");
        struct Sub { std::size_t idx; std::uint16_t bits; const char* what; };
        const Sub subs[] = {
            {0, 0x7BFF, "V +Inf read as the finite 65504"},
            {1, 0x0000, "V NaN read as a zero scale"},
            {2, 0x7C00, "V -Inf read as +Inf (sign of the Inf lost)"},
            {3, 0x0000, "K NaN read as a zero scale"},
            {4, 0x7BFF, "K +Inf read as the finite 65504"},
        };
        int si = 1;
        for (const Sub& sub : subs) {
            std::vector<Poison> pm = kSparsePoison;
            pm[sub.idx].bits = sub.bits;
            Rng r1(kSeed);
            Cache c1 = make_cache<2>(1000, r1, false, &pm);
            const Out v3_mut = run_kernel<2>(gqa_prefill_grouped_wmma_kernel_v3<>, c1, d_q, d_pos, d_tr, 64, 0, 64, 4, 0.0625f);
            const std::size_t d = diff_out(legacy, v3_mut);
            std::printf("  S%d (%s): %zu result elements differ from legacy\n", si, sub.what, d);
            char what[200];
            std::snprintf(what, sizeof(what), "S%d: %s must go RED", si, sub.what);
            check(d > 0, what);
            free_cache(c1);
            ++si;
        }
        dfree(d_q); dfree(d_pos); dfree(d_tr);
        free_cache(c0);
    }
    {
        auto fbits = [](std::uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
        Out x;
        x.out = {0x3f80, 0x7fc0, 0x7f80, 0xff80};
        x.acc = {1.0f, fbits(0xffc00000u), fbits(0x7f800000u), fbits(0xff800000u), 0.5f};
        x.ml = {fbits(0x7fc01234u), 2.0f};
        auto edited = [&x](auto&& edit) { Out y = x; edit(y); return y; };
        const std::uint64_t seed = 1469598103934665603ull;
        const Out w4 = edited([&](Out& y) { y.acc[1] = fbits(0xffc00a3du); y.ml[0] = fbits(0xffc00000u); y.out[1] = 0xffc1; });
        check(diff_out(x, w4) == 3 && diff_out_nan_canon(x, w4) == 0,
              "W4: NaN payload/sign-only differences (fp32 acc, fp32 ml, bf16 out) are tolerated by the NaN-canonical rule (raw sees all 3)");
        check(fold_hash_nan_canon(seed, x) == fold_hash_nan_canon(seed, w4) && fold_hash(seed, x) != fold_hash(seed, w4),
              "W4b: the NaN-canonical hash ignores payload/sign, the raw hash does not");
        const Out w5 = edited([&](Out& y) { y.acc[1] = 1.0f; });
        check(diff_out_nan_canon(x, w5) == 1, "W5: NaN -> finite is a mismatch");
        const Out w6 = edited([&](Out& y) { y.acc[0] = fbits(0x7fc00000u); });
        check(diff_out_nan_canon(x, w6) == 1, "W6: finite -> NaN is a mismatch");
        const Out w7 = edited([&](Out& y) { y.acc[2] = fbits(0xff800000u); });
        check(diff_out_nan_canon(x, w7) == 1, "W7: +Inf -> -Inf is a mismatch");
        const Out w8 = edited([&](Out& y) { y.acc[2] = fbits(0x7fc00000u); y.acc[1] = fbits(0x7f800000u); });
        check(diff_out_nan_canon(x, w8) == 2, "W8: +Inf <-> NaN is a mismatch in both directions");
        const Out w9 = edited([&](Out& y) { y.acc[4] = fbits(0x3f000001u); y.out[0] ^= 1; });
        check(diff_out_nan_canon(x, w9) == 2, "W9: a one-bit change of a finite element (fp32 or bf16) is a mismatch");
        const Out w10 = edited([&](Out& y) { y.out[2] = 0x7fc0; y.out[1] = 0x7f80; });
        check(diff_out_nan_canon(x, w10) == 2, "W10: bf16 +Inf <-> NaN is a mismatch in both directions");
        check(fold_hash_nan_canon(seed, x) != fold_hash_nan_canon(seed, w5) && fold_hash_nan_canon(seed, x) != fold_hash_nan_canon(seed, w8) &&
              fold_hash_nan_canon(seed, x) != fold_hash_nan_canon(seed, w9),
              "W11: the NaN-canonical hash still sees NaN <-> finite, Inf <-> NaN and a finite bit flip");
    }
    return finish();
#endif
}
