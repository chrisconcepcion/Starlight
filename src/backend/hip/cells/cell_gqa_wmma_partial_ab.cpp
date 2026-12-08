#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdlib>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {

struct Cache {
    std::uint8_t *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
    int phys_pages = 0, logical_pages = 0;
    std::int32_t* bt = nullptr;
};

Cache make_cache(int window, Rng& r, bool outlier_scales) {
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
            if (outlier_scales && (r.next() % 37) == 0) { s *= 12.0f; }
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

struct Out {
    std::vector<std::uint16_t> acc;
    std::vector<float> m, l;
};

template <typename K>
Out run_kernel(K kernel, const Cache& c, const std::uint16_t* d_q, const std::int32_t* d_pos, const std::int32_t* d_tr,
               const std::int32_t* d_valid, int window, int tokens, int splits, float scale) {
    const std::size_t acc_n = std::size_t(HD) * kQHeads * tokens * splits;
    const std::size_t st_n = std::size_t(kQHeads) * tokens * splits;
    std::uint16_t* d_acc = nullptr;
    float *d_m = nullptr, *d_l = nullptr;
    CELL_HIP(hipMalloc(&d_acc, acc_n * 2));
    CELL_HIP(hipMalloc(&d_m, st_n * 4));
    CELL_HIP(hipMalloc(&d_l, st_n * 4));
    CELL_HIP(hipMemset(d_acc, 0xA5, acc_n * 2));
    CELL_HIP(hipMemset(d_m, 0xA5, st_n * 4));
    CELL_HIP(hipMemset(d_l, 0xA5, st_n * 4));
    const dim3 grid(kKvHeads, splits, 1);
    hipLaunchKernelGGL(kernel, grid, dim3(256), 0, 0, d_q, d_pos, d_tr, c.bt, c.logical_pages,
                       static_cast<const void*>(c.kq), static_cast<const void*>(c.vq), c.ks, c.vs, scale, tokens, tokens, 0,
                       c.logical_pages * PAGE, splits, d_valid, d_acc, d_m, d_l, 0, tokens);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    Out o{dev_download(d_acc, acc_n), dev_download(d_m, st_n), dev_download(d_l, st_n)};
    dfree(d_acc); dfree(d_m); dfree(d_l);
    return o;
}

std::size_t diff_out(const Out& a, const Out& b) { return diff_count(a.acc, b.acc) + diff_count(a.m, b.m) + diff_count(a.l, b.l); }

std::uint64_t fold_hash(std::uint64_t h, const Out& o) {
    auto eat = [&h](const void* p, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
    };
    eat(o.acc.data(), o.acc.size() * sizeof(o.acc[0]));
    eat(o.m.data(), o.m.size() * sizeof(o.m[0]));
    eat(o.l.data(), o.l.size() * sizeof(o.l[0]));
    return h;
}
#if defined(STARLIGHT_GFX1100)
constexpr std::uint64_t kPinnedSweepHash = 0x8905134724bf898cull;
#else
constexpr std::uint64_t kPinnedSweepHash = 0x50dee45d5795cdebull;
#endif

}

int main() {
    auto legacy = gqa_small_t_partial_wmma_kernel<2>;
    auto v2 = gqa_small_t_partial_wmma_kernel_v2<2>;
    Rng r(0x9a0e5eedull);
    std::size_t total_cases = 0, total_bad = 0;
    std::uint64_t sweep_hash_v2 = 1469598103934665603ull, sweep_hash_legacy = 1469598103934665603ull;
    std::printf("A/B sweep (legacy vs v2 partials, byte-for-byte):\n");

    const int windows[] = {70, 200, 1000, 4097, 4500, 10000, 12347, 40000};
    for (int window : windows) {
        Cache c = make_cache(window, r, true);
        const int splits = std::min(64, std::max(4, (window + 63) / 64));
        for (int tokens = 1; tokens <= 4; ++tokens) {
            std::vector<std::uint16_t> q(std::size_t(HD) * kQHeads * tokens);
            for (auto& v : q) { v = f32_to_bf16(r.pm1() * 1.5f); }
            auto* d_q = dev_upload(q);
            std::vector<std::int32_t> tr(1, 0);
            auto* d_tr = dev_upload(tr);
            for (int gap = 0; gap < 2; ++gap) {
                std::vector<std::int32_t> pos(tokens);
                for (int t = 0; t < tokens; ++t) { pos[t] = window - 1 - (tokens - 1 - t) * (gap ? 3 : 1); }
                if (pos[0] < 0) { continue; }
                auto* d_pos = dev_upload(pos);
                for (int vc = 0; vc < 2; ++vc) {
                    std::vector<std::int32_t> valid(1, vc ? std::max(1, tokens - 1) : tokens);
                    auto* d_valid = vc ? dev_upload(valid) : nullptr;
                    for (float scale : {0.0625f, 2.0f}) {
                        Out a = run_kernel(legacy, c, d_q, d_pos, d_tr, d_valid, window, tokens, splits, scale);
                        Out b = run_kernel(v2, c, d_q, d_pos, d_tr, d_valid, window, tokens, splits, scale);
                        const std::size_t bad = diff_out(a, b);
                        sweep_hash_v2 = fold_hash(sweep_hash_v2, b);
                        sweep_hash_legacy = fold_hash(sweep_hash_legacy, a);
                        ++total_cases;
                        if (bad != 0) {
                            ++total_bad;
                            std::printf("  DIFF window=%d T=%d gap=%d valid=%d scale=%g : %zu elems\n", window, tokens, gap, vc, scale, bad);
                        }
                    }
                    if (d_valid != nullptr) { dfree(d_valid); }
                }
                dfree(d_pos);
            }
            dfree(d_q); dfree(d_tr);
        }
        std::printf("  window=%-6d done (cases so far %zu, bad %zu)\n", window, total_cases, total_bad);
        free_cache(c);
    }
    check(total_bad == 0, "v2 == legacy on every case (acc, m, l byte-identical)");
    std::printf("K10-GOLDEN sweep_hash_v2=0x%016llx sweep_hash_legacy=0x%016llx (%zu cases)\n",
                static_cast<unsigned long long>(sweep_hash_v2), static_cast<unsigned long long>(sweep_hash_legacy), total_cases);
    check(sweep_hash_v2 == sweep_hash_legacy, "sweep hash v2 == legacy");
    check(sweep_hash_v2 == kPinnedSweepHash,
          "sweep hash == the value pinned from the pre-K10 binary (a shared-helper change moved the numerics)");

    std::printf("witnesses:\n");
    {
        const int window = 4097, tokens = 4, splits = 64;
        Cache c = make_cache(window, r, true);
        std::vector<std::uint16_t> q(std::size_t(HD) * kQHeads * tokens);
        for (auto& v : q) { v = f32_to_bf16(r.pm1() * 1.5f); }
        auto* d_q = dev_upload(q);
        std::vector<std::int32_t> tr(1, 0), pos(tokens);
        for (int t = 0; t < tokens; ++t) { pos[t] = window - tokens + t; }
        auto* d_tr = dev_upload(tr);
        auto* d_pos = dev_upload(pos);
        Out a = run_kernel(legacy, c, d_q, d_pos, d_tr, nullptr, window, tokens, splits, 0.0625f);
        Out b = run_kernel(v2, c, d_q, d_pos, d_tr, nullptr, window, tokens, splits, 0.0625f);
        check(diff_out(a, b) == 0, "W0 baseline pair identical");
        Out flip = b;
        std::uint32_t bits;
        std::memcpy(&bits, &flip.l[17], 4);
        bits ^= 1u;
        std::memcpy(&flip.l[17], &bits, 4);
        check(diff_out(a, flip) == 1, "W1 comparator sees ONE flipped mantissa bit in partial_l");
        Out pert = run_kernel(v2, c, d_q, d_pos, d_tr, nullptr, window, tokens, splits, 0.0626f);
        check(diff_out(a, pert) > 0, "W2 perturbed score scale (0.0626) differs from legacy");
        std::vector<std::int32_t> pos2 = pos;
        for (auto& p : pos2) { p -= 1; }
        auto* d_pos2 = dev_upload(pos2);
        Out shifted = run_kernel(v2, c, d_q, d_pos2, d_tr, nullptr, window, tokens, splits, 0.0625f);
        check(diff_out(a, shifted) > 0, "W3 window shifted by one key differs from legacy");
        {
            const std::uint64_t seed = 1469598103934665603ull;
            check(fold_hash(seed, b) != fold_hash(seed, flip), "W4 sweep hash sees ONE flipped bit in one partial");
            check(fold_hash(seed, b) == fold_hash(seed, b), "W4 sweep hash is deterministic on identical partials");
        }
        dfree(d_pos2); dfree(d_pos); dfree(d_tr); dfree(d_q); free_cache(c);
    }

    std::printf("timing (T=4, 16 layers cycled, ~150 ms warm-up):\n");
    for (int window : {10000, 40000}) {
        const int tokens = 4, splits = 64, kLayers = 16, reps = 160;
        std::vector<Cache> layers;
        for (int i = 0; i < kLayers; ++i) { layers.push_back(make_cache(window, r, false)); }
        std::vector<std::uint16_t> q(std::size_t(HD) * kQHeads * tokens);
        for (auto& v : q) { v = f32_to_bf16(r.pm1()); }
        auto* d_q = dev_upload(q);
        std::vector<std::int32_t> tr(1, 0), pos(tokens);
        for (int t = 0; t < tokens; ++t) { pos[t] = window - tokens + t; }
        auto* d_tr = dev_upload(tr);
        auto* d_pos = dev_upload(pos);
        std::uint16_t* d_acc = nullptr;
        float *d_m = nullptr, *d_l = nullptr;
        CELL_HIP(hipMalloc(&d_acc, std::size_t(HD) * kQHeads * tokens * splits * 2));
        CELL_HIP(hipMalloc(&d_m, std::size_t(kQHeads) * tokens * splits * 4));
        CELL_HIP(hipMalloc(&d_l, std::size_t(kQHeads) * tokens * splits * 4));
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        auto time_it = [&](auto kernel) {
            auto run = [&](int li) {
                const Cache& c = layers[li];
                hipLaunchKernelGGL(kernel, dim3(kKvHeads, splits, 1), dim3(256), 0, 0, d_q, d_pos, d_tr, c.bt, c.logical_pages,
                                   static_cast<const void*>(c.kq), static_cast<const void*>(c.vq), c.ks, c.vs, 0.0625f, tokens,
                                   tokens, 0, c.logical_pages * PAGE, splits, static_cast<const std::int32_t*>(nullptr), d_acc, d_m,
                                   d_l, 0, tokens);
            };
            for (int i = 0; i < 300; ++i) { run(i % kLayers); }
            CELL_HIP(hipDeviceSynchronize());
            CELL_HIP(hipEventRecord(e0));
            for (int i = 0; i < reps; ++i) { run(i % kLayers); }
            CELL_HIP(hipEventRecord(e1));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0;
            CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            return ms * 1e3 / reps;
        };
        const double t_old = time_it(legacy), t_new = time_it(v2), t_old2 = time_it(legacy);
        std::printf("  window=%-6d legacy %7.1f us (re-run %7.1f)   v2 %7.1f us   speedup x%.2f\n", window, t_old, t_old2, t_new,
                    0.5 * (t_old + t_old2) / t_new);
        for (auto& c : layers) { free_cache(c); }
        dfree(d_q); dfree(d_tr); dfree(d_pos); dfree(d_acc); dfree(d_m); dfree(d_l);
    }
    return finish();
}
