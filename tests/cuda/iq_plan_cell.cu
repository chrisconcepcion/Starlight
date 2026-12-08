#include "ops/linear/iq/iq_wide.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace starlight::ops::detail::iq;

namespace {

int g_cases = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        if (g_fail <= 120) { std::printf("  FAIL %s\n", what.c_str()); }
    }
}

int planned_sms(int sms) {
#ifdef STARLIGHT_IQ_PLAN_CELL_BLIND
    (void)sms;
    return kRefSms;
#else
    return sms;
#endif
}

namespace legacy {
constexpr int kWarps = 8;
int default_split(int n, int k) {
    const int row_blocks = ((n >> 4) + kWarps - 1) / kWarps;
    const int nblk       = k >> 8;
    int ks               = (280 + row_blocks - 1) / row_blocks;
    if (ks > nblk / 8) { ks = nblk / 8; }
    if (ks > 8) { ks = 8; }
    return ks < 1 ? 1 : ks;
}
int plan(int ns, int n, int k) {
    if ((n % 16) != 0 || (k % 512) != 0) { return 0; }
    const int tiles = (n >> 4) * ns;
    if (tiles >= 640) { return 1; }
    if (ns != 1) { return 0; }
    if (tiles < 160) { return 0; }
    const int ks = default_split(n, k);
    return ks >= 2 ? ks : 0;
}
struct Shape { int warps, ks; };
Shape mma_shape(int fmt, int ns, int ntiles, int nt) {
    const bool small = ntiles * ns < 512;
    Shape sh{4, 4};
    if (nt >= 4) {
        const int work = ntiles * ns;
        if (work < 1536 || (fmt == kFmtIq3S && ns == 1 && work < 4096)) {
            sh = Shape{4, 4};
        } else {
            sh = Shape{4, 2};
        }
    } else if (fmt == kFmtIq4Xs) {
        sh = small ? Shape{6, 6} : Shape{4, 4};
    } else if (fmt == kFmtIq3S) {
        sh = small ? Shape{4, 4} : Shape{6, 3};
    }
    if (sh.ks > sh.warps) { sh.ks = sh.warps; }
    while (sh.warps % sh.ks != 0) { --sh.ks; }
    return sh;
}
int mma_min_tokens(int fmt) { return fmt == kFmtIq4Xs ? 5 : (fmt == kFmtIq3Xxs ? 3 : 2); }
}

int blocks_of(int n, int ks) { return ks * (((n >> 4) + kWideWarps - 1) / kWideWarps); }

void reference_identity() {
    long mism_plan = 0, mism_split = 0, mism_shape = 0, n_plan = 0, n_shape = 0;
    for (int ns = 1; ns <= 2; ++ns) {
        for (int n = 16; n <= 141312; n += 16) {
            for (int k = 512; k <= 17408; k += 512) {
                ++n_plan;
                if (wide_plan(ns, n, k, kRefSms) != legacy::plan(ns, n, k)) { ++mism_plan; }
            }
        }
    }
    for (int n = 16; n <= 141312; n += 16) {
        for (int k = 512; k <= 17408; k += 512) {
            if (wide_default_split(n, k, kRefSms) != legacy::default_split(n, k)) { ++mism_split; }
        }
    }
    for (int fmt = 0; fmt <= 2; ++fmt) {
        for (int ns = 1; ns <= 2; ++ns) {
            for (int ntiles = 1; ntiles <= 9000; ++ntiles) {
                for (int nt = 1; nt <= 8; nt *= 2) {
                    ++n_shape;
                    const MmaShape a = mma_shape(fmt, ns, ntiles, nt);
                    const legacy::Shape b = legacy::mma_shape(fmt, ns, ntiles, nt);
                    if (a.warps != b.warps || a.ks != b.ks) { ++mism_shape; }
                }
            }
        }
    }
    check(mism_plan == 0, "wide_plan at 70 SMs equals the frozen 5070 Ti plan (" + std::to_string(mism_plan) + " of " + std::to_string(n_plan) + " shapes differ)");
    check(mism_split == 0, "wide_default_split at 70 SMs equals the frozen function (" + std::to_string(mism_split) + " differ)");
    check(mism_shape == 0, "mma_shape (the narrow path's block shapes, not a function of the card) equals the frozen function (" + std::to_string(mism_shape) + " of " + std::to_string(n_shape) + " differ)");
    check(wide_min_tiles(kRefSms) == 640, "wide_min_tiles(70) == 640");
    for (int sms : {70, 71, 76, 84, 96, 128, 170}) {
        for (int fmt = 0; fmt <= 2; ++fmt) {
            for (int fused = 0; fused <= 1; ++fused) {
                check(mma_min_tokens_for(fmt, sms, fused != 0) == legacy::mma_min_tokens(fmt),
                      "mma_min_tokens_for(fmt " + std::to_string(fmt) + ", " + std::to_string(sms) + " SMs, " + (fused ? "fused SwiGLU" : "plain") + ") equals the frozen reference value " + std::to_string(legacy::mma_min_tokens(fmt)));
            }
        }
    }
    check(scale_to_sms(512, kRefSms) == 512 && scale_to_sms(1536, kRefSms) == 1536 && scale_to_sms(4096, kRefSms) == 4096 &&
              scale_to_sms(160, kRefSms) == 160 && scale_to_sms(280, kRefSms) == 280,
          "scale_to_sms is the identity at the reference card");
}

void scaling() {
    const int cards[] = {16, 20, 24, 30, 36, 46, 48, 56, 60, 68, 70, 76, 84, 96, 128, 170};
    int prev_min = 0;
    for (int card : cards) {
        const int s = planned_sms(card);
        const std::string tag = " @" + std::to_string(card) + " SMs";
        const int mt = wide_min_tiles(s);
        check(mt == (640 * card + 35) / 70, "wide_min_tiles = 640 x sms / 70 rounded: got " + std::to_string(mt) + tag);
        check(mt >= prev_min, "wide_min_tiles is monotone in sms" + tag);
        prev_min = mt;
        const double waves = static_cast<double>(mt) / kWideWarps / card;
        check(waves > 1.10 && waves < 1.20, "the wide threshold is about 1.14 waves: " + std::to_string(waves) + tag);
        const int ks_k[] = {17408, 6144, 8704, 3072};
        for (int k : ks_k) {
            const int n        = 5120;
            const int row_blk  = ((n >> 4) + kWideWarps - 1) / kWideWarps;
            const int ks       = wide_default_split(n, k, s);
            const int blocks   = blocks_of(n, ks);
            const int nblk     = k >> 8;
            const bool clamped = ks == nblk / 8 || ks == 8 || ks == 1;
            check(blocks < 4 * card + row_blk, "split target: blocks " + std::to_string(blocks) + " < 4 x sms + one row-block set, K=" + std::to_string(k) + tag);
            if (!clamped) { check(blocks >= 4 * card, "split target: blocks " + std::to_string(blocks) + " >= 4 x sms, K=" + std::to_string(k) + tag); }
            check(wide_ws_bytes(ks, 128, n) <= (std::size_t{24} << 20), "split workspace fits 24 MiB, K=" + std::to_string(k) + tag);
            check(ks >= 1 && ks <= 8 && ks <= (nblk / 8 > 0 ? nblk / 8 : 1), "split count within its bounds, K=" + std::to_string(k) + tag);
        }
        const int tiles_at = card * 8;
        check(wide_plan(1, tiles_at * 16, 5120, s) == 0 || wide_plan(1, tiles_at * 16, 5120, s) >= 2, "one wave of tiles is not plain wide" + tag);
        check(wide_plan(1, (mt)*16, 5120, s) == 1, "exactly the threshold's tiles is plain wide" + tag);
        check(wide_plan(1, (mt - 1) * 16, 5120, s) != 1, "one tile below the threshold is not plain wide" + tag);
        const int m4 = mma_min_tokens_for(kFmtIq4Xs, s), m3 = mma_min_tokens_for(kFmtIq3S, s), mx = mma_min_tokens_for(kFmtIq3Xxs, s);
        const int m4f = mma_min_tokens_for(kFmtIq4Xs, s, true), m3f = mma_min_tokens_for(kFmtIq3S, s, true), mxf = mma_min_tokens_for(kFmtIq3Xxs, s, true);
        check(m4 == (card < kRefSms ? 3 : 5), "plain IQ4_XS matrix window opens at " + std::string(card < kRefSms ? "3" : "5") + " tokens: got " + std::to_string(m4) + tag);
        check(m4f == 5, "fused SwiGLU IQ4_XS matrix window opens at 5 tokens on every card: got " + std::to_string(m4f) + tag);
        check(m3 == 2 && mx == 3, "IQ3_S opens at 2 and IQ3_XXS at 3 tokens on every card: got " + std::to_string(m3) + " / " + std::to_string(mx) + tag);
        check(m3f == 2 && mxf == 3, "fused SwiGLU IQ3_S opens at 2 and IQ3_XXS at 3 tokens on every card: got " + std::to_string(m3f) + " / " + std::to_string(mxf) + tag);
        check(m4 <= legacy::mma_min_tokens(kFmtIq4Xs), "a smaller card never opens the matrix window later than the reference card" + tag);
    }
    check(scale_to_sms(640, 140) == 1280 && scale_to_sms(280, 35) == 140, "scale_to_sms doubles / halves exactly");
}

void anchors() {
    struct Anchor { int card; int ns, n, k; int plan; const char* what; };
    const Anchor a[] = {
        {70, 1, 5120, 17408, 7, "down 5120x17408"},
        {70, 1, 5120, 6144, 3, "out 5120x6144"},
        {70, 1, 14336, 5120, 1, "attention input 14336x5120"},
        {70, 1, 16384, 5120, 1, "GDN input 16384x5120"},
        {70, 2, 17408, 5120, 1, "SwiGLU pair 2 x 17408 x 5120"},
        {70, 1, 141312, 5120, 1, "head 141312x5120"},
        {36, 1, 5120, 17408, 4, "down 5120x17408"},
        {36, 1, 5120, 6144, 3, "out 5120x6144"},
        {36, 1, 14336, 5120, 1, "attention input 14336x5120"},
        {36, 2, 17408, 5120, 1, "SwiGLU pair"},
        {36, 1, 5120, 8704, 4, "down, TP2 half K = 8704"},
        {36, 1, 5120, 3072, 4, "out, TP2 half K = 3072 (12 super-blocks: blocks of 3 super-blocks; the narrow 64-column slices cost 92 us per 128 columns, the wide kernel 71 us)"},
        {84, 1, 5120, 17408, 8, "down 5120x17408"},
        {84, 1, 5120, 6144, 3, "out 5120x6144"},
        {84, 1, 14336, 5120, 1, "attention input 14336x5120"},
        {84, 2, 17408, 5120, 1, "SwiGLU pair"},
    };
    for (const Anchor& x : a) {
        const int got = wide_plan(x.ns, x.n, x.k, planned_sms(x.card));
        check(got == x.plan, std::string(x.what) + " @" + std::to_string(x.card) + " SMs: plan " + std::to_string(got) + ", expected " + std::to_string(x.plan));
    }
    struct Route { int card; int fmt; int t; bool fused; bool matrix; const char* what; };
    const Route r[] = {
        {36, kFmtIq4Xs, 4, false, true, "IQ4_XS plain gate_up (TP2 shard), MTP-3 verify (4 tokens): matrix path (107.3 us in the engine against the GEMV's 122.6 us)"},
        {36, kFmtIq4Xs, 3, false, true, "IQ4_XS plain gate_up, 3 tokens: matrix path"},
        {36, kFmtIq4Xs, 2, false, false, "IQ4_XS plain gate_up, 2 tokens: GEMV (114.0 us against 115.8 us)"},
        {36, kFmtIq4Xs, 1, false, false, "IQ4_XS plain gate_up, 1 token: GEMV"},
        {36, kFmtIq4Xs, 8, false, true, "IQ4_XS plain gate_up, DFlash2 verify (8 tokens): matrix path"},
        {36, kFmtIq4Xs, 4, true, false, "IQ4_XS fused SwiGLU gate_up (TP1), MTP-3 verify (4 tokens): GEMV (228.2 us in the engine, the matrix kernel 229.8 us: a tie, numerics left alone)"},
        {36, kFmtIq4Xs, 3, true, false, "IQ4_XS fused SwiGLU gate_up, 3 tokens: GEMV"},
        {36, kFmtIq4Xs, 5, true, true, "IQ4_XS fused SwiGLU gate_up, 5 tokens: matrix path (the reference crossover)"},
        {36, kFmtIq4Xs, 8, true, true, "IQ4_XS fused SwiGLU gate_up, DFlash2 verify (8 tokens): matrix path"},
        {36, kFmtIq3S, 2, false, true, "IQ3_S, 2 tokens: matrix path"},
        {36, kFmtIq3S, 2, true, true, "IQ3_S fused SwiGLU, 2 tokens: matrix path"},
        {36, kFmtIq3Xxs, 3, false, true, "IQ3_XXS, 3 tokens: matrix path"},
        {36, kFmtIq3Xxs, 3, true, true, "IQ3_XXS fused SwiGLU, 3 tokens: matrix path (202.9 us in the engine)"},
        {36, kFmtIq3Xxs, 2, false, false, "IQ3_XXS, 2 tokens: GEMV (85.4 us against 92.1 us)"},
        {70, kFmtIq4Xs, 4, false, false, "5070 Ti: IQ4_XS gate_up at 4 tokens stays on the GEMV (the frozen crossover)"},
        {70, kFmtIq4Xs, 5, false, true, "5070 Ti: IQ4_XS gate_up at 5 tokens: matrix path"},
        {84, kFmtIq4Xs, 4, false, false, "5080: IQ4_XS gate_up at 4 tokens stays on the GEMV (not measured: the reference rule)"},
    };
    for (const Route& x : r) {
        const bool got = x.t >= mma_min_tokens_for(x.fmt, planned_sms(x.card), x.fused);
        check(got == x.matrix, std::string(x.what) + " @" + std::to_string(x.card) + " SMs: " + (got ? "matrix" : "GEMV") + ", expected " + (x.matrix ? "matrix" : "GEMV"));
    }
    const int ks84 = wide_default_split(5120, 17408, planned_sms(84));
    check(blocks_of(5120, ks84) * 1.0 / 84 >= 3.8, "5080: down runs >= 3.8 waves of blocks (the reference plan: 3.33): " + std::to_string(blocks_of(5120, ks84) * 1.0 / 84));
}

void slab_groups() {
    constexpr std::size_t kCap = std::size_t{48} << 20;
    check(kWideMaxSlabs == 4 && kWideMaxColumns == 128, "kWideMaxSlabs == 4 slabs of kWideMaxColumns == 128");
    bool aligned = true;
    for (int k = 512; k <= 17408; k += 512) {
        aligned &= wide_act_bytes(128, k) % 16 == 0 && wide_act_bytes(64, k) % 16 == 0;
        aligned &= wide_act_bytes(128, k) == static_cast<std::size_t>(k / 32) * 128 * 32 + static_cast<std::size_t>(k / 256) * 128 * 4;
    }
    check(aligned, "wide_act_bytes: 16-byte multiples (every slab starts aligned) and codes + per-256 scales, K = 512..17408");
    long bad = 0, n_cases = 0;
    for (int left = 1; left <= 2200; ++left) {
        for (int max_slabs = 1; max_slabs <= kWideMaxSlabs; ++max_slabs) {
            for (int ks : {1, 2, 3, 4, 7, 8}) {
                for (int n : {5120, 2048, 17408}) {
                    ++n_cases;
                    const int ns = wide_slab_group(left, max_slabs, ks, n, kCap);
                    bool ok = ns >= 1 && ns <= max_slabs;
                    if (left < 2 * kWideMaxColumns) { ok &= ns == 1; }
                    if (left >= kWideMaxColumns) { ok &= ns <= left / kWideMaxColumns; }
                    if (ks == 1 && left >= kWideMaxColumns) { ok &= ns == std::min(max_slabs, left / kWideMaxColumns); }
                    if (ks > 1 && ns > 1) { ok &= static_cast<std::size_t>(ns) * wide_ws_bytes(ks, kWideMaxColumns, n) <= kCap; }
                    if (ks > 1 && left >= kWideMaxColumns && ns < std::min(max_slabs, left / kWideMaxColumns)) {
                        ok &= static_cast<std::size_t>(ns + 1) * wide_ws_bytes(ks, kWideMaxColumns, n) > kCap;
                    }
                    if (!ok) { ++bad; }
                }
            }
        }
    }
    check(bad == 0, "wide_slab_group over left 1..2200 x limit 1..4 x ks x n: full slabs only, within the limit and the workspace (" + std::to_string(bad) + " of " + std::to_string(n_cases) + " violate)");
    struct Fit { int card; int n, k; int slabs; const char* what; };
    const Fit f[] = {
        {36, 5120, 17408, 4, "down 5120x17408 (4 splits, 10.5 MB per slab)"},
        {36, 5120, 6144, 4, "out 5120x6144 (3 splits)"},
        {36, 5120, 8704, 4, "down, TP2 half K = 8704 (4 splits)"},
        {36, 5120, 3072, 4, "out, TP2 half K = 3072 (4 splits)"},
        {70, 5120, 17408, 2, "down 5120x17408 (7 splits, 18.4 MB per slab: two slabs)"},
        {84, 5120, 17408, 2, "down 5120x17408 (8 splits, 21 MB per slab: two slabs)"},
    };
    for (const Fit& x : f) {
        const int ks = wide_plan(1, x.n, x.k, planned_sms(x.card));
        const int got = wide_slab_group(4 * kWideMaxColumns, kWideMaxSlabs, ks, x.n, kCap);
        check(got == x.slabs, std::string(x.what) + " @" + std::to_string(x.card) + " SMs: plan " + std::to_string(ks) + ", " + std::to_string(got) + " slabs per launch, expected " + std::to_string(x.slabs));
    }
    long tiling_bad = 0;
    for (int t = 1; t <= 2200; ++t) {
        for (int max_slabs = 1; max_slabs <= kWideMaxSlabs; ++max_slabs) {
            for (int ks : {1, 4}) {
                int c0 = 0, launches = 0;
                bool ok = true;
                while (c0 < t) {
                    const int tc = std::min(kWideMaxColumns, t - c0);
                    int step = tc;
                    if (tc > 32) {
                        const int ns = tc == kWideMaxColumns ? wide_slab_group(t - c0, max_slabs, ks, 5120, kCap) : 1;
                        ok &= ns >= 1 && (ns == 1 || tc == kWideMaxColumns);
                        step = tc * ns;
                    }
                    ok &= step >= 1 && c0 + step <= t;
                    c0 += step;
                    ++launches;
                }
                ok &= c0 == t;
                if (max_slabs == 1) { ok &= launches == (t + kWideMaxColumns - 1) / kWideMaxColumns; }
                if (!ok) { ++tiling_bad; }
            }
        }
    }
    check(tiling_bad == 0, "the dispatcher's steps tile every chunk of 1..2200 columns exactly once at slab limits 1..4; limit 1 = one launch per 128-column slice (" + std::to_string(tiling_bad) + " chunks violate)");
}

}

int main() {
    std::printf("iq_plan_cell: %s\n",
#ifdef STARLIGHT_IQ_PLAN_CELL_BLIND
                "BLIND arm (every card planned as the 70-SM reference: must go RED on scaling / anchors)"
#else
                "the plans follow the card"
#endif
    );
    for (const char* v : {"STARLIGHT_IQ_WIDE_KS", "STARLIGHT_IQ_WIDE_SPLIT", "STARLIGHT_IQ_WIDE_MIN_TILES", "STARLIGHT_IQ_MMA_WARPS", "STARLIGHT_IQ_MMA_KS"}) {
        check(std::getenv(v) == nullptr, std::string("the tuning override ") + v + " is unset (the cell tests the engine rule)");
    }
    reference_identity();
    scaling();
    anchors();
    slab_groups();
    std::printf("RESULT: %s  (%d checks, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
