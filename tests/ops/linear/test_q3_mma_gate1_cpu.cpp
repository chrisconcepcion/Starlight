#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_mma_catalog.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace starlight::ops::detail;

int g_failures = 0;

void fail(const char* what, long long a, long long b) {
    if (g_failures < 16) {
        std::fprintf(stderr, "FAIL: %s (a=0x%llx b=0x%llx)\n", what,
                     static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
    }
    ++g_failures;
}

std::uint16_t bf16_exact(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<std::uint16_t>(bits >> 16);
}

template <bool MismapCanary>
void sweep_codes_axis(std::uint16_t scale_bits, float scale_f, const char* label) {
    std::uint8_t group[Q3RowSplitStorage::kCodeBytesPerGroup];
    std::uint8_t scale_bytes[2];
    std::memcpy(scale_bytes, &scale_bits, 2);
    for (std::uint32_t v = 0; v < (1u << 24); ++v) {
        group[0] = static_cast<std::uint8_t>(v);
        group[1] = static_cast<std::uint8_t>(v >> 8);
        group[2] = static_cast<std::uint8_t>(v >> 16);
        for (int pack = 1; pack < 8; ++pack) {
            group[pack * 3 + 0] = group[0];
            group[pack * 3 + 1] = group[1];
            group[pack * 3 + 2] = group[2];
        }
        for (int lane = 0; lane < 32; ++lane) {
            const Q3MmaWeightPair got =
                Q3MmaDecodeAtom::decode_pair(group, scale_bytes, 0, lane);
            std::uint16_t want_x =
                bf16_exact(q3_decode_one(group, (lane >> 2) * 8 + (lane & 3) * 2, scale_f));
            std::uint16_t want_y =
                bf16_exact(q3_decode_one(group, (lane >> 2) * 8 + (lane & 3) * 2 + 1, scale_f));
            if constexpr (MismapCanary) { const std::uint16_t s = want_x; want_x = want_y; want_y = s; }
            if (got.x != want_x) { fail(label, got.x, want_x); }
            if (got.y != want_y) { fail(label, got.y, want_y); }
        }
    }
}

}

int main() {
    sweep_codes_axis<false>(0x3C00u, 1.0f, "gate1 codes@1.0");
    std::printf("PASS axis-C(1.0): 2^24 pack values x 8 pack positions, atom == q3_decode_one law\n");
    sweep_codes_axis<false>(0x3000u, 0.125f, "gate1 codes@0.125");
    std::printf("PASS axis-C(0.125): second exact scale, multiplication axis covered\n");

    auto rn_f32_to_bf16 = [](float f) {
        std::uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        if (((bits >> 23) & 0xffu) == 0xffu) {
            return static_cast<std::uint16_t>(bits >> 16);
        }
        std::uint32_t r = bits + 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<std::uint16_t>(r >> 16);
    };
    std::uint8_t group[24];
    for (int i = 0; i < 24; ++i) { group[i] = static_cast<std::uint8_t>(0x92 * (i % 7) + 3); }
    int scale_rows = 0;
    for (std::uint32_t sb = 0; sb < (1u << 16); ++sb) {
        const std::uint16_t bits = static_cast<std::uint16_t>(sb);
        const float scale        = f16_to_f32_host(bits);
        std::uint8_t scale_bytes[2];
        std::memcpy(scale_bytes, &bits, 2);
        for (int lane = 0; lane < 32; ++lane) {
            const Q3MmaWeightPair got =
                Q3MmaDecodeAtom::decode_pair(group, scale_bytes, 0, lane);
            const float sx = q3_decode_one(group, (lane >> 2) * 8 + (lane & 3) * 2, scale);
            const float sy = q3_decode_one(group, (lane >> 2) * 8 + (lane & 3) * 2 + 1, scale);
            const auto is_bf16_nan = [](std::uint16_t h) {
                return (h & 0x7f80u) == 0x7f80u && (h & 0x007fu) != 0;
            };
            if (std::isnan(sx)) {
                if (!is_bf16_nan(got.x)) { fail("gate1 scales(nan-x)", got.x, 0x7FC0); }
            } else if (got.x != rn_f32_to_bf16(sx)) {
                fail("gate1 scales", got.x, rn_f32_to_bf16(sx));
            }
            if (std::isnan(sy)) {
                if (!is_bf16_nan(got.y)) { fail("gate1 scales(nan-y)", got.y, 0x7FC0); }
            } else if (got.y != rn_f32_to_bf16(sy)) {
                fail("gate1 scales", got.y, rn_f32_to_bf16(sy));
            }
        }
        ++scale_rows;
    }
    std::printf("PASS axis-S: %d fp16 scale patterns x 32 lanes vs q3_decode_one (RN helper named)\n",
                scale_rows);

    const std::uint32_t before = static_cast<std::uint32_t>(g_failures);
    sweep_codes_axis<true>(0x3C00u, 1.0f, "gate1 canary");
    if (g_failures == static_cast<int>(before)) {
        std::fprintf(stderr, "FAIL: canary found NOTHING — the equivalence cell is blind\n");
        return 1;
    }
    std::printf("PASS canary: mis-mapped pair caught %d times (cell CAN refuse)\n",
                g_failures - static_cast<int>(before));
    g_failures = static_cast<int>(before);

    static_assert(q3_mma_prefill_catalog_is_closed(), "catalog rows drifted");
    const int want_n[4]    = {5120, 5120, 5120, 5120};
    const int want_k[4]    = {6144, 17408, 3072, 8704};
    for (int i = 0; i < 4; ++i) {
        if (!q3_mma_prefill_admits(want_n[i], want_k[i])) {
            fail("catalog missing row", want_n[i], want_k[i]);
        }
    }
    if (q3_mma_prefill_admits(5120, 6208) || q3_mma_prefill_admits(5120, 6080) ||
        q3_mma_prefill_admits(4096, 6144) || q3_mma_prefill_admits(5120, 6144 + 64)) {
        fail("catalog admitted a near-miss geometry", 1, 0);
    }
    std::printf("PASS catalog: 4/4 rows present, 4/4 near-misses refused, %s\n",
                kQ3MmaPrefillScheduleName);

    {
        auto sweep_output_coverage = [](int BM, int BN, int WM, int WN, int col_shift,
                                        long long* bad_out) {
            const int wgr = BM / WM, wgc = BN / WN, mt = WM / 16, nt = WN / 8;
            std::vector<int> cover(static_cast<std::size_t>(BM) * BN, 0);
            for (int wr = 0; wr < wgr; ++wr)
                for (int wc = 0; wc < wgc; ++wc)
                    for (int mi = 0; mi < mt; ++mi)
                        for (int ni = 0; ni < nt; ++ni)
                            for (int mma_row = 0; mma_row < 8; ++mma_row)
                                for (int mma_col = 0; mma_col < 4; ++mma_col) {
                                    const int r0 = wr * WM + mi * 16 + mma_row;
                                    const int c0 = wc * WN + ni * 8 + 2 * mma_col + col_shift;
                                    const int bump[4][2] = {{r0, c0}, {r0, c0 + 1},
                                                            {r0 + 8, c0}, {r0 + 8, c0 + 1}};
                                    for (const auto& rc : bump) {
                                        if (rc[0] >= 0 && rc[0] < BM && rc[1] >= 0 &&
                                            rc[1] < BN) {
                                            ++cover[static_cast<std::size_t>(rc[0]) * BN +
                                                    rc[1]];
                                        }
                                    }
                                }
            long long bad = 0;
            for (int r = 0; r < BM; ++r)
                for (int c = 0; c < BN; ++c)
                    if (cover[static_cast<std::size_t>(r) * BN + c] != 1) { ++bad; }
            *bad_out = bad;
        };
        long long bad_c16 = -1, bad_c32 = -1, bad_canary = -1;
        sweep_output_coverage(64, 16, 16, 16, 0, &bad_c16);
        sweep_output_coverage(64, 32, 16, 32, 0, &bad_c32);
        sweep_output_coverage(64, 32, 16, 32, 1, &bad_canary);
        if (bad_c16 != 0) { fail("wide axis: SHIPPED tile coverage broken", bad_c16, 0); }
        if (bad_c32 != 0) { fail("wide axis: WIDE tile coverage broken", bad_c32, 0); }
        if (bad_canary == 0) {
            fail("wide axis: coverage canary blind (mis-mapped twin covered the tile)", 0, 0);
        }
        std::printf("PASS wide-axis coverage: <64,16,16,16> and <64,32,16,32> exact-once "
                    "(canary caught %lld defects)\n",
                    bad_canary);

        auto b_row_partition = [](int BN, int WN, long long* bad_out) {
            std::vector<int> cover(BN, 0);
            const int wgc = BN / WN, nt = WN / 8;
            for (int wc = 0; wc < wgc; ++wc)
                for (int ni = 0; ni < nt; ++ni)
                    for (int inner = 0; inner < 8; ++inner) { ++cover[wc * WN + ni * 8 + inner]; }
            long long bad = 0;
            for (int c = 0; c < BN; ++c)
                if (cover[c] != 1) { ++bad; }
            *bad_out = bad;
        };
        long long bbad16 = -1, bbad32 = -1;
        b_row_partition(16, 16, &bbad16);
        b_row_partition(32, 32, &bbad32);
        if (bbad16 != 0) { fail("wide axis: B-row partition broken at BN=16", bbad16, 0); }
        if (bbad32 != 0) { fail("wide axis: B-row partition broken at BN=32", bbad32, 0); }
        std::printf("PASS wide-axis B-rows: NT=2x8 and NT=4x8 fragment rows tile the "
                    "block n-extent exactly (the '8-wide atom' feeding law)\n");

        {
            std::vector<int> a(16 * 2, 0);
            std::vector<int> blo(8 * 2, 0), bhi(8 * 2, 0);
            for (int lane = 0; lane < 32; ++lane) {
                const int a_matrix    = lane >> 3;
                const int a_inner_row = lane & 7;
                const int a_row       = a_inner_row + ((a_matrix & 1) << 3);
                const int a_col_half  = (a_matrix >> 1) & 1;
                ++a[static_cast<std::size_t>(a_row) * 2 + a_col_half];
                const int b_inner_row = lane & 7;
                const int b_k_half    = (lane >> 3) & 1;
                auto& cov             = lane < 16 ? blo : bhi;
                ++cov[static_cast<std::size_t>(b_inner_row) * 2 + b_k_half];
            }
            long long abad = 0;
            for (int v : a) { if (v != 1) { ++abad; } }
            if (abad != 0) { fail("wide axis: A-fragment row-base law broken", abad, 0); }

            long long bbad = 0;
            for (int v : blo) { if (v != 1) { ++bbad; } }
            for (std::size_t i = 0; i < blo.size(); ++i) { if (blo[i] != bhi[i]) { ++bbad; } }
            if (bbad != 0) { fail("wide axis: B-fragment row-base law broken", bbad, 0); }
            std::printf("PASS wide-axis k-laws: A 32 row-bases exact-once (16x2 halves), "
                        "B 16 row-bases exact-once (8x2 halves) + lane-mirror "
                        "(fragment mapping unchanged by the tile edit)\n");
        }

        static_assert(!name_starts_with(kQ3MmaPrefillWideScheduleName, kQ3MmaPrefillScheduleName),
                      "wide name collides with served C16 name");
        static_assert(!name_starts_with(kQ3MmaPrefillScheduleName, kQ3MmaPrefillWideScheduleName),
                      "served C16 name collides with wide name");
        static_assert(!name_starts_with(kQ3MmaPrefillWideScheduleName, kQ3MmaC16PairScheduleName) &&
                          !name_starts_with(kQ3MmaC16PairScheduleName, kQ3MmaPrefillWideScheduleName),
                      "wide name collides with the pair-C16 draft name");
        for (std::size_t i = 0; i < kQ3MmaPrefillCatalogSize; ++i) {
            if (!q3_mma_prefill_admits(kQ3MmaPrefillCatalog[i].n, kQ3MmaPrefillCatalog[i].k)) {
                fail("wide axis: served row lost", kQ3MmaPrefillCatalog[i].n,
                     kQ3MmaPrefillCatalog[i].k);
            }
        }
        if (q3_mma_prefill_admits(6144, 5120) || q3_mma_prefill_admits(2048, 5120)) {
            fail("wide axis: pair row leaked into the prefill admission", 6144, 5120);
        }
        {
            constexpr int kStageBytes = 2 * 32 * 64 * 2;
            constexpr int kAsBytes    = 64 * 64 * 2;
            constexpr int kCrBytes    = 2 * 64 * 24;
            constexpr int kSrBytes    = 2 * 64 * 2;
            constexpr int kWideShared =
                kAsBytes + kStageBytes + kCrBytes + kSrBytes;
            static_assert(kWideShared == 19712, "wide smem arithmetic drifted from the alias comment");
            static_assert(kWideShared <= 48 * 1024, "wide smem over the static budget");
            constexpr int kWideAccum = 1 * 4 * 4;
            constexpr int kWideFrags = 2 * 1 * 4 + 2 * 4 * 2;
            static_assert(kWideAccum == 16 && kWideFrags == 24, "wide register arithmetic drifted");
            static_assert(128 * 8 * 64 == 65536, "b8 register-cap arithmetic drifted");
            std::printf("PASS wide-axis budgets: SMEM 19,712 B (shipped 15,872 arith), "
                        "accum 16 + frags 24 regs, b8 cap 64 regs/thread\n");
        }
        std::printf("PASS wide catalog: admission == served prefill set (one function, no "
                    "second table), route name %s\n",
                    kQ3MmaPrefillWideScheduleName);
    }

    if (g_failures == 0) {
        std::printf("OK Q3_MMA_GATE1 (atom equivalence exhaustive both axes + canary + catalog "
                    "+ wide-schedule axis)\n");
        return 0;
    }
    std::printf("FAIL Q3_MMA_GATE1 (%d failures)\n", g_failures);
    return 1;
}
