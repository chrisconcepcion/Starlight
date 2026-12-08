#include "runtime/tp2/mtp_stage_set.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using starlight::runtime::tp2::alloc_mtp_stage_set;
using starlight::runtime::tp2::kMtpCkptWinCols;
using starlight::runtime::tp2::mtp_stage_set_bytes;
using starlight::runtime::tp2::mtp_stage_set_fits;

namespace {
int g_fail = 0;
#define EXPECT(cond, ...)                                       \
    do {                                                        \
        if (!(cond)) {                                          \
            ++g_fail;                                           \
            std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                           \
            std::printf("\n");                                  \
        }                                                       \
    } while (0)

constexpr std::size_t kMiB = 1024ULL * 1024ULL;

std::size_t hand_bytes(std::uint32_t chunk) {
    auto up = [](std::size_t b) { return (b + 255) / 256 * 256; };
    const std::size_t cols = 64 + chunk;
    return up(5120 * cols * 2) + up(5120 * 64 * 2) + up(cols * 4) + up(cols * 4) + up(5120 * 2);
}
}

int main() {
    for (std::uint32_t chunk : {128u, 256u, 512u, 1024u, 2048u, 3072u, 3584u, 4096u, 8192u, 16384u}) {
        EXPECT(mtp_stage_set_bytes(chunk) == hand_bytes(chunk), "chunk=%u dry=%zu hand=%zu", chunk,
               mtp_stage_set_bytes(chunk), hand_bytes(chunk));
    }

    EXPECT(mtp_stage_set_bytes(512) == 6568448, "chunk 512 = %zu", mtp_stage_set_bytes(512));
    EXPECT(mtp_stage_set_bytes(3584) == 38050304, "chunk 3584 = %zu", mtp_stage_set_bytes(3584));

    EXPECT(mtp_stage_set_bytes(3584) - mtp_stage_set_bytes(512) ==
               static_cast<std::size_t>(3584 - 512) * (5120 * 2 + 2 * 4),
           "slope");

    const double residue_512  = 8.65 - mtp_stage_set_bytes(512) / double(kMiB);
    const double residue_3584 = 38.67 - mtp_stage_set_bytes(3584) / double(kMiB);
    EXPECT(residue_512 > 2.3 && residue_512 < 2.5, "residue@512=%.3f MiB", residue_512);
    EXPECT(residue_3584 > 2.3 && residue_3584 < 2.5, "residue@3584=%.3f MiB", residue_3584);
    EXPECT(residue_512 - residue_3584 < 0.02 && residue_3584 - residue_512 < 0.02,
           "residues disagree: %.3f vs %.3f", residue_512, residue_3584);

    const std::size_t cap = 48 * kMiB;
    const std::size_t used_boot = static_cast<std::size_t>(2.39 * kMiB);
    EXPECT(mtp_stage_set_fits(mtp_stage_set_bytes(512), used_boot, cap), "default chunk must ride staging");
    EXPECT(mtp_stage_set_fits(mtp_stage_set_bytes(3584), used_boot, cap), "3584 must ride staging (measured)");
    std::uint32_t ceil_chunk = 0;
    for (std::uint32_t c = 128; c <= 16384; c += 128) {
        if (mtp_stage_set_fits(mtp_stage_set_bytes(c), used_boot, cap)) { ceil_chunk = c; }
    }
    EXPECT(ceil_chunk == 4480, "arena ceiling chunk = %u (expected 4480 at 2.39 MiB residue / 48 MiB)", ceil_chunk);
    EXPECT(!mtp_stage_set_fits(mtp_stage_set_bytes(4608), used_boot, cap), "4608 must spill");
    EXPECT(!mtp_stage_set_fits(mtp_stage_set_bytes(8192), used_boot, cap), "8192 must spill");
    EXPECT(mtp_stage_set_fits(1000, 0, 1255), "need+255 == capacity-used fits");
    EXPECT(!mtp_stage_set_fits(1000, 0, 1254), "one byte short must not fit");
    EXPECT(!mtp_stage_set_fits(1, 100, 99), "used > capacity must not fit");

    {
        starlight::WorkspaceLayoutBuilder dry;
        const auto s = alloc_mtp_stage_set(dry, 512);
        EXPECT(s.ph_plane.ne[0] == 5120 && s.ph_plane.ne[1] == 64 + 512, "plane shape");
        EXPECT(s.win_buf.ne[0] == 5120 && s.win_buf.ne[1] == kMtpCkptWinCols, "window shape");
        EXPECT(s.pass_ids.ne[0] == 64 + 512 && s.pass_pos.ne[0] == 64 + 512, "ids/pos shape");
        EXPECT(s.last_mh.ne[0] == 5120 && s.last_mh.ne[1] == 1, "last_mh shape");
    }

    {
        using starlight::runtime::tp2::MtpPassPiece;
        using starlight::runtime::tp2::plan_mtp_pass_pieces;
        const auto red = plan_mtp_pass_pieces(6 + 512, 512);
        EXPECT(red.size() == 2 && red[0].off == 0 && red[0].len == 512 && red[1].off == 512 && red[1].len == 6,
               "6+512 @ chunk 512 -> {0,512},{512,6}; got %zu pieces", red.size());
        for (int n : {1, 63, 64, 283, 511, 512}) {
            const auto one = plan_mtp_pass_pieces(n, 512);
            EXPECT(one.size() == 1 && one[0].off == 0 && one[0].len == n, "n=%d single piece", n);
        }
        EXPECT(plan_mtp_pass_pieces(0, 512).empty() && plan_mtp_pass_pieces(-3, 512).empty(), "empty");
        {
            const auto at = plan_mtp_pass_pieces(100, 100);
            EXPECT(at.size() == 1 && at[0].off == 0 && at[0].len == 100, "n == limit (100, not a page multiple) is one piece");
            const auto over = plan_mtp_pass_pieces(101, 100);
            EXPECT(over.size() == 2 && over[0].off == 0 && over[0].len == 64 && over[1].off == 64 && over[1].len == 37, "101 at limit 100 -> {0,64},{64,37}");
            const auto tiny = plan_mtp_pass_pieces(100, 63);
            EXPECT(tiny.size() == 2 && tiny[0].off == 0 && tiny[0].len == 64 && tiny[1].off == 64 && tiny[1].len == 36, "100 at limit 63 -> {0,64},{64,36}");
            const auto one = plan_mtp_pass_pieces(64, 10);
            EXPECT(one.size() == 1 && one[0].off == 0 && one[0].len == 64, "64 at limit 10 is one page");
            const auto fit = plan_mtp_pass_pieces(10, 63);
            EXPECT(fit.size() == 1 && fit[0].off == 0 && fit[0].len == 10, "10 at limit 63 is whole");
        }
        long checked = 0;
        for (int chunk : {65, 100, 127, 128, 200, 256, 384, 512, 1024, 2048, 3584, 4608, 8192, 16384}) {
            for (int a0 = 0; a0 < 64; ++a0) {
                for (int processed : {1, 2, 63, 64, 65, 127, 128, 255, 256, 511, 512, 513, 1000, 1024, 2047, 2048,
                                      3583, 3584, 4096, 4608, 8192, 16384}) {
                    if (processed > chunk) { continue; }
                    const int n = a0 + processed;
                    const auto ps = plan_mtp_pass_pieces(n, chunk);
                    ++checked;
                    int next = 0;
                    bool ok = !ps.empty();
                    for (std::size_t i = 0; i < ps.size() && ok; ++i) {
                        const MtpPassPiece& p = ps[i];
                        ok = ok && p.off == next;
                        ok = ok && p.len >= 1 && p.len <= chunk;
                        ok = ok && p.off % 64 == 0;
                        ok = ok && (i + 1 == ps.size() || p.len % 64 == 0);
                        next += p.len;
                    }
                    ok = ok && next == n;
                    ok = ok && (n > chunk || ps.size() == 1);
                    if (!ok) {
                        EXPECT(false, "chunk=%d a0=%d processed=%d n=%d pieces=%zu", chunk, a0, processed, n, ps.size());
                    }
                }
            }
        }
        EXPECT(checked > 1000, "sweep too small (%ld)", checked);
    }

    {
        using starlight::runtime::tp2::Tp2StagingShape;
        using starlight::runtime::tp2::tp2_staging_arena_bytes;
        constexpr std::size_t kOld = 48ULL * 1024ULL * 1024ULL;
        const double kMiBd = 1024.0 * 1024.0;
        for (int vocab : {70656, 124160}) {
            for (int lanes : {-3, 0}) {
                EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{lanes, vocab, 4, 512, 262144, 2, true}) == kOld, "vocab=%d lanes=%d must be the old 48 MiB", vocab, lanes);
            }
            for (int lanes = 1; lanes <= 8; ++lanes) {
                EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{lanes, vocab, 4, 512, 262144, 2, false}) == kOld, "not batched MTP (vocab=%d lanes=%d) must stay 48 MiB", vocab, lanes);
            }
            for (int lanes = 1; lanes <= 3; ++lanes) {
                EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{lanes, vocab, 4, 512, 262144, 2, true}) == kOld, "vocab=%d lanes=%d at 262,144 must stay 48 MiB", vocab, lanes);
            }
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 0, 4, 512, 4096, 2, true}) == kOld, "an unknown vocabulary keeps 48 MiB");
        struct PageStart { const char* what; int lanes; int rows; int window; bool bigger; };
        const PageStart page[] = {
            {"IQ-A 2 chats",              2,  70656, 262144, false}, {"IQ-A 3 chats",              3,  70656, 226304, false}, {"IQ-A 4 chats",              4,  70656, 160768, false},
            {"NVFP4 2 chats",             2, 124160, 198656, false}, {"NVFP4 3 chats",             3, 124160, 118784, false}, {"NVFP4 4 chats",             4, 124160,  76800, true},
            {"Ninfer-original 2 chats",   2, 124160, 220160, false}, {"Ninfer-original 3 chats",   3, 124160, 133120, false}, {"Ninfer-original 4 chats",   4, 124160,  86016, true},
        };
        for (const PageStart& ps : page) {
            const std::size_t cap = tp2_staging_arena_bytes(Tp2StagingShape{ps.lanes, ps.rows, 4, 512, ps.window, 2, true});
            if (ps.bigger) {
                const double base = ps.rows == 70656 ? 2.40 : 3.74, per_lane = ps.rows == 70656 ? 8.38 : 10.63;
                const double need = base + per_lane * ps.lanes + ps.lanes * (ps.window * 8.0 / kMiBd);
                EXPECT(cap > kOld, "%s: %zu must be bigger than 48 MiB", ps.what, cap);
                EXPECT(cap / kMiBd >= need + 1.0, "%s: capacity %.2f MiB < measured line %.2f MiB + 1 (every prompt as long as the window)", ps.what, cap / kMiBd, need);
                EXPECT(cap / kMiBd <= 56.0, "%s: capacity %.2f MiB grew more than a few MiB", ps.what, cap / kMiBd);
            } else {
                EXPECT(cap == kOld, "%s must stay exactly 48 MiB, got %zu", ps.what, cap);
            }
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{4, 124160, 4, 512, 76800, 2, true}) > 50585344ULL, "NVFP4 four chats must clear the refused end offset");
        for (int lanes = 4; lanes <= 8; ++lanes) {
            const double used = 2.40 + 8.38 * lanes + lanes * (262144 * 8.0 / kMiBd);
            const double cap  = tp2_staging_arena_bytes(Tp2StagingShape{lanes, 70656, 4, 512, 262144, 2, true}) / kMiBd;
            EXPECT(cap >= used + 1.0, "IQ-A %d lanes: capacity %.2f MiB < measured need %.2f MiB + 1", lanes, cap, used);
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{6, 70656, 4, 512, 4096, 2, true}) > 52618752ULL, "six lanes must clear the refused end offset");
        for (int lanes = 4; lanes <= 8; ++lanes) {
            const double need = 3.74 + 10.63 * lanes + lanes * (262144 * 8.0 / kMiBd);
            const double cap  = tp2_staging_arena_bytes(Tp2StagingShape{lanes, 124160, 4, 512, 262144, 2, true}) / kMiBd;
            EXPECT(cap >= need + 1.0, "full vocabulary %d lanes: capacity %.2f MiB < need %.2f MiB + 1", lanes, cap, need);
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 4, 1024, 4096, 2, true}) > tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 4, 512, 4096, 2, true}), "chunk");
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 6, 512, 4096, 2, true}) > tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 4, 512, 4096, 2, true}), "width");
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 4, 512, 262144, 2, true}) > tp2_staging_arena_bytes(Tp2StagingShape{8, 70656, 4, 512, 4096, 2, true}), "window");
        for (int vocab : {70656, 124160}) {
            for (int lanes = 1; lanes < 8; ++lanes) {
                EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{lanes + 1, vocab, 4, 512, 76800, 2, true}) >= tp2_staging_arena_bytes(Tp2StagingShape{lanes, vocab, 4, 512, 76800, 2, true}),
                       "capacity shrinks from %d to %d lanes (vocab %d)", lanes, lanes + 1, vocab);
            }
        }
    }

    {
        using starlight::runtime::tp2::Tp2StagingShape;
        using starlight::runtime::tp2::tp2_staging_arena_bytes;
        const auto hand = [](int lanes, int rows, int width, int chunk, int max_context, int world, bool batched) -> std::size_t {
            const std::size_t MiB = 1048576, base = 48 * MiB;
            if (!batched || lanes <= 0 || rows <= 0 || width <= 0 || chunk <= 0 || world <= 0) { return base; }
            const std::size_t plane  = std::size_t(2) * 5120 * std::size_t(chunk);
            const std::size_t verify = std::size_t(2) * std::size_t(rows) * std::size_t(width) * (1 + 2 * std::size_t(world));
            const std::size_t prompt = std::size_t(8) * std::size_t(max_context > 0 ? max_context : 0);
            const std::size_t need   = 3 * MiB + std::size_t(lanes) * (plane + verify + prompt + 2 * MiB);
            const std::size_t up     = (need + MiB - 1) / MiB * MiB;
            return up > base ? up : base;
        };
        long cells = 0, above = 0, exact_mib_need = 0;
        for (int lanes : {1, 2, 3, 4, 5, 6, 8, 9}) {
            for (int rows : {1, 70656, 124160}) {
                for (int width : {1, 4, 6}) {
                    for (int chunk : {64, 512, 1024}) {
                        for (int max_context : {0, 1, 4096, 76800, 262144}) {
                            for (int world : {1, 2, 4}) {
                                const std::size_t want = hand(lanes, rows, width, chunk, max_context, world, true);
                                const std::size_t got  = tp2_staging_arena_bytes(Tp2StagingShape{lanes, rows, width, chunk, max_context, world, true});
                                ++cells;
                                if (want > 48ULL * 1048576ULL) { ++above; }
                                if (got != want) {
                                    EXPECT(false, "lanes=%d rows=%d width=%d chunk=%d max_context=%d world=%d: %zu bytes, the hand figure is %zu", lanes, rows, width, chunk, max_context, world, got, want);
                                }
                            }
                        }
                    }
                }
            }
        }
        EXPECT(cells == 8 * 3 * 3 * 3 * 5 * 3 && above > 1000 && above < cells, "the grid has %ld cells, %ld of them above 48 MiB: it must have both kinds", cells, above);
        {
            const std::size_t got = tp2_staging_arena_bytes(Tp2StagingShape{4, 131072, 4, 512, 131072, 2, true});
            EXPECT(got == (3 + 4 * (5 + 5 + 1 + 2)) * 1048576ULL, "an exact MiB need (55 MiB) is not rounded up: %zu", got);
            const std::size_t over = tp2_staging_arena_bytes(Tp2StagingShape{4, 131072, 4, 512, 131073, 2, true});
            EXPECT(over == (3 + 4 * (5 + 5 + 1 + 2) + 1) * 1048576ULL, "one prompt token more (32 bytes over) rounds up to the next MiB: %zu", over);
            exact_mib_need = 1;
        }
        EXPECT(exact_mib_need == 1, "the exact-MiB case ran");
        {
            const std::size_t MiB = 1048576;
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{4, 131072, 4, 512, 0, 2, true}) == 51 * MiB, "an unknown max_context (0) takes no prompt: exactly 51 MiB");
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{4, 131072, 4, 512, -5, 2, true}) == 51 * MiB, "a negative max_context takes no prompt: exactly 51 MiB");
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{4, 131072, 4, 512, 1, 2, true}) == 52 * MiB, "one prompt token a lane (32 bytes over 51 MiB) rounds up to 52 MiB");
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{7, 3, 1, 512, -5, 1, true}) == 53ULL * 1048576ULL, "a negative max_context takes no prompt at the edge too (53 MiB)");
        {
            const std::size_t MiB = 1048576;
            const std::size_t need = 3 * MiB + (std::size_t(2) * 5120 * 16384 + std::size_t(2) * 3 * 1 * 3 + std::size_t(8) * 131070 + 2 * MiB);
            EXPECT(need % MiB == 2 && need / MiB == 166, "the edge case sits 2 bytes over 166 MiB (%zu MiB and %zu bytes)", need / MiB, need % MiB);
            const std::size_t got = tp2_staging_arena_bytes(Tp2StagingShape{1, 3, 1, 16384, 131070, 1, true});
            EXPECT(got == 167 * MiB, "a need 2 bytes over a whole MiB rounds up to the next one: %zu", got);
        }
        const std::size_t big = tp2_staging_arena_bytes(Tp2StagingShape{8, 124160, 4, 512, 262144, 2, true});
        EXPECT(big > 48ULL * 1048576ULL * 2, "the reference shape is far above 48 MiB (%zu)", big);
        for (int bad : {0, -1}) {
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{bad, 124160, 4, 512, 262144, 2, true}) == 48ULL * 1048576ULL, "lanes=%d", bad);
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, bad, 4, 512, 262144, 2, true}) == 48ULL * 1048576ULL, "rows=%d", bad);
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 124160, bad, 512, 262144, 2, true}) == 48ULL * 1048576ULL, "verify_width=%d", bad);
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 124160, 4, bad, 262144, 2, true}) == 48ULL * 1048576ULL, "prefill_chunk=%d", bad);
            EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 124160, 4, 512, 262144, bad, true}) == 48ULL * 1048576ULL, "world=%d", bad);
        }
        EXPECT(tp2_staging_arena_bytes(Tp2StagingShape{8, 124160, 4, 512, 262144, 2, false}) == 48ULL * 1048576ULL, "not batched MTP is the old constant whatever the lanes");
        const Tp2StagingShape d{};
        EXPECT(d.lanes == 1 && d.vocab_shard_rows == 0 && d.verify_width == 4 && d.prefill_chunk == 512 && d.max_context == 0 && d.world == 2 && !d.batched_mtp, "the defaults of Tp2StagingShape");
        const Tp2StagingShape o{11, 22, 33, 44, 55, 66, true};
        EXPECT(o.lanes == 11 && o.vocab_shard_rows == 22 && o.verify_width == 33 && o.prefill_chunk == 44 && o.max_context == 55 && o.world == 66 && o.batched_mtp, "the field order of Tp2StagingShape");
    }

    if (g_fail != 0) {
        std::printf("test_mtp_stage_set: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("test_mtp_stage_set: all checks passed\n");
    return 0;
}
