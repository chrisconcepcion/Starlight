#include "targets/qwen3_8_flash_next/gen/flash_piece_controller.h"
#include "targets/qwen3_8_flash_next/impl/kv_slots_policy.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

using starlight::flash_next::multichat::FlashPieceController;
using starlight::runtime::UnitKind;

static constexpr std::uint64_t kLegacySoloPieceUs = 4'500'000ULL;
static constexpr std::uint64_t kLegacyReadPieceUs = 4'000'000ULL;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

static void test_zero_loan_1024_pieces_and_interleaving() {
    FlashPieceController ctrl( 2, 1024);
    check(ctrl.has_free_lane(), "has_free_lane on init");
    check(!ctrl.any_busy(), "not busy on init");

    int l0 = ctrl.pick_free_lane({0, 0});
    check(l0 == 0, "l0 == 0");
    ctrl.admit(l0, 101, 0);
    check(ctrl.writing_mask() == 1U, "writing_mask == 1");

    int l1 = ctrl.pick_free_lane({0, 0});
    check(l1 == 1, "l1 == 1");
    ctrl.admit(l1, 102, 3500);

    std::uint32_t read_tokens_total = 0;
    std::size_t write_rounds = 0;
    std::size_t read_pieces = 0;

    while (read_tokens_total < 3500) {
        auto u = ctrl.next_unit();
        check(u.kind != UnitKind::None, "next_unit not None while reading");
        if (u.kind == UnitKind::None) break;
        if (u.kind == UnitKind::ReadPiece) {
            check(u.lane == 1, "read unit targets lane 1");
            check(u.tokens <= 1024, "zero-loan cap <= 1024");
            const std::uint32_t rem = 3500 - read_tokens_total;
            read_pieces == 0 ? check(u.tokens == 256, "cold writer-active first piece == 256")
                             : (rem >= 1024 ? check(u.tokens == 1024, "warm full piece == 1024")
                                            : check(u.tokens == rem, "tail piece == rem"));
            read_tokens_total += u.tokens;
            ++read_pieces;
            ctrl.record_read_piece(1, u.tokens, u.tokens * 250ULL,
                                   (read_tokens_total == 3500));
        } else if (u.kind == UnitKind::WriteRound) {
            ++write_rounds;
            ctrl.record_write_round( 23'900);
        }
    }

    check(read_pieces == 5, "5 read pieces (256 + 1024*3 + 172)");
    check(write_rounds > 0, "writer interleaved (>0 write rounds)");
    check(ctrl.writing_mask() == 3U, "both lanes writing at end");
    std::printf("PASS FlashPieceController: 256->1,024 adaptive pieces interleaved with %zu write rounds\n",
                write_rounds);
}

static void test_prefix_reuse_lane_choice_and_cancel() {
    FlashPieceController ctrl( 2, 1024);

    int chosen = ctrl.pick_free_lane({0, 4096});
    check(chosen == 1, "prefix reuse chooses lane 1");
    ctrl.admit(chosen, 201, 2048);

    auto u = ctrl.next_unit();
    check(u.kind == UnitKind::ReadPiece && u.lane == 1 && u.tokens == 960, "first solo read piece == 960 under 1.0s target and 1000 us/tok seed");
    ctrl.record_read_piece(1, 960, 240'000, false);
    ctrl.finish_or_cancel(1, 5120);

    auto u2 = ctrl.next_unit();
    check(u2.kind == UnitKind::None, "no further units after cancel");
    check(ctrl.has_free_lane(), "has_free_lane after cancel");

    int next_lane = ctrl.pick_free_lane({0, 0});
    check(next_lane == 0, "0-reuse prefers shortest-retained lane 0");
    std::printf("PASS FlashPieceController: prefix reuse lane choice, shortest-retained preservation, and mid-read cancel\n");
}

static void test_api_key_lane_affinity() {
    FlashPieceController ctrl( 2, 1024);

    int l_a1 = ctrl.pick_free_lane({0, 0}, "alice");
    check(l_a1 == 0, "alice first takes lane 0");
    ctrl.admit(l_a1, 1, 0, "alice");
    ctrl.finish_or_cancel(0, 4096);

    int l_b1 = ctrl.pick_free_lane({0, 0}, "bob");
    check(l_b1 == 1, "bob takes unowned lane 1");
    ctrl.admit(l_b1, 2, 0, "bob");
    ctrl.finish_or_cancel(1, 512);

    {
        FlashPieceController ctrl2( 2, 1024);
        ctrl2.admit(0, 10, 0, "alice");
        ctrl2.finish_or_cancel(0, 4096);
        ctrl2.admit(1, 11, 0, "");
        ctrl2.finish_or_cancel(1, 512);
        ctrl2.admit(0, 12, 0, "");
        ctrl2.finish_or_cancel(0, 4096);
        int back = ctrl2.pick_free_lane({0, 0}, "alice");
        check(back == 0, "keyless job does not erase owner_key on lane 0");
    }

    int l_a2 = ctrl.pick_free_lane({0, 0}, "alice");
    check(l_a2 == 0, "alice returns to owned lane 0");
    std::printf("PASS FlashPieceController: API-key lane affinity keeps keys isolated\n");
}

static void test_adaptive_no_writer_read_caps() {
    FlashPieceController ctrl( 2, 1024);
    ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                       kLegacySoloPieceUs, kLegacyReadPieceUs);

    ctrl.admit(0, 301, 60000);
    auto u_solo = ctrl.next_unit();
    check(u_solo.kind == UnitKind::ReadPiece && u_solo.lane == 0 && u_solo.tokens == 4480,
          "safe-default unmeasured solo reader uses 4480 tokens (keeps 4k single-piece)");
    ctrl.record_read_piece(0, 4480, 4480ULL * 226ULL, false);
    auto u_solo2 = ctrl.next_unit();
    check(u_solo2.kind == UnitKind::ReadPiece && u_solo2.lane == 0 && u_solo2.tokens == 16384,
          "measured fast solo reader expands to 16384 tokens");
    ctrl.record_read_piece(0, 16384, 3'700'000, false);

    ctrl.admit(1, 302, 40000);
    auto u_m0 = ctrl.next_unit();
    check(u_m0.kind == UnitKind::ReadPiece && u_m0.lane == 0 && u_m0.tokens == 8192,
          "multi-read drops lane 0 cap to 8192");
    ctrl.record_read_piece(0, 8192, 8192ULL * 226ULL, false);

    auto u_m1 = ctrl.next_unit();
    check(u_m1.kind == UnitKind::ReadPiece && u_m1.lane == 1 && u_m1.tokens == 3968,
          "unmeasured second multi-read lane bounds piece 1 safely at 3968 tokens");
    ctrl.record_read_piece(1, u_m1.tokens, u_m1.tokens * 226ULL, false);
    auto u_m0b = ctrl.next_unit();
    if (u_m0b.kind == UnitKind::ReadPiece && u_m0b.lane == 0) {
        ctrl.record_read_piece(0, u_m0b.tokens, u_m0b.tokens * 226ULL, false);
    }
    auto u_m1b = ctrl.next_unit();
    check(u_m1b.kind == UnitKind::ReadPiece && u_m1b.lane == 1 && u_m1b.tokens == 8192,
          "measured second multi-read lane expands to 8192");
    ctrl.record_read_piece(1, u_m1b.tokens, u_m1b.tokens * 226ULL, false);

    {
        setenv("STARLIGHT_FN_FIRST_READ_US", "250", 1);
        FlashPieceController ctrl_fast( 2, 1024);
        ctrl_fast.enable_adaptive_no_writer_caps( 16384, 8192,
                                       kLegacySoloPieceUs, kLegacyReadPieceUs);
        unsetenv("STARLIGHT_FN_FIRST_READ_US");
        ctrl_fast.admit(0, 305, 60000);
        auto uf = ctrl_fast.next_unit();
        check(uf.kind == UnitKind::ReadPiece && uf.tokens == 16384,
              "STARLIGHT_FN_FIRST_READ_US=250 keeps cold 16k solo single-piece");
    }

    ctrl.finish_or_cancel(0, 40000);
    ctrl.admit(0, 303, 0);
    check(ctrl.writing_mask() == 1U, "writer active on lane 0");
    auto u_with_writer = ctrl.next_unit();
    for (int r = 0; r < 64 && u_with_writer.kind == UnitKind::WriteRound; ++r) {
        ctrl.record_write_round(23'900);
        u_with_writer = ctrl.next_unit();
    }
    check(u_with_writer.kind == UnitKind::ReadPiece && u_with_writer.lane == 1 && u_with_writer.tokens == 1024,
          "writer active drops read cap to 1024");
    {
        FlashPieceController ctrl_w( 2, 1024);
        ctrl_w.enable_adaptive_no_writer_caps( 16384, 8192);
        ctrl_w.admit(0, 310, 0);
        ctrl_w.admit(1, 311, 40000);
        auto u1 = ctrl_w.next_unit();
        for (int r = 0; r < 64 && u1.kind == UnitKind::WriteRound; ++r) {
            ctrl_w.record_write_round(23'900);
            u1 = ctrl_w.next_unit();
        }
        check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens == 256, "fresh writer-active cold probe == 256");
        ctrl_w.record_read_piece(1, u1.tokens, u1.tokens * 226ULL, false);
        auto u2 = ctrl_w.next_unit();
        for (int r = 0; r < 64 && u2.kind == UnitKind::WriteRound; ++r) {
            ctrl_w.record_write_round(23'900);
            u2 = ctrl_w.next_unit();
        }
        check(u2.kind == UnitKind::ReadPiece && u2.lane == 1 && u2.tokens == 1024,
              "fresh writer-active measured reader must stay capped at 1024 (never widen to 8192)");
    }
    std::printf("PASS FlashPieceController: adaptive read caps (4480->16384 solo, 8192 multi-read, 1024 writer-active)\n");
}

static void test_slow_backend_time_bound() {
    {
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                       kLegacySoloPieceUs, kLegacyReadPieceUs);
        ctrl.admit(0, 401, 60000);
        auto u1 = ctrl.next_unit();
        check(u1.kind == UnitKind::ReadPiece && u1.tokens == 4480, "safe-default solo piece 1 is 4480");
        ctrl.record_read_piece(0, u1.tokens, u1.tokens * 1070ULL, false);

        auto u2 = ctrl.next_unit();
        check(u2.kind == UnitKind::ReadPiece && u2.tokens > 1024 && u2.tokens <= 4224,
              "slow measured solo piece time-bounded (~4.5s, never 18s)");
        std::printf("PASS FlashPieceController: slow-backend time bound (1070 us/tok -> %u tokens)\n", u2.tokens);
    }

    {
        setenv("STARLIGHT_FN_FIRST_READ_US", "2929", 1);
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                       kLegacySoloPieceUs, kLegacyReadPieceUs);
        ctrl.admit(0, 402, 60000);
        auto u1 = ctrl.next_unit();
        unsetenv("STARLIGHT_FN_FIRST_READ_US");
        check(u1.kind == UnitKind::ReadPiece && u1.tokens >= 1024 && u1.tokens <= 1536,
              "slow-seeded piece 1 immediately bounded by time (<= 1536 tokens)");
        std::printf("PASS FlashPieceController: slow-seed piece 1 time-bounded (%u tokens)\n", u1.tokens);
    }

    {
        FlashPieceController ctrl( 2, 1024);
        ctrl.admit(0, 403, 0);
        ctrl.admit(1, 404, 8192);
        auto u1 = ctrl.next_unit();
        for (int r = 0; r < 64 && u1.kind == UnitKind::WriteRound; ++r) {
            ctrl.record_write_round(23'900);
            u1 = ctrl.next_unit();
        }
        check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens == 256,
              "cold writer-active piece 1 bounded at 256");
        ctrl.record_read_piece(1, u1.tokens, u1.tokens * 1500ULL, false);
        auto u2 = ctrl.next_unit();
        for (int r = 0; r < 64 && u2.kind == UnitKind::WriteRound; ++r) {
            ctrl.record_write_round(23'900);
            u2 = ctrl.next_unit();
        }
        check(u2.kind == UnitKind::ReadPiece && u2.lane == 1 && u2.tokens == 640,
              "slow writer-active piece 2 hits 1.0s target -> 640 tokens at 1500 us/tok");
        std::uint32_t last_slow = u2.tokens;
        for (int step = 0; step < 5; ++step) {
            ctrl.record_read_piece(1, last_slow, last_slow * 4100ULL, false);
            auto ux = ctrl.next_unit();
            for (int r = 0; r < 160 && ux.kind == UnitKind::WriteRound; ++r) {
                ctrl.record_write_round(23'900);
                ux = ctrl.next_unit();
            }
            check(ux.kind == UnitKind::ReadPiece && ux.lane == 1, "slow read piece scheduled");
            last_slow = ux.tokens;
        }
        check(last_slow == 256,
              "very slow cold writer-active piece drops cleanly to 256 min floor (keeps gap <= 1.5s)");
        std::printf("PASS FlashPieceController: slow writer-active adaptation (1500 us/tok -> %u, 4100 us/tok -> %u tokens)\n", u2.tokens, last_slow);
    }

    {
        setenv("STARLIGHT_FN_FIRST_READ_US", "250", 1);
        FlashPieceController ctrl( 2, 1024);
        unsetenv("STARLIGHT_FN_FIRST_READ_US");
        ctrl.admit(0, 405, 0);
        ctrl.admit(1, 406, 8192);
        auto u1 = ctrl.next_unit();
        for (int r = 0; r < 64 && u1.kind == UnitKind::WriteRound; ++r) {
            ctrl.record_write_round(23'900);
            u1 = ctrl.next_unit();
        }
        check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens == 256,
              "fast-seeded cold writer-active piece 1 still probes at <= 256");
        std::printf("PASS FlashPieceController: writer-active cold probe under fast seed (%u tokens)\n", u1.tokens);
    }
}

static void test_continuous_writer_does_not_starve_overhead_reader() {
    for (int min_cfg : {0, 512}) {
        if (min_cfg > 0) setenv("STARLIGHT_FN_PIECE_MIN", "512", 1);
        else unsetenv("STARLIGHT_FN_PIECE_MIN");
        FlashPieceController ctrl( 2, 1024);
        unsetenv("STARLIGHT_FN_PIECE_MIN");
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                           kLegacySoloPieceUs, kLegacyReadPieceUs);
        ctrl.admit(0, 501, 0);
        ctrl.admit(1, 502, 32768);

        std::vector<std::uint32_t> read_sizes;
        std::uint32_t done = 0;
        std::size_t small_256 = 0;
        while (done < 32768) {
            auto u = ctrl.next_unit();
            if (u.kind == UnitKind::None) break;
            if (u.kind == UnitKind::WriteRound) {
                ctrl.record_write_round( 30'000);
            } else if (u.kind == UnitKind::ReadPiece) {
                read_sizes.push_back(u.tokens);
                if (u.tokens == 256) ++small_256;
                const std::uint64_t elapsed_us = (read_sizes.size() == 1 && u.tokens == 256)
                    ? 810'000ULL
                    : (500'000ULL + 450ULL * u.tokens);
                done += u.tokens;
                ctrl.record_read_piece(1, u.tokens, elapsed_us, (done >= 32768));
            }
        }
        check(read_sizes.size() >= 8, "ran multiple pieces");
        check(small_256 <= 1, "at most 1 piece of 256 tokens under continuous writer + fixed overhead");
        const std::uint32_t settled = read_sizes[read_sizes.size() - 2];
        check(settled >= 512,
              "continuous writer with fixed per-piece overhead must not collapse reader below 512 tokens");
        check(settled <= 1024,
              "while a chat writes, a reading piece stays at the writer-active cap (1,024): the no-writer widening must not apply");
        std::printf("PASS FlashPieceController: continuous writer (min=%d) settled at %u tokens (%zu pieces, small_256=%zu)\n",
                    min_cfg ? 512 : 256, settled, read_sizes.size(), small_256);
    }

    {
        unsetenv("STARLIGHT_FN_PIECE_MIN");
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192);
        ctrl.admit(0, 503, 0);
        ctrl.admit(1, 504, 16384);
        std::size_t small_256 = 0;
        std::uint32_t piece3 = 0;
        for (int p = 0; p < 3; ++p) {
            auto u = ctrl.next_unit();
            while (u.kind == UnitKind::WriteRound) {
                ctrl.record_write_round( 30'000);
                u = ctrl.next_unit();
            }
            check(u.kind == UnitKind::ReadPiece && u.lane == 1, "read piece scheduled during spike recovery");
            if (u.tokens == 256) ++small_256;
            if (p == 2) piece3 = u.tokens;
            const std::uint64_t elapsed_us = (p == 0) ? 950'000ULL : (p == 1 ? 450'000ULL : 600'000ULL);
            ctrl.record_read_piece(1, u.tokens, elapsed_us, false);
        }
        check(piece3 >= 512, "fast Piece 2 unlocks >= 512 tokens on Piece 3 after slow cold Piece 1");
        check(small_256 <= 2, "spike recovery limits 256-token pieces");
        std::printf("PASS FlashPieceController: fast recovery after slow cold Piece 1 (piece3=%u, 256s=%zu)\n",
                    piece3, small_256);
    }
}

static void test_warm_lane_then_cold_prompt() {
    FlashPieceController ctrl( 2, 1024);
    ctrl.admit(0, 601, 0);
    ctrl.admit(1, 602, 128);
    auto uw = ctrl.next_unit();
    for (int r = 0; r < 64 && uw.kind == UnitKind::WriteRound; ++r) {
        ctrl.record_write_round(20'000);
        uw = ctrl.next_unit();
    }
    check(uw.kind == UnitKind::ReadPiece && uw.lane == 1 && uw.tokens == 128, "cached turn reads 128 tokens");
    ctrl.record_read_piece(1, 128, 128ULL * 40ULL, true);
    ctrl.finish_or_cancel(1, 50000);

    ctrl.admit(1, 603, 16384);
    auto u1 = ctrl.next_unit();
    for (int r = 0; r < 128 && u1.kind == UnitKind::WriteRound; ++r) {
        ctrl.record_write_round(20'000);
        u1 = ctrl.next_unit();
    }
    check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens == 256,
          "warm-lane new cold prompt must probe piece 1 at <=256 tokens");
    ctrl.record_read_piece(1, u1.tokens, u1.tokens * 4000ULL, false);
    auto u2 = ctrl.next_unit();
    for (int r = 0; r < 128 && u2.kind == UnitKind::WriteRound; ++r) {
        ctrl.record_write_round(20'000);
        u2 = ctrl.next_unit();
    }
    check(u2.kind == UnitKind::ReadPiece && u2.lane == 1 && u2.tokens == 256,
          "warm-lane new cold prompt re-seeds from piece 1 cost (piece 2 stays 256 at 4000 us/tok)");
    std::printf("PASS FlashPieceController: warm-lane -> cold-prompt resets probe & re-seeds rate (256 -> 256)\n");
}

static void test_inter_answer_gap_stays_multi_read_cap() {
    FlashPieceController ctrl( 2, 1024);
    ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                        4'500'000ULL, 4'000'000ULL);
    ctrl.admit(0, 501, 0);
    ctrl.finish_or_cancel(0, 2048);

    ctrl.admit(1, 502, 60000);
    auto u1 = ctrl.next_unit();
    check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens <= 1024,
          "inter-answer gap right after neighbor finish caps at max_piece_tokens (<= 1024)");
    ctrl.record_read_piece(1, u1.tokens, u1.tokens * 250ULL, false);
    auto u2 = ctrl.next_unit();
    check(u2.kind == UnitKind::ReadPiece && u2.lane == 1 && u2.tokens == 1024,
          "measured warm inter-answer gap caps at 1024 tokens");

    ctrl.admit(0, 503, 3079);
    auto u3 = ctrl.next_unit();
    if (u3.kind == UnitKind::ReadPiece && u3.lane == 1) {
        check(u3.tokens == 1024, "lane 1 stays capped at 1024 right after lane 0 finished");
        ctrl.record_read_piece(1, u3.tokens, u3.tokens * 250ULL, false);
        u3 = ctrl.next_unit();
    }
    check(u3.kind == UnitKind::ReadPiece && u3.lane == 0 && u3.tokens == 3079,
          "two concurrent readers use multi_read_cap (3079-token turn runs whole)");
    std::printf("PASS FlashPieceController: inter-answer gap caps at 1024 while two-reader multi-read keeps 8192\n");
}

static void test_write_lead_preserves_headroom_for_planted_target() {
    {
        FlashPieceController ctrl( 2, 1024);
        check(ctrl.config().target_piece_us == 1'000'000U, "default target_piece_us == 1000ms");
        check(ctrl.config().write_lead_us == 1'400'000U, "default write_lead_us == 1400ms");
    }
    {
        setenv("STARLIGHT_FN_TARGET_PIECE_US", "600000", 1);
        FlashPieceController ctrl( 2, 1024);
        unsetenv("STARLIGHT_FN_TARGET_PIECE_US");
        check(ctrl.config().target_piece_us == 600'000U, "planted target_piece_us == 600ms");
        check(ctrl.config().write_lead_us == 1'000'000U, "planted target preserves 400ms write_lead_us headroom (1000ms)");
    }
    {
        setenv("STARLIGHT_FN_TARGET_PIECE_US", "1000000", 1);
        setenv("STARLIGHT_FN_WRITE_LEAD_US", "1000000", 1);
        FlashPieceController ctrl( 2, 1024);
        unsetenv("STARLIGHT_FN_TARGET_PIECE_US");
        unsetenv("STARLIGHT_FN_WRITE_LEAD_US");
        check(ctrl.config().write_lead_us == 1'000'000U, "explicit STARLIGHT_FN_WRITE_LEAD_US overrides headroom");
    }
    std::printf("PASS FlashPieceController: write_lead_us preserves 400ms headroom for default and planted targets\n");
}

static void test_kv_slots_policy_predicate() {
    using starlight::flash_next::idle_lane_should_evict;
    using starlight::flash_next::kv_rearm_cooldown_seconds;
    using starlight::flash_next::kv_slots_default_enabled;
    using starlight::flash_next::kv_slots_enabled;
    using starlight::flash_next::kv_slots_should_rearm_after_idle;
    using starlight::flash_next::kv_slots_should_retire_for_concurrent;

    check(kv_slots_default_enabled( true, 1, false),
          "q4 + single lane + car off -> kv slots enabled at boot");
    check(kv_slots_default_enabled( true, 1, true),
          "q4 + single lane + car on -> kv slots enabled at boot (Matrix unchanged)");
    check(kv_slots_default_enabled( true, 2, false),
          "q4 + 2 lanes + car off -> kv slots enabled at boot");
    check(kv_slots_default_enabled( true, 2, true),
          "q4 + 2 lanes + car on -> kv slots enabled at boot for lone-chat speed parity");
    check(!kv_slots_default_enabled( false, 1, false),
          "non-q4 -> kv slots disabled");

    check(!kv_slots_should_retire_for_concurrent(true, 1, nullptr), "1 active lane does not retire KV-tail");
    check(kv_slots_should_retire_for_concurrent(true, 2, nullptr), "2 active lanes with CAR retires KV-tail");
    check(!kv_slots_should_retire_for_concurrent(false, 2, nullptr), "CAR off does not force-retire KV-tail");
    check(!kv_slots_should_retire_for_concurrent(true, 2, "1"), "STARLIGHT_FN_KV_SLOTS=1 blocks concurrent retire");
    check(!kv_slots_should_rearm_after_idle(true, 2, 60.0, 30.0, nullptr), "active_lanes=2 never re-arms");
    check(!kv_slots_should_rearm_after_idle(true, 1, 10.0, 30.0, nullptr), "cooldown not elapsed does not re-arm");
    check(kv_slots_should_rearm_after_idle(true, 1, 30.0, 30.0, nullptr), "single/idle after cooldown re-arms");
    check(!kv_slots_should_rearm_after_idle(true, 0, 60.0, 30.0, "0"), "STARLIGHT_FN_KV_SLOTS=0 blocks re-arm");
    check(kv_rearm_cooldown_seconds(nullptr) == 30.0, "default cooldown is 30s");
    check(kv_rearm_cooldown_seconds("5.5") == 5.5, "env cooldown parses seconds");

    {
        using starlight::flash_next::VictimL2;
        VictimL2 l2;
        l2.init(3);
        l2.activate(0);
        l2.activate(1);
        l2.activate(2);
        const int s1 = l2.alloc_save(101);
        const int s2 = l2.alloc_save(102);
        const int s3 = l2.alloc_save(103);
        check(s1 >= 0 && s2 >= 0 && s3 >= 0 && s1 != s2 && s2 != s3 && s1 != s3,
              "VictimL2 saves fill distinct activated foreign slots");
        const int hit = l2.claim_hit(102);
        check(hit == s2, "VictimL2 claim_hit locates resident backup slot");
        check(l2.claim_hit(102) == -1, "VictimL2 held slot cannot be double-claimed");
        const int s4 = l2.alloc_save(104);
        check(s4 == s1 && s4 != s2, "VictimL2 alloc_save skips held promoted slot while D2D reads it");
        l2.release_hit(hit);
        check(!l2.retire(hit), "retiring released free L2 slot reports not live");
        check(l2.retire(s3), "retiring live L2 slot reports live");
        check(l2.claim_hit(103) == -1, "retired L2 key is no longer claimable");
        l2.flush();
        check(l2.claim_hit(104) == -1, "flush clears remaining live L2 keys");
        l2.activate(hit);

        const int u0 = l2.alloc_save(201, 10ULL, 4ULL);
        const int u1 = l2.alloc_save(202, 10ULL, 4ULL);
        check(u0 >= 0 && u1 >= 0 && u0 != u1, "in-place L2 fills remaining live slots");
        const int uh0 = l2.use_hit(201, 11ULL);
        check(uh0 == u0, "use_hit returns live slot");
        l2.release_use(uh0);
        check(l2.use_hit(201, 12ULL) == u0, "release_use retains expert key at MRU for repeated hits");
        l2.release_use(uh0);
        check(l2.alloc_save(203, 13ULL, 4ULL) == -1, "min_age=4 protects recently used L2 slots from same-pipeline overwrite");
        check(l2.alloc_save(203, 14ULL, 4ULL) == u1, "once aged past min_age, alloc_save evicts LRU (202) and keeps MRU (201)");
    }

    check(!idle_lane_should_evict(true, true, 50000, 1000.0, 900), "busy lane is never evicted");
    check(!idle_lane_should_evict(false, false, 50000, 1000.0, 900), "never-finished lane is not evicted");
    check(!idle_lane_should_evict(false, true, 0, 1000.0, 900), "empty retained lane needs no eviction");
    check(!idle_lane_should_evict(false, true, 50000, 899.9, 900), "below TTL does not evict");
    check(idle_lane_should_evict(false, true, 50000, 900.0, 900), "at TTL evicts idle retained lane");
    check(!idle_lane_should_evict(false, true, 50000, 9999.0, 0), "ttl=0 disables eviction");

    check(!kv_slots_enabled(true, 1, false, "0"), "STARLIGHT_FN_KV_SLOTS=0 forces off");
    check(kv_slots_enabled(true, 2, true, "1"), "STARLIGHT_FN_KV_SLOTS=1 keeps on");
    check(kv_slots_enabled(true, 2, true, ""), "empty env falls back to default (enabled at boot)");
    check(kv_slots_enabled(true, 2, true, nullptr), "nullptr env falls back to default (enabled at boot)");
    check(!kv_slots_default_enabled(false, 2, true), "non-q4 + 2 lanes + car on -> still disabled at boot");
    check(kv_slots_enabled(false, 1, false, "1"), "STARLIGHT_FN_KV_SLOTS=1 forces on a non-q4 KV");
    check(!kv_slots_enabled(false, 2, true, ""), "empty env falls back to the default for a non-q4 KV (off)");
    check(!kv_slots_should_retire_for_concurrent(true, 0, nullptr), "no active lane does not retire KV-tail");
    check(kv_slots_should_retire_for_concurrent(true, 2, ""), "an empty STARLIGHT_FN_KV_SLOTS overrides nothing (2 lanes retire)");
    check(kv_slots_should_retire_for_concurrent(true, 2, "0"), "STARLIGHT_FN_KV_SLOTS=0 overrides nothing either (nothing is lent to retire)");
    check(!kv_slots_should_retire_for_concurrent(false, 3, nullptr), "3 lanes with CAR off do not retire");
    check(!kv_slots_should_rearm_after_idle(false, 1, 60.0, 30.0, nullptr), "CAR off never re-arms (nothing was retired)");
    check(kv_slots_should_rearm_after_idle(true, 0, 30.0, 30.0, nullptr), "zero active lanes (the idle server) re-arms after the cooldown");
    check(kv_slots_should_rearm_after_idle(true, 1, 10.0, 0.0, nullptr), "a cooldown of 0 re-arms at once");
    check(kv_slots_should_rearm_after_idle(true, 1, 10.0, 5.0, ""), "an empty STARLIGHT_FN_KV_SLOTS does not block the re-arm");
    check(!kv_slots_should_rearm_after_idle(true, 1, 5.0, 10.0, nullptr), "5 s into a 10 s cooldown does not re-arm");
    check(kv_slots_should_rearm_after_idle(true, 1, 10.0, -5.0, nullptr), "a negative cooldown passed to the predicate does not block the re-arm");
    check(kv_rearm_cooldown_seconds("") == 30.0, "an empty STARLIGHT_FN_KV_REARM_COOLDOWN_S is the default");
    check(kv_rearm_cooldown_seconds("0") == 0.0, "a cooldown of 0 parses");
    check(kv_rearm_cooldown_seconds("-3") == 0.0, "a negative cooldown is 0, not a wait that never ends");
    check(!idle_lane_should_evict(false, true, 50000, 1e9, -5), "a negative TTL (--idle-lane-ttl-s below 0 is clamped to 0 by main) evicts nothing");
    check(!idle_lane_should_evict(true, true, 50000, 1e9, 900), "a lane that is busy and retained past the TTL is still not evicted");
    check(idle_lane_should_evict(false, true, 1, 900.0, 900), "one retained token past the TTL is enough");
    std::printf("PASS kv_slots_policy: dynamic concurrent retire, idle cooldown re-arm, and idle-lane TTL\n");
}

static void test_cancel_in_flight_skips_reprobe_and_serves_sibling() {
    FlashPieceController ctrl( 2, 1024);
    ctrl.enable_adaptive_no_writer_caps( 16384, 8192,
                                        4'500'000ULL, 4'000'000ULL);
    ctrl.admit(0, 601, 72);
    ctrl.record_read_piece(0, 72, 288'000ULL, true);
    ctrl.finish_or_cancel(0, 72);

    ctrl.admit(0, 602, 3500);
    ctrl.admit(1, 603, 72);

    ctrl.mark_cancel_in_flight(0);
    auto u = ctrl.next_unit();
    check(u.kind == UnitKind::ReadPiece && u.lane == 1 && u.tokens == 72,
          "cancel in flight skips cold probe on lane 0 and immediately serves sibling lane 1");
    check(!ctrl.has_free_lane(), "cancelling lane stays busy until finish_or_cancel completes");

    ctrl.finish_or_cancel(0, 0);
    check(ctrl.has_free_lane(), "lane 0 frees after finish_or_cancel");
    std::printf("PASS FlashPieceController: cancel-in-flight skips re-probe and serves sibling immediately\n");
}

static void test_default_no_writer_budgets_stay_inside_the_silence_bound() {
    using starlight::flash_next::multichat::kNoWriterReadPieceUsDefault;
    using starlight::flash_next::multichat::kNoWriterSoloPieceUsDefault;
    using starlight::flash_next::multichat::kTp2SplitPieceUsDefault;
    using starlight::flash_next::multichat::kWriterSilenceBoundUs;

    check(kTp2SplitPieceUsDefault == 850'000ULL, "the two-card split's piece budget is the 0.85 s it was measured at");
    check(kTp2SplitPieceUsDefault < kWriterSilenceBoundUs, "the two-card split's piece budget is under the silence bound");

#if !defined(STARLIGHT_FN_GFX1100)
    check(kWriterSilenceBoundUs == 1'500'000ULL, "the silence bound is 1.5 s");
    check(kNoWriterSoloPieceUsDefault == 4'500'000ULL, "other builds: the default solo reading-piece budget is the 4.5 s every other card was accepted with");
    check(kNoWriterReadPieceUsDefault == 4'000'000ULL, "other builds: the default shared-reader piece budget is the 4.0 s every other card was accepted with");
    {
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192);
        const std::string plan = ctrl.describe();
        check(plan.find("solo 16384 tokens or 4500000 us, several readers 8192 tokens or 4000000 us") != std::string::npos,
              "other builds: the engine's start plan holds the 4.5 s / 4.0 s budgets");
    }
    std::printf("PASS FlashPieceController: default no-writer budgets of every build but the 7900's stay 4.5 s solo / 4.0 s shared\n");
#else

    check(kWriterSilenceBoundUs == 1'500'000ULL, "the silence bound is 1.5 s");
    check(kNoWriterSoloPieceUsDefault < kWriterSilenceBoundUs, "default solo reading-piece budget is under the silence bound");
    check(kNoWriterReadPieceUsDefault < kWriterSilenceBoundUs, "default shared-reader piece budget is under the silence bound");

    struct Rate { std::uint64_t us_per_token; std::uint32_t solo_tokens; };
    const Rate rates[] = {{226, 6144}, {600, 2304}, {1000, 1344}, {1070, 1280}};
    for (const Rate& r : rates) {
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192);
        ctrl.admit(0, 601, 200000);
        auto u1 = ctrl.next_unit();
        check(u1.kind == UnitKind::ReadPiece && u1.lane == 0 && u1.tokens == 1344,
              "default budget: the unmeasured solo piece is 1.4 s at the 1000 us/token default = 1344 tokens");
        ctrl.record_read_piece(0, u1.tokens, u1.tokens * r.us_per_token, false);

        auto u2 = ctrl.next_unit();
        check(u2.kind == UnitKind::ReadPiece && u2.lane == 0 && u2.tokens == r.solo_tokens,
              "default budget: the measured solo piece is the 1.4 s budget divided by the rate");
        check(static_cast<std::uint64_t>(u2.tokens) * r.us_per_token <= kNoWriterSoloPieceUsDefault,
              "default budget: a solo reading piece runs at most the default solo budget");
        check(u2.tokens >= 1024, "default budget: a solo piece never collapses below the 1,024-token base piece");
        ctrl.record_read_piece(0, u2.tokens, u2.tokens * r.us_per_token, false);

        ctrl.admit(1, 602, 200000);
        auto u3 = ctrl.next_unit();
        check(u3.kind == UnitKind::ReadPiece && u3.lane == 0,
              "default budget: the measured lane keeps its turn when a second reader arrives");
        check(static_cast<std::uint64_t>(u3.tokens) * r.us_per_token <= kNoWriterReadPieceUsDefault,
              "default budget: a shared-reader piece runs at most the default shared budget");
        check(u3.tokens >= 1024, "default budget: a shared-reader piece never collapses below the 1,024-token base piece");
    }
    std::printf("PASS FlashPieceController: default no-writer budgets (1.4 s) keep every reading piece under the 1.5 s silence bound\n");
#endif
}

namespace {
struct Pick {
    int lane;
    std::uint32_t tokens;
    bool operator==(const Pick& o) const { return lane == o.lane && tokens == o.tokens; }
};
struct Admit { int after_unit; int lane; std::uint32_t tokens; };

std::vector<Pick> run_scenario(bool rule_on, const std::vector<Admit>& admits, int units) {
    ::setenv("STARLIGHT_FN_SHORT_FIRST", rule_on ? "1" : "0", 1);
    FlashPieceController ctrl( 4, 1024);
    ::unsetenv("STARLIGHT_FN_SHORT_FIRST");
    std::vector<std::uint32_t> left(4, 0);
    std::vector<Pick> out;
    std::uint64_t job = 800;
    auto admit_due = [&](int n) {
        for (const Admit& a : admits) {
            if (a.after_unit == n) {
                ctrl.admit(a.lane, ++job, a.tokens);
                left[static_cast<std::size_t>(a.lane)] = a.tokens;
            }
        }
    };
    admit_due(0);
    for (int i = 0; i < units; ++i) {
        auto u = ctrl.next_unit();
        if (u.kind == UnitKind::None) break;
        if (u.kind == UnitKind::WriteRound) {
            out.push_back({-1, 0});
            ctrl.record_write_round(20'000);
        } else {
            out.push_back({static_cast<int>(u.lane), u.tokens});
            auto& l = left[u.lane];
            l -= std::min(l, u.tokens);
            ctrl.record_read_piece(static_cast<int>(u.lane), u.tokens, 1000ULL * u.tokens, l == 0);
        }
        admit_due(i + 1);
    }
    return out;
}

int first_read_of(const std::vector<Pick>& v, int lane) {
    for (std::size_t i = 0; i < v.size(); ++i) if (v[i].lane == lane) return static_cast<int>(i);
    return -1;
}
}

static void test_short_read_goes_first_once_and_changes_nothing_else() {
    {
        const auto off = run_scenario(false, {{0, 0, 3000}, {0, 1, 72}}, 200);
        const auto on  = run_scenario(true,  {{0, 0, 3000}, {0, 1, 72}}, 200);
        check(!off.empty() && off[0].lane == 0 && off[0].tokens >= 512, "rule off: the long read's first piece runs first (the old order, the red case)");
        check(!on.empty() && on[0].lane == 1 && on[0].tokens == 72, "rule on: the 72-token read runs first, whole, in one piece");
        check(first_read_of(on, 0) > first_read_of(on, 1), "rule on: the long read still gets its piece right after (it is passed once, not dropped)");
    }
    {
        const auto on = run_scenario(true, {{0, 2, 0}, {0, 0, 3000}, {0, 1, 72}}, 200);
        const int r0 = first_read_of(on, 0), r1 = first_read_of(on, 1);
        check(r1 >= 0 && r0 >= 0 && r1 < r0, "rule on, a writer present: the short read runs before the long read's first piece");
    }
    {
        const auto on = run_scenario(true, {{0, 0, 3000}, {0, 1, 72}, {1, 2, 64}}, 200);
        const int r0 = first_read_of(on, 0), r2 = first_read_of(on, 2);
        check(r0 >= 0 && r2 >= 0 && r0 < r2, "once per long read: a second short chat waits behind the long read's first piece (a stream of short chats cannot starve it)");
    }
    struct Same { const char* what; std::vector<Admit> admits; int units; };
    const Same same[] = {
        {"two long reads keep their arrival order",                     {{0, 0, 3000}, {0, 1, 2000}},              8},
        {"two short reads keep their arrival order",                    {{0, 0, 100}, {0, 1, 72}},                  8},
        {"a read just above the smallest piece (700) is not passed",    {{0, 0, 3000}, {0, 1, 700}},                8},
        {"a short read that arrived first is already first",            {{0, 0, 72}, {0, 1, 3000}},                 8},
        {"a read that has begun is never passed",                       {{0, 0, 3000}, {1, 1, 72}},                 8},
        {"a short chat that arrives after the long read began waits",   {{0, 0, 200000}, {2, 1, 72}},               8},
    };
    for (const Same& s : same) {
        const auto off = run_scenario(false, s.admits, s.units);
        const auto on  = run_scenario(true,  s.admits, s.units);
        check(!off.empty() && off == on, s.what);
    }
    {
        ::setenv("STARLIGHT_FN_SHORT_FIRST", "1", 1);
        FlashPieceController ctrl( 2, 1024);
        ::unsetenv("STARLIGHT_FN_SHORT_FIRST");
        ctrl.admit(0, 901, 3000);
        ctrl.admit(1, 902, 72);
        auto u = ctrl.next_unit();
        check(u.kind == UnitKind::ReadPiece && u.lane == 1, "reused lane, first read: the short read goes first");
        ctrl.finish_or_cancel(0);
        ctrl.finish_or_cancel(1);
        ctrl.admit(0, 903, 3000);
        ctrl.admit(1, 904, 72);
        auto v = ctrl.next_unit();
        check(v.kind == UnitKind::ReadPiece && v.lane == 1 && v.tokens == 72, "reused lane, second long read: passed again (the flag is reset at admission)");
    }
    {
        ::unsetenv("STARLIGHT_FN_SHORT_FIRST");
        FlashPieceController dflt( 2, 1024);
        dflt.admit(0, 911, 3000);
        dflt.admit(1, 912, 72);
        auto u = dflt.next_unit();
#if defined(STARLIGHT_FN_GFX1100)
        check(u.kind == UnitKind::ReadPiece && u.lane == 1, "no environment setting: the rule is ON by default");
#else
        check(u.kind == UnitKind::ReadPiece && u.lane == 0, "no environment setting: the rule is OFF by default in every build but the RX 7900 XTX's (the order each card was accepted with)");
#endif
        ::setenv("STARLIGHT_FN_SHORT_FIRST", "0", 1);
        FlashPieceController off( 2, 1024);
        ::unsetenv("STARLIGHT_FN_SHORT_FIRST");
        off.admit(0, 913, 3000);
        off.admit(1, 914, 72);
        auto w = off.next_unit();
        check(w.kind == UnitKind::ReadPiece && w.lane == 0, "STARLIGHT_FN_SHORT_FIRST=0: the old arrival order");
    }
    std::printf("PASS FlashPieceController: short read first - once per long read, nothing else reordered, A/B switch\n");
}

static void test_short_read_first_ignores_a_chat_that_is_leaving() {
    ::setenv("STARLIGHT_FN_SHORT_FIRST", "1", 1);
    FlashPieceController ctrl( 2, 1024);
    ::unsetenv("STARLIGHT_FN_SHORT_FIRST");
    ctrl.admit(0, 921, 3000);
    ctrl.admit(1, 922, 72);
    ctrl.mark_cancel_in_flight(1);
    auto u = ctrl.next_unit();
    check(u.kind == UnitKind::ReadPiece && u.lane == 0, "a short chat that is leaving is not passed ahead of the long read, and its read is not served");
    check(!ctrl.lane_meta(0).jumped, "nothing is recorded as passed when the short chat was leaving");
    std::printf("PASS FlashPieceController: short read first ignores a chat that is leaving (cancel in flight)\n");
}

static std::uint32_t reader_piece_after_writer_left(const char* grace_us, int read_pieces_after, std::uint32_t read_piece_us) {
    if (grace_us) setenv("STARLIGHT_FN_WRITER_GRACE_US", grace_us, 1); else unsetenv("STARLIGHT_FN_WRITER_GRACE_US");
    setenv("STARLIGHT_FN_PIECE_MIN", "256", 1);
    setenv("STARLIGHT_FN_TARGET_PIECE_US", "750000", 1);
    FlashPieceController ctrl( 2, 1024);
    ctrl.enable_adaptive_no_writer_caps( 16384, 8192, 4'500'000ULL, 4'000'000ULL);
    ctrl.admit(0, 601, 0);
    ctrl.admit(1, 602, 100000);
    bool measured = false;
    for (int i = 0; i < 400 && !measured; ++i) {
        const auto u = ctrl.next_unit();
        if (u.kind == UnitKind::ReadPiece) { ctrl.record_read_piece(1, u.tokens, u.tokens * 3000ULL, false); measured = true; }
        else if (u.kind == UnitKind::WriteRound) ctrl.record_write_round(24'000);
        else break;
    }
    ctrl.finish_or_cancel(0, 33);
    for (int k = 0; k < read_pieces_after; ++k) ctrl.record_read_piece(1, 256, read_piece_us, false);
    const auto u = ctrl.next_unit();
    return (measured && u.kind == UnitKind::ReadPiece && u.lane == 1) ? u.tokens : 0;
}

static void test_writer_grace() {
    const char* saved_c = std::getenv("STARLIGHT_FN_PIECE_MIN");
    const std::string saved = saved_c ? saved_c : "";
    const bool had = saved_c != nullptr;
    check(reader_piece_after_writer_left(nullptr, 0, 800'000) == 256, "no environment setting: this build has no grace, so M1's inter-answer rule holds the reader to the ordinary piece (256) right after another lane's answer");
    check(reader_piece_after_writer_left("0", 0, 800'000) == 256, "no grace (0): the same, M1's inter-answer rule holds the reader to the ordinary piece (256)");
    check(reader_piece_after_writer_left("5000000", 0, 800'000) == 256, "grace 5 s: right after a writer's last round the reader's piece is the ordinary one (256), not widened");
    check(reader_piece_after_writer_left("5000000", 4, 800'000) == 256, "grace 5 s: 3.2 s of reading later the piece is still the ordinary one");
    check(reader_piece_after_writer_left("5000000", 6, 800'000) > 1024, "grace 5 s: after 4.8 s + the first piece (5.6 s) of reading without a writing round the piece widens");
    check(reader_piece_after_writer_left("5000000", 100, 800'000) > 1024, "grace 5 s: a long quiet read keeps the wide pieces");
    {
        setenv("STARLIGHT_FN_WRITER_GRACE_US", "5000000", 1);
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192);
        ctrl.admit(1, 611, 100000);
        const auto u0 = ctrl.next_unit();
        check(u0.kind == UnitKind::ReadPiece && u0.tokens > 1024, "a reader alone on a server that has never written widens at once (nobody wrote since the start)");
        ctrl.record_read_piece(1, u0.tokens, u0.tokens * 3000ULL, false);
        ctrl.admit(0, 612, 0);
        ctrl.record_write_round(24'000);
        ctrl.finish_or_cancel(0, 33);
        const auto u1 = ctrl.next_unit();
        check(u1.kind == UnitKind::ReadPiece && u1.lane == 1 && u1.tokens <= 1024, "a writing round starts the grace again: the next piece of the reader is an ordinary one");
    }
    {
        setenv("STARLIGHT_FN_WRITER_GRACE_US", "5000000", 1);
        FlashPieceController ctrl( 2, 1024);
        ctrl.enable_adaptive_no_writer_caps( 16384, 8192);
        ctrl.admit(0, 621, 0);
        ctrl.record_write_round(24'000);
        ctrl.finish_or_cancel(0, 33);
        ctrl.admit(0, 622, 100000);
        const auto u = ctrl.next_unit();
        check(u.kind == UnitKind::ReadPiece && u.lane == 0 && u.tokens > 1024, "a lane's own answer does not start the grace: its next prompt widens at once");
        FlashPieceController two( 2, 1024);
        two.enable_adaptive_no_writer_caps( 16384, 8192);
        two.admit(1, 623, 0);
        two.record_write_round(24'000);
        two.finish_or_cancel(1, 33);
        two.admit(0, 624, 100000);
        const auto u2 = two.next_unit();
        check(u2.kind == UnitKind::ReadPiece && u2.lane == 0 && u2.tokens <= 1024, "another lane's answer starts the grace: the reader's piece is an ordinary one");
    }
    if (had) setenv("STARLIGHT_FN_PIECE_MIN", saved.c_str(), 1); else unsetenv("STARLIGHT_FN_PIECE_MIN");
    unsetenv("STARLIGHT_FN_WRITER_GRACE_US");
    unsetenv("STARLIGHT_FN_TARGET_PIECE_US");
    std::printf("PASS FlashPieceController: a reader's widening waits for the writer's grace (0 = none, 5 s)\n");
}


static void test_idle_ttl_lane_meta() {
    using starlight::flash_next::idle_lane_should_evict;
    FlashPieceController ctrl( 2, 1024);
    check(!ctrl.lane_meta(0).ever_finished && !ctrl.lane_meta(1).ever_finished, "a lane that never ran a chat is not ever_finished");

    const int l0 = ctrl.pick_free_lane({0, 0});
    ctrl.admit(l0, 7, 0, "key-A");
    check(ctrl.lane_meta(l0).busy && !ctrl.lane_meta(l0).ever_finished, "a lane running a chat is busy and not yet ever_finished");
    const auto t_before = std::chrono::steady_clock::now();
    ctrl.finish_or_cancel(l0, 50000);
    const auto t_after = std::chrono::steady_clock::now();
    const auto& m0 = ctrl.lane_meta(l0);
    check(!m0.busy && m0.ever_finished, "a lane that ended a chat is free and ever_finished");
    check(m0.last_finish_at >= t_before && m0.last_finish_at <= t_after, "last_finish_at is the moment the chat ended");
    check(m0.retained_tokens == 50000, "the lane keeps what it retained");
    check(m0.owner_key == "key-A", "the lane keeps its key until it is evicted");
    check(!ctrl.lane_meta(1 - l0).ever_finished, "the other lane is untouched");
    const bool would_fire = idle_lane_should_evict(m0.busy, m0.ever_finished, m0.retained_tokens, 1e9, 900);

    ctrl.clear_retained(l0);
    const auto& e0 = ctrl.lane_meta(l0);
    check(!e0.ever_finished, "an evicted lane is not ever_finished (the TTL cannot fire on it again before its next chat ends)");
    check(e0.retained_tokens == 0, "an evicted lane retains nothing");
    check(e0.owner_key.empty(), "an evicted lane keeps no key");
    check(!ctrl.lane_meta(1 - l0).ever_finished && ctrl.lane_meta(1 - l0).owner_key.empty(), "clear_retained on one lane leaves the other alone");

    const int l1 = ctrl.pick_free_lane({0, 0});
    ctrl.admit(l1, 8, 0, "key-B");
    ctrl.finish_or_cancel(l1, 0);
    const auto& m1 = ctrl.lane_meta(l1);
    check(m1.ever_finished && m1.retained_tokens == 0, "a cancelled lane ended a chat and kept nothing");
    check(!idle_lane_should_evict(m1.busy, m1.ever_finished, m1.retained_tokens, 1e9, 900), "... so the TTL never fires on it");
    check(would_fire, "and the TTL would have fired on that lane before the eviction");

    const auto snap = [&] {
        std::vector<std::tuple<bool, std::uint32_t, std::string>> s;
        for (int l = 0; l < ctrl.num_lanes(); ++l) {
            const auto& x = ctrl.lane_meta(l);
            s.emplace_back(x.ever_finished, x.retained_tokens, x.owner_key);
        }
        return s;
    };
    const auto before = snap();
    ctrl.clear_retained(-1);
    ctrl.clear_retained(ctrl.num_lanes());
    check(snap() == before, "clear_retained outside the lanes changes nothing");
    std::printf("PASS FlashPieceController: the idle-TTL lane fields (ever_finished, last_finish_at, retained, owner key)\n");
}

int main() {
    test_short_read_goes_first_once_and_changes_nothing_else();
    test_short_read_first_ignores_a_chat_that_is_leaving();
    test_zero_loan_1024_pieces_and_interleaving();
    test_prefix_reuse_lane_choice_and_cancel();
    test_api_key_lane_affinity();
    test_adaptive_no_writer_read_caps();
    test_slow_backend_time_bound();
    test_default_no_writer_budgets_stay_inside_the_silence_bound();
    test_continuous_writer_does_not_starve_overhead_reader();
    test_warm_lane_then_cold_prompt();
    test_inter_answer_gap_stays_multi_read_cap();
    test_write_lead_preserves_headroom_for_planted_target();
    test_kv_slots_policy_predicate();
    test_cancel_in_flight_skips_reprobe_and_serves_sibling();
    test_writer_grace();
    test_idle_ttl_lane_meta();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
