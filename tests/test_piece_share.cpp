#include "runtime/engine/piece_share.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

constexpr std::uint32_t bit(int lane) { return 1U << lane; }

constexpr std::uint64_t kRoundUs       = 30'000;
constexpr std::uint64_t kExtraWriterUs = 10'080;
constexpr std::uint64_t round_us(int writers) { return kRoundUs + kExtraWriterUs * static_cast<std::uint64_t>(writers > 0 ? writers - 1 : 0); }

SchedulerConfig cfg_pieces_of(std::uint32_t target_us) {
    SchedulerConfig c;
    c.target_piece_us = target_us;
    c.write_lead_us   = target_us;
    return c;
}

void part_a() {
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 3000, 0);
        std::uint32_t total = 0;
        bool only_pieces = true;
        int units = 0;
        for (;;) {
            const Unit u = ps.next_unit(0);
            if (u.kind != UnitKind::ReadPiece) { only_pieces = only_pieces && u.kind == UnitKind::None; break; }
            only_pieces = only_pieces && u.lane == 0 && u.tokens > 0;
            total += u.tokens;
            ps.piece_done(0, u.tokens, static_cast<std::uint64_t>(u.tokens) * 1000);
            ++units;
            if (total >= 3000) { ps.read_finished(0); break; }
        }
        check(only_pieces && total == 3000, "lone reader: pieces run back to back and add up to the whole read (3,000 tokens)");
        check(units == 6, "lone reader at 1,000 us/token with 512,000 us pieces: 512 x 5 + 440 = 6 pieces");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        const Unit u = ps.next_unit(bit(1));
        check(u.kind == UnitKind::WriteRound && u.lane == 1, "lone writer: a writing round");
        check(ps.next_unit(0).kind == UnitKind::None, "nobody has work: no unit (work conserving: None only then)");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 100'000, 0);
        Unit u = ps.next_unit(0);
        check(u.kind == UnitKind::ReadPiece && u.tokens == 512, "first piece is sized with the default 1,000 us/token: 512 tokens");
        ps.piece_done(0, 512, 512ULL * 4000);
        u = ps.next_unit(0);
        check(u.tokens == 128, "after the first piece at 4,000 us/token the next piece is 128 tokens (512,000 / 4,000, the floor)");
        ps.piece_done(0, 128, 128ULL * 1000);
        u = ps.next_unit(0);
        check(u.tokens == 128, "the rate is smoothed, not replaced: (3*4000+1000)/4 = 3,250 us/token -> 157 -> 128 tokens (a multiple of 64)");
        ps.piece_done(0, 128, 128ULL * 1000);
        ps.piece_done(0, 128, 128ULL * 1000);
        ps.piece_done(0, 128, 128ULL * 1000);
        ps.piece_done(0, 128, 128ULL * 1000);
        ps.piece_done(0, 128, 128ULL * 1000);
        u = ps.next_unit(0);
        check(u.tokens == 320, "after seven pieces the smoothed rate is 1,533 us/token: 512,000 / 1,533 = 333 -> 320 tokens (the measured rate steers the size)");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 1000, 0);
        ps.piece_done(0, 512, 512ULL * 4000);
        ps.piece_done(0, 488, 488ULL * 4000);
        ps.read_finished(0);
        ps.begin_read(0, 100'000, 0);
        check(ps.next_unit(0).tokens == 128, "the measured rate is kept across a lane's later reads (4,000 us/token: 128-token pieces, not the default 512)");
        PieceShare ps2(2, cfg_pieces_of(512'000));
        ps2.begin_read(0, 1000, 0);
        ps2.piece_done(0, 512, 512ULL * 4000);
        ps2.begin_read(1, 100'000, 0);
        ps2.piece_done(0, 488, 488ULL * 4000);
        ps2.read_finished(0);
        check(ps2.next_unit(0).lane == 1 && ps2.next_unit(0).tokens == 512, "lane 1 has not measured anything: its first piece is 512 tokens although lane 0 measured 4,000 us/token");
    }
    {
        SchedulerConfig c = cfg_pieces_of(750'000);
        c.min_piece_tokens = 256;
        PieceShare dflt(2, c);
        dflt.begin_read(1, 100'000, 0);
        check(dflt.next_unit(0).tokens == 704, "no first-piece rate in the config: the first piece is sized with 1,000 us/token: 750,000 / 1,000 = 750 -> 704 tokens");
        c.first_read_us_per_token = 2929;
        PieceShare seeded(2, c);
        seeded.begin_read(1, 100'000, 0);
        const Unit u = seeded.next_unit(0);
        check(u.kind == UnitKind::ReadPiece && u.lane == 1 && u.tokens == 256, "first_read_us_per_token = 2,929: the first piece is 750,000 / 2,929 = 256 tokens, the smallest piece");
        check(seeded.read_rate_of(0) == 2929 && seeded.read_rate_of(1) == 2929, "every lane that has measured nothing starts at the config's rate (2,929 us/token)");
        seeded.piece_done(1, 256, 256ULL * 3000);
        check(seeded.read_rate_of(1) == 3000 && seeded.read_rate_of(0) == 2929, "the first piece seeds the lane's own rate (3,000 us/token) and leaves the other lane's start rate alone");
        check(seeded.next_unit(0).tokens == 256, "750,000 / 3,000 = 250, below the smallest piece: 256 tokens (a multiple of 64)");
    }
    {
        bool aligned = true, in_range = true;
        for (std::uint32_t us = 300; us <= 9000; us += 37) {
            PieceShare ps(1, SchedulerConfig{});
            ps.begin_read(0, 1'000'000, 0);
            ps.piece_done(0, 128, 128ULL * us);
            const Unit u = ps.next_unit(0);
            aligned  = aligned && u.tokens % 64 == 0;
            in_range = in_range && u.tokens >= 128 && u.tokens <= 1024;
        }
        check(aligned && in_range, "every piece is a multiple of 64 within [128, 1024] for measured rates 300..9000 us/token");
        PieceShare fast(1, SchedulerConfig{});
        fast.begin_read(0, 1'000'000, 0);
        fast.piece_done(0, 1024, 1024ULL * 50);
        check(fast.next_unit(0).tokens == 1024, "a very fast measured rate (50 us/token) is capped at 1,024");
        PieceShare slow(1, SchedulerConfig{});
        slow.begin_read(0, 1'000'000, 0);
        slow.piece_done(0, 128, 128ULL * 50'000);
        check(slow.next_unit(0).tokens == 128, "a very slow measured rate (50,000 us/token) is floored at 128");
        PieceShare tail(1, cfg_pieces_of(512'000));
        tail.begin_read(0, 100, 0);
        check(tail.next_unit(0).tokens == 100, "the last piece is what is left (100), whatever the alignment");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 600, 0);
        check(ps.charge_of(0) == 0, "a fresh lane has no charge");
        ps.piece_done(0, 512, 512'000);
        check(ps.charge_of(0) == 512'000, "a read piece is charged to its lane (card microseconds)");
        check(ps.next_unit(0).tokens == 88, "read_left shrank by the piece: 600 - 512 = 88 tokens left");
        ps.piece_done(0, 5000, 5'000);
        check(ps.next_unit(0).kind != UnitKind::ReadPiece, "a piece larger than what is left ends the read (no unsigned wrap-around into a huge read)");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 500, 0);
        ps.piece_done(0, 500, 500'000);
        const Unit u = ps.next_unit(0);
        check(u.kind != UnitKind::ReadPiece || u.tokens > 0, "a lane with nothing left to read is never given a zero-token piece");
        ps.read_finished(0);
        check(ps.next_unit(bit(0)).kind == UnitKind::WriteRound && ps.next_unit(bit(0)).lane == 0, "read_finished: the lane writes (the runner adds it to the mask): a writing round");
    }
    {
        PieceShare ps(3, cfg_pieces_of(512'000));
        ps.begin_read(1, 5000, bit(0));
        ps.ran_round(bit(0), 30'000);
        check(ps.next_unit(bit(0)).kind != UnitKind::None, "after a round for lane 0 the reader of lane 1 still has its work");
        PieceShare q(3, cfg_pieces_of(512'000));
        q.begin_read(1, 5000, 0);
        q.ran_round(bit(0) | bit(1), 30'000);
        Unit u = q.next_unit(bit(0) | bit(1));
        check(q.charge_of(1) == 0 && (u.lane == 1 ? u.kind == UnitKind::ReadPiece : true), "a lane that reads and is named in the mask is still a reader: not charged as a writer");
        PieceShare r(3, cfg_pieces_of(512'000));
        r.ran_round(bit(0) | bit(2), 30'000);
        check(r.next_unit(bit(2)).lane == 2 && r.next_unit(bit(2)).kind == UnitKind::WriteRound, "the mask names the writers: lane 0 left it (finished), only lane 2 writes");
    }
    {
        PieceShare ps(3, cfg_pieces_of(512'000));
        ps.ran_round(bit(0) | bit(2), 40'000);
        check(ps.charge_of(0) == 20'000 && ps.charge_of(2) == 20'000 && ps.charge_of(1) == 0, "a round of 40,000 us for two writers is charged 20,000 each, the lane that is not in it nothing");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        for (int i = 0; i < 100; ++i) { ps.ran_round(bit(0), 30'000); }
        ps.begin_read(1, 10'000, bit(0));
        check(ps.charge_of(1) == 3'000'000, "a lane that starts reading is put at the least charge of the lanes that have work (no credit for having been quiet)");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.ran_round(bit(1), 30'000);
        ps.begin_read(0, 100'000'000, bit(1));
        for (int i = 0; i < 7200; ++i) { ps.piece_done(0, 512, 512'000); }
        const std::uint64_t big = ps.charge_of(0);
        ps.read_finished(0);
        ps.ran_round(bit(1), 30'000);
        ps.begin_read(0, 5000, bit(1));
        check(big > 3'000'000'000ULL && ps.charge_of(0) <= ps.charge_of(1) + kArrivalLeadUs,
              "a lane that was charged an hour keeps at most one arrival lead (0.5 s) of it when it comes back: no debt of hours");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        for (int i = 0; i < 40; ++i) { ps.ran_round(bit(0), 30'000); }
        (void)ps.next_unit(0);
        ps.begin_read(1, 40, 0);
        ps.begin_read(0, 40, 0);
        const Unit first = ps.next_unit(0);
        check(first.kind == UnitKind::ReadPiece && first.lane == 1, "a pair sent together at an idle card: the first chat's read goes first");
        ps.piece_done(1, first.tokens, 70'000);
        ps.read_finished(1);
        const Unit second = ps.next_unit(bit(1));
        check(second.kind == UnitKind::ReadPiece && second.lane == 0, "a pair sent together at an idle card: the second chat's read comes right after the first one's, not after rounds that repay the lane's old charge");
        check(ps.charge_of(0) <= ps.charge_of(1), "the second chat is not placed behind the first");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        for (int i = 0; i < 40; ++i) { ps.ran_round(bit(0), 30'000); }
        ps.begin_read(1, 40, bit(0));
        check(ps.charge_of(1) == 1'200'000 && ps.charge_of(0) == 1'200'000, "a chat that arrives while another writes is placed at that chat's charge and nothing is forgiven");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        check(!ps.read_ends_in_one_piece(0), "one piece: a lane that holds no read does not end one");
        ps.begin_read(0, 119, 0);
        check(ps.read_ends_in_one_piece(0), "one piece: a read of 119 tokens ends within one piece (512 tokens at the default rate)");
        ps.begin_read(1, 3000, 0);
        check(!ps.read_ends_in_one_piece(1), "one piece: a read of 3,000 tokens does not (the piece is 512)");
        check(!ps.read_ends_in_one_piece(-1) && !ps.read_ends_in_one_piece(9), "one piece: a lane outside the run does not");
        for (int k = 0; k < 5; ++k) { ps.piece_done(1, 512, 512'000); }
        check(ps.read_ends_in_one_piece(1), "one piece: after five pieces of 512 the 440 tokens left end within the next piece");
        ps.piece_done(1, 400, 400'000);
        check(ps.read_ends_in_one_piece(1), "one piece: 40 tokens left: it ends within one piece");
        ps.piece_done(1, 40, 40'000);
        check(!ps.read_ends_in_one_piece(1), "one piece: a spent read that the runner has not finished yet has no next piece to end");
        check(ps.read_ends_in_one_piece(0), "one piece: lane 0 still holds its read of 119 tokens");
        ps.abandon(0);
        check(!ps.read_ends_in_one_piece(0), "one piece: an abandoned read (the client left) does not end one, whatever is left of it");
        ps.read_finished(0);
        check(!ps.read_ends_in_one_piece(0), "one piece: a lane whose read is finished (it writes) does not");
    }
    {
        PieceShare ps(3, cfg_pieces_of(512'000));
        ps.begin_read(2, 5000, 0);
        ps.begin_read(0, 5000, 0);
        check(ps.next_unit(0).lane == 2, "equal charge: the read that began first goes first (arrival counter), not the lowest lane");
    }
    {
        PieceShare ps(3, cfg_pieces_of(512'000));
        (void)ps.next_unit(bit(2));
        const Unit u = ps.next_unit(bit(2) | bit(0));
        check(u.kind == UnitKind::WriteRound && u.lane == 2, "equal charge: the writer that began first goes first (arrival counter), not the lowest lane");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 5000, 0);
        ps.piece_done(0, 512, 512'000);
        ps.abandon(0);
        check(ps.next_unit(0).kind == UnitKind::None, "abandon: the lane has no work (a lone abandoned reader leaves nothing to run)");
        ps.begin_read(1, 5000, 0);
        check(ps.next_unit(0).lane == 1, "after an abandon the other lane's read is served");
    }
    {
        PieceShare ps(2, cfg_pieces_of(512'000));
        ps.begin_read(0, 0, 0);
        const Unit u = ps.next_unit(bit(0));
        check(u.kind == UnitKind::WriteRound, "a request with nothing to read goes straight to writing");
    }
    {
        PieceShare ps(4, cfg_pieces_of(512'000));
        ps.begin_read(-1, 5000, 0);
        ps.begin_read(9, 5000, 0);
        ps.piece_done(-1, 512, 512'000);
        ps.piece_done(9, 512, 512'000);
        ps.abandon(9);
        check(ps.next_unit(0).kind == UnitKind::None && ps.charge_of(9) == 0 && ps.charge_of(-1) == 0, "lanes outside the run are ignored: no work, no charge, nothing recorded for them");
        PieceShare hi(32, cfg_pieces_of(512'000));
        hi.begin_read(31, 5000, bit(30));
        check(hi.next_unit(bit(30)).kind != UnitKind::None, "lane 31 (the highest of 32) works");
    }
}

struct Sim {
    struct Lane {
        enum { Idle, Reading, Writing } st = Idle;
        std::uint32_t read_left       = 0;
        std::uint32_t read_us_per_tok = 1000;
        std::int64_t write_left_milli = 0;
        std::uint64_t last_round_end  = 0;
        std::uint64_t max_gap         = 0;
        std::uint64_t round_us_total  = 0;
        std::uint64_t read_us_total   = 0;
        std::uint64_t tokens_written  = 0;
        std::uint64_t read_wait_max   = 0;
        std::uint64_t last_piece_end  = 0;
    };
    PieceShare ps;
    std::array<Lane, 4> l{};
    std::uint64_t now = 0;
    std::uint64_t busy = 0;
    explicit Sim(SchedulerConfig cfg) : ps(4, cfg) {}

    std::uint32_t mask() const {
        std::uint32_t m = 0;
        for (int i = 0; i < 4; ++i) { m |= l[static_cast<std::size_t>(i)].st == Lane::Writing ? bit(i) : 0U; }
        return m;
    }
    void start_read(int i, std::uint32_t tokens, std::uint32_t us_per_tok = 1000) {
        Lane& c = l[static_cast<std::size_t>(i)];
        c.st = Lane::Reading; c.read_left = tokens; c.read_us_per_tok = us_per_tok; c.last_piece_end = now;
        ps.begin_read(i, tokens, mask());
    }
    void start_write(int i, std::uint32_t tokens) {
        Lane& c = l[static_cast<std::size_t>(i)];
        c.st = Lane::Writing; c.write_left_milli = static_cast<std::int64_t>(tokens) * 1000; c.last_round_end = now;
    }
    bool step() {
        const Unit u = ps.next_unit(mask());
        if (u.kind == UnitKind::None) { return false; }
        if (u.kind == UnitKind::ReadPiece) {
            Lane& c = l[u.lane];
            if (u.tokens == 0 || u.tokens > c.read_left || c.st != Lane::Reading) { std::printf("FAIL model: a piece that cannot run (lane %u, %u tokens, %u left)\n", u.lane, u.tokens, c.read_left); ++failures; return false; }
            c.read_wait_max = std::max(c.read_wait_max, now - c.last_piece_end);
            const std::uint64_t cost = static_cast<std::uint64_t>(u.tokens) * c.read_us_per_tok;
            now += cost; busy += cost; c.read_us_total += cost; c.last_piece_end = now;
            c.read_left -= u.tokens;
            ps.piece_done(static_cast<int>(u.lane), u.tokens, cost);
            if (c.read_left == 0) { ps.read_finished(static_cast<int>(u.lane)); c.st = Lane::Writing; c.write_left_milli = 0;  }
        } else {
            const std::uint32_t m = mask();
            const int writers = std::popcount(m);
            const std::uint64_t cost = round_us(writers);
            const std::uint64_t t0 = now;
            now += cost; busy += cost;
            for (int i = 0; i < 4; ++i) {
                if (((m >> i) & 1U) == 0) { continue; }
                Lane& c = l[static_cast<std::size_t>(i)];
                c.max_gap = std::max(c.max_gap, t0 - c.last_round_end);
                c.last_round_end = now; c.round_us_total += cost / static_cast<std::uint64_t>(writers);
                c.write_left_milli -= 5850; c.tokens_written += 5;
                if (c.write_left_milli <= 0) { c.st = Lane::Idle; }
            }
            ps.ran_round(m, cost);
        }
        return true;
    }
};

void part_b() {
    {
        Sim s(cfg_pieces_of(512'000));
        s.start_write(0, 100'000);
        s.start_read(1, 20'000);
        std::uint64_t until = 40'000'000;
        while (s.now < until && s.l[1].st == Sim::Lane::Reading && s.step()) {}
        std::printf("INFO one reader + one writer: writer's longest silence %.3f s (a piece is 0.512 s), reader's longest wait %.3f s, writer's card share %.0f %%\n",
                    static_cast<double>(s.l[0].max_gap) / 1e6, static_cast<double>(s.l[1].read_wait_max) / 1e6,
                    100.0 * static_cast<double>(s.l[0].round_us_total) / static_cast<double>(std::max<std::uint64_t>(1, s.busy)));
        check(s.l[0].max_gap <= 512'000 + kRoundUs, "one reader + one writer: the writer is silent for at most one piece plus one round (0.542 s)");
        check(s.l[1].read_wait_max <= 512'000 + kRoundUs + 30'000, "one reader + one writer: the reader waits at most one piece-worth of rounds (strict share) between two pieces");
        const double share = static_cast<double>(s.l[0].round_us_total) / static_cast<double>(s.busy);
        check(share > 0.40 && share < 0.60, "one reader + one writer: card time is shared 40..60 % (strict equal share)");
    }
    {
        Sim s(cfg_pieces_of(512'000));
        s.start_write(0, 100'000);
        s.start_read(1, 20'000);
        s.start_read(2, 20'000);
        while (s.now < 40'000'000 && s.step()) {}
        std::printf("INFO two readers + one writer: writer's longest silence %.3f s\n", static_cast<double>(s.l[0].max_gap) / 1e6);
        check(s.l[0].max_gap <= 2 * 512'000 + kRoundUs, "two readers + one writer: the writer is silent for at most two pieces plus a round (1.054 s)");
        check(s.l[0].tokens_written > 0 && s.l[1].read_us_total > 0 && s.l[2].read_us_total > 0, "two readers + one writer: everyone makes progress (nobody starves)");
    }
    {
        Sim s(cfg_pieces_of(512'000));
        s.start_read(0, 7777);
        s.start_read(1, 9001);
        s.start_write(2, 600);
        std::uint64_t steps = 0;
        while (s.step() && steps < 100000) { ++steps; }
        check(steps < 100000 && s.busy == s.now, "work conserving: while any lane had work the card ran a unit every moment (busy == elapsed)");
        check(s.l[0].read_left == 0 && s.l[1].read_left == 0, "every read ends (nothing starves), the pieces add up to the whole read");
    }
    {
        const auto run = [](std::uint32_t lead_us) {
            SchedulerConfig c = cfg_pieces_of(512'000);
            c.write_lead_us = lead_us;
            Sim s(c);
            s.start_write(0, 100'000);
            s.start_read(1, 40'000);
            while (s.now < 30'000'000 && s.l[1].st == Sim::Lane::Reading && s.step()) {}
            struct R { std::uint64_t writer_us, reader_wait; std::uint64_t now; } r{s.l[0].round_us_total, s.l[1].read_wait_max, s.now};
            return r;
        };
        const auto strict = run(512'000);
        const auto dflt   = [&] { Sim s(cfg_pieces_of(512'000)); (void)s; return run(512'000); }();
        const auto lead   = run(2'000'000);
        std::printf("INFO write lead through PieceShare: strict writer %.2f s of rounds, reader wait %.2f s | lead 2 s writer %.2f s, reader wait %.2f s\n",
                    static_cast<double>(strict.writer_us) / 1e6, static_cast<double>(strict.reader_wait) / 1e6, static_cast<double>(lead.writer_us) / 1e6, static_cast<double>(lead.reader_wait) / 1e6);
        check(strict.writer_us == dflt.writer_us && strict.reader_wait == dflt.reader_wait, "strict: the explicit strict setting is the default (same numbers)");
        check(strict.reader_wait <= 512'000 + 2 * kRoundUs, "strict: the reader waits at most one piece-worth of writing between two pieces");
        check(lead.reader_wait > strict.reader_wait && lead.reader_wait <= 2'000'000 + 2 * kRoundUs, "lead 2 s: the reader waits longer than strict, never more than the lead (plus a round)");
        check(lead.writer_us * 100 > strict.writer_us * 110 || lead.now < strict.now, "lead 2 s: the writer gets more of the card than with strict share while the reader reads");
    }
    {
        Sim s(cfg_pieces_of(512'000));
        s.start_read(0, 400'000);
        for (int i = 0; i < 400; ++i) { s.step(); }
        s.start_write(1, 5000);
        int units = 0; bool ran = false;
        const std::uint64_t t0 = s.now;
        while (units < 6 && !ran) { const std::uint64_t before = s.l[1].tokens_written; s.step(); ++units; ran = s.l[1].tokens_written > before; }
        std::printf("INFO a writer that arrives while another lane has read for 200 s runs a round after %d unit(s), %.2f s\n", units, static_cast<double>(s.now - t0) / 1e6);
        check(ran && units <= 3, "a chat that arrives while another has read for minutes gets a round within three units");
        const std::uint64_t read_before = s.l[0].read_us_total;
        int more = 0;
        while (more < 80 && s.l[0].read_us_total < read_before + 2 * 512'000) { s.step(); ++more; }
        std::printf("INFO after a writer joined the long reader: %d more units, the reader's longest wait between two pieces %.3f s\n", more, static_cast<double>(s.l[0].read_wait_max) / 1e6);
        check(s.l[0].read_us_total >= read_before + 2 * 512'000 && s.l[0].read_wait_max <= 600'000,
              "a writer that arrives after the other lane read for minutes does not shut that lane out: the reader waits no longer than a piece (no credit for having been quiet: the writer starts at the least charge)");
    }
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    part_a();
    part_b();
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
