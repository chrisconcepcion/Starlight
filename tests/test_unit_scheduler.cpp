#include "runtime/engine/unit_scheduler.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace starlight::runtime;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

constexpr std::uint64_t kRoundUs         = 30'000;
constexpr std::uint64_t kExtraWriterUs   = 10'080;
constexpr std::uint32_t kTokPerRoundMilli = 5'850;

constexpr std::uint64_t round_us(std::uint64_t writers) { return kRoundUs + kExtraWriterUs * (writers > 0 ? writers - 1 : 0); }
constexpr std::uint32_t read_us_per_token(std::uint32_t depth) { return 530U + static_cast<std::uint32_t>((static_cast<std::uint64_t>(depth) * 947U) / 100'000U); }

struct Turn {
    std::uint32_t depth = 0;
    std::uint32_t read  = 0;
    std::uint32_t write = 0;
};

struct ModelChat {
    ChatWork w;
    std::vector<Turn> turns;
    std::size_t idx                 = 0;
    std::uint32_t depth_now         = 0;
    std::uint64_t write_left_milli  = 0;
    std::uint64_t last_tok_us       = 0;
    std::uint64_t max_gap_us        = 0;
    std::uint64_t card_us           = 0;
    std::uint64_t arrived_us        = 0;
    std::uint64_t last_service_us   = 0;
    std::uint64_t max_read_wait_us  = 0;
    std::uint64_t read_done_us      = 0;
    std::uint64_t writing_us_total  = 0;
    std::uint64_t long_tokens_total = 0;
    std::uint64_t turns_done        = 0;
    std::uint64_t first_word_sum_us = 0;
    std::uint64_t turn_sum_us       = 0;
    bool finished                   = false;
};

enum class Rule { UnitScheduler, Alternate, ReadFirst };

struct Engine {
    std::vector<ModelChat> chats;
    Rule rule                = Rule::UnitScheduler;
    SchedulerConfig cfg;
    std::uint32_t fixed_piece = 0;
    std::uint64_t now_us      = 0;
    std::uint64_t arrivals    = 0;
    std::uint64_t busy_us     = 0;
    std::uint64_t max_unit_us = 0;
    std::uint64_t max_spread  = 0;
    bool prev_round           = false;
    int staged                = -1;

    void view(std::vector<ChatWork>& out) const {
        out.clear();
        for (const ModelChat& c : chats) { out.push_back(c.w); }
    }
    void store(const std::vector<ChatWork>& in) {
        for (std::size_t i = 0; i < chats.size(); ++i) { chats[i].w = in[i]; }
    }

    void start_turn(std::size_t i) {
        ModelChat& c = chats[i];
        if (c.idx >= c.turns.size()) { c.finished = true; c.w.phase = ChatPhase::Idle; return; }
        const Turn& t   = c.turns[c.idx];
        c.arrived_us    = now_us;
        c.last_service_us = now_us;
        c.depth_now     = t.depth;
        c.w.arrival     = ++arrivals;
        c.w.read_left   = t.read;
        c.w.read_us_per_token = read_us_per_token(t.depth);
        if (t.read == 0) { begin_writing(i); return; }
        c.w.phase = ChatPhase::Reading;
        std::vector<ChatWork> v;
        view(v);
        on_work_arrives(v, i);
        store(v);
    }

    void begin_writing(std::size_t i) {
        ModelChat& c       = chats[i];
        const Turn& t      = c.turns[c.idx];
        c.read_done_us     = now_us;
        c.last_tok_us      = now_us;
        c.first_word_sum_us += now_us - c.arrived_us;
        c.write_left_milli = (t.write > 1) ? static_cast<std::uint64_t>(t.write - 1) * 1000U : 0U;
        const bool was_idle = c.w.phase == ChatPhase::Idle;
        c.w.phase          = ChatPhase::Writing;
        if (c.write_left_milli == 0) { end_turn(i); return; }
        if (was_idle) {
            std::vector<ChatWork> v;
            view(v);
            on_work_arrives(v, i);
            store(v);
        }
    }

    void end_turn(std::size_t i) {
        ModelChat& c = chats[i];
        const Turn& t = c.turns[c.idx];
        ++c.turns_done;
        c.turn_sum_us += now_us - c.arrived_us;
        if (t.write >= 100 && now_us > c.read_done_us) {
            c.writing_us_total += now_us - c.read_done_us;
            c.long_tokens_total += t.write;
        }
        ++c.idx;
        c.w.phase = ChatPhase::Idle;
        start_turn(i);
    }

    std::uint64_t run_read(std::size_t i, std::uint32_t tokens) {
        ModelChat& c       = chats[i];
        const std::uint64_t cost = static_cast<std::uint64_t>(tokens) * c.w.read_us_per_token;
        c.max_read_wait_us = std::max(c.max_read_wait_us, now_us - c.last_service_us);
        now_us += cost; busy_us += cost; c.card_us += cost;
        c.depth_now += tokens;
        c.w.read_left -= tokens;
        c.w.read_us_per_token = read_us_per_token(c.depth_now);
        c.last_service_us = now_us;
        max_unit_us = std::max(max_unit_us, cost);
        prev_round = false;
        return cost;
    }

    std::uint64_t run_round() {
        std::uint64_t writers = 0;
        for (const ModelChat& c : chats) { writers += c.w.phase == ChatPhase::Writing; }
        const std::uint64_t cost = round_us(writers);
        const std::uint64_t t0   = now_us;
        now_us += cost; busy_us += cost;
        max_unit_us = std::max(max_unit_us, cost);
        for (std::size_t i = 0; i < chats.size(); ++i) {
            ModelChat& c = chats[i];
            if (c.w.phase != ChatPhase::Writing) { continue; }
            c.max_gap_us = std::max(c.max_gap_us, t0 - c.last_tok_us);
            c.last_tok_us = now_us;
            c.card_us += cost / writers;
            c.write_left_milli = c.write_left_milli > kTokPerRoundMilli ? c.write_left_milli - kTokPerRoundMilli : 0;
        }
        prev_round = true;
        return cost;
    }

    void finish_writers() {
        for (std::size_t i = 0; i < chats.size(); ++i) {
            if (chats[i].w.phase == ChatPhase::Writing && chats[i].write_left_milli == 0) { end_turn(i); }
        }
    }

    void track_spread() {
        std::uint64_t lo = ~0ULL, hi = 0; int n = 0;
        for (const ModelChat& c : chats) {
            if (!has_work(c.w)) { continue; }
            lo = std::min(lo, c.w.vruntime); hi = std::max(hi, c.w.vruntime); ++n;
        }
        if (n >= 2) { max_spread = std::max(max_spread, hi - lo); }
    }

    bool step() {
        std::vector<ChatWork> v;
        view(v);
        if (rule == Rule::UnitScheduler) {
            const Unit u = choose_unit(v, cfg);
            if (u.kind == UnitKind::None) { return false; }
            std::size_t pick = 0;
            for (std::size_t i = 0; i < chats.size(); ++i) { if (chats[i].w.lane == u.lane) { pick = i; } }
            if (u.kind == UnitKind::ReadPiece) {
                const std::uint64_t cost = run_read(pick, u.tokens);
                charge_read(chats[pick].w, cost);
                if (chats[pick].w.read_left == 0) { begin_writing(pick); }
            } else {
                const std::uint64_t cost = run_round();
                std::vector<ChatWork> w2;
                view(w2);
                charge_round(w2, cost);
                store(w2);
                finish_writers();
            }
            track_spread();
            return true;
        }
        std::vector<std::size_t> readers, writers;
        for (std::size_t i = 0; i < chats.size(); ++i) {
            if (chats[i].w.phase == ChatPhase::Reading) { readers.push_back(i); }
            if (chats[i].w.phase == ChatPhase::Writing) { writers.push_back(i); }
        }
        if (readers.empty() && writers.empty()) { return false; }
        const auto oldest = [&](const std::vector<std::size_t>& r) {
            return *std::min_element(r.begin(), r.end(), [&](std::size_t a, std::size_t b) { return chats[a].w.arrival < chats[b].w.arrival; });
        };
        if (rule == Rule::ReadFirst) {
            if (!readers.empty()) {
                const std::size_t i = oldest(readers);
                run_read(i, chats[i].w.read_left);
                begin_writing(i);
            } else {
                run_round();
                finish_writers();
            }
            return true;
        }
        if (staged >= 0 && chats[static_cast<std::size_t>(staged)].w.phase != ChatPhase::Reading) { staged = -1; }
        const auto piece = [&](std::size_t i) { return std::min(fixed_piece, chats[i].w.read_left); };
        if (staged >= 0) {
            if (!writers.empty() && !prev_round) { run_round(); finish_writers(); return true; }
            const std::size_t i = static_cast<std::size_t>(staged);
            run_read(i, piece(i));
            if (chats[i].w.read_left == 0) { begin_writing(i); }
            return true;
        }
        if (!readers.empty() && (writers.empty() || prev_round)) {
            staged = static_cast<int>(oldest(readers));
            const std::size_t i = static_cast<std::size_t>(staged);
            run_read(i, piece(i));
            if (chats[i].w.read_left == 0) { begin_writing(i); }
            return true;
        }
        run_round();
        finish_writers();
        return true;
    }

    void start_all() { for (std::size_t i = 0; i < chats.size(); ++i) { chats[i].w.lane = static_cast<std::uint32_t>(i); start_turn(i); } }
};

void part_a() {
    SchedulerConfig cfg;
    ChatWork c;
    c.read_left = 100'000;
    c.read_us_per_token = 788;
    check(piece_tokens(c, cfg) == 576, "piece at 788 us/token (28k deep) is 576 tokens (0.45 s)");
    c.read_us_per_token = 1136;
    check(piece_tokens(c, cfg) == 384, "piece at 1,136 us/token (66k deep) is 384 tokens (0.44 s)");
    c.read_us_per_token = 1923;
    check(piece_tokens(c, cfg) == 256, "piece at 1,923 us/token (147k deep) is 256 tokens (0.49 s)");
    c.read_us_per_token = 100;
    check(piece_tokens(c, cfg) == 1024, "piece is capped at max_piece_tokens (1,024)");
    c.read_us_per_token = 20'000;
    check(piece_tokens(c, cfg) == 128, "piece is never below min_piece_tokens (128)");
    c.read_us_per_token = 1136; c.read_left = 50;
    check(piece_tokens(c, cfg) == 50, "the last piece is what is left, whatever the alignment");
    c.read_left = 0;
    check(piece_tokens(c, cfg) == 0, "no read left: no piece");
    bool aligned = true;
    for (std::uint32_t us = 300; us < 6000; us += 7) { c.read_us_per_token = us; c.read_left = 1'000'000; aligned = aligned && piece_tokens(c, cfg) % 64 == 0 && piece_tokens(c, cfg) >= 128 && piece_tokens(c, cfg) <= 1024; }
    check(aligned, "every piece is a multiple of 64 and within [128, 1024] for 300..6000 us/token");

    std::array<ChatWork, 3> a{};
    check(choose_unit(a, cfg).kind == UnitKind::None, "nobody has work: no unit");
    for (std::size_t i = 0; i < 3; ++i) { a[i].lane = static_cast<std::uint32_t>(i); a[i].phase = ChatPhase::Reading; a[i].read_left = 5000; a[i].arrival = i; }
    a[0].vruntime = 30; a[1].vruntime = 10; a[2].vruntime = 20;
    check(choose_unit(a, cfg).lane == 1 && choose_unit(a, cfg).kind == UnitKind::ReadPiece, "the chat with the least charge runs next (a read piece)");
    a[1].phase = ChatPhase::Writing;
    check(choose_unit(a, cfg).lane == 1 && choose_unit(a, cfg).kind == UnitKind::WriteRound, "a writing chat with the least charge: a writing round");
    a[0].vruntime = a[1].vruntime = a[2].vruntime = 10;
    a[0].arrival = 5; a[1].arrival = 4; a[2].arrival = 3;
    check(choose_unit(a, cfg).lane == 2, "an exact tie goes to the earliest arrival (here the highest lane, so it is not the lane that decides)");
    a[0].arrival = a[1].arrival = a[2].arrival = 7;
    a[2].lane = 0; a[0].lane = 2;
    check(choose_unit(a, cfg).lane == 0, "then to the lowest lane, whatever the array order");
    a[2].phase = ChatPhase::Idle;
    check(choose_unit(a, cfg).lane == 1, "an idle chat is never chosen");

    {
        const auto pair = [&](std::uint64_t ahead, std::uint32_t writer_weight = 1000) {
            std::array<ChatWork, 2> p{};
            p[0] = ChatWork{.lane = 0, .phase = ChatPhase::Reading, .read_left = 5000, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 1'000'000, .arrival = 1};
            p[1] = ChatWork{.lane = 1, .phase = ChatPhase::Writing, .read_left = 0, .read_us_per_token = 1000, .weight_permille = writer_weight, .vruntime = 1'000'000 + ahead, .arrival = 2};
            return p;
        };
        SchedulerConfig strict;
        SchedulerConfig lead = strict; lead.write_lead_us = 2'000'000;
        check(strict.write_lead_us == strict.target_piece_us, "the default is strict share: write_lead_us equals one piece");
        auto p = pair(0);
        check(choose_unit(p, strict).kind == UnitKind::ReadPiece, "strict: an exact tie goes to the earliest arrival (the reader), however the writer is placed");
        p = pair(100);
        check(choose_unit(p, strict).kind == UnitKind::ReadPiece, "strict: a writer 100 us ahead of the reader gets no round (no lead)");
        SchedulerConfig below = strict; below.write_lead_us = 0;
        check(choose_unit(p, below).kind == UnitKind::ReadPiece, "a lead below one piece is the same as strict (no wrap-around of the unsigned subtraction)");
        p = pair(0);
        check(choose_unit(p, lead).kind == UnitKind::WriteRound && choose_unit(p, lead).lane == 1, "with a lead, a writer level with the reader may spend it: a writing round runs");
        p = pair(1'499'999);
        check(choose_unit(p, lead).kind == UnitKind::WriteRound, "with a lead of 2 s (1.5 s beyond the piece): a writer 1.499999 s ahead still gets a round");
        p = pair(1'500'000);
        check(choose_unit(p, lead).kind == UnitKind::ReadPiece, "...and a writer 1.5 s ahead does not: the reader takes the card back (the cap)");
        std::array<ChatWork, 3> q{};
        q[0] = ChatWork{.lane = 0, .phase = ChatPhase::Reading, .read_left = 5000, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 1'000'000, .arrival = 1};
        q[1] = ChatWork{.lane = 1, .phase = ChatPhase::Writing, .read_left = 0, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 1'000'000 + 749'999, .arrival = 2};
        q[2] = ChatWork{.lane = 2, .phase = ChatPhase::Writing, .read_left = 0, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 1'000'000 + 800'000, .arrival = 3};
        check(choose_unit(q, lead).kind == UnitKind::WriteRound && choose_unit(q, lead).lane == 1, "two writers: allowance is 0.75 s each: 0.749999 s ahead still writes (the round runs for both)");
        q[1].vruntime = 1'000'000 + 750'000;
        check(choose_unit(q, lead).kind == UnitKind::ReadPiece, "two writers: 0.75 s ahead is the cap (the same 1.5 s of card time as one writer)");
        p = pair(749'999, 2000);
        check(choose_unit(p, lead).kind == UnitKind::WriteRound, "weight 2000 writer: allowance is 0.75 s of charge (the same 1.5 s of card time): below it writes");
        p = pair(750'000, 2000);
        check(choose_unit(p, lead).kind == UnitKind::ReadPiece, "weight 2000 writer: at 0.75 s of charge the reader takes the card back");
        std::array<ChatWork, 2> ww{};
        ww[0] = ChatWork{.lane = 0, .phase = ChatPhase::Writing, .vruntime = 10, .arrival = 1};
        ww[1] = ChatWork{.lane = 1, .phase = ChatPhase::Writing, .vruntime = 20, .arrival = 2};
        check(choose_unit(ww, lead).kind == UnitKind::WriteRound && choose_unit(ww, lead).lane == 0, "two writers, nobody reading: a round for the least charge, with or without a lead");
        std::array<ChatWork, 2> rr{};
        rr[0] = ChatWork{.lane = 0, .phase = ChatPhase::Reading, .read_left = 5000, .read_us_per_token = 1000, .vruntime = 0, .arrival = 1};
        rr[1] = ChatWork{.lane = 1, .phase = ChatPhase::Reading, .read_left = 5000, .read_us_per_token = 1000, .vruntime = 5, .arrival = 2};
        check(choose_unit(rr, lead).kind == UnitKind::ReadPiece && choose_unit(rr, lead).lane == 0, "two readers: the lead changes nothing (no writer to spend it)");
    }

    std::uint32_t seed = 12345;
    const auto rnd = [&]() { seed = seed * 1664525U + 1013904223U; return seed >> 8; };
    bool same = true;
    for (int trial = 0; trial < 400 && same; ++trial) {
        std::array<ChatWork, 4> r{};
        for (std::size_t i = 0; i < 4; ++i) {
            r[i].lane = static_cast<std::uint32_t>(i);
            r[i].phase = (rnd() % 4 == 0) ? ChatPhase::Idle : ((rnd() % 2) ? ChatPhase::Reading : ChatPhase::Writing);
            r[i].read_left = 100 + rnd() % 5000;
            r[i].vruntime = rnd() % 6;
            r[i].arrival = rnd() % 3;
        }
        SchedulerConfig lead_cfg = cfg; lead_cfg.write_lead_us = 2'000'000;
        for (std::size_t i = 0; i < 4; ++i) { r[i].vruntime *= 700'000; }
        const Unit ref  = choose_unit(r, cfg);
        const Unit refl = choose_unit(r, lead_cfg);
        std::array<int, 4> p{0, 1, 2, 3};
        do {
            std::array<ChatWork, 4> q{};
            for (std::size_t i = 0; i < 4; ++i) { q[i] = r[static_cast<std::size_t>(p[i])]; }
            const Unit u  = choose_unit(q, cfg);
            const Unit ul = choose_unit(q, lead_cfg);
            same = same && u.kind == ref.kind && u.lane == ref.lane && u.tokens == ref.tokens;
            same = same && ul.kind == refl.kind && ul.lane == refl.lane && ul.tokens == refl.tokens;
        } while (std::next_permutation(p.begin(), p.end()));
    }
    check(same, "the choice does not depend on the order of the chats (400 random sets x 24 orders, strict and with a lead): two ranks agree");

    std::array<ChatWork, 3> w{};
    w[0].phase = ChatPhase::Writing; w[0].vruntime = 5000;
    w[1].phase = ChatPhase::Reading; w[1].vruntime = 3000;
    w[2].phase = ChatPhase::Reading; w[2].vruntime = 100;
    on_work_arrives(w, 2);
    check(w[2].vruntime == 3000, "a chat that starts having work is put at the least charge of the others (3000), not at its old 100");
    w[2].vruntime = 9000;
    on_work_arrives(w, 2);
    check(w[2].vruntime == 9000, "a chat between requests keeps a lead smaller than one piece (9000 against a least of 3000, in these units): weights survive request boundaries");
    w[0].vruntime = 5'000'000; w[1].vruntime = 3'000'000; w[2].vruntime = 3'600'000'000ULL;
    on_work_arrives(w, 2);
    check(w[2].vruntime == 3'000'000 + kArrivalLeadUs, "a chat that was busy for an hour before it went quiet keeps only one piece of it (least + kArrivalLeadUs), not the hour: no debt either");
    w[0].vruntime = 5'000'000; w[1].vruntime = 3'000'000; w[2].vruntime = 3'600'000'000ULL;
    on_work_arrives(w, 2, 3'000'000);
    check(w[2].vruntime == 3'000'000 + 3'000'000, "the lead can be given: a runner that reads a request whole keeps one read (3 s) of debt, not one piece");
    w[2].vruntime = 5'000'000;
    on_work_arrives(w, 2, 3'000'000);
    check(w[2].vruntime == 5'000'000, "a debt smaller than the lead that was given is kept whole");
    on_work_arrives(w, 2);
    check(w[2].vruntime == 3'000'000 + kArrivalLeadUs, "the same debt with the default lead is forgiven down to one piece");

    {
        std::array<ChatWork, 2> d{};
        d[0] = ChatWork{.lane = 0, .phase = ChatPhase::Writing, .read_left = 0, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 3'600'000'000ULL, .arrival = 2};
        d[1] = ChatWork{.lane = 1, .phase = ChatPhase::Reading, .read_left = 10'000'000, .read_us_per_token = 1000, .weight_permille = 1000, .vruntime = 600'000'000ULL, .arrival = 1};
        on_work_arrives(d, 0);
        int units_until_a_round = 0;
        bool a_ran = false;
        for (int u = 0; u < 8 && !a_ran; ++u) {
            const Unit unit = choose_unit(d, SchedulerConfig{});
            ++units_until_a_round;
            if (unit.kind == UnitKind::WriteRound) { a_ran = true; charge_round(d, 30'000); }
            else if (unit.kind == UnitKind::ReadPiece) { charge_read(d[1], 500'000); d[1].read_left -= unit.tokens; }
        }
        check(a_ran && units_until_a_round <= 3, "a chat that returns after an hour alone gets a writing round within a few units, not after the other chat repays its old charge");
    }
    std::array<ChatWork, 2> one{};
    one[0].phase = ChatPhase::Reading; one[0].vruntime = 77;
    on_work_arrives(one, 0);
    check(one[0].vruntime == 77, "with nobody else it keeps its charge");

    {
        std::array<ChatWork, 3> q{};
        q[0].phase = ChatPhase::Idle;    q[0].vruntime = 6'000'000;
        q[1].phase = ChatPhase::Idle;    q[1].vruntime = 1'000'000;
        q[2].phase = ChatPhase::Reading; q[2].vruntime = 2'000'000;
        on_work_arrives(q, 2);
        check(q[2].vruntime == 2'000'000, "a chat that starts the card again keeps its own charge");
        check(q[0].vruntime == 2'000'000, "an idle chat that was charged more than the chat that starts the card again is brought down to it (no debt for time shared with nobody)");
        check(q[1].vruntime == 1'000'000, "an idle chat that was charged less keeps its charge (nothing is added)");
        q[0].phase = ChatPhase::Reading; q[0].read_left = 40; q[0].arrival = 2;
        q[2].read_left = 40; q[2].arrival = 1;
        on_work_arrives(q, 0);
        check(q[0].vruntime == q[2].vruntime, "the second chat of a pair sent together is placed at the first one's charge: no wait for rounds that repay a debt");
    }
    {
        std::array<ChatWork, 2> r{};
        r[0].phase = ChatPhase::Writing; r[0].vruntime = 2'000'000;
        r[1].phase = ChatPhase::Reading; r[1].vruntime = 2'300'000;
        on_work_arrives(r, 1);
        check(r[1].vruntime == 2'300'000 && r[0].vruntime == 2'000'000, "with another chat at work a small debt is kept and the other chat's charge is not touched");
    }

    std::array<ChatWork, 3> g{};
    g[0].phase = ChatPhase::Writing; g[1].phase = ChatPhase::Writing; g[2].phase = ChatPhase::Reading;
    g[1].weight_permille = 2000;
    charge_round(g, 40'000);
    check(g[0].vruntime == 20'000 && g[1].vruntime == 10'000 && g[2].vruntime == 0, "a round is split between the writers, scaled by weight; a reader is not charged");
    charge_read(g[2], 500'000);
    check(g[2].vruntime == 500'000, "a read piece is charged to its chat");
}

struct Rnd { std::uint32_t s; std::uint32_t next() { s = s * 1664525U + 1013904223U; return s >> 8; } };

std::vector<Turn> random_turns(Rnd& r, int n) {
    std::vector<Turn> t;
    std::uint32_t depth = 20'000 + r.next() % 120'000;
    for (int i = 0; i < n; ++i) {
        Turn x;
        x.depth = depth;
        x.read  = (r.next() % 5 == 0) ? 0U : 200U + r.next() % 6000U;
        x.write = 1 + r.next() % 700U;
        t.push_back(x);
        depth += x.read + x.write;
    }
    return t;
}

void part_b() {
    bool two_ok = true, finished_ok = true, busy_ok = true;
    std::uint64_t worst_spread = 0, worst_unit = 0;
    for (std::uint32_t seed = 1; seed <= 60; ++seed) {
        Rnd r{seed * 7919U};
        for (int n = 2; n <= 4; ++n) {
            Engine e;
            e.cfg = SchedulerConfig{};
            for (int i = 0; i < n; ++i) { ModelChat c; c.turns = random_turns(r, 6 + static_cast<int>(r.next() % 6)); e.chats.push_back(c); }
            e.start_all();
            std::uint64_t steps = 0;
            while (e.step() && steps < 200'000) { ++steps; }
            finished_ok = finished_ok && steps < 200'000;
            for (const ModelChat& c : e.chats) { finished_ok = finished_ok && c.finished && c.turns_done == c.turns.size(); }
            busy_ok = busy_ok && e.busy_us == e.now_us;
            if (n == 2) {
                two_ok = two_ok && e.max_spread <= e.max_unit_us;
                worst_spread = std::max(worst_spread, e.max_spread);
                worst_unit = std::max(worst_unit, e.max_unit_us);
            }
        }
    }
    std::printf("INFO worst spread of two chats' charges %llu us against the longest unit %llu us\n", static_cast<unsigned long long>(worst_spread), static_cast<unsigned long long>(worst_unit));
    check(two_ok, "two chats, equal weights: their charges never differ by more than the longest unit (60 random scenarios)");
    check(finished_ok, "two to four chats: every chat finishes every turn (nothing starves) (180 random scenarios)");
    check(busy_ok, "the card is never idle while a chat has work (busy time == elapsed time)");

    {
        Engine e;
        ModelChat a, b;
        a.turns.push_back(Turn{40'000, 400'000, 1});
        b.turns.push_back(Turn{40'000, 400'000, 1});
        a.w.weight_permille = 3000;
        e.chats = {a, b};
        e.start_all();
        while (e.step() && !e.chats[0].finished && !e.chats[1].finished) {}
        const double ratio = static_cast<double>(e.chats[0].card_us) / static_cast<double>(e.chats[1].card_us);
        std::printf("INFO card time ratio at weights 3:1, one long read each = %.3f\n", ratio);
        check(ratio > 2.97 && ratio < 3.03, "weights 3000:1000, one long read each: three times the card time (2.97 to 3.03)");
    }
    {
        Engine e;
        ModelChat a, b;
        for (int i = 0; i < 200; ++i) { a.turns.push_back(Turn{40'000, 4000, 1}); b.turns.push_back(Turn{40'000, 4000, 1}); }
        a.w.weight_permille = 3000;
        e.chats = {a, b};
        e.start_all();
        while (e.step() && !e.chats[0].finished && !e.chats[1].finished) {}
        const double ratio = static_cast<double>(e.chats[0].card_us) / static_cast<double>(e.chats[1].card_us);
        std::printf("INFO card time ratio at weights 3:1, requests of 4,000 tokens back to back = %.3f\n", ratio);
        check(ratio > 2.5 && ratio < 3.05, "weights 3000:1000, many short requests: between 2.5 and 3.05 times the card time (a request boundary costs the heavy chat up to one piece)");
    }
    {
        bool fin = true, busy = true, wait_ok = true;
        std::uint64_t worst_wait = 0;
        for (std::uint32_t seed = 1; seed <= 60; ++seed) {
            Rnd r{seed * 104729U};
            Engine e;
            e.cfg.write_lead_us = 2'000'000;
            for (int i = 0; i < 2; ++i) { ModelChat c; c.turns = random_turns(r, 6 + static_cast<int>(r.next() % 6)); e.chats.push_back(c); }
            e.start_all();
            std::uint64_t steps = 0;
            while (e.step() && steps < 200'000) { ++steps; }
            fin = fin && steps < 200'000;
            for (const ModelChat& c : e.chats) { fin = fin && c.finished && c.turns_done == c.turns.size(); worst_wait = std::max(worst_wait, c.max_read_wait_us); }
            busy = busy && e.busy_us == e.now_us;
        }
        wait_ok = worst_wait <= 2'000'000 + kArrivalLeadUs + 500'000 + 100'000;
        std::printf("INFO with a 2 s lead: the longest a read waited for its next piece, over 60 random two-chat scenarios: %llu us\n", static_cast<unsigned long long>(worst_wait));
        check(fin, "writing lead on: two chats, every chat finishes every turn (nothing starves) (60 random scenarios)");
        check(busy, "writing lead on: the card is never idle while a chat has work");
        check(wait_ok, "writing lead on: a read never waits longer than the lead plus the arrival lead plus a piece plus a round for its next piece");
    }
    {
        std::uint64_t t[3];
        const Rule rules[3] = {Rule::UnitScheduler, Rule::Alternate, Rule::ReadFirst};
        for (int k = 0; k < 3; ++k) {
            Engine e;
            e.rule = rules[k];
            e.fixed_piece = 1024;
            ModelChat c;
            for (int i = 0; i < 10; ++i) { c.turns.push_back(Turn{40'000, 3000, 300}); }
            e.chats = {c};
            e.start_all();
            while (e.step()) {}
            t[k] = e.now_us;
        }
        const std::uint64_t lo = *std::min_element(t, t + 3), hi = *std::max_element(t, t + 3);
        std::printf("INFO one chat alone: %llu / %llu / %llu us\n", static_cast<unsigned long long>(t[0]), static_cast<unsigned long long>(t[1]), static_cast<unsigned long long>(t[2]));
        check((hi - lo) * 100 <= hi, "one chat alone: the three rules take the same time within 1 %");
    }
}

struct Outcome {
    double writer_tok_s    = 0;
    double writer_gap_p_s  = 0;
    double reader_share    = 0;
    double reader_turn_s   = 0;
    double reader_wait_s   = 0;
    double reader_first_s  = 0;
    double done_s          = 0;
    std::uint64_t writer_turns = 0;
};

Outcome reader_versus_writer(Rule rule, std::uint32_t piece, std::uint32_t reader_weight_permille = 1000, std::uint32_t lead_us = 500'000, std::uint32_t reader_read = 2255) {
    Engine e;
    e.cfg.write_lead_us = lead_us;
    e.rule = rule;
    e.fixed_piece = piece;
    e.cfg.max_piece_tokens = piece == 0 ? 1024 : piece;
    ModelChat reader, writer;
    for (int i = 0; i < 400; ++i) { reader.turns.push_back(Turn{40'000U + static_cast<std::uint32_t>(i) * 2300U, reader_read, 60}); }
    for (int i = 0; i < 8; ++i) { writer.turns.push_back(Turn{40'000, 400, 900}); }
    reader.w.weight_permille = reader_weight_permille;
    e.chats = {reader, writer};
    e.start_all();
    while (e.step() && !e.chats[1].finished) {}
    const ModelChat& w = e.chats[1];
    const ModelChat& rd = e.chats[0];
    Outcome o;
    o.writer_tok_s   = static_cast<double>(w.long_tokens_total) / (static_cast<double>(w.writing_us_total) / 1e6);
    o.writer_gap_p_s = static_cast<double>(w.max_gap_us) / 1e6;
    o.reader_share   = static_cast<double>(rd.card_us) / static_cast<double>(rd.card_us + w.card_us);
    o.reader_turn_s  = rd.turns_done ? static_cast<double>(rd.turn_sum_us) / static_cast<double>(rd.turns_done) / 1e6 : 0.0;
    o.writer_turns   = w.turns_done;
    o.reader_wait_s  = static_cast<double>(rd.max_read_wait_us) / 1e6;
    o.reader_first_s = rd.turns_done ? static_cast<double>(rd.first_word_sum_us) / static_cast<double>(rd.turns_done) / 1e6 : 0.0;
    o.done_s         = static_cast<double>(e.now_us) / 1e6;
    return o;
}

Outcome two_readers_one_writer() {
    Engine e;
    e.rule = Rule::UnitScheduler;
    ModelChat r1, r2, writer;
    for (int i = 0; i < 400; ++i) { r1.turns.push_back(Turn{40'000U + static_cast<std::uint32_t>(i) * 2300U, 2255, 60}); }
    for (int i = 0; i < 400; ++i) { r2.turns.push_back(Turn{40'000U + static_cast<std::uint32_t>(i) * 2300U, 2255, 60}); }
    for (int i = 0; i < 8; ++i) { writer.turns.push_back(Turn{40'000, 400, 900}); }
    e.chats = {r1, r2, writer};
    e.start_all();
    while (e.step() && !e.chats[2].finished) {}
    const ModelChat& w = e.chats[2];
    Outcome o;
    o.writer_tok_s   = static_cast<double>(w.long_tokens_total) / (static_cast<double>(w.writing_us_total) / 1e6);
    o.writer_gap_p_s = static_cast<double>(w.max_gap_us) / 1e6;
    o.writer_turns   = w.turns_done;
    return o;
}

void part_c() {
    const double solo = 195.0;
    const Outcome neu   = reader_versus_writer(Rule::UnitScheduler, 0);
    const Outcome alt   = reader_versus_writer(Rule::Alternate, 1024);
    const Outcome first = reader_versus_writer(Rule::ReadFirst, 0);
    std::printf("INFO writer speed / longest silence / reader card share: new %.1f tok/s %.2fs %.0f%% | alternate(1024) %.1f %.2fs %.0f%% | read-first %.1f %.2fs %.0f%%\n",
                neu.writer_tok_s, neu.writer_gap_p_s, neu.reader_share * 100, alt.writer_tok_s, alt.writer_gap_p_s, alt.reader_share * 100,
                first.writer_tok_s, first.writer_gap_p_s, first.reader_share * 100);
    check(neu.writer_tok_s >= 0.40 * solo, "NEW rule: the writer keeps at least 0.40 of its solo speed against a reader that never stops");
    check(neu.writer_gap_p_s <= 1.0, "NEW rule: the writer is never silent for more than 1.0 s");
    check(neu.reader_share >= 0.40 && neu.reader_share <= 0.60, "NEW rule: the reader's share of the card is within 40 to 60 %");
    check(first.writer_tok_s < 0.25 * solo, "RED reference (the two-card engine today: read the new request whole, first): the writer is under a quarter of its solo speed");
    check(first.writer_gap_p_s > 2.0, "RED reference (read first): the writer is silent for more than 2 s");
    check(alt.writer_tok_s < 0.25 * solo, "RED reference (the one-card executor's strict alternation, 1,024 pieces): the writer is still under a quarter of its solo speed");
    check(alt.reader_share > 0.70, "RED reference (strict alternation): the reader gets more than 70 % of the card");
    const Outcome fav = reader_versus_writer(Rule::UnitScheduler, 0, 500);
    std::printf("INFO reader at half weight: writer %.1f tok/s, reader share %.0f%%\n", fav.writer_tok_s, fav.reader_share * 100);
    check(fav.reader_share < 0.40 && fav.writer_tok_s > neu.writer_tok_s, "weights: a reader at half weight gets less than 40 % and the writer is faster than with equal weights");
    {
        const Outcome strict = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 500'000);
        const Outcome same_  = reader_versus_writer(Rule::UnitScheduler, 0);
        const Outcome l1     = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 1'000'000);
        const Outcome l15    = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 1'500'000);
        const Outcome l2     = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 2'000'000);
        const Outcome l4     = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 4'000'000);
        const auto line = [](const char* name, const Outcome& o) {
            std::printf("INFO lead %-7s writer %6.1f tok/s, writer silence %.2fs, reader share %2.0f%%, reader turn %.2fs, reader's longest wait %.2fs, writer done at %.0fs\n", name, o.writer_tok_s, o.writer_gap_p_s,
                        o.reader_share * 100, o.reader_turn_s, o.reader_wait_s, o.done_s);
        };
        line("strict", strict); line("1.0 s", l1); line("1.5 s", l15); line("2.0 s", l2); line("4.0 s", l4);
        check(strict.writer_tok_s == same_.writer_tok_s && strict.done_s == same_.done_s && strict.reader_share == same_.reader_share, "the explicit strict setting and the default are the same rule, to the digit");
        check(l15.writer_tok_s >= 110.0 && l15.writer_tok_s >= 1.15 * strict.writer_tok_s, "lead 1.5 s: the writer is at least 110 tok/s and at least 15 % faster than strict (the lead earns its place)");
        check(l15.writer_gap_p_s <= 1.0, "lead 1.5 s: the writer's silence is still within 1.0 s");
        check(l15.reader_share >= 0.40, "lead 1.5 s: the reader's share of the card stays at or above 40 % (acceptance band of section 6)");
        check(l15.reader_wait_s <= 1.5 + 0.1, "lead 1.5 s: the reader's read never waits longer than the lead (plus a round) for its next piece");
        check(strict.reader_wait_s <= 0.55, "strict: the reader's read never waits longer than one piece for its next piece");
        check(l15.reader_turn_s - strict.reader_turn_s <= 1.0, "lead 1.5 s: the reader's turn is at most 1.0 s longer than strict (the model says about +0.8; the plan's +0.5 holds only for a lead of 1.0 s)");
        check(l1.reader_turn_s - strict.reader_turn_s <= 0.5 && l1.writer_tok_s > strict.writer_tok_s, "lead 1.0 s: the reader's turn is at most 0.5 s longer than strict and the writer is faster than strict");
        check(l2.reader_share < 0.40 && l4.reader_share < l2.reader_share, "a lead of 2 s or more takes the reader below 40 % of the card: the trade is real, so the plan's acceptance band caps the lead");
        check(l1.writer_tok_s > strict.writer_tok_s && l15.writer_tok_s > l1.writer_tok_s && l4.writer_tok_s > l15.writer_tok_s, "the writer's speed rises with the lead (1.0 s, 1.5 s, 4.0 s)");
        check(l15.done_s < strict.done_s, "lead 1.5 s: the writer's last answer is done earlier than with strict share");
        const Outcome ls = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 500'000, 20'000);
        const Outcome ll = reader_versus_writer(Rule::UnitScheduler, 0, 1000, 1'500'000, 20'000);
        std::printf("INFO long-read cell (20,000 new tokens): reader's first word strict %.1fs, lead 1.5 s %.1fs; writer %.1f vs %.1f tok/s\n", ls.reader_first_s, ll.reader_first_s, ls.writer_tok_s, ll.writer_tok_s);
        check(ll.reader_first_s <= 2.0 * ls.reader_first_s && ll.writer_tok_s > ls.writer_tok_s, "long-read cell, lead 1.5 s: the reader's first word is at most twice strict's and the writer is faster");
    }
    const Outcome crowd = two_readers_one_writer();
    std::printf("INFO two readers + one writer: writer %.1f tok/s, longest silence %.2fs\n", crowd.writer_tok_s, crowd.writer_gap_p_s);
    check(crowd.writer_turns == 8, "three chats: the writer finishes all of its turns against two readers that never stop");
    check(crowd.writer_gap_p_s <= 1.25, "three chats: the writer's silence stays within one piece per reader plus a round (<= 1.25 s), the bound the plan now states");
    check(crowd.writer_tok_s >= 0.20 * solo, "three chats: the writer keeps at least a fifth of its solo speed against two readers");
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    part_a();
    part_b();
    part_c();
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
