#include "runtime/tp2/lane_token_counts.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;

static long long checks = 0;
static int failures     = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        ++checks;                                \
        if (!(cond)) {                           \
            ++failures;                          \
            std::printf("FAIL " __VA_ARGS__);    \
            std::printf("\n");                   \
        }                                        \
    } while (0)

namespace {

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed * 2654435761ull + 88172645463325252ull) {}
    std::uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
};

void test_small_rules() {
    const float pens[] = {0.0f, 0.5f, -0.5f};
    for (const float p : pens) {
        for (const float f : pens) {
            CHECK(lane_has_penalty(p, f) == (p != 0.0f || f != 0.0f), "has_penalty(%g, %g)", p, f);
        }
    }
    CHECK(lane_has_penalty(-0.0f, 0.0f) == false, "a negative zero is no penalty");
    CHECK(kLaneCountVocab == 248320, "the width of a lane's array is the vocabulary");
    for (const bool a : {false, true}) {
        for (const bool j : {false, true}) { CHECK(lane_counts_allocated(a, j) == (a || j), "allocated(%d, %d)", a, j); }
    }
    CHECK(lane_counts_allocated(false, true), "a run that takes chats in holds the arrays although no lane of its start has a penalty");
    CHECK(!lane_counts_allocated(false, false), "a run that takes no chats in and has no penalty holds none");
    const float temps[] = {0.0f, -1.0f, 0.3f, 1.0f};
    const int words[]   = {-5, -1, 0, 1, 1000, kLaneCountVocab - 1, kLaneCountVocab, kLaneCountVocab + 7};
    for (const float t : temps) {
        for (const float p : pens) {
            for (const float f : pens) {
                for (const int w : words) {
                    const int got = lane_counts_first_word(t, p, f, w);
                    const bool counted = t > 0.0f && (p != 0.0f || f != 0.0f) && w >= 0 && w < kLaneCountVocab;
                    CHECK(got == (counted ? w : -1), "first_word(t=%g, p=%g, f=%g, w=%d) = %d", t, p, f, w, got);
                }
            }
        }
    }
}

struct Chat {
    float temperature;
    float presence;
    float frequency;
    int   first;
    std::vector<int> words;
};

using Counts = std::map<int, int>;

Counts alone_after(const Chat& c, std::size_t words_written) {
    Counts k;
    const bool counts = c.temperature > 0.0f && lane_has_penalty(c.presence, c.frequency);
    if (!counts) { return k; }
    ++k[c.first];
    for (std::size_t i = 0; i < words_written; ++i) { ++k[c.words[i]]; }
    return k;
}

struct Model {
    std::vector<Counts> slice;
    explicit Model(std::size_t lanes) : slice(lanes) {}
    void produced(std::size_t lane, const Chat& c, int w) {
        if (c.temperature > 0.0f && lane_has_penalty(c.presence, c.frequency)) { ++slice[lane][w]; }
    }
};

struct Tally {
    long long scenarios = 0, wrong_scenarios = 0, compared = 0, mismatched = 0;
    long long zero_calls = 0, count_calls = 0, order_errors = 0;
};

Chat random_chat(Rng& r) {
    Chat c;
    const float temps[] = {0.0f, 0.0f, 0.4f, 0.8f, 1.2f};
    const float pens[]  = {0.0f, 0.0f, 0.3f, -0.3f, 1.5f};
    c.temperature = temps[r.below(5)];
    c.presence    = pens[r.below(5)];
    c.frequency   = pens[r.below(5)];
    c.first       = r.below(7);
    const int n   = r.below(9);
    for (int i = 0; i < n; ++i) { c.words.push_back(r.below(7)); }
    return c;
}

void run_scenario(std::uint64_t seed, bool old_behaviour, Tally& t) {
    Rng r(seed);
    const std::size_t lanes = 1 + static_cast<std::size_t>(r.below(4));
    Model m(lanes);
    long long wrong_before = t.mismatched;
    const int seats = 2 + r.below(10);
    for (int i = 0; i < seats; ++i) {
        const std::size_t lane = static_cast<std::size_t>(r.below(static_cast<int>(lanes)));
        const Chat c = random_chat(r);
        std::vector<char> log;
        if (old_behaviour) {
        } else {
            lane_counts_seat(
                c.temperature, c.presence, c.frequency, c.first,
                [&]() { m.slice[lane].clear(); log.push_back('z'); ++t.zero_calls; },
                [&](int w, int times) { m.slice[lane][w] = times; log.push_back('c'); ++t.count_calls; });
            const bool pen = lane_has_penalty(c.presence, c.frequency);
            const bool sampled = c.temperature > 0.0f;
            const std::string expect = !pen ? "" : sampled ? "zc" : "z";
            if (std::string(log.begin(), log.end()) != expect) { ++t.order_errors; }
        }
        if (lane_has_penalty(c.presence, c.frequency)) {
            ++t.compared;
            if (m.slice[lane] != alone_after(c, 0)) { ++t.mismatched; }
        }
        for (std::size_t w = 0; w < c.words.size(); ++w) {
            m.produced(lane, c, c.words[w]);
            if (lane_has_penalty(c.presence, c.frequency)) {
                ++t.compared;
                if (m.slice[lane] != alone_after(c, w + 1)) { ++t.mismatched; }
            }
        }
    }
    ++t.scenarios;
    if (t.mismatched != wrong_before) { ++t.wrong_scenarios; }
}

void test_scenarios() {
    Tally good, old;
    for (std::uint64_t seed = 1; seed <= 20000; ++seed) { run_scenario(seed, false, good); }
    for (std::uint64_t seed = 1; seed <= 20000; ++seed) { run_scenario(seed, true, old); }
    CHECK(good.compared > 100000, "B0 the scenarios compare a lot (%lld)", good.compared);
    CHECK(good.mismatched == 0, "B1 a lane's counts equal the counts of the same chat alone, after every seat and every word (%lld of %lld differ)", good.mismatched, good.compared);
    CHECK(good.order_errors == 0, "B2 a chat with a penalty zeroes its lane and then counts its first word once (a sampled one), a greedy one only zeroes, a chat without one does nothing (%lld wrong)", good.order_errors);
    CHECK(good.zero_calls > 10000 && good.count_calls > 10000, "B3 both calls happen in the scenarios (%lld zeroings, %lld counts)", good.zero_calls, good.count_calls);
    CHECK(old.wrong_scenarios > old.scenarios / 4, "C1 the old behaviour (zeroed once, the first word never counted) is wrong in many scenarios (%lld of %lld)", old.wrong_scenarios, old.scenarios);
    CHECK(old.mismatched > 10000, "C2 ... and in many comparisons (%lld of %lld)", old.mismatched, old.compared);

    {
        Model m(2);
        Chat first;  first.temperature = 0.8f; first.presence = 0.5f; first.frequency = 0.0f; first.first = 3; first.words = {3, 3, 4};
        Chat second; second.temperature = 0.8f; second.presence = 0.5f; second.frequency = 0.0f; second.first = 5; second.words = {3, 6};
        lane_counts_seat(first.temperature, first.presence, first.frequency, first.first, [&]() { m.slice[0].clear(); }, [&](int w, int n) { m.slice[0][w] = n; });
        for (const int w : first.words) { m.produced(0, first, w); }
        CHECK(m.slice[0][3] == 3 && m.slice[0][4] == 1, "the first chat in the lane wrote word 3 three times (its first word and two more) and word 4 once");
        lane_counts_seat(second.temperature, second.presence, second.frequency, second.first, [&]() { m.slice[0].clear(); }, [&](int w, int n) { m.slice[0][w] = n; });
        CHECK(m.slice[0].size() == 1 && m.slice[0][5] == 1 && m.slice[0].count(3) == 0, "the second chat in that lane starts with its own first word only");
        m.produced(0, second, 3);
        CHECK(m.slice[0][3] == 1 && m.slice[0][5] == 1, "the word 3 the second chat writes is its first, not the fourth");
    }
    {
        int zeroed = 0, counted = 0;
        lane_counts_seat(0.8f, 0.0f, 0.0f, 3, [&]() { ++zeroed; }, [&](int, int) { ++counted; });
        CHECK(zeroed == 0 && counted == 0, "a chat without a penalty touches nothing");
        lane_counts_seat(0.0f, 0.5f, 0.0f, 3, [&]() { ++zeroed; }, [&](int, int) { ++counted; });
        CHECK(zeroed == 1 && counted == 0, "a greedy chat with a penalty zeroes and counts nothing (it picks its first word by the largest score)");
        lane_counts_seat(0.8f, 0.0f, 0.25f, kLaneCountVocab, [&]() { ++zeroed; }, [&](int, int) { ++counted; });
        CHECK(zeroed == 2 && counted == 0, "a first word outside the vocabulary is not counted (and the lane is still zeroed)");
        lane_counts_seat(0.8f, 0.0f, 0.25f, 7, [&]() { ++zeroed; }, [&](int w, int n) { ++counted; CHECK(w == 7 && n == 1, "the word counted is the first word, once"); });
        CHECK(zeroed == 3 && counted == 1, "a sampled chat with a frequency penalty zeroes and counts its first word");
    }
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string squash(const std::string& s) {
    std::string out;
    bool sp = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { sp = true; continue; }
        if (sp && !out.empty()) { out.push_back(' '); }
        sp = false;
        out.push_back(c);
    }
    return out;
}

std::size_t count_of(const std::string& hay, const std::string& needle) {
    std::size_t n = 0, at = 0;
    while ((at = hay.find(needle, at)) != std::string::npos) { ++n; at += needle.size(); }
    return n;
}

void test_engine_text(const std::string& backend_path) {
    const std::string raw = read_file(backend_path);
    CHECK(!raw.empty(), "D0 the runner's source can be read");
    if (raw.empty()) { return; }
    const std::string b = squash(raw);
    const std::size_t npos = std::string::npos;

    CHECK(b.find("if (starlight::runtime::tp2::lane_counts_allocated(any_penalty, join_armed)) {") != npos, "D1 the run holds the per-lane arrays when a lane of its start has a penalty OR it takes chats in");
    CHECK(b.find("if (any_penalty) {") == npos, "D2 the old condition (only a penalty at the start) is gone");
    CHECK(b.find("any_penalty = any_penalty || starlight::runtime::tp2::lane_has_penalty(sp.presence_penalty, sp.frequency_penalty);") != npos, "D3 'a lane has a penalty' is the header's, one definition");

    const std::size_t seat_def = b.find("const auto seat_lane_counts = [&](std::size_t b) {");
    CHECK(seat_def != npos, "D4 the engine has one function that seats a lane's counts");
    if (seat_def != npos) {
        const std::size_t seat_end = b.find("{ bool any_penalty = false;", seat_def);
        const std::string body = b.substr(seat_def, seat_end == npos ? 2000 : seat_end - seat_def);
        CHECK(body.find("if (mb_tc_base == nullptr) { return; }") != npos, "D5 ... that does nothing when the run holds no arrays");
        CHECK(body.find("lane_counts_seat( sp.temperature, sp.presence_penalty, sp.frequency_penalty, t0[b], [&]() {") != npos, "D6 ... asks the header's rule with the chat's own sampler and the lane's first word (t0 of THIS lane)");
        CHECK(body.find("const auto& sp = lanes[b].req->sampling;") != npos, "D6b ... read off the lane's own request");
        CHECK(body.find("mb_tc_base + static_cast<std::ptrdiff_t>(b) * 248320") != npos, "D7 ... on the slice of THAT lane");
        CHECK(body.find("cudaMemsetAsync(slice, 0, static_cast<std::size_t>(248320) * sizeof(std::int32_t), s)") != npos, "D8 ... zeroing the whole slice on the run's stream");
        CHECK(body.find("upload_penalty_counts(slice, s, [&](auto&& count_words) {") != npos && body.find("count_words); });") != npos, "D9 ... and writing the counts through the one upload, to that slice, on the same stream");
    }
    {
        const std::size_t h = b.find("static void upload_penalty_counts(std::int32_t* dst, cudaStream_t s, Fill&& fill) {");
        CHECK(h != npos, "D18 the engine has one upload of the counts");
        if (h != npos) {
            const std::string hb = b.substr(h, 600);
            CHECK(hb.find("dense[static_cast<std::size_t>(word)] = times;") != npos, "D19 ... that sets each word's counter to the number the rule gives");
            CHECK(hb.find("if (!dense.empty()) { CUDA_CHECK(cudaMemcpyAsync(dst, dense.data(), dense.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, s)); }") != npos, "D20 ... in ONE copy of the whole array, on the run's stream, and none when nothing is counted");
            CHECK(hb.find("dense.assign(248320, 0)") != npos, "D21 ... of the vocabulary's width");
        }
    }
    CHECK(count_of(b, "seat_lane_counts(") == 2, "D10 the function is called twice: for the lanes of the start and for a chat that joins (%zu)", count_of(b, "seat_lane_counts("));

    CHECK(b.find("if (!lane_starts_free(b)) { seat_lane_counts(b); } fill_lane_cfg(b); }") != npos, "D11 the lanes of the start are seated (a lane the run starts free has no chat) before their sampling rows are made");

    const std::size_t js = b.find("const auto join_seat = [&](std::size_t j) {");
    const std::size_t ja = b.find("const auto join_admit = [&](std::size_t j, bool has_flag, const std::atomic<bool>* cancel) -> bool {");
    CHECK(js != npos && ja != npos && js < ja, "D12 the seat of a joining chat is found");
    if (js != npos && ja != npos && js < ja) {
        const std::string seat = b.substr(js, ja - js);
        const std::size_t post = seat.find("post_prefill_lane(j, true);");
        const std::size_t sl   = seat.find("seat_lane_counts(j);");
        const std::size_t fl   = seat.find("fill_lane_cfg(j);");
        const std::size_t up   = seat.find("cudaMemcpyAsync(mb_scfg.data, lane_cfgs_h.data()");
        CHECK(post != npos && sl != npos && post < sl, "D13 the lane's counts are seated after its first word is written (t0 and the history)");
        CHECK(sl != npos && fl != npos && sl < fl, "D14 the lane's counts are zeroed BEFORE the sampling row that points at them is made");
        CHECK(fl != npos && up != npos && fl < up, "D15 ... and the row is uploaded after that");
        CHECK(seat.find("throw std::invalid_argument(") != npos && seat.find("&& mb_tc_base == nullptr") != npos, "D16 a chat with a penalty in a run that holds no arrays stops loudly instead of ignoring its penalty");
        CHECK(seat.find("cannot join a running batch") == npos, "D17 the old refusal (a penalty cannot join) is gone");
    }
}

void test_engine_first_draw_text(const std::string& backend_path) {
    const std::string raw = read_file(backend_path);
    CHECK(!raw.empty(), "E0 the runner's source can be read");
    if (raw.empty()) { return; }
    const std::string b = squash(raw);
    const std::size_t npos = std::string::npos;
    const std::size_t fn  = b.find("static void arm_first_token_sampling(TpRankState& st, const decltype(TpRequestConfig::sampling)& sampling, cudaStream_t s) {");
    const std::size_t end = fn == npos ? npos : b.find("st.text->set_prefill_sampled(sampling.temperature > 0.0f);", fn);
    CHECK(fn != npos && end != npos, "E1 the arming helper is found, and it takes no leg of a paused answer");
    if (fn == npos || end == npos) { return; }
    const std::string h = b.substr(fn, end - fn);
    CHECK(h.find("host_cfg.token_counts = nullptr;") != npos && count_of(h, "token_counts =") == 1, "E2 the first word's sampler row points at no counts (it has no history to penalise), and nothing in the helper sets a pointer");
    CHECK(h.find("mb_tc_base") == npos && h.find("upload_penalty_counts") == npos, "E3 the draw never reads or writes a lane's array (the seat zeroes it and counts the first word once)");
    CHECK(count_of(b, "arm_first_token_sampling(st, req.sampling, s);") == 1, "E4 the lanes' prefill arms the first word with the request's sampler (one prefill site)");
    CHECK(count_of(b, "arm_first_token_sampling(") == 2, "E5 the helper is defined once and called once");
    CHECK(b.find("token_counts_buf") == npos, "E6 no one-chat array of counts is left in the runner (the one-chat runners were deleted in S6)");
    CHECK(b.find("written_from") == npos, "E7 no continuation of a paused answer is left in the runner");
    const std::string dir = backend_path.substr(0, backend_path.find_last_of('/') + 1);
    for (const char* name : {"tp2_request.h", "lane_token_counts.h", "tp2_backend.h"}) {
        const std::string t = read_file(dir + name);
        CHECK(!t.empty() && t.find("written_from") == std::string::npos && t.find("token_counts_buf") == std::string::npos, "E8 %s has no `written_from` and no `token_counts_buf`", name);
    }
}

}

int main(int argc, char** argv) {
    std::string backend;
    if (argc >= 2) {
        backend = argv[1];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        backend = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp2_backend.cpp";
#else
        std::printf("FAIL no source path: give tp2_backend.cpp as an argument\n");
        return 1;
#endif
    }
    test_small_rules();
    test_scenarios();
    test_engine_text(backend);
    test_engine_first_draw_text(backend);
    std::printf("lane_token_counts: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
