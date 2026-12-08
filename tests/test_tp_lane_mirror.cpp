#include "runtime/tp2/tp_lane_mirror.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace starlight::runtime::tp2;

static int failures = 0;
static long long checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++checks;                                                              \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("  FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

static std::vector<int> tokens_of(int count, int seed) {
    std::vector<int> t;
    for (int i = 0; i < count; ++i) { t.push_back(10 + (seed * 7 + i * 13) % 97); }
    return t;
}

static LaneCacheEntry entry_of(std::vector<int> tokens, bool valid, long long ckpt, int snap, std::uint64_t used = 0) {
    LaneCacheEntry e;
    e.cached_tokens = std::move(tokens);
    e.cache_valid   = valid;
    e.gdn_ckpt_valid       = ckpt >= 0;
    e.gdn_ckpt_token_count = ckpt;
    e.kvarn_prefix_snap.valid       = snap >= 0;
    e.kvarn_prefix_snap.token_count = snap;
    e.last_used = used;
    return e;
}

static void test_fresh() {
    TpLaneMirror m(3);
    CHECK(m.lanes() == 3, "three lanes");
    for (std::size_t l = 0; l < 3; ++l) {
        CHECK(m.claim(l, tokens_of(50, 1)) == 0 && m.retained_tokens(l) == 0, "a lane nobody refreshed holds nothing (lane %zu)", l);
    }
}

static void test_parity_with_the_join_rule() {
    const std::vector<int> chat = tokens_of(200, 3);
    int compared = 0;
    int nonzero  = 0;
    for (const bool valid : {true, false}) {
        for (const long long ckpt : {-1LL, 32LL, 64LL, 128LL, 200LL, 400LL}) {
            for (const int snap : {-1, 64, 128, 200}) {
                for (const int common : {0, 20, 64, 100, 128, 199, 200}) {
                    std::vector<int> prompt = chat;
                    prompt.resize(static_cast<std::size_t>(common));
                    for (int i = 0; i < 30; ++i) { prompt.push_back(500 + i); }
                    const LaneCacheEntry e = entry_of(chat, valid, ckpt, snap);
                    TpLaneMirror m(1);
                    m.refresh(0, e);
                    const std::vector<LaneCacheEntry> original{e};
                    const std::size_t want = join_lane_claim(prompt, original, 0);
                    CHECK(m.claim(0, prompt) == want, "claim differs from the join rule (valid=%d ckpt=%lld snap=%d common=%d: %u against %zu)", valid, ckpt, snap, common, m.claim(0, prompt), want);
                    ++compared;
                    if (want > 0) { ++nonzero; }
                }
            }
        }
    }
    CHECK(compared == 2 * 6 * 4 * 7, "the grid ran in full");
    CHECK(nonzero > 40, "the grid has claims in it (%d), or the parity says nothing", nonzero);
}

static void test_every_fact_is_copied() {
    const std::vector<int> chat = tokens_of(150, 5);
    std::vector<int> prompt     = chat;
    prompt.resize(130);
    prompt.push_back(900);
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, true, 128, -1));
        CHECK(m.claim(0, prompt) == 130 && m.retained_tokens(0) == 150, "a saved chat with its checkpoint is claimed and has its length");
    }
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, false, 128, -1));
        CHECK(m.claim(0, prompt) == 0 && m.retained_tokens(0) == 0, "a lane whose memory is not valid gives back nothing and retains nothing");
    }
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, true, -1, -1));
        CHECK(m.claim(0, prompt) == 0 && m.retained_tokens(0) == 150, "no checkpoint: nothing is claimed, but the lane still holds its chat");
    }
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, true, 140, -1));
        CHECK(m.claim(0, prompt) == 0, "a checkpoint beyond the common start is no claim");
    }
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, true, 128, 128));
        CHECK(m.claim(0, prompt) == 130, "a snapshot at the checkpoint is a claim too");
    }
    {
        TpLaneMirror m(1);
        m.refresh(0, entry_of(chat, true, 128, -1));
        std::vector<int> other = chat;
        other.resize(40);
        other.push_back(901);
        CHECK(m.claim(0, other) == 0, "a start that two chats merely share (below the checkpoint) is no claim");
    }
}

static void test_refresh_replaces_and_clear_empties() {
    TpLaneMirror m(2);
    const std::vector<int> long_chat  = tokens_of(300, 2);
    const std::vector<int> short_chat = tokens_of(80, 4);
    m.refresh(0, entry_of(long_chat, true, 256, -1));
    m.refresh(1, entry_of(short_chat, true, 64, -1));
    CHECK(m.retained_tokens(0) == 300 && m.retained_tokens(1) == 80, "each lane has its own copy");
    m.refresh(0, entry_of(short_chat, true, 64, -1));
    CHECK(m.retained_tokens(0) == 80, "a refresh replaces the older copy (a shorter chat is shorter)");
    CHECK(m.claim(0, short_chat) == short_chat.size() && m.claim(1, short_chat) == short_chat.size(), "both lanes now claim the same chat");
    std::vector<int> continued = short_chat;
    continued.push_back(77);
    CHECK(m.claim(0, continued) == short_chat.size(), "the chat's next turn is claimed up to where the saved chat ends");
    m.clear(0);
    CHECK(m.retained_tokens(0) == 0 && m.claim(0, short_chat) == 0, "a lane that was cleared holds nothing");
    CHECK(m.retained_tokens(1) == 80, "and the other lane is untouched");
}

static void test_out_of_range() {
    TpLaneMirror m(2);
    CHECK(m.claim(5, tokens_of(10, 1)) == 0 && m.retained_tokens(5) == 0, "a lane that does not exist holds nothing");
    bool threw = false;
    try {
        m.refresh(5, LaneCacheEntry{});
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw, "refreshing a lane that does not exist is refused");
    threw = false;
    try {
        m.clear(7);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw, "clearing a lane that does not exist is refused");
}

static void test_readers_never_see_a_torn_copy() {
    const std::vector<int> a = tokens_of(20000, 1);
    const std::vector<int> b = tokens_of(1000, 2);
    const LaneCacheEntry ea  = entry_of(a, true, 256, -1);
    const LaneCacheEntry eb  = entry_of(b, true, 64, -1);
    const std::size_t claim_a = join_lane_claim(a, std::vector<LaneCacheEntry>{ea}, 0);
    const std::size_t claim_b = join_lane_claim(b, std::vector<LaneCacheEntry>{eb}, 0);
    TpLaneMirror m(1);
    std::atomic<bool> stop{false};
    std::atomic<long long> torn{0};
    std::atomic<long long> reads{0};
    std::thread reader([&] {
        while (!stop.load()) {
            const std::uint32_t ca = m.claim(0, a);
            const std::uint32_t cb = m.claim(0, b);
            const std::uint32_t n  = m.retained_tokens(0);
            const bool copy_is_a   = ca == claim_a && cb == 0 && n == a.size();
            const bool copy_is_b   = cb == claim_b && ca == 0 && n == b.size();
            const bool nothing     = ca == 0 && cb == 0 && n == 0;
            (void)copy_is_a; (void)copy_is_b; (void)nothing;
            if (!((ca == claim_a || ca == 0) && (cb == claim_b || cb == 0) && (n == a.size() || n == b.size() || n == 0))) { torn.fetch_add(1); }
            reads.fetch_add(1);
        }
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
    while (std::chrono::steady_clock::now() < until) {
        m.refresh(0, ea);
        m.refresh(0, eb);
        m.clear(0);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    stop.store(true);
    reader.join();
    CHECK(torn.load() == 0, "a reader on another thread saw %lld torn answers in %lld reads", torn.load(), reads.load());
    CHECK(reads.load() > 5, "the reader ran (%lld reads)", reads.load());
}

int main() {
    test_fresh();
    test_parity_with_the_join_rule();
    test_every_fact_is_copied();
    test_refresh_replaces_and_clear_empties();
    test_out_of_range();
    test_readers_never_see_a_torn_copy();
    std::printf("tp_lane_mirror: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
