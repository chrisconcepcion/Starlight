#include "runtime/tp2/pool_geometry.h"

#include <cstdint>
#include <cstdio>

using namespace starlight::runtime;
using namespace starlight::runtime::tp2;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, what)                                                                                        \
    do {                                                                                                         \
        ++g_checks;                                                                                              \
        if (!(cond)) { ++g_failed; std::printf("FAIL: %s  [%s:%d]\n", what, __FILE__, __LINE__); }               \
    } while (0)

static std::uint32_t pages_of(std::uint64_t tokens) { return tokens == 0 ? 0U : static_cast<std::uint32_t>(1U + (tokens - 1U) / 64U); }

int main() {
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(100000, 12, 1, true);
        CHECK(!g.shared && g.pool_pages == pages_of(100012) && g.row_pages == g.pool_pages && g.chat_tokens_max == 100000, "P2 one lane: the older layout, a chat holds the window");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(100000, 12, 3, true);
        CHECK(g.shared && g.pool_pages == 3 * pages_of(100012) && g.chat_tokens_max == 262144, "P2 the MTP speed shares like the others (step S3b)");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(100000, 12, 3, false);
        CHECK(!g.shared && g.pool_pages == 3 * pages_of(100012) && g.row_pages == pages_of(100012) && g.chat_tokens_max == 100000, "P2 the switch off keeps the lanes' own slabs");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(100000, 12, 9, true);
        CHECK(!g.shared, "P2 more lanes than the plan can name keeps the older layout");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(136192, 12, 2, true);
        CHECK(g.shared && g.pool_pages == 2 * pages_of(136204), "P1 shared: the pool is two slabs");
        CHECK(g.chat_tokens_max == 262144, "P3 a chat may hold the model's limit when the pool has room for it");
        CHECK(g.row_pages == pages_of(262144 + 12), "P4 the row is the longest chat plus the slack");
        CHECK(g.row_pages <= g.pool_pages, "P4 the row fits the pool");
        CHECK(g.slack_tokens == 12, "P5 the geometry keeps the slack it was given");
    }
    {
        const Tp2PoolGeometry g0 = tp2_pool_geometry(0, 12, 2, true);
        const Tp2PoolGeometry g1 = tp2_pool_geometry(1, 12, 2, true);
        const Tp2PoolGeometry gn = tp2_pool_geometry(-100, 12, 2, true);
        CHECK(g0.pool_pages == g1.pool_pages && gn.pool_pages == g1.pool_pages && g0.pool_pages == 2 * pages_of(13), "P1 a window below one token is read as one token");
        CHECK(g0.chat_tokens_max >= 1 && gn.chat_tokens_max >= 1, "P3 a chat holds at least one token");
        const Tp2PoolGeometry l0 = tp2_pool_geometry(1000, 12, 0, true);
        const Tp2PoolGeometry l1 = tp2_pool_geometry(1000, 12, 1, true);
        const Tp2PoolGeometry ln = tp2_pool_geometry(1000, 12, -3, true);
        CHECK(!l0.shared && !ln.shared && l0.pool_pages == l1.pool_pages && ln.pool_pages == l1.pool_pages && l0.pool_pages == pages_of(1012), "P2 a lane count below one is read as one lane: nothing to share");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(118784, 12, 3, true);
        CHECK(g.shared && g.chat_tokens_max == 262144, "P3 three chats: the model's limit again");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(50000, 12, 2, true);
        const std::uint32_t pool = g.pool_pages;
        CHECK(g.shared && g.chat_tokens_max == pool * 64 - 12, "P3 a small pool: one chat holds all of it less the slack");
        CHECK(g.row_pages == pages_of(g.chat_tokens_max + 12) && g.row_pages <= pool, "P4 the row of a small pool");
        CHECK(g.chat_tokens_max >= 50000, "P3 never below the window of the older layout");
    }
    {
        const Tp2PoolGeometry g = tp2_pool_geometry(300000, 12, 2, true);
        CHECK(g.chat_tokens_max >= 300000, "P3 a window above the model's limit is kept");
    }
    for (int lanes = 1; lanes <= 8; ++lanes) {
        for (int w = 64; w <= 300000; w += (w < 4096 ? 61 : 7919)) {
            for (int slack : {0, 4, 12}) {
                {
                    const Tp2PoolGeometry g = tp2_pool_geometry(w, slack, lanes, true);
                    const std::uint32_t slab = pages_of(static_cast<std::uint64_t>(w) + slack);
                    if (g.pool_pages != slab * static_cast<std::uint32_t>(lanes)) { CHECK(false, "P1 the pool is the lanes' slabs"); }
                    if (g.row_pages < slab) { CHECK(false, "P4 the row is never below one slab"); }
                    if (g.row_pages > g.pool_pages) { CHECK(false, "P4 the row never exceeds the pool"); }
                    if (g.chat_tokens_max < static_cast<std::uint32_t>(w)) { CHECK(false, "P3 a chat holds at least the window"); }
                    if (g.shared && (static_cast<std::uint64_t>(g.chat_tokens_max) + slack > static_cast<std::uint64_t>(g.pool_pages) * 64ULL)) { CHECK(false, "P3 a chat never holds more than the pool"); }
                    if (g.shared && g.chat_tokens_max < 262144U && g.chat_tokens_max + slack + 64U <= static_cast<std::uint64_t>(g.pool_pages) * 64ULL && w < 262144) { CHECK(false, "P3 a shared chat holds the model's limit or the whole pool"); }
                    if (g.row_pages != pages_of(static_cast<std::uint64_t>(g.chat_tokens_max) + slack)) { CHECK(false, "P4 the row is the longest chat and the slack"); }
                    ++g_checks;
                }
            }
        }
    }
    CHECK(tp2_request_pages(0, 512, 0, 12, 4000) == 0, "P5 no prompt, no page");
    CHECK(tp2_request_pages(1, 0, 0, 0, 4000) == 1, "P5 one token is one page");
    CHECK(tp2_request_pages(64, 0, 0, 0, 4000) == 1 && tp2_request_pages(65, 0, 0, 0, 4000) == 2, "P5 page boundary");
    CHECK(tp2_request_pages(1000, 512, 0, 12, 4000) == pages_of(1524), "P5 prompt + answer + slack");
    CHECK(tp2_request_pages(300000, 512, 0, 12, 4100) == 4100, "P5 never more than the row");
    CHECK(tp2_request_pages(1000, 4000000000U, 0, 12, 4096) == 4096, "P5 a huge answer is clipped to the row (no wrap)");
    CHECK(tp2_request_pages(635, 0, 0, 70, 4000) == pages_of(705) && pages_of(705) != pages_of(775), "P5 the slack is added once (a page boundary lies between once and twice)");
    CHECK(tp2_request_pages(1000, 5000, 3000, 12, 4096) == pages_of(3012), "P5 the request's own limit cuts the answer");
    CHECK(tp2_request_pages(1000, 100, 3000, 12, 4096) == pages_of(1112), "P5 a limit above prompt + answer changes nothing");
    CHECK(tp2_request_pages(5000, 100, 3000, 12, 4096) == pages_of(5012), "P5 a limit below the prompt never cuts the prompt (the tolerance zone)");
    CHECK(tp2_request_pages(1000, 100, 1100, 0, 4096) == pages_of(1100), "P5 a limit equal to prompt + answer");
    for (std::uint32_t prompt : {1U, 63U, 64U, 65U, 1000U, 50000U}) {
        for (std::uint32_t out : {0U, 1U, 512U, 70000U}) {
            for (std::uint32_t limit : {0U, 2000U, 60000U, 300000U}) {
                for (std::uint32_t slack : {0U, 12U}) {
                    const std::uint32_t pg = tp2_request_pages(prompt, out, limit, slack, 3000);
                    if (pg > 3000 || pg < 1 || pg < std::min<std::uint32_t>(3000, pages_of(prompt))) { CHECK(false, "P5 within [pages of the prompt, row]"); }
                    if (tp2_request_pages(prompt, out + 64, limit, slack, 3000) < pg) { CHECK(false, "P5 monotone in the answer"); }
                    ++g_checks;
                }
            }
        }
    }
    std::printf("pool_geometry: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
