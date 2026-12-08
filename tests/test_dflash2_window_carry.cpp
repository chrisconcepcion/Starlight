#include "runtime/tp2/dflash2_window_carry.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime::tp2;

static int failures = 0;
static long long checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++checks;                                                              \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            if (failures <= 25) {                                              \
                std::printf("  FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);  \
                std::printf(__VA_ARGS__);                                      \
                std::printf("\n");                                             \
            }                                                                  \
        }                                                                      \
    } while (0)

struct Prompt {
    std::vector<std::int32_t> tokens;
    std::vector<std::int64_t> ids;
    int size() const { return static_cast<int>(tokens.size()); }
};

static Prompt make_prompt(int shared_seed_len, int own_seed, int n) {
    Prompt pr;
    pr.tokens.resize(static_cast<std::size_t>(n));
    pr.ids.resize(static_cast<std::size_t>(n));
    std::uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; ++i) {
        pr.tokens[static_cast<std::size_t>(i)] = i < shared_seed_len ? 1000 + i : 100000 * own_seed + i;
        h ^= static_cast<std::uint32_t>(pr.tokens[static_cast<std::size_t>(i)]);
        h *= 1099511628211ULL;
        pr.ids[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(h & 0x7FFFFFFFFFFFFFFFULL);
    }
    return pr;
}

struct Pool {
    int window;
    std::vector<std::int64_t> slot;
    explicit Pool(int w) : window(w), slot(static_cast<std::size_t>(w), -1) {}
    void write(std::int64_t p, std::int64_t id) { slot[static_cast<std::size_t>(p % window)] = id; }
    std::int64_t read(std::int64_t p) const { return slot[static_cast<std::size_t>(p % window)]; }
};

struct Ckpt {
    bool valid = false;
    int frontier = 0;
    std::vector<std::int64_t> image;
    std::int64_t lo = 0;
    std::uint64_t hash = 0;
};

struct Outcome {
    std::int64_t floor = 0;
    int cols = 0;
    bool carried = false;
    bool restored = false;
};

static Outcome run_request(Pool& pool, Ckpt& ckpt, const Prompt& pr, int shared_with_ckpt, int chunk, int capture_at, bool tp2_feed_rule, bool old_rule) {
    const int W = pool.window, plen = pr.size();
    Outcome out;
    int base = 0;
    if (ckpt.valid && ckpt.frontier > 0 && shared_with_ckpt >= ckpt.frontier && ckpt.frontier < plen) {
        base         = ckpt.frontier;
        out.restored = true;
    }
    std::int64_t carried_lo = -1;
    if (out.restored && !old_rule) {
        Dflash2WindowCarry carry;
        carry.slab.assign(1, std::byte{1});
        carry.frontier    = ckpt.frontier;
        carry.lo          = static_cast<std::int32_t>(ckpt.lo);
        carry.prefix_hash = ckpt.hash;
        if (dflash2_carry_applies(carry, base, plen, W, dflash2_prefix_hash(pr.tokens.data(), static_cast<std::size_t>(base)))) {
            pool.slot  = ckpt.image;
            carried_lo = carry.lo;
        }
    }
    const int feed_from = std::max(0, plen - W);
    std::int64_t fed_lo = -1;
    int fed_cols = 0;
    for (int cursor = base; cursor < plen;) {
        const int len  = std::min(chunk, plen - cursor);
        const bool feed = !tp2_feed_rule || cursor + len > feed_from;
        if (feed) {
            const int drop = len > W ? len - W : 0;
            if (fed_lo < 0) { fed_lo = cursor + drop; }
            for (int p = cursor + drop; p < cursor + len; ++p) { pool.write(p, pr.ids[static_cast<std::size_t>(p)]); }
            fed_cols += len - drop;
        }
        cursor += len;
        if (capture_at > 0 && cursor == capture_at && fed_cols > 0) {
            const bool carried_now = carried_lo >= 0 && fed_lo == base;
            ckpt.valid    = true;
            ckpt.frontier = cursor;
            ckpt.image    = pool.slot;
            ckpt.lo       = dflash2_snapshot_lo(cursor, W, dflash2_first_valid_column(fed_lo, carried_now ? carried_lo : -1));
            ckpt.hash     = dflash2_prefix_hash(pr.tokens.data(), static_cast<std::size_t>(cursor));
        }
    }
    out.carried = carried_lo >= 0 && fed_cols > 0 && fed_lo == base;
    const std::int64_t pool_floor = fed_cols > 0 ? (base > 0 ? dflash2_first_valid_column(fed_lo, out.carried ? carried_lo : -1) : 0) : plen;
    out.floor = fed_cols > 0 ? std::max<std::int64_t>(pool_floor, plen - W) : plen;
    out.cols  = fed_cols > 0 ? static_cast<int>(plen - out.floor) : 0;
    return out;
}

static bool window_is_faithful(const Pool& pool, const Outcome& o, const Prompt& pr) {
    for (std::int64_t p = o.floor; p < pr.size(); ++p) {
        if (pool.read(p) != pr.ids[static_cast<std::size_t>(p)]) { return false; }
    }
    return true;
}

static std::int64_t oracle_floor(const Pool& pool, const Prompt& pr) {
    std::int64_t lo = pr.size();
    for (std::int64_t p = pr.size() - 1; p >= std::max<std::int64_t>(0, pr.size() - pool.window); --p) {
        if (pool.read(p) != pr.ids[static_cast<std::size_t>(p)]) { break; }
        lo = p;
    }
    return lo;
}

static void dirty(Pool& pool, int upto) {
    for (int p = 0; p < upto; ++p) { pool.write(p, -1000000 - p); }
}

int main() {
    {
        CHECK(dflash2_first_valid_column(100, -1) == 100, "no image: valid from the first appended column");
        CHECK(dflash2_first_valid_column(100, 60) == 60, "image: valid from its lo");
        CHECK(dflash2_pool_floor_at(2100, 2048, 100) == 100, "floor above the window start (short pool history)");
        CHECK(dflash2_pool_floor_at(2100, 2048, 0) == 52, "floor = at - window when everything below is valid");
        CHECK(dflash2_pool_floor_at(1000, 2048, 0) == 0, "short prompt: floor 0");
        CHECK(dflash2_pool_floor_at(2048, 2048, 0) == 0, "at == window: floor 0 (the old >= and the new > agree)");
        CHECK(dflash2_snapshot_lo(5120, 2048, 3072) == 3072, "image lo = max(first valid, frontier - window)");
        CHECK(dflash2_snapshot_lo(5120, 2048, 0) == 3072, "image lo clipped to the window");
        for (int prompt = 0; prompt <= 64; ++prompt) {
            for (int base = 0; base <= prompt; ++base) {
                const int old_floor = std::max(base, prompt >= 16 ? prompt - 16 : 0);
                CHECK(dflash2_pool_floor_at(prompt, 16, dflash2_first_valid_column(base, -1)) == old_floor, "pre-carry floor reproduced (prompt=%d base=%d)", prompt, base);
            }
        }
    }

    {
        const Prompt a = make_prompt(1000, 1, 1000), b = make_prompt(40, 2, 1000);
        Dflash2WindowCarry c;
        c.slab.assign(8, std::byte{0});
        c.frontier    = 512;
        c.lo          = 100;
        c.prefix_hash = dflash2_prefix_hash(a.tokens.data(), 512);
        const std::uint64_t h = c.prefix_hash;
        CHECK(dflash2_carry_applies(c, 512, 600, 2048, h), "applies: same checkpoint, same prefix, suffix inside the window");
        CHECK(!dflash2_carry_applies(c, 512, 600, 2048, dflash2_prefix_hash(b.tokens.data(), 512)), "a different prefix never applies (hash)");
        CHECK(!dflash2_carry_applies(c, 448, 600, 2048, h), "a different frontier never applies");
        CHECK(!dflash2_carry_applies(c, 512, 512, 2048, h), "no suffix (base == plen): nothing to carry into");
        CHECK(!dflash2_carry_applies(c, 512, 512 + 2048, 2048, h), "suffix of exactly one window: the image lies entirely below the first round's window");
        CHECK(dflash2_carry_applies(c, 512, 512 + 2047, 2048, h), "suffix of window - 1: one image column is still inside the window");
        Dflash2WindowCarry empty;
        CHECK(!dflash2_carry_applies(empty, 512, 600, 2048, h), "no image never applies");
        Dflash2WindowCarry no_lo = c;
        no_lo.lo = 512;
        CHECK(!dflash2_carry_applies(no_lo, 512, 600, 2048, h), "an image with no column below the frontier never applies");
        CHECK(dflash2_full_hit_carry_applies(c, 512, 512, h), "full hit: same checkpoint, same prefix, nothing to feed: the image goes back");
        CHECK(!dflash2_full_hit_carry_applies(c, 512, 600, h), "a suffix to feed is the partial-hit rule's");
        CHECK(!dflash2_full_hit_carry_applies(c, 448, 448, h), "full hit: a different frontier never applies");
        CHECK(!dflash2_full_hit_carry_applies(c, 512, 512, dflash2_prefix_hash(b.tokens.data(), 512)), "full hit: a different prefix never applies (hash)");
        CHECK(!dflash2_full_hit_carry_applies(empty, 512, 512, h), "full hit: no image never applies");
        CHECK(!dflash2_full_hit_carry_applies(no_lo, 512, 512, h), "full hit: an image with no column below the frontier never applies");
        CHECK(dflash2_full_hit_pool_floor(c, true, 512) == 100, "full hit with the image written back: the pool is valid from the image's lo");
        CHECK(dflash2_full_hit_pool_floor(c, false, 512) == 512, "full hit without the image: the old floor, plen (the drafter reads nothing)");
        CHECK(dflash2_full_hit_pool_floor(empty, true, 512) == 512, "full hit with no image: plen");
        Dflash2WindowCarry cleared = c;
        cleared.clear();
        CHECK(!cleared.has_image() && cleared.frontier == -1, "clear() empties the carry");
        CHECK(dflash2_prefix_hash(a.tokens.data(), 512) != dflash2_prefix_hash(a.tokens.data(), 511), "the hash covers the frontier");
        CHECK(dflash2_prefix_hash(a.tokens.data(), 512) == dflash2_prefix_hash(a.tokens.data(), 512), "the hash is deterministic");
    }

    long long scenarios = 0, with_carry = 0, red_rows = 0, restored_rows = 0;
    for (const int W : {8, 16}) {
        for (const int chunk : {2, 4}) {
            for (const bool tp2_rule : {false, true}) {
                for (int pa = 1; pa <= 3 * W + 3; ++pa) {
                    const int margin = 1;
                    int cap = 0;
                    for (int cur = chunk; cur < pa; cur += chunk) {
                        if (cur + margin <= pa) { cap = cur; }
                    }
                    if (cap == 0) { continue; }
                    for (int q = cap; q <= pa; ++q) {
                        for (int ex = (q == pa ? 1 : 1); ex <= 2 * W + 1; ++ex) {
                            const int pb = q + ex;
                            if (pb <= cap) { continue; }
                            const Prompt A = make_prompt(pa, 1, pa);
                            const Prompt B = make_prompt(q, 2, pb);
                            for (const bool old_rule : {false, true}) {
                                Pool pool(W);
                                Ckpt ckpt;
                                dirty(pool, 4 * W);
                                const Outcome oa = run_request(pool, ckpt, A, 0, chunk, cap, tp2_rule, old_rule);
                                CHECK(ckpt.valid && ckpt.frontier == cap, "A captured at its boundary (W=%d chunk=%d pa=%d)", W, chunk, pa);
                                CHECK(window_is_faithful(pool, oa, A), "cold request: window faithful (W=%d chunk=%d pa=%d)", W, chunk, pa);
                                const int g = (pa + ex) % (W + 2);
                                for (int p = pa; p < pa + g; ++p) { pool.write(p, -2000000 - p); }
                                const Outcome ob = run_request(pool, ckpt, B, q, chunk, 0, tp2_rule, old_rule);
                                ++scenarios;
                                CHECK(ob.restored, "B restores from A's checkpoint (W=%d pa=%d q=%d)", W, pa, q);
                                restored_rows += ob.restored ? 1 : 0;
                                const std::int64_t oracle = oracle_floor(pool, B);
                                CHECK(ob.floor >= oracle, "SAFETY: floor %lld is below the lowest faithful column %lld (W=%d chunk=%d pa=%d q=%d ex=%d old=%d tp2=%d)", static_cast<long long>(ob.floor),
                                      static_cast<long long>(oracle), W, chunk, pa, q, ex, old_rule ? 1 : 0, tp2_rule ? 1 : 0);
                                CHECK(window_is_faithful(pool, ob, B), "SAFETY: restored window faithful (W=%d chunk=%d pa=%d q=%d ex=%d old=%d tp2=%d)", W, chunk, pa, q, ex, old_rule ? 1 : 0,
                                      tp2_rule ? 1 : 0);
                                const int suffix = pb - cap;
                                if (!old_rule && ob.carried) {
                                    ++with_carry;
                                    CHECK(ob.floor == oracle, "EXACT: a carried restore reads every faithful column (W=%d chunk=%d pa=%d q=%d ex=%d tp2=%d floor=%lld oracle=%lld)", W, chunk, pa, q, ex,
                                          tp2_rule ? 1 : 0, static_cast<long long>(ob.floor), static_cast<long long>(oracle));
                                }
                                if (!old_rule && suffix < W) {
                                    CHECK(ob.carried, "the carry applies for every suffix shorter than the window (W=%d chunk=%d pa=%d q=%d ex=%d tp2=%d)", W, chunk, pa, q, ex, tp2_rule ? 1 : 0);
                                }
                                if (old_rule && suffix < W && pb > W) {
                                    CHECK(ob.cols < W, "RED model: the pre-carry window is partial (cols=%d)", ob.cols);
                                    ++red_rows;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    {
        const int W = 16, chunk = 4, pa = 40, pb = 43;
        const Prompt A = make_prompt(pa, 1, pa), B = make_prompt(pa, 2, pb);
        for (const bool old_rule : {true, false}) {
            Pool pool(W);
            Ckpt ckpt;
            run_request(pool, ckpt, A, 0, chunk, 36, true, old_rule);
            const Outcome ob = run_request(pool, ckpt, B, pa, chunk, 0, true, old_rule);
            std::printf("  window row W=%d chunk=%d: A %d tokens, checkpoint at %d; B = A + %d tokens restored: %s reads %d of %d columns (floor %lld)\n", W, chunk, pa, ckpt.frontier,
                        pb - pa, old_rule ? "pre-carry " : "with carry", ob.cols, W, static_cast<long long>(ob.floor));
            CHECK(old_rule ? ob.cols == pb - 36 : ob.cols == W, "representative row (old=%d): cols=%d", old_rule ? 1 : 0, ob.cols);
        }
    }

    {
        const int W = 16, chunk = 4;
        const Prompt A = make_prompt(44, 1, 44);
        const Prompt B = make_prompt(44, 2, 74);
        Prompt C = B;
        for (int i = 0; i < 5; ++i) {
            C.tokens.push_back(777000 + i);
            C.ids.push_back(7770000000LL + i);
        }
        Pool pool(W);
        Ckpt ckpt;
        dirty(pool, 64);
        run_request(pool, ckpt, A, 0, chunk, 40, false, false);
        const Outcome ob = run_request(pool, ckpt, B, 44, chunk, 72, false, false);
        CHECK(ob.restored && !ob.carried, "gen 2: B restored at 40 and a suffix longer than the window carries nothing");
        CHECK(window_is_faithful(pool, ob, B), "gen 2: B window faithful");
        CHECK(ckpt.frontier == 72, "gen 2: B captured the second checkpoint");
        CHECK(ckpt.lo >= 72 - W, "gen 2: image lo inside the window of its frontier (lo=%lld)", static_cast<long long>(ckpt.lo));
        const Outcome oc = run_request(pool, ckpt, C, 74, chunk, 0, false, false);
        CHECK(oc.restored && oc.carried && oc.cols == W, "gen 3: C restores B's image and drafts from a full window (cols=%d carried=%d)", oc.cols, oc.carried ? 1 : 0);
        CHECK(window_is_faithful(pool, oc, C), "gen 3: C window faithful");
        Ckpt ck2;
        Pool pool2(W);
        dirty(pool2, 64);
        run_request(pool2, ck2, A, 0, chunk, 40, true, false);
        Prompt D = make_prompt(44, 3, 52);
        const Outcome od = run_request(pool2, ck2, D, 44, chunk, 48, true, false);
        CHECK(od.carried && od.cols == W, "gen 2b: D carries A's image (cols=%d)", od.cols);
        CHECK(window_is_faithful(pool2, od, D), "gen 2b: D window faithful");
        CHECK(ck2.frontier == 48 && ck2.lo == 32, "gen 2b: D's own checkpoint at 48 records lo = 48 - 16 (lo=%lld)", static_cast<long long>(ck2.lo));
        Prompt E = make_prompt(44, 3, 52);
        E.tokens.resize(52);
        for (int i = 0; i < 6; ++i) { E.tokens.push_back(555000 + i); E.ids.push_back(5550000000LL + i); }
        const Outcome oe = run_request(pool2, ck2, E, 52, chunk, 0, true, false);
        CHECK(oe.restored && oe.carried && oe.cols == W, "gen 3b: E restores D's image (cols=%d)", oe.cols);
        CHECK(window_is_faithful(pool2, oe, E), "gen 3b: E window faithful");
    }

    {
        Dflash2RingGeometry g{2, 8, 8, 2, 4};
        const std::size_t row = static_cast<std::size_t>(g.head_dim) * 2;
        const auto image_at = [&](int start) {
            std::vector<std::byte> img(g.image_bytes(), std::byte{0});
            for (int plane = 0; plane < g.layers * 2; ++plane) {
                for (int i = 0; i < 7; ++i) {
                    const int slot = (start + i) % g.capacity;
                    for (int h = 0; h < g.kv_heads; ++h) {
                        for (std::size_t d = 0; d < row; ++d) {
                            const std::size_t off = static_cast<std::size_t>(plane) * g.plane_bytes() + row * (static_cast<std::size_t>(slot) + static_cast<std::size_t>(g.padded) * static_cast<std::size_t>(h)) + d;
                            img[off] = static_cast<std::byte>((plane * 31 + i * 7 + h * 3 + static_cast<int>(d)) & 0xFF);
                        }
                    }
                }
            }
            return img;
        };
        const std::vector<std::byte> a = image_at(33), b = image_at(41), c = image_at(34);
        CHECK(dflash2_window_hash(a.data(), g, 33, 40) == dflash2_window_hash(b.data(), g, 41, 48), "the same window content at another place in the ring (same slots, later positions) hashes equal");
        CHECK(dflash2_window_hash(a.data(), g, 33, 40) == dflash2_window_hash(c.data(), g, 34, 41), "the same window content at shifted slots hashes equal");
        std::vector<std::byte> flipped = a;
        flipped[static_cast<std::size_t>(g.plane_bytes()) * 3 + row * 1 + 2] ^= std::byte{1};
        CHECK(dflash2_window_hash(a.data(), g, 33, 40) != dflash2_window_hash(flipped.data(), g, 33, 40), "one flipped byte inside the window changes the hash");
        CHECK(dflash2_window_hash(a.data(), g, 33, 40) != dflash2_window_hash(a.data(), g, 33, 39), "a shorter window hashes differently");
        std::vector<std::byte> outside = a;
        outside[row * 0 + 1] ^= std::byte{1};
        CHECK(dflash2_window_hash(a.data(), g, 33, 40) == dflash2_window_hash(outside.data(), g, 33, 40), "a byte outside the window does not move the hash");
    }

    std::printf("dflash2_window_carry host test: %lld checks, %lld model scenarios (%lld restored, %lld with the image carried, %lld pre-carry RED rows), %d failure(s)\n", checks, scenarios,
                restored_rows, with_carry, red_rows, failures);
    return failures == 0 ? 0 : 1;
}
