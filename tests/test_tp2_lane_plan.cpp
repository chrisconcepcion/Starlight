#include "starlight/types.h"
#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/pool_geometry.h"
#include "runtime/tp2/tp2_budget.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using starlight::runtime::tp2::Budget;
using starlight::runtime::tp2::TpBackend;
using starlight::runtime::tp2::TpBackendOptions;

namespace {
int g_fail = 0;
#define EXPECT(cond, ...)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++g_fail;                                                        \
            std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr int kWorld         = 2;
constexpr int kCapE1 = 100000 + 3 + 4;

TpBackendOptions opts(starlight::KvCacheStorage kv) {
    TpBackendOptions o;
    o.mtp_k               = 3;
    o.speculative_backend = starlight::SpeculativeBackend::Mtp;
    o.kv_cache            = kv;
    return o;
}

std::uint64_t plan(const TpBackendOptions& o, int lanes, int cap) {
    return static_cast<std::uint64_t>(TpBackend::planned_decoder_state_bytes(o, kWorld, lanes, cap));
}
}

int main() {
    ::setenv("STARLIGHT_D2_STACK_EXT", "6:8", 1);

    {
        const std::uint64_t q4[]    = {1542, 2571, 3747, 4997};
        const std::uint64_t kvarn[] = {1400, 2286, 3319, 4426};
        const auto q4_opts    = opts(starlight::KvCacheStorage::Int4Group64);
        const auto kvarn_opts = opts(starlight::KvCacheStorage::KvarnK3V3);
        for (int lanes = 1; lanes <= 4; ++lanes) {
            EXPECT(plan(q4_opts, lanes, kCapE1) / kMiB == q4[lanes - 1],
                   "q4_0 lanes=%d plan=%llu MB want %llu MB", lanes,
                   static_cast<unsigned long long>(plan(q4_opts, lanes, kCapE1) / kMiB),
                   static_cast<unsigned long long>(q4[lanes - 1]));
            EXPECT(plan(kvarn_opts, lanes, kCapE1) / kMiB == kvarn[lanes - 1],
                   "kvarn_k3v3 lanes=%d plan=%llu MB want %llu MB", lanes,
                   static_cast<unsigned long long>(plan(kvarn_opts, lanes, kCapE1) / kMiB),
                   static_cast<unsigned long long>(kvarn[lanes - 1]));
        }
    }

    {
        EXPECT(plan(opts(starlight::KvCacheStorage::Int4Group64), 1, 420743) / kMiB == 4371,
               "q4_0 1 lane @420743 = %llu MB want 4371",
               static_cast<unsigned long long>(plan(opts(starlight::KvCacheStorage::Int4Group64), 1, 420743) / kMiB));
        EXPECT(plan(opts(starlight::KvCacheStorage::KvarnK3V3), 1, 459015) / kMiB == 4054,
               "kvarn_k3v3 1 lane @459015 = %llu MB want 4054",
               static_cast<unsigned long long>(plan(opts(starlight::KvCacheStorage::KvarnK3V3), 1, 459015) / kMiB));
        EXPECT(plan(opts(starlight::KvCacheStorage::Nvfp4Group16), 1, 420743) / kMiB == 4590,
               "nvfp4 1 lane @420743 = %llu MB want 4590",
               static_cast<unsigned long long>(plan(opts(starlight::KvCacheStorage::Nvfp4Group16), 1, 420743) / kMiB));
        EXPECT(plan(opts(starlight::KvCacheStorage::Int8Group64), 1, 222727) / kMiB == 4474,
               "int8 1 lane @222727 = %llu MB want 4474",
               static_cast<unsigned long long>(plan(opts(starlight::KvCacheStorage::Int8Group64), 1, 222727) / kMiB));
    }

    {
        const std::uint64_t want_mib[] = {0, 0, 146, 440, 807};
        for (const auto kv : {starlight::KvCacheStorage::Int4Group64, starlight::KvCacheStorage::KvarnK3V3,
                              starlight::KvCacheStorage::Nvfp4Group16, starlight::KvCacheStorage::Int8Group64}) {
            const auto o = opts(kv);
            EXPECT(TpBackend::planned_lane_state_bytes(o, kWorld, 1) == 0, "one lane has no lane state");
            for (int lanes = 2; lanes <= 4; ++lanes) {
                const std::uint64_t got = TpBackend::planned_lane_state_bytes(o, kWorld, lanes) / kMiB;
                EXPECT(got + 1 >= want_mib[lanes] && got <= want_mib[lanes] + 1,
                       "kv=%d lanes=%d lane state %llu MiB, want %llu MiB (+/-1)", static_cast<int>(kv),
                       lanes, static_cast<unsigned long long>(got),
                       static_cast<unsigned long long>(want_mib[lanes]));
            }
        }
    }

    {
        constexpr int kC1 = 131072, kC2 = 65536;
        auto flat = opts(starlight::KvCacheStorage::Int4Group64);
        flat.kv_pool_shared = false;
        for (int lanes = 2; lanes <= 8; ++lanes) {
            const std::uint64_t lhs = plan(flat, lanes, kC1) - plan(flat, lanes, kC2);
            const std::uint64_t rhs = static_cast<std::uint64_t>(lanes) * (plan(flat, 1, kC1) - plan(flat, 1, kC2));
            EXPECT(lhs == rhs, "lanes=%d (one slab for each lane): KV bytes must scale exactly with lanes (%llu vs %llu)", lanes,
                   static_cast<unsigned long long>(lhs), static_cast<unsigned long long>(rhs));
        }
        const auto o = opts(starlight::KvCacheStorage::Int4Group64);
        constexpr std::int64_t kTables = 2;
        constexpr int kSlack           = 3 + 4;
        const auto row_pages = [&](int lanes, int cap) {
            return static_cast<std::int64_t>(starlight::runtime::tp2::tp2_pool_geometry(cap - kSlack, kSlack, lanes, true).row_pages);
        };
        for (int lanes = 2; lanes <= 8; ++lanes) {
            const std::int64_t lhs = static_cast<std::int64_t>(plan(o, lanes, kC1)) - static_cast<std::int64_t>(plan(o, lanes, kC2));
            const std::int64_t rhs = static_cast<std::int64_t>(lanes) * (static_cast<std::int64_t>(plan(o, 1, kC1)) - static_cast<std::int64_t>(plan(o, 1, kC2)));
            const std::int64_t rows_shared = row_pages(lanes, kC1) - row_pages(lanes, kC2);
            const std::int64_t rows_slab   = row_pages(1, kC1) - row_pages(1, kC2);
            const std::int64_t tables      = kTables * 4 * lanes * (rows_shared - rows_slab);
            const std::int64_t off         = (lhs - rhs) - tables;
            EXPECT(off >= -1024 && off <= 1024,
                   "lanes=%d (shared pool): the window moves the KV pages exactly with lanes and the block tables' rows by %lld bytes; the plan differs by %lld (off by %lld, rounding allows 1024)", lanes,
                   static_cast<long long>(tables), static_cast<long long>(lhs - rhs), static_cast<long long>(off));
            EXPECT(tables != 0 || lanes > 8, "lanes=%d: the shared pool's block table must move with the window (else this check proves nothing)", lanes);
        }
    }

    {
        const auto o = opts(starlight::KvCacheStorage::Int4Group64);
        std::uint64_t prev = 0;
        for (int lanes = 2; lanes <= 8; ++lanes) {
            const std::uint64_t g = TpBackend::planned_lane_state_bytes(o, kWorld, lanes);
            EXPECT(g > prev, "lane state must grow with lanes (lanes=%d: %llu <= %llu)", lanes,
                   static_cast<unsigned long long>(g), static_cast<unsigned long long>(prev));
            prev = g;
            const std::uint64_t kv1 = (plan(o, 1, 8192) - plan(o, 1, 4096)) * 8192 / 4096;
            const std::uint64_t alt = plan(o, lanes, 8192) - plan(o, 1, 8192) - static_cast<std::uint64_t>(lanes - 1) * kv1;
            const std::uint64_t diff = alt > g ? alt - g : g - alt;
            EXPECT(diff <= 64 * 1024, "lanes=%d: lane state is cap independent (%llu vs %llu)", lanes,
                   static_cast<unsigned long long>(alt), static_cast<unsigned long long>(g));
        }
    }

    {
        TpBackendOptions o;
        o.mtp_k               = 7;
        o.speculative_backend = starlight::SpeculativeBackend::DFlash2;
        o.kv_cache            = starlight::KvCacheStorage::Int4Group64;
        EXPECT(TpBackend::planned_lane_state_bytes(o, kWorld, 2) > 0, "dflash2 lane state > 0");
        EXPECT(plan(o, 2, 100000 + 7 + 4) > plan(o, 1, 100000 + 7 + 4), "dflash2: 2 lanes cost more than 1");
    }

    {
        bool threw = false;
        try {
            (void)TpBackend::planned_decoder_state_bytes(opts(starlight::KvCacheStorage::Int4Group64), 3, 2, 4096);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT(threw, "world=3 must throw (10240 conv channels not divisible by 3)");
    }

    {
        struct Tier { starlight::KvCacheStorage kv; const char* name; std::uint64_t unit; std::uint64_t tensors; };
        const Tier tiers[] = {
            {starlight::KvCacheStorage::Int4Group64, "q4_0", 544, 4},
            {starlight::KvCacheStorage::Nvfp4Group16, "nvfp4", 576, 4},
            {starlight::KvCacheStorage::Int8Group64, "int8", 1056, 4},
            {starlight::KvCacheStorage::BFloat16, "bf16", 2048, 2},
            {starlight::KvCacheStorage::KvarnK3V3, "kvarn_k3v3", 456, 3},
        };
        for (const Tier& t : tiers) {
            const auto bc = TpBackend::planned_boot_cache(opts(t.kv), kWorld);
            EXPECT(bc.gdn_slab_bytes == 74 * kMiB, "%s: slab %llu B want 74 MiB", t.name,
                   static_cast<unsigned long long>(bc.gdn_slab_bytes));
            EXPECT(bc.gdn_slab_bytes >= 73 * kMiB + 400 * 1024 && bc.gdn_slab_bytes < 76 * kMiB,
                   "%s: slab covers the logged 73.4 MiB", t.name);
            EXPECT(bc.sidecar_bytes == 2 * kMiB, "%s: sidecar %llu B want 2 MiB", t.name,
                   static_cast<unsigned long long>(bc.sidecar_bytes));
            EXPECT(bc.park_bytes_per_token == t.unit, "%s: park %llu B/token want %llu", t.name,
                   static_cast<unsigned long long>(bc.park_bytes_per_token),
                   static_cast<unsigned long long>(t.unit));
            EXPECT(bc.park_tensors == t.tensors, "%s: %llu park tensors want %llu", t.name,
                   static_cast<unsigned long long>(bc.park_tensors),
                   static_cast<unsigned long long>(t.tensors));
            EXPECT(bc.granule_bytes == 2 * kMiB, "allocation granule is 2 MiB");
            for (std::uint64_t lanes = 1; lanes <= 4; ++lanes) {
                const std::uint64_t want = (lanes - 1) * 74 * kMiB + lanes * (2 + 2 * t.tensors) * kMiB;
                EXPECT(bc.fixed_bytes(lanes) == want, "%s lanes=%llu fixed %llu MiB want %llu MiB", t.name,
                       static_cast<unsigned long long>(lanes),
                       static_cast<unsigned long long>(bc.fixed_bytes(lanes) / kMiB),
                       static_cast<unsigned long long>(want / kMiB));
            }
            EXPECT(bc.gdn_slab_bytes <= Budget::kGdnPrefixCkptChargeBytes, "%s: lane 0's slab fits its 80 MiB row", t.name);
            EXPECT(bc.fixed_bytes(0) == bc.fixed_bytes(1), "lanes=0 reads as one lane");
        }
    }

    {
        TpBackendOptions off = opts(starlight::KvCacheStorage::Nvfp4Group16);
        off.prefix_cache     = false;
        const auto bc = TpBackend::planned_boot_cache(off, kWorld);
        EXPECT(bc.gdn_slab_bytes == 0 && bc.sidecar_bytes == 0 && bc.park_bytes_per_token == 0 &&
                   bc.park_tensors == 0 && bc.fixed_bytes(4) == 0,
               "prefix cache not resident: nothing priced");
        TpBackendOptions df = opts(starlight::KvCacheStorage::Nvfp4Group16);
        df.mtp_k               = 7;
        df.speculative_backend = starlight::SpeculativeBackend::DFlash2;
        const auto bd = TpBackend::planned_boot_cache(df, kWorld);
        EXPECT(bd.gdn_slab_bytes == 74 * kMiB && bd.sidecar_bytes == 0 && bd.park_bytes_per_token == 0 &&
                   bd.park_tensors == 0 && bd.fixed_bytes(3) == 2 * 74 * kMiB,
               "dflash2: no drafter pool to park, the slab per lane remains");
        bool threw = false;
        try { (void)TpBackend::planned_boot_cache(opts(starlight::KvCacheStorage::Int4Group64), 3); }
        catch (const std::invalid_argument&) { threw = true; }
        EXPECT(threw, "world=3 must throw");
    }

    {
        struct Park { starlight::KvCacheStorage kv; const char* name; int lanes; int pages; double mib; };
        const Park parks[] = {
            {starlight::KvCacheStorage::Int4Group64, "V q4_0 n1", 1, 11150, 370.2},
            {starlight::KvCacheStorage::Int4Group64, "V q4_0 n2", 2, 5452, 362.0},
            {starlight::KvCacheStorage::Int4Group64, "V q4_0 n3", 3, 3471, 345.7},
            {starlight::KvCacheStorage::Int4Group64, "V q4_0 n4", 4, 2450, 325.4},
            {starlight::KvCacheStorage::Nvfp4Group16, "V nvfp4 n1", 1, 11150, 392.0},
            {starlight::KvCacheStorage::Nvfp4Group16, "V nvfp4 n2", 2, 5452, 383.3},
            {starlight::KvCacheStorage::Nvfp4Group16, "V nvfp4 n3", 3, 3471, 366.1},
            {starlight::KvCacheStorage::Nvfp4Group16, "V nvfp4 n4", 4, 2450, 344.5},
            {starlight::KvCacheStorage::Nvfp4Group16, "A nvfp4 n4", 4, 1306, 183.7},
            {starlight::KvCacheStorage::Nvfp4Group16, "B nvfp4 n4", 4, 1431, 201.2},
            {starlight::KvCacheStorage::Int8Group64, "V int8 n1", 1, 5903, 380.5},
            {starlight::KvCacheStorage::Int8Group64, "V int8 n4", 4, 1297, 334.4},
            {starlight::KvCacheStorage::Int8Group64, "A int8 n1", 1, 3481, 224.4},
            {starlight::KvCacheStorage::KvarnK3V3, "V kvarn n1", 1, 12163, 285.2},
            {starlight::KvCacheStorage::KvarnK3V3, "V kvarn n4", 4, 2673, 250.7},
            {starlight::KvCacheStorage::KvarnK3V3, "A kvarn n1", 1, 7173, 168.2},
        };
        for (const Park& p : parks) {
            const auto bc = TpBackend::planned_boot_cache(opts(p.kv), kWorld);
            const bool kvarn = p.kv == starlight::KvCacheStorage::KvarnK3V3;
            const std::uint64_t unit = bc.park_bytes_per_token - (kvarn ? 72 : 0);
            const double mib = static_cast<double>(unit) * p.lanes * p.pages * 64 / static_cast<double>(kMiB);
            EXPECT(mib > p.mib - 0.15 && mib < p.mib + 0.15, "%s: planned park %.2f MiB, serve log %.1f MiB",
                   p.name, mib, p.mib);
        }
    }

    {
        struct Cell {
            const char* name;
            starlight::KvCacheStorage kv;
            std::uint64_t placement_mib;
            int lanes;
            std::uint64_t c_old;
            std::uint64_t slack_mib;
            std::uint64_t park_actual;
        };
        const Cell cells[] = {
            {"V nvfp4 n1", starlight::KvCacheStorage::Nvfp4Group16, 6325, 1, 713536, 218, 576},
            {"V nvfp4 n2", starlight::KvCacheStorage::Nvfp4Group16, 6325, 2, 348864, 148, 576},
            {"V nvfp4 n3", starlight::KvCacheStorage::Nvfp4Group16, 6325, 3, 222080, 82, 576},
            {"V nvfp4 n4", starlight::KvCacheStorage::Nvfp4Group16, 6325, 4, 156736, 22, 576},
            {"A nvfp4 n4", starlight::KvCacheStorage::Nvfp4Group16, 9059, 4, 83520, 180, 576},
            {"B nvfp4 n4", starlight::KvCacheStorage::Nvfp4Group16, 8761, 4, 91520, 164, 576},
            {"A int8 n4", starlight::KvCacheStorage::Int8Group64, 9059, 4, 44224, 296, 1056},
            {"V int8 n4", starlight::KvCacheStorage::Int8Group64, 6325, 4, 82944, 212, 1056},
            {"V q4_0 n4", starlight::KvCacheStorage::Int4Group64, 6325, 4, 156736, 362, 544},
            {"V q4_0 n1", starlight::KvCacheStorage::Int4Group64, 6325, 1, 713536, 608, 544},
            {"V kvarn n4", starlight::KvCacheStorage::KvarnK3V3, 6325, 4, 171008, 920, 384},
            {"B kvarn n1", starlight::KvCacheStorage::KvarnK3V3, 8761, 1, 493888, 1002, 384},
        };
        constexpr std::uint64_t kFreeMiB     = 15738;
        constexpr std::uint64_t kSlackFloorMiB = 450;
        std::uint64_t least_slack = ~0ULL;
        const char* least_name    = "";
        for (const Cell& c : cells) {
            if (c.slack_mib < least_slack) { least_slack = c.slack_mib; least_name = c.name; }
        }
        EXPECT(std::string(least_name) == "V nvfp4 n4" && least_slack == 22,
               "the launch that died is the one with the least slack (%s, %llu MiB)", least_name,
               static_cast<unsigned long long>(least_slack));
        for (const Cell& c : cells) {
            const auto o = opts(c.kv);
            Budget old = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::Mtp, 3, c.lanes,
                                       Budget::kv_bytes_for_tier(c.kv, 0, 0), 1024ULL * kMiB,
                                       starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
            old.static_weights_bytes = c.placement_mib * kMiB;
            old.kv_lanes             = static_cast<std::uint64_t>(c.lanes);
            old.lane_state_bytes     = TpBackend::planned_lane_state_bytes(o, kWorld, c.lanes);
            const std::uint64_t free_bytes = kFreeMiB * kMiB;
            const std::uint64_t c_old = old.max_context_fitting(free_bytes, 3) / 64 * 64;
            EXPECT(c_old == c.c_old || c_old == c.c_old + 64, "%s: pre-fix proposal %llu, measured %llu", c.name,
                   static_cast<unsigned long long>(c_old), static_cast<unsigned long long>(c.c_old));

            const auto bc = TpBackend::planned_boot_cache(o, kWorld);
            Budget priced = old;
            priced.lane_boot_fixed_bytes = bc.fixed_bytes(static_cast<std::uint64_t>(c.lanes));
            priced.park_bytes_per_token  = bc.park_bytes_per_token;
            EXPECT(priced.required_bytes(c.c_old, 3) > free_bytes,
                   "%s: RED — the pre-fix proposal does not fit once the boot buffers are priced", c.name);
            const std::uint64_t c_new = priced.max_context_fitting(free_bytes, 3) / 64 * 64;
            EXPECT(priced.required_bytes(c_new, 3) <= free_bytes &&
                       priced.required_bytes(c_new + 64, 3) > free_bytes,
                   "%s: GREEN — the priced proposal fits and is maximal", c.name);
            EXPECT(c_new < c.c_old, "%s: the priced proposal is smaller (%llu < %llu)", c.name,
                   static_cast<unsigned long long>(c_new), static_cast<unsigned long long>(c.c_old));
            const std::uint64_t pool_unit = (plan(o, 1, 8192) - plan(o, 1, 4096)) / 4096;
            const std::uint64_t given_back = (c.c_old - c_new) * static_cast<std::uint64_t>(c.lanes) *
                                             (pool_unit + c.park_actual);
            const std::uint64_t new_slack_mib = c.slack_mib + given_back / kMiB;
            EXPECT(new_slack_mib >= kSlackFloorMiB,
                   "%s: slack after the fix %llu MiB (measured %llu + %llu given back) < floor %llu MiB", c.name,
                   static_cast<unsigned long long>(new_slack_mib), static_cast<unsigned long long>(c.slack_mib),
                   static_cast<unsigned long long>(given_back / kMiB),
                   static_cast<unsigned long long>(kSlackFloorMiB));
            const std::uint64_t lanes_u = static_cast<std::uint64_t>(c.lanes);
            const std::uint64_t unpriced = priced.required_bytes(c.c_old, 3) - old.required_bytes(c.c_old, 3);
            const std::uint64_t pages = 1 + (c.c_old + 3 + 4 - 1) / 64;
            const std::uint64_t logged = (lanes_u - 1) * 74 * kMiB + lanes_u * 2 * kMiB +
                                         lanes_u * pages * 64 * c.park_actual;
            const bool is_kvarn_cell = c.kv == starlight::KvCacheStorage::KvarnK3V3;
            const std::uint64_t upper = logged + lanes_u * bc.park_tensors * 2 * kMiB +
                                        (is_kvarn_cell ? lanes_u * (c.c_old + 3 + 4) * 72 : 0) + kMiB;
            EXPECT(unpriced + kMiB >= logged && unpriced <= upper,
                   "%s: priced boot buffers %llu MiB vs allocator %llu MiB (bound %llu MiB)", c.name,
                   static_cast<unsigned long long>(unpriced / kMiB), static_cast<unsigned long long>(logged / kMiB),
                   static_cast<unsigned long long>(upper / kMiB));
            if (std::string(c.name) == "V nvfp4 n4") {
                EXPECT(c_new == 141440, "V nvfp4 n4: priced proposal %llu (pinned 141,440; was 156,736)",
                       static_cast<unsigned long long>(c_new));
            }
        }
    }

    {
        Budget b = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::Mtp, 3, 4,
                                 Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Nvfp4Group16, 0, 0),
                                 1024ULL * kMiB, starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
        b.static_weights_bytes = 6325 * kMiB;
        EXPECT(b.lane_boot_fixed_bytes == 0 && b.park_bytes_per_token == 0, "defaults: nothing boot-cache priced");
        for (const std::uint64_t c : {1ULL, 4096ULL, 156736ULL, 262144ULL}) {
            EXPECT(b.required_bytes(c, 3) ==
                       b.fixed_bytes() + b.hidden_state_bytes(c) + (c + 3 + 4) * b.kv_unit_bytes(),
                   "defaults: required_bytes unchanged at c=%llu", static_cast<unsigned long long>(c));
        }
        b.kv_lanes = 4;
        b.lane_boot_fixed_bytes = 262 * kMiB;
        b.park_bytes_per_token  = 576;
        for (const std::uint64_t cc : {1000ULL, 50000ULL, 141440ULL, 200000ULL}) {
            const std::uint64_t req = b.required_bytes(cc, 3);
            EXPECT(b.max_context_fitting(req, 3) == cc && b.max_context_fitting(req - 1, 3) == cc - 1,
                   "inverse exact with boot-cache terms at c=%llu", static_cast<unsigned long long>(cc));
        }
    }

    {
        TpBackendOptions d2;
        d2.mtp_k               = 7;
        d2.speculative_backend = starlight::SpeculativeBackend::DFlash2;
        d2.kv_cache            = starlight::KvCacheStorage::Int4Group64;

        EXPECT(plan(d2, 2, 333387) / kMiB == 7150, "dflash2 k=7 q4_0 2 lanes @333387 = %llu MB want 7150",
               static_cast<unsigned long long>(plan(d2, 2, 333387) / kMiB));
        EXPECT(plan(d2, 2, 65547) / kMiB == 2704, "dflash2 k=7 q4_0 2 lanes @65547 = %llu MB want 2704",
               static_cast<unsigned long long>(plan(d2, 2, 65547) / kMiB));
        EXPECT(TpBackend::planned_lane_state_bytes(d2, kWorld, 2) / kMiB == 220,
               "dflash2 k=7 2-lane growth = %llu MiB, the log says 220",
               static_cast<unsigned long long>(TpBackend::planned_lane_state_bytes(d2, kWorld, 2) / kMiB));

        const std::uint64_t excess = TpBackend::planned_base_state_excess_bytes(d2, kWorld, Budget::kDecoderFixedBaseBytes);
        EXPECT(excess / kMiB >= 881 && excess / kMiB <= 887,
               "dflash2 k=7 base-state excess %llu MiB, anchors give 884 +/- 3",
               static_cast<unsigned long long>(excess / kMiB));

        struct Spec { const char* name; int k; starlight::SpeculativeBackend sb; };
        const Spec specs[] = {
            {"mtp k=3", 3, starlight::SpeculativeBackend::Mtp},
            {"dflash2 k=5", 5, starlight::SpeculativeBackend::DFlash2},
            {"dflash2 k=7", 7, starlight::SpeculativeBackend::DFlash2},
        };
        int red_rows = 0;
        for (const Spec& sp : specs) {
            for (const auto kv : {starlight::KvCacheStorage::Int4Group64, starlight::KvCacheStorage::KvarnK3V3,
                                  starlight::KvCacheStorage::Nvfp4Group16, starlight::KvCacheStorage::Int8Group64}) {
                TpBackendOptions o = d2;
                o.mtp_k = sp.k; o.speculative_backend = sp.sb; o.kv_cache = kv;
                const std::uint64_t exc = TpBackend::planned_base_state_excess_bytes(o, kWorld, Budget::kDecoderFixedBaseBytes);
                for (int lanes = 1; lanes <= 4; ++lanes) {
                    const std::uint64_t one_lo = plan(o, 1, 2048), one_hi = plan(o, 1, 4096);
                    const std::uint64_t kv1    = (one_hi - one_lo) * 4096 / 2048;
                    const std::uint64_t many   = plan(o, lanes, 4096);
                    const std::uint64_t non_kv = many - static_cast<std::uint64_t>(lanes) * kv1;
                    const std::uint64_t grown  = TpBackend::planned_lane_state_bytes(o, kWorld, lanes);
                    const std::uint64_t priced = Budget::kDecoderFixedBaseBytes + exc + grown;
                    EXPECT(priced + kMiB >= non_kv,
                           "%s kv=%d lanes=%d: priced non-KV arena %llu MiB < plan %llu MiB", sp.name,
                           static_cast<int>(kv), lanes, static_cast<unsigned long long>(priced / kMiB),
                           static_cast<unsigned long long>(non_kv / kMiB));
                    const std::uint64_t pre_fix = Budget::kDecoderFixedBaseBytes + grown;
                    if (pre_fix + kMiB < non_kv) { ++red_rows; }
                }
            }
        }
        EXPECT(red_rows >= 16, "RED rows (pre-fix arena under-priced): %d, want >= 16 (dflash2 k=5/k=7 x 4 tiers x lanes)",
               red_rows);
        EXPECT(TpBackend::planned_base_state_excess_bytes(opts(starlight::KvCacheStorage::Int4Group64), kWorld,
                                                          Budget::kDecoderFixedBaseBytes) / kMiB <= 160,
               "mtp k=3 base-state excess stays small (<= 160 MiB)");

        TpBackendOptions none = d2; none.mtp_k = 0; none.speculative_backend = starlight::SpeculativeBackend::None;
        EXPECT(TpBackend::materializes_mtp_weights(d2), "dflash2 k=7 materializes the mtp/ head");
        EXPECT(TpBackend::materializes_mtp_weights(opts(starlight::KvCacheStorage::Int4Group64)), "mtp k=3 does");
        EXPECT(!TpBackend::materializes_mtp_weights(none), "no draft depth: mtp/ filtered");

        constexpr std::uint64_t kFreeMiB = 15738;
        const std::uint64_t free_bytes   = kFreeMiB * kMiB;
        Budget old = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::DFlash2, 7, 2,
                                   Budget::kv_bytes_for_tier(d2.kv_cache, 0, 0), 1024ULL * kMiB,
                                   starlight::kPrefixCacheCapacityUnclamped, 947 * kMiB, 512, true);
        old.static_weights_bytes = 6197 * kMiB;
        old.kv_lanes             = 2;
        old.lane_state_bytes     = TpBackend::planned_lane_state_bytes(d2, kWorld, 2);
        const auto bc            = TpBackend::planned_boot_cache(d2, kWorld);
        old.lane_boot_fixed_bytes = bc.fixed_bytes(2);
        old.park_bytes_per_token  = bc.park_bytes_per_token;
        const std::uint64_t c_old = old.max_context_fitting(free_bytes, 7) / 64 * 64;
        EXPECT(c_old == 333376 || c_old == 333376 + 64, "pre-fix proposal reproduces the measured capacity: %llu vs 333,376",
               static_cast<unsigned long long>(c_old));

        Budget fixed = old;
        fixed.static_weights_bytes = 6325 * kMiB;
        fixed.decoder_excess_bytes = excess;
        EXPECT(fixed.required_bytes(333376, 7) > free_bytes,
               "RED: the measured proposal does not fit once the weights and the arena are priced exactly");
        const std::uint64_t c_new = fixed.max_context_fitting(free_bytes, 7) / 64 * 64;
        EXPECT(fixed.required_bytes(c_new, 7) <= free_bytes && fixed.required_bytes(c_new + 64, 7) > free_bytes,
               "GREEN: the exactly-priced proposal fits and is maximal (%llu)", static_cast<unsigned long long>(c_new));
        EXPECT(c_new < c_old, "the exactly-priced proposal is smaller (%llu < %llu)",
               static_cast<unsigned long long>(c_new), static_cast<unsigned long long>(c_old));
        const std::uint64_t pool_unit  = (plan(d2, 1, 8192) - plan(d2, 1, 4096)) / 4096;
        const std::uint64_t given_back = (c_old - c_new) * 2 * pool_unit;
        const long long slack_mib = static_cast<long long>(given_back / kMiB) - 341;
        std::printf("info: dflash2 bare launch  c_old=%llu  c_new=%llu  handed back %llu MiB  slack after boot %lld MiB  (excess %llu MiB, lane state %llu MiB)\n",
                    static_cast<unsigned long long>(c_old), static_cast<unsigned long long>(c_new),
                    static_cast<unsigned long long>(given_back / kMiB), slack_mib,
                    static_cast<unsigned long long>(excess / kMiB),
                    static_cast<unsigned long long>(old.lane_state_bytes / kMiB));
        constexpr long long kSlackFloorMiB = 450;
        EXPECT(slack_mib >= kSlackFloorMiB, "slack after the fix %lld MiB < floor %lld MiB", slack_mib, kSlackFloorMiB);
    }

    {
        Budget b = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::DFlash2, 7, 2,
                                 Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Int4Group64, 0, 0),
                                 1024ULL * kMiB, starlight::kPrefixCacheCapacityUnclamped, 947 * kMiB, 512, true);
        b.static_weights_bytes = 6325 * kMiB;
        EXPECT(b.decoder_excess_bytes == 0, "default: no decoder excess priced");
        for (const std::uint64_t c : {1ULL, 4096ULL, 156736ULL, 262144ULL}) {
            EXPECT(b.required_bytes(c, 7) == b.fixed_bytes() + b.hidden_state_bytes(c) + (c + 7 + 4) * b.kv_unit_bytes(),
                   "default: required_bytes unchanged at c=%llu", static_cast<unsigned long long>(c));
        }
        b.kv_lanes             = 2;
        b.decoder_excess_bytes = 884 * kMiB;
        for (const std::uint64_t cc : {1000ULL, 50000ULL, 279000ULL}) {
            const std::uint64_t req = b.required_bytes(cc, 7);
            EXPECT(b.max_context_fitting(req, 7) == cc && b.max_context_fitting(req - 1, 7) == cc - 1,
                   "inverse exact with the decoder excess at c=%llu", static_cast<unsigned long long>(cc));
        }
    }

    {
        TpBackendOptions band24 = TpBackendOptions{};
        band24.mtp_k               = 7;
        band24.speculative_backend = starlight::SpeculativeBackend::DFlash2;
        band24.kv_cache            = starlight::KvCacheStorage::Int4Group64;
        band24.d2_mb_band_cols     = 24;
        TpBackendOptions no_band = band24;
        no_band.d2_mb_band_cols  = 0;

        EXPECT(TpBackend::planned_lane_state_bytes(band24, kWorld, 2) / kMiB == 513,
               "dflash2 k=7 q4_0 band 24, 2 lanes: lane state %llu MiB/rank, the 28 Oct guard-cell log says 513 (the lone-chat ring plans 1101)",
               static_cast<unsigned long long>(TpBackend::planned_lane_state_bytes(band24, kWorld, 2) / kMiB));
        TpBackendOptions k4 = band24;
        k4.mtp_k = 4;
        EXPECT(TpBackend::planned_lane_state_bytes(k4, kWorld, 2) / kMiB == 734,
               "dflash2 k=4 q4_0 band 24, 2 lanes: lane state %llu MiB/rank, the share rule plans 734 (the lone-chat ring plans 880)",
               static_cast<unsigned long long>(TpBackend::planned_lane_state_bytes(k4, kWorld, 2) / kMiB));
        for (const auto kvarn : {starlight::KvCacheStorage::KvarnK3V3, starlight::KvCacheStorage::KvarnK4V2}) {
            TpBackendOptions kb = band24;
            kb.kv_cache = kvarn;
            TpBackendOptions kn = no_band;
            kn.kv_cache = kvarn;
            EXPECT(TpBackend::planned_lane_state_bytes(kb, kWorld, 2) == TpBackend::planned_lane_state_bytes(kn, kWorld, 2),
                   "dflash2 KVarN (%d) 2 lanes: the band widens the ring by %lld MiB/rank (the lone-chat ring: +881 MiB at k = 7)", static_cast<int>(kvarn),
                   static_cast<long long>(TpBackend::planned_lane_state_bytes(kb, kWorld, 2) / kMiB) -
                       static_cast<long long>(TpBackend::planned_lane_state_bytes(kn, kWorld, 2) / kMiB));
        }
        EXPECT(TpBackend::planned_lane_state_bytes(band24, kWorld, 3) == TpBackend::planned_lane_state_bytes(no_band, kWorld, 3),
               "dflash2 k=7 q4_0, 3 lanes: the band widens the ring by %lld MiB/rank, the share rule leaves 0 rows",
               static_cast<long long>(TpBackend::planned_lane_state_bytes(band24, kWorld, 3) / kMiB) -
                   static_cast<long long>(TpBackend::planned_lane_state_bytes(no_band, kWorld, 3) / kMiB));
        for (const auto kv : {starlight::KvCacheStorage::Int4Group64, starlight::KvCacheStorage::KvarnK3V3}) {
            TpBackendOptions with = band24;
            with.kv_cache = kv;
            TpBackendOptions without = no_band;
            without.kv_cache = kv;
            EXPECT(plan(with, 1, 8192) == plan(without, 1, 8192),
                   "dflash2 k=7 (%d) 1 lane: the band changes the arena by %lld bytes, the lone chat's ring must cost nothing on a one-chat server",
                   static_cast<int>(kv), static_cast<long long>(plan(with, 1, 8192)) - static_cast<long long>(plan(without, 1, 8192)));
        }
    }

    if (g_fail == 0) {
        std::printf("tp2_lane_plan: all checks passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", g_fail);
    return 1;
}
