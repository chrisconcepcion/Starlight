#pragma once
#include <cstdint>

namespace starlight::ops::shape_table {

enum class Tier : std::uint8_t { NVFP4, FP8_E4M3FN_ROW_BF16S, Q2, Q3, Q4, Q5, W8, BF16 };
enum class Split : std::uint8_t { None, N, K };

struct RoleRow {
    const char* role;
    Tier        tier;
    int         full_n;
    int         full_k;
    Split       split;
    int         align;
    const char* status;
};

inline constexpr RoleRow kTierRows[] = {
    RoleRow{"attention/output", Tier::Q3, 5120, 6144, Split::K, 64, "consumed:q3-linear-add"},
    RoleRow{"gdn/output", Tier::Q3, 5120, 6144, Split::K, 64, "consumed:q3-linear-add"},
    RoleRow{"mlp/down", Tier::Q3, 5120, 17408, Split::K, 64, "consumed:q3-linear-add"},
    RoleRow{"gdn/query_key", Tier::Q3, 4096, 5120, Split::N, 64, "consumed:q3-linear-add-verify"},
    RoleRow{"gdn/value_z", Tier::Q3, 12288, 5120, Split::N, 64, "consumed:q3-linear-add-verify"},
    RoleRow{"attention/query_key", Tier::Q4, 7168, 5120, Split::N, 64, "pending:step2"},
    RoleRow{"gdn/query_key", Tier::Q4, 4096, 5120, Split::N, 64, "pending:step2"},
    RoleRow{"mlp/gate_up", Tier::Q4, 34816, 5120, Split::N, 64, "pending:step2"},
    RoleRow{"draft_head", Tier::Q4, 131072, 5120, Split::N, 64, "pending:mtp-family"},
    RoleRow{"attention/gate_value", Tier::Q5, 7168, 5120, Split::N, 64, "pending:step2"},
    RoleRow{"gdn/value_z", Tier::Q5, 12288, 5120, Split::N, 64, "pending:step2"},
    RoleRow{"attention/output_ref", Tier::Q5, 5120, 6144, Split::K, 64, "pending:step2"},
    RoleRow{"gdn/output_ref", Tier::Q5, 5120, 6144, Split::K, 64, "pending:step2"},
    RoleRow{"mlp/down_ref", Tier::Q5, 5120, 17408, Split::K, 64, "pending:step2"},
    RoleRow{"mtp/input_projection", Tier::W8, 5120, 10240, Split::K, 32, "pending:mtp-family"},
    RoleRow{"mtp/query_key_gate_value", Tier::W8, 14336, 5120, Split::N, 32, "pending:mtp-family"},
    RoleRow{"mtp/output", Tier::W8, 5120, 6144, Split::K, 32, "pending:mtp-family"},
    RoleRow{"mtp/gate_up", Tier::W8, 34816, 5120, Split::N, 32, "pending:mtp-family"},
    RoleRow{"mtp/down", Tier::W8, 5120, 17408, Split::K, 32, "pending:mtp-family"},
    RoleRow{"vision/merger_fc2", Tier::W8, 5120, 4608, Split::K, 32, "pending:vision"},
    RoleRow{"gdn/a_projection", Tier::BF16, 48, 5120, Split::N, 1, "pending:gdn-control"},
    RoleRow{"gdn/b_projection", Tier::BF16, 48, 5120, Split::N, 1, "pending:gdn-control"},
    RoleRow{"token_embedding", Tier::Q3, 248320, 5120, Split::N, 64, "declared:gather-path-generic"},
};
inline constexpr int kRoleCount = static_cast<int>(sizeof(kTierRows) / sizeof(kTierRows[0]));


inline constexpr int kServedWorlds[] = {1, 2, 4};
inline constexpr bool world_served(int w) noexcept {
    for (int s : kServedWorlds) { if (s == w) return true; }
    return false;
}
inline constexpr const char* world_refusal_reason(int w) noexcept {
    return w == 3 ? "tier_shape_table: world=3 is not a served TP topology — falsified by 5120%3=2 and 17408%3=2; the 6144/3=2048 clean division is ALSO refused: policy, not arithmetic, gates the world"
         : w == 8 ? "tier_shape_table: world=8 is not a served TP topology on this board (all q3 shards are %64-clean at 8 — arithmetic legality is not admission)"
                   : "tier_shape_table: world is not served";
}

constexpr int shard_of(int full, int world, Split split) noexcept {
    return split == Split::None ? full : full / world;
}

static_assert(6144 % 1 == 0, "q3 role attention/output: split axis not divisible by world 1");
static_assert(6144 % 64 == 0, "q3 role attention/output: shard loses group alignment at world 1");
static_assert(6144 % 2 == 0, "q3 role attention/output: split axis not divisible by world 2");
static_assert(3072 % 64 == 0, "q3 role attention/output: shard loses group alignment at world 2");
static_assert(6144 % 4 == 0, "q3 role attention/output: split axis not divisible by world 4");
static_assert(1536 % 64 == 0, "q3 role attention/output: shard loses group alignment at world 4");
static_assert(6144 % 1 == 0, "q3 role gdn/output: split axis not divisible by world 1");
static_assert(6144 % 64 == 0, "q3 role gdn/output: shard loses group alignment at world 1");
static_assert(6144 % 2 == 0, "q3 role gdn/output: split axis not divisible by world 2");
static_assert(3072 % 64 == 0, "q3 role gdn/output: shard loses group alignment at world 2");
static_assert(6144 % 4 == 0, "q3 role gdn/output: split axis not divisible by world 4");
static_assert(1536 % 64 == 0, "q3 role gdn/output: shard loses group alignment at world 4");
static_assert(17408 % 1 == 0, "q3 role mlp/down: split axis not divisible by world 1");
static_assert(17408 % 64 == 0, "q3 role mlp/down: shard loses group alignment at world 1");
static_assert(17408 % 2 == 0, "q3 role mlp/down: split axis not divisible by world 2");
static_assert(8704 % 64 == 0, "q3 role mlp/down: shard loses group alignment at world 2");
static_assert(17408 % 4 == 0, "q3 role mlp/down: split axis not divisible by world 4");
static_assert(4352 % 64 == 0, "q3 role mlp/down: shard loses group alignment at world 4");
static_assert(4096 % 1 == 0, "q3 role gdn/query_key: split axis not divisible by world 1");
static_assert(4096 % 64 == 0, "q3 role gdn/query_key: shard loses group alignment at world 1");
static_assert(4096 % 2 == 0, "q3 role gdn/query_key: split axis not divisible by world 2");
static_assert(2048 % 64 == 0, "q3 role gdn/query_key: shard loses group alignment at world 2");
static_assert(4096 % 4 == 0, "q3 role gdn/query_key: split axis not divisible by world 4");
static_assert(1024 % 64 == 0, "q3 role gdn/query_key: shard loses group alignment at world 4");
static_assert(12288 % 1 == 0, "q3 role gdn/value_z: split axis not divisible by world 1");
static_assert(12288 % 64 == 0, "q3 role gdn/value_z: shard loses group alignment at world 1");
static_assert(12288 % 2 == 0, "q3 role gdn/value_z: split axis not divisible by world 2");
static_assert(6144 % 64 == 0, "q3 role gdn/value_z: shard loses group alignment at world 2");
static_assert(12288 % 4 == 0, "q3 role gdn/value_z: split axis not divisible by world 4");
static_assert(3072 % 64 == 0, "q3 role gdn/value_z: shard loses group alignment at world 4");
static_assert(248320 % 1 == 0, "q3 role token_embedding: split axis not divisible by world 1");
static_assert(248320 % 64 == 0, "q3 role token_embedding: shard loses group alignment at world 1");
static_assert(248320 % 2 == 0, "q3 role token_embedding: split axis not divisible by world 2");
static_assert(124160 % 64 == 0, "q3 role token_embedding: shard loses group alignment at world 2");
static_assert(248320 % 4 == 0, "q3 role token_embedding: split axis not divisible by world 4");
static_assert(62080 % 64 == 0, "q3 role token_embedding: shard loses group alignment at world 4");
static_assert(7168 % 64 == 0, "q3 role attention/query_key: shard loses group alignment at world 1");
static_assert(3584 % 64 == 0, "q3 role attention/query_key: shard loses group alignment at world 2");
static_assert(1792 % 64 == 0, "q3 role attention/query_key: shard loses group alignment at world 4");

struct Q3SupportSpec { int rows; int k; int padded_k; };
inline constexpr Q3SupportSpec kQ3LinearAddShards[] = {
    Q3SupportSpec{5120, 6144, 6144},
    Q3SupportSpec{5120, 3072, 3072},
    Q3SupportSpec{5120, 1536, 1536},
    Q3SupportSpec{5120, 6144, 6144},
    Q3SupportSpec{5120, 3072, 3072},
    Q3SupportSpec{5120, 1536, 1536},
    Q3SupportSpec{5120, 17408, 17408},
    Q3SupportSpec{5120, 8704, 8704},
    Q3SupportSpec{5120, 4352, 4352},
    Q3SupportSpec{34816, 5120, 5120},
    Q3SupportSpec{17408, 5120, 5120},
    Q3SupportSpec{8704, 5120, 5120},
};
inline constexpr Q3SupportSpec kQ3LinearAddVerifyShards[] = {
    Q3SupportSpec{4096, 5120, 5120},
    Q3SupportSpec{2048, 5120, 5120},
    Q3SupportSpec{1024, 5120, 5120},
    Q3SupportSpec{12288, 5120, 5120},
    Q3SupportSpec{6144, 5120, 5120},
    Q3SupportSpec{3072, 5120, 5120},
    Q3SupportSpec{7168, 5120, 5120},
    Q3SupportSpec{3584, 5120, 5120},
    Q3SupportSpec{1792, 5120, 5120},
};
constexpr bool q3_linear_add_admits_shape(int rows, int k, int padded) noexcept {
    for (const auto& s : kQ3LinearAddShards) {
        if (s.rows == rows && s.k == k && s.padded_k == padded) return true;
    }
    for (const auto& s : kQ3LinearAddVerifyShards) {
        if (s.rows == rows && s.k == k && s.padded_k == padded) return true;
    }
    return false;
}

inline constexpr int kQ3AttnGdnK_W1 = 6144;
inline constexpr int kQ3AttnGdnK_W2 = 3072;
inline constexpr int kQ3AttnGdnK_W4 = 1536;
inline constexpr int kQ3DownK_W1    = 17408;
inline constexpr int kQ3DownK_W2    = 8704;
inline constexpr int kQ3DownK_W4    = 4352;
inline constexpr int kQ3Rows        = 5120;
inline constexpr int kQ3VerifyK        = 5120;
inline constexpr int kQ3VerifyRowsQkW1 = 4096;
inline constexpr int kQ3VerifyRowsAttnQkW1 = 7168;
inline constexpr int kQ3VerifyRowsAttnQkW2 = 3584;
inline constexpr int kQ3VerifyRowsAttnQkW4 = 1792;
inline constexpr int kQ3VerifyRowsQkW2 = 2048;
inline constexpr int kQ3VerifyRowsQkW4 = 1024;
inline constexpr int kQ3VerifyRowsVzW1 = 12288;
inline constexpr int kQ3VerifyRowsVzW2 = 6144;
inline constexpr int kQ3VerifyRowsVzW4 = 3072;

struct HeadGeom {
    const char* family; int world;
    int total_q, total_kv;
    int q_local, kv_local, group;
    int decode_split_scale;
};
inline constexpr HeadGeom kHeadGeometries[] = {
    HeadGeom{"Gqa27", 1, 24, 4, 24, 4, 6, 1},
    HeadGeom{"Gqa27", 2, 24, 4, 12, 2, 6, 2},
    HeadGeom{"Gqa27", 4, 24, 4, 6, 1, 6, 2},
    HeadGeom{"Gqa35", 1, 16, 2, 16, 2, 8, 2},
};
constexpr const HeadGeom* head_geom_for_config(int total_q, int total_kv, int world) noexcept {
    for (const auto& h : kHeadGeometries)
        if (h.total_q == total_q && h.total_kv == total_kv && h.world == world) return &h;
    return nullptr;
}
constexpr bool heads_pair_legal(int total_q, int total_kv, int world) noexcept {
    return world > 0 && total_q % world == 0 && total_kv % world == 0 &&
           total_kv / world >= 1;
}
constexpr const HeadGeom* head_geom_for_q(int q_local) noexcept {
    for (const auto& h : kHeadGeometries) { if (h.q_local == q_local) return &h; }
    return nullptr;
}
constexpr bool kv_heads_served(int kv) noexcept {
    for (const auto& h : kHeadGeometries) { if (h.kv_local == kv) return true; }
    return false;
}
static_assert(24 % 1 == 0 && 4 % 1 == 0 && 4 / 1 >= 1, "Gqa27 world 1 legality");
static_assert(24 % 2 == 0 && 4 % 2 == 0 && 4 / 2 >= 1, "Gqa27 world 2 legality");
static_assert(24 % 4 == 0 && 4 % 4 == 0 && 4 / 4 >= 1, "Gqa27 world 4 legality");
static_assert(16 % 1 == 0 && 2 % 1 == 0 && 2 / 1 >= 1, "Gqa35 world 1 legality");
constexpr bool head_key_collision_free() noexcept {
    for (int i = 0; i < static_cast<int>(sizeof(kHeadGeometries) / sizeof(HeadGeom)); ++i)
        for (int j = i + 1; j < static_cast<int>(sizeof(kHeadGeometries) / sizeof(HeadGeom)); ++j)
            if (kHeadGeometries[i].q_local == kHeadGeometries[j].q_local &&
                kHeadGeometries[i].kv_local != kHeadGeometries[j].kv_local) return false;
    return true;
}
static_assert(head_key_collision_free(), "tier_shape_table: q_local projection is UNSOUND — two families/worlds share local q with different kv; migrate callers to head_geom_for_config(pair,world) before adding the row");


}
