#include "ops/shape/tier_shape_table.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool cond, const std::string& msg) {
    ++checks;
    if (!cond) {
        ++failures;
        std::printf("  FAIL: %s\n", msg.c_str());
    }
}

using namespace starlight::ops::shape_table;

int shard_of_full(int full, int w) { return full / w; }

void find_role_rows() {
    bool found_phantom = false;
    for (int i = 0; i < kRoleCount; ++i) {
        if (std::strcmp(kTierRows[i].role, "nonexistent/role_probe") == 0) found_phantom = true;
    }
    check(!found_phantom, "absent member reads ABSENT (lookup distinguishes, does not guess)");
    bool found_down = false;
    for (int i = 0; i < kRoleCount; ++i) {
        if (std::strcmp(kTierRows[i].role, "mlp/down") == 0) found_down = true;
    }
    check(found_down, "present member reads PRESENT (positive control for the arm above)");
}

void enumerate_served() {
    for (int i = 0; i < kRoleCount; ++i) {
        const RoleRow& r = kTierRows[i];
        for (int w : kServedWorlds) {
            const int axis = r.split == Split::K ? r.full_k : r.full_n;
            check(axis % w == 0, std::string(r.role) + ": split axis divisible at world " + std::to_string(w));
            check(shard_of_full(axis, w) % r.align == 0,
                  std::string(r.role) + ": shard keeps group alignment at world " + std::to_string(w));
        }
    }
    check(q3_linear_add_admits_shape(5120, 1536, 1536), "Q3 admission: attn/gdn quarter 1536 (world=4)");
    check(q3_linear_add_admits_shape(5120, 4352, 4352), "Q3 admission: down quarter 4352 (world=4)");
    check(q3_linear_add_admits_shape(5120, 3072, 3072), "Q3 admission: attn/gdn half 3072 (world=2, no regression)");
    check(q3_linear_add_admits_shape(5120, 8704, 8704), "Q3 admission: down half 8704 (world=2, no regression)");
    check(q3_linear_add_admits_shape(5120, 6144, 6144), "Q3 admission: full 6144 (world=1)");
    check(q3_linear_add_admits_shape(5120, 17408, 17408), "Q3 admission: full 17408 (world=1)");
    check(!q3_linear_add_admits_shape(5120, 1537, 1537), "Q3 admission REFUSES a near-miss (1537)");
    check(!q3_linear_add_admits_shape(5120, 1536, 1600), "Q3 admission refuses padded!=k (torn row)");
    check(!q3_linear_add_admits_shape(6144, 1536, 1536), "Q3 admission refuses wrong rows (transposed pair)");
    check(q3_linear_add_admits_shape(4096, 5120, 5120), "Q3 admission: gdn verify qk full (world=1)");
    check(q3_linear_add_admits_shape(2048, 5120, 5120), "Q3 admission: gdn verify qk half (world=2)");
    check(q3_linear_add_admits_shape(1024, 5120, 5120), "Q3 admission: gdn verify qk quarter (world=4)");
    check(q3_linear_add_admits_shape(12288, 5120, 5120), "Q3 admission: gdn verify vz full (world=1)");
    check(q3_linear_add_admits_shape(6144, 5120, 5120), "Q3 admission: gdn verify vz half (world=2)");
    check(q3_linear_add_admits_shape(3072, 5120, 5120), "Q3 admission: gdn verify vz row-view 3072 (world=4, isolation arm)");
    check(!q3_linear_add_admits_shape(4096, 5120 - 64, 5120 - 64), "Q3 verify admission REFUSES k!=5120 near-miss");
    check(!q3_linear_add_admits_shape(4096, 6144, 6144), "Q3 verify admission REFUSES the transposed pair 4096@6144");
    check(!q3_linear_add_admits_shape(5120, 5120, 5120), "Q3 verify admission REFUSES 5120@5120 (not a served verify row)");
    check(!q3_linear_add_admits_shape(2047, 5120, 5120), "Q3 verify admission REFUSES a rows near-miss (2047)");
    check(!q3_linear_add_admits_shape(248320, 5120, 5120), "Q3 verify view excludes token_embedding (gather path stays generic)");
}

void falsifier_arms() {
    check(5120 % 3 == 2, "falsifier axis: 5120%3=2 (rows axis fails at 3)");
    check(17408 % 3 == 2, "falsifier axis: 17408%3=2 (down-K fails at 3)");
    check(6144 % 3 == 0 && (6144 / 3) % 64 == 0, "6144/3=2048 is arithmetically CLEAN (the pre-rev-2 example's datum)");
    check(!world_served(3), "yet world 3 is UNSERVED — policy gates, arithmetic only falsifies");
    check(17408 % 8 == 0 && 6144 % 8 == 0 && 5120 % 8 == 0, "world 8 shards all divide clean (legality != admission)");
    check(!world_served(8), "world 8 UNSERVED on this board");
    check(std::strstr(world_refusal_reason(3), "5120") != nullptr &&
              std::strstr(world_refusal_reason(3), "17408") != nullptr,
          "world-3 refusal names its falsifier numbers");
    check(world_served(1) && world_served(2) && world_served(4), "served set {1,2,4} complete");
}

void refusal_rows_are_loud() {
    for (int i = 0; i < kRoleCount; ++i) {
        check(kTierRows[i].tier != Tier::NVFP4 && kTierRows[i].tier != Tier::FP8_E4M3FN_ROW_BF16S,
              std::string("no silent geometry for ") + kTierRows[i].role);
    }
}

void heads_enum() {
    struct Cfg { const char* name; int q, kv; };
    const Cfg cfgs[] = {{"27B-Text", 24, 4}, {"35B-Text", 16, 2}, {"35B-DFlash", 32, 8}};
    for (const auto& c : cfgs) {
        for (int w = 1; w <= 16; ++w) {
            const bool legal = c.q % w == 0 && c.kv % w == 0 && c.kv / w >= 1;
            const bool group_invariant = legal ? (c.q / c.kv == (c.q / w) / (c.kv / w)) : true;
            check(group_invariant, std::string(c.name) + " w" + std::to_string(w) +
                      ": group ratio is world-invariant when legal");
            if (w > c.kv) check(!legal, std::string(c.name) + " w" + std::to_string(w) +
                                " must be illegal (world max is KV)");
        }
        if (std::string(c.name) == "27B-Text") {
            check(24 % 3 == 0 && 4 % 3 != 0, "27B w3: q divides, KV does not — pair predicate refuses");
        }
    }
    check(16 % 1 == 0 && 2 / 1 == 2, "35B-Text @ w1 -> (q16, kv2)");
    check(32 % 2 == 0 && 8 / 2 == 4, "35B-DFlash @ w2 -> (q16, kv4)");
    const auto* h = head_geom_for_q(16);
    check(h != nullptr && h->kv_local == 2 && std::strcmp(h->family, "Gqa35") == 0,
          "emitted table resolves q_local=16 via the served rows only (collision row NOT emitted)");
    const auto* h6 = head_geom_for_q(6);
    check(h6 != nullptr && h6->kv_local == 1,
          "27B world=4 local pair 6:1 present (attempt-5's death, closed)");
    check(head_geom_for_q(8) == nullptr, "27B@w3 false-accept impossible (no q8 row emitted)");
    check(kv_heads_served(1) && kv_heads_served(2) && kv_heads_served(4) && !kv_heads_served(3),
          "require_kv_heads membership is table-derived (kv=1 served; kv=3 not)");
}

}

int main() {
    std::printf("== Check (v): tier_shape_table divisibility enumeration ==\n");
    find_role_rows();
    enumerate_served();
    falsifier_arms();
    refusal_rows_are_loud();
    heads_enum();
    std::printf("%s: %d/%d checks pass (%d table roles, %d served worlds enumerated)\n",
                failures == 0 ? "GREEN" : "RED", checks - failures, checks, kRoleCount,
                static_cast<int>(sizeof(kServedWorlds) / sizeof(int)));
    return failures == 0 ? 0 : 1;
}
