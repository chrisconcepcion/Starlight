#include "targets/qwen3_6_27b/impl/load/tp_load.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using starlight::targets::qwen3_6_27b::detail::TpLocalShape;
using starlight::targets::qwen3_6_27b::detail::TpRole;
using starlight::targets::qwen3_6_27b::detail::tp_local_shape;

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

struct Row {
    TpRole role;
    const char* name;
    std::int32_t full_rows;
    std::int32_t full_columns;
    std::int32_t local_rows_w2;
    std::int32_t local_rows_w4;
};

const std::vector<Row> kRows = {
    {TpRole::MultiRangeGateUp, "mlp/gate_up attn-qkv fused", 34816, 5120, 17408, 8704},
    {TpRole::MultiRangeQKV, "attention/query_key_gate_value", 14336, 5120, 7168, 3584},
    {TpRole::MultiRangeQK, "attention/query_key", 7168, 5120, 3584, 1792},
    {TpRole::MultiRangeGV, "attention/gate_value", 7168, 5120, 3584, 1792},
    {TpRole::MultiRangeGQK, "gdn/query_key", 4096, 5120, 2048, 1024},
    {TpRole::MultiRangeGZ, "gdn/value_z", 12288, 5120, 6144, 3072},
    {TpRole::MultiRangeGQKV, "gdn/query_key_value_z", 16384, 5120, 8192, 4096},
};

TpLocalShape shape_at(TpRole role, std::int32_t full_rows, std::int32_t full_columns, int world) {
    return tp_local_shape(role, 0, world, full_rows, full_columns);
}

std::string shape_str(const TpLocalShape& s) {
    return std::to_string(s.rows) + "x" + std::to_string(s.columns);
}

bool throws_with(const std::vector<std::string>& needles, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        const std::string what = e.what();
        for (const auto& n : needles) {
            if (what.find(n) == std::string::npos) { return false; }
        }
        return true;
    }
    return false;
}

}

int main() {
    std::cout << "=== paper test: TP geometry at world=2 (equality) and world=4 (derived) ===\n";

    for (const auto& r : kRows) {
        const TpLocalShape s2 = shape_at(r.role, r.full_rows, r.full_columns, 2);
        check(s2.rows == r.local_rows_w2,
              std::string("world=2 equality: ") + r.name + " local rows == retired literal " +
                  std::to_string(r.local_rows_w2) + " (got " + shape_str(s2) + ")");
        check(s2.columns == r.full_columns,
              std::string("world=2: ") + r.name + " columns untouched by a row split");
    }

    for (const auto& r : kRows) {
        const TpLocalShape s4 = shape_at(r.role, r.full_rows, r.full_columns, 4);
        check(s4.rows == r.local_rows_w4,
              std::string("world=4 derived: ") + r.name + " local rows == full_rows/4 == " +
                  std::to_string(r.local_rows_w4) + " (got " + shape_str(s4) + ")");
        check(static_cast<std::int64_t>(s4.rows) * 4 == r.full_rows,
              std::string("world=4: ") + r.name + " four ranks reconstruct the full tensor exactly");
        check(s4.rows != r.local_rows_w2,
              std::string("world=4 != world=2 for ") + r.name + " (a remembered half would repeat)");
    }

    {
        const TpLocalShape attn_out = shape_at(TpRole::RowK, 5120, 6144, 4);
        check(attn_out.rows == 5120 && attn_out.columns == 1536,
              "RowK @4: attention/output [5120,6144] -> 5120x1536 + AR (got " + shape_str(attn_out) + ")");
        const TpLocalShape conv = shape_at(TpRole::GdnConv, 4, 10240, 4);
        check(conv.rows == 4 && conv.columns == 2560,
              "GdnConv @4: [4,10240] -> 4x2560 (got " + shape_str(conv) + ")");
        const TpLocalShape head = shape_at(TpRole::ColumnN, 248320, 5120, 4);
        check(head.rows == 62080 && head.columns == 5120,
              "ColumnN @4: output_head 248320 vocab rows -> 62080/rank (got " + shape_str(head) + ")");
        check(248320 % 4 == 0 && 6144 % 4 == 0 && 10240 % 4 == 0,
              "world=4 divisibility holds for every non-MultiRange split axis in this artifact");
        const TpLocalShape rep = shape_at(TpRole::Replicate, 5120, 5120, 4);
        check(rep.rows == 5120 && rep.columns == 5120, "Replicate is world-invariant (role-based 81-tensor hazard stays inert)");
    }

    {
        auto fires = [](TpRole role, std::int32_t full_rows, std::uint32_t w) {
            try { shape_at(role, full_rows, 5120, (int)w); return false; } catch (const std::exception&) { return true; }
        };
        check(!fires(TpRole::MultiRangeGZ, 12288, 3),
              "GZ @w=3 PASSES divisibility (6144=2^11*3 — the vacuity named, now DATA)");
        check(fires(TpRole::MultiRangeGZ, 12288, 5), "GZ @w=5 THROWS — GZ's paired firing world");
        check(fires(TpRole::MultiRangeGateUp, 34816, 3), "GateUp @w=3 THROWS (17408%3=2)");
        check(fires(TpRole::MultiRangeQKV, 14336, 3),   "QKV @w=3 THROWS (1024-part)");
        check(fires(TpRole::MultiRangeQK, 7168, 3),     "QK @w=3 THROWS (1024-part)");
        check(fires(TpRole::MultiRangeGV, 7168, 3),     "GV @w=3 THROWS (1024-part)");
        check(fires(TpRole::MultiRangeGQK, 4096, 3),    "GQK @w=3 THROWS (2048-part)");
        check(fires(TpRole::MultiRangeGQKV, 16384, 3),  "GQKV @w=3 THROWS (2048-part)");
        bool any_pow2_fire = false;
        for (const auto& r : kRows)
            for (std::uint32_t w : {2u, 4u})
                if (fires(r.role, r.full_rows, w)) any_pow2_fire = true;
        check(!any_pow2_fire,
              "the whole 2-power family (incl. the w=4 arms above) NEVER fires divisibility — "
              "GCD 1024; their w=4 PASSes are vacuous by construction, which is exactly why "
              "every paired w3/w5 THROW above is load-bearing");
        check(fires(TpRole::MultiRangeQK, 7168, 16),  "QK @w=16 THROWS head-alignment (1024/16 = 64 = half head)");
        check(fires(TpRole::MultiRangeGateUp, 34816, 16), "GateUp @w=16 THROWS head-alignment (17408/16 = 8.5 heads)");
        {
            bool w8_fire = false;
            for (const auto& r : kRows) if (fires(r.role, r.full_rows, 8)) w8_fire = true;
            check(!w8_fire, "w=8 passes BOTH predicates for every role (all slices head-aligned) — "
                            "the new guard is strictly stronger but does NOT over-reject any "
                            "legitimate geometry; shipped w=2/w=4 provably unchanged above");
        }
    }
    {
        check(throws_with({"MultiRangeGateUp", "world=3"},
                          [&] { shape_at(TpRole::MultiRangeGateUp, 34816, 5120, 3); }),
              "NEGATIVE: GateUp @world=3 throws naming role + world (no silent truncation)");
        check(throws_with({"MultiRangeQK", "world=3"},
                          [&] { shape_at(TpRole::MultiRangeQK, 7168, 5120, 3); }),
              "NEGATIVE: MultiRangeQK @world=3 throws naming role + world");
        check(throws_with({"MultiRangeGZ", "8000", "12288"},
                          [&] { shape_at(TpRole::MultiRangeGZ, 8000, 5120, 4); }),
              "NEGATIVE: declared full_rows != table sum throws with BOTH numbers (corrupt-vs-tight)");
        bool threw_zero = false;
        try { shape_at(TpRole::MultiRangeQKV, 14336, 5120, 0); } catch (const std::exception&) { threw_zero = true; }
        check(threw_zero, "NEGATIVE: world=0 throws (no divide-by-zero on the geometry path)");
    }

    {
        const int q_heads = 6144 / 128, kv_heads = 1024 / 128;
        check(q_heads == 48 && kv_heads == 8, "attention head census: q 48, kv 8 (predicate: 128-wide heads)");
        check((q_heads / 4) * 128 == 1536 && (kv_heads / 4) * 128 == 256,
              "world=4 per-rank: q 12 heads (1536 rows), kv 2 heads (256 rows) — derives, no remainder");
        check(q_heads % 4 == 0 && kv_heads % 4 == 0,
              "GQA group divisibility at world=4: 48%4==0, 8%4==0 (world=8 would be the first strainer)");
    }

    if (failures == 0) {
        std::cout << "tp4_geometry: all checks passed (clean exit 0)\n";
        return 0;
    }
    std::cerr << "tp4_geometry: " << failures << " check(s) failed\n";
    return 1;
}
