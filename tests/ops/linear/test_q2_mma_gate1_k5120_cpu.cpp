#include "ops/linear/q2/q2_mma_decode_atom.cuh"
#include "ops/linear/q2/q2_mma_store_geometry.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace starlight::ops::detail;

constexpr int kGroupK = Q2RowSplitStorage::kGroupK;
constexpr int kCodeB  = Q2RowSplitStorage::kCodeBytesPerGroup;
constexpr int kBM     = 64;
constexpr int kChunks = kCodeB / 8;
constexpr int kGPR    = 5120 / kGroupK;
constexpr int kTiles  = 5120 / kGroupK;

inline std::uint8_t code_at(std::int64_t row, int group, int sub) {
    return static_cast<std::uint8_t>((row * 131 + group * 17 + sub * 3 + 1) & 0xFFu);
}
inline std::uint16_t scale_at(std::int64_t row, int group) {
    return static_cast<std::uint16_t>(0x3C00u + ((row * 80 + group) & 0x3FFu));
}

struct Sweep {
    std::int64_t mapping = 0, mapping_fails = 0;
    std::int64_t offsets8 = 0, offsets16 = 0, misaligned = 0, oob = 0;
    std::int64_t visits_expected = 0, visits_wrong = 0;
    std::int64_t decode = 0, decode_fails = 0;
    std::int64_t refuse_total() const {
        return mapping_fails + misaligned + oob + visits_wrong + decode_fails;
    }
};

Sweep sweep(std::int64_t n, int groups_per_row, int code_stride, bool check_decode,
            const std::vector<std::uint8_t>& plane, const std::vector<std::uint16_t>& scales,
            std::vector<int>* visits) {
    Sweep s;
    const std::int64_t plane_groups = n * kGPR;
    const std::int64_t plane_bytes  = plane_groups * kCodeB;
    const std::int64_t blocks       = n / kBM;
    std::vector<std::uint8_t> tile(static_cast<std::size_t>(kBM) * kCodeB, 0);
    std::vector<std::uint16_t> tile_scale(kBM, 0);
    for (std::int64_t b = 0; b < blocks; ++b) {
        for (int t = 0; t < kTiles; ++t) {
            for (int lr = 0; lr < kBM; ++lr) {
                const std::int64_t row  = b * kBM + lr;
                const std::int64_t gidx = row * groups_per_row + t;
                ++s.mapping;
                if (gidx / kGPR != row || gidx % kGPR != t) ++s.mapping_fails;
                bool ok = true;
                for (int ch = 0; ch < kChunks; ++ch) {
                    const std::int64_t src = gidx * code_stride + ch * 8;
                    const std::int64_t dst = static_cast<std::int64_t>(lr) * kCodeB + ch * 8;
                    if (src < 0 || src + 8 > plane_bytes || dst + 8 > kBM * kCodeB) { ++s.oob; ok = false; continue; }
                    ++s.offsets8;
                    if (src % 8 || dst % 8) ++s.misaligned;
                    if (src % 16 == 0 && dst % 16 == 0) ++s.offsets16;
                    for (int j = 0; j < 8; ++j)
                        tile[static_cast<std::size_t>(dst + j)] = plane[static_cast<std::size_t>(src + j)];
                }
                if (visits && ok) {
                    if (gidx >= 0 && gidx < plane_groups) {
                        ++(*visits)[static_cast<std::size_t>(gidx)];
                    } else { ++s.visits_wrong; }
                }
                tile_scale[lr] = (gidx >= 0 && gidx < static_cast<std::int64_t>(scales.size()))
                                     ? scales[static_cast<std::size_t>(gidx)] : 0u;
                if (check_decode && ok) {
                    const std::int64_t true_gidx = row * kGPR + t;
                    const std::uint8_t* gcode = &plane[static_cast<std::size_t>(true_gidx * kCodeB)];
                    const std::uint16_t su    = tile_scale[lr];
                    const float sc = q2_f16_to_f32_host(su);
                    for (int L = 0; L < 32; ++L) {
                        const Q2MmaWeightPair got =
                            Q2MmaDecodeAtom::decode_pair_host(tile.data(), su, lr, L);
                        const std::uint16_t w0 = Q2MmaDecodeAtom::f32_to_bf16_rn_host(q2_decode_one(gcode, 2 * L, sc));
                        const std::uint16_t w1 = Q2MmaDecodeAtom::f32_to_bf16_rn_host(q2_decode_one(gcode, 2 * L + 1, sc));
                        s.decode += 2;
                        const bool nan0 = (w0 & 0x7F80u) == 0x7F80u && (w0 & 0x007fu) != 0;
                        const bool nan1 = (w1 & 0x7F80u) == 0x7F80u && (w1 & 0x007fu) != 0;
                        if (!(got.x == w0 || nan0) || !(got.y == w1 || nan1)) ++s.decode_fails;
                    }
                }
            }
        }
    }
    (void)s;
    return s;
}

int g_red = 0;
void expect(bool cond, const char* what) {
    if (!cond) { std::printf("FAIL: %s\n", what); ++g_red; }
}

std::vector<std::uint8_t> plane_codes;
std::vector<std::uint16_t> plane_scales;
std::int64_t plane_rows = 0;

void build_plane(std::int64_t n) {
    plane_rows = n;
    plane_codes.resize(static_cast<std::size_t>(n) * kGPR * kCodeB);
    plane_scales.resize(static_cast<std::size_t>(n) * kGPR);
    for (std::int64_t r = 0; r < n; ++r)
        for (int g = 0; g < kGPR; ++g) {
            for (int s = 0; s < kCodeB; ++s)
                plane_codes[static_cast<std::size_t>((r * kGPR + g) * kCodeB + s)] = code_at(r, g, s);
            plane_scales[static_cast<std::size_t>(r * kGPR + g)] = scale_at(r, g);
        }
}

void run_arm(std::int64_t n, const char* label) {
    build_plane(n);
    std::vector<int> visits(static_cast<std::size_t>(n) * kGPR, 0);
    Sweep s = sweep(n, kGPR, kCodeB, true, plane_codes, plane_scales, &visits);
    std::int64_t over = 0, once = 0, zero = 0;
    for (int v : visits) { if (v == 1) ++once; else if (v > 1) { ++over; } else ++zero; }
    const std::int64_t offsets_total = n * kGPR * kCodeB;
    std::printf("RAN %s: mapping=%lld map_fails=%lld offsets8=%lld (16-align=%lld) oob=%lld misalign8=%lld "
                "visit-once=%lld over=%lld never=%lld decode=%lld decode_fails=%lld\n",
                label, (long long)s.mapping, (long long)s.mapping_fails, (long long)s.offsets8,
                (long long)s.offsets16, (long long)s.oob, (long long)s.misaligned,
                (long long)once, (long long)over, (long long)zero,
                (long long)s.decode, (long long)s.decode_fails);
    expect(s.mapping > 0, "A1 mapping axis ran (armed-and-no-line guard)");
    expect(s.mapping_fails == 0, "A1 mapping identity clean");
    expect(s.offsets8 == offsets_total / 8, "A2 every byte position offset-checked");
    expect(s.misaligned == 0, "A2 8-alignment law holds on the q2 plane (q3's odd-group class is absent here)");
    expect(s.oob == 0, "A3 no out-of-range staged read");
    expect(once == n * kGPR && over == 0 && zero == 0, "A3 bijection: every group staged exactly once");
    expect(s.decode == n * kGPR * 32 * 2, "A4 decode axis ran fully");
    expect(s.decode_fails == 0, "A4 decode-through-staging bit-equality");
}

void run_canary(std::int64_t n, int groups_per_row, int code_stride, const char* label) {
    build_plane(n);
    Sweep s = sweep(n, groups_per_row, code_stride, true, plane_codes, plane_scales, nullptr);
    const std::int64_t refuse = s.refuse_total();
    std::printf("%s canary %s: map_fails=%lld oob=%lld misalign=%lld decode_fails=%lld (nonzero REQUIRED)\n",
                refuse ? "PASS" : "FAIL", label, (long long)s.mapping_fails, (long long)s.oob,
                (long long)s.misaligned, (long long)s.decode_fails);
    expect(refuse > 0, label);
}

}

struct Row { std::int32_t n, k, padded; bool want; const char* what; };
int axis_predicate() {
    static const Row rows[] = {
        {4096, 5120, 5120, true,  "full query_key admits"},
        {12288, 5120, 5120, true, "full value_z admits"},
        {2048, 5120, 5120, true,  "TP-local query_key admits"},
        {6144, 5120, 5120, true,  "TP-local value_z admits"},
        {3072, 5120, 5120, true,  "verify row-view admits (A4's law; swept below)"},
        {5120, 5120, 5120, false, "n=5120 is NOT in the pair membership law"},
        {4096, 5120, 5248, false, "padded!=k refuses"},
        {4096, 5184, 5184, false, "k!=5120 is not the pair door"},
        {4160, 5120, 5120, false, "near-miss n refuses (membership, not folklore)"},
        {5120, 6144, 6144, true,  "plan door still admits via shared predicate"},
        {5120, 17408, 17408, true, "plan door 17408 admits"},
        {5120, 3072, 3072, false, "TP K-half is NOT a twin door (SIMT-only, plan-door grammar)"},
    };
    int bad = 0;
    for (const Row& r : rows) {
        const bool got = q2_mma_store_admits(r.n, r.k, r.padded);
        if (got != r.want) { std::printf("FAIL A0 %s: got %d want %d\n", r.what, (int)got, (int)r.want); ++bad; }
    }
    std::printf("RAN A0 predicate truth-table: %zu rows through the launcher's OWN constexpr, bad=%d\n",
                sizeof(rows)/sizeof(rows[0]), bad);
    return bad;
}
int main() {
    std::printf("ARMED gate-1-k5120 (geometry law; measured population; door stays CLOSED regardless)\n");
    if (axis_predicate()) return 1;
    run_arm(2048,  "tp-local query_key n=2048  k=5120");
    run_arm(6144,  "tp-local value_z   n=6144  k=5120");
    run_arm(4096,  "full     query_key n=4096  k=5120");
    run_arm(12288, "full     value_z   n=12288 k=5120");
    run_arm(3072,  "verify row-view n=3072   k=5120");
    if ((kGPR * kCodeB) % 16 != 0) { std::printf("FAIL A5 rebase invariant: 1280 B/row not 16-multiple\n"); return 1; }
    std::printf("RAN A5 rebase invariant: row stride %d B %% 16 == 0 — row-VIEW slices keep every source offset aligned\n",
                kGPR * kCodeB);

    run_canary(4096, kGPR, 24, "C1 kCodeBytesPerGroup=24 fork-copy on the 16B plane");
    run_canary(4096, 96, kCodeB, "C2 groups_per_row=96 borrowed 6144-plane law");

    if (g_red) { std::printf("RED Q2_MMA_GATE1_K5120\n"); return 1; }
    std::printf("OK Q2_MMA_GATE1_K5120 (host; exhaustive staging+decode equality on the measured k=5120 population; "
                "no rate, no launch, launcher guard untouched and CLOSED)\n");
    return 0;
}
