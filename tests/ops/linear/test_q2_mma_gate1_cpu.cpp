#include "ops/linear/q2/q2_mma_decode_atom.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include <cstdio>
#include <cstring>
using namespace starlight::ops::detail;

static int fails = 0, checks = 0;
static std::uint16_t f32_to_bf16_rn_guard(float f) { return Q2MmaDecodeAtom::f32_to_bf16_rn_host(f); }
static void expect_pair(const std::uint8_t* g16, std::uint16_t su, int i0, int lane, int which) {
    Q2MmaWeightPair got = Q2MmaDecodeAtom::decode_pair_host(g16, su, 0, lane);
    const float s = q2_f16_to_f32_host(su);
    const float want_f = q2_decode_one(g16, i0, s);
    const std::uint16_t want = Q2MmaDecodeAtom::f32_to_bf16_rn_host(want_f);
    const std::uint16_t have = which == 0 ? got.x : got.y;
    ++checks;
    const bool nanw = (want & 0x7f80u) == 0x7f80u && (want & 0x007fu) != 0;
    const bool nanh = (have & 0x7f80u) == 0x7f80u && (have & 0x007fu) != 0;
    if (!(have == want || (nanw && nanh))) {
        if (++fails < 6)
            std::printf("FAIL i0=%d lane=%d which=%d b=0x%02x su=0x%04x have=0x%04x want=0x%04x\n",
                        i0, lane, which, g16[lane >> 1], su, have, want);
    }
}
int main() {
    const std::uint16_t scales[2] = {0x3C00u, 0x2C00u};
    for (int sc = 0; sc < 2; ++sc) {
        std::uint8_t g[16];
        for (int pos = 0; pos < 16; ++pos) {
            for (int b = 0; b < 256; ++b) {
                for (int i = 0; i < 16; ++i) g[i] = (i == pos) ? (std::uint8_t)b : 0;
                for (int sub = 0; sub < 4; ++sub) {
                    const int i0 = 4 * pos + sub;
                    const int L  = i0 / 2;
                    expect_pair(g, scales[sc], i0, L, i0 & 1);
                }
            }
        }
    }
    std::printf("PASS axis-B: 256 byte-values x 16 positions x 4 subslots x 2 scales (exhaustive)\n");
    std::uint8_t g[16];
    for (int i = 0; i < 16; ++i) g[i] = (std::uint8_t)(0x93u ^ (unsigned)i * 0x2Du);
    for (std::uint32_t su = 0; su < 65536u; ++su) {
        if (su == 0) continue;
        const int L = (int)(su % 32u);
        expect_pair(g, (std::uint16_t)su, 2 * L, L, 0);
        expect_pair(g, (std::uint16_t)su, 2 * L + 1, L, 1);
    }
    std::printf("PASS axis-S: all 65535 fp16 scale patterns x lane-mapped pairs (NaN classes by-check)\n");
    {
        auto decode_one_legacy = [](const std::uint8_t* codes16, int i, float scale) {
            const int u = (codes16[i >> 2] >> ((i & 3) * 2)) & 0x3;
            return static_cast<float>(u - 2) * scale;
        };
        int legacy_fails = 0, cur_fails = 0;
        std::uint8_t g[16];
        for (int pos = 0; pos < 16; ++pos) for (int b = 0; b < 256; ++b) {
            for (int i = 0; i < 16; ++i) g[i] = (i == pos) ? (std::uint8_t)b : 0;
            for (int i0 = 0; i0 < 64; ++i0) {
                const int L = i0 >> 1, which = i0 & 1;
                Q2MmaWeightPair got = Q2MmaDecodeAtom::decode_pair_host(g, 0x3C00u, 0, L);
                const std::uint16_t have = which ? got.y : got.x;
                if (f32_to_bf16_rn_guard(decode_one_legacy(g, i0, 1.0f)) != have) ++legacy_fails;
                if (f32_to_bf16_rn_guard(q2_decode_one(g, i0, 1.0f))    != have) ++cur_fails;
            }
        }
        std::printf("%s canary-2 (pre-186 offset-binary wire THROUGH the cell): %d refusals "
                    "(vs %d against shipped law)\n",
                    (legacy_fails > 0 && cur_fails == 0) ? "PASS" : "FAIL", legacy_fails, cur_fails);
        if (!(legacy_fails > 0 && cur_fails == 0)) {
            std::printf("FAIL: canary-2 not discriminating through comparison path — cell dead\n"); return 1; }
    }
    std::printf("checks=%d fails=%d -> %s\n", checks, fails, fails ? "RED" : "OK Q2_MMA_GATE1");
    return fails != 0;
}
