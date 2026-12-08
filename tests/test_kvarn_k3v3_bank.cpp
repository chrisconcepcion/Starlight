#include <cstdint>
#include <cstdio>
#include <set>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("  FAIL: %s\n", what);
    } else {
        std::printf("  ok: %s\n", what);
    }
}

inline int k3_off(int d, int byte) { return 12 * d + 4 * (d >> 3) + byte; }

}

int main() {
    std::printf("[k3v3 bank] K3 skewed bank: 32 distinct banks per (i, byte)\n");
    {
        bool all_distinct = true;
        for (int i = 0; i < 8 && all_distinct; ++i) {
            for (int t = 0; t < 32 && all_distinct; ++t) {
                const int b = (t * 3) >> 3;
                std::set<int> banks;
                for (int l = 0; l < 32; ++l) {
                    const int d = 8 * l + i;
                    banks.insert(((k3_off(d, 0) + b) / 4) % 32);
                }
                if (banks.size() != 32) { all_distinct = false; }
            }
        }
        check(all_distinct, "K3 primary reads hit 32 distinct banks (all i, all t)");
    }

    std::printf("[k3v3 bank] K3 straddle second-byte: bounded 2-way\n");
    {
        int worst = 0;
        for (int i = 0; i < 8; ++i) {
            for (int t = 0; t < 32; ++t) {
                const int b = (t * 3) >> 3;
                int per_bank[32] = {0};
                for (int l = 0; l < 32; ++l) {
                    const int d = 8 * l + i;
                    per_bank[((k3_off(d, 0) + b) / 4) % 32]++;
                    per_bank[((k3_off(d, 0) + b + 1) / 4) % 32]++;
                }
                for (int k = 0; k < 32; ++k) { worst = per_bank[k] > worst ? per_bank[k] : worst; }
            }
        }
        std::printf("  worst bank occupancy over both bytes: %d\n", worst);
        check(worst <= 3, "K3 two-byte worst occupancy <= 3 (vs K5's every-read 8-way)");
    }

    std::printf("[k3v3 bank] tile sizes + bounds\n");
    {
        const int k_tile = 256 * 12 + 32 * 4;
        const int v_tile = 32 * 96;
        check(k_tile == 3200, "K3 tile bytes = 3200");
        check(v_tile == 3072, "V3 tile bytes = 3072");
        check(k_tile + v_tile == 6272, "k3v3 stage bytes = 6272 (< k4v4 8320 < k5v4 9232)");
        check(k3_off(255, 0) + 13 <= 3200, "max K3 address 3197 fits the 3200 B bank");
        check(96 % 16 == 0, "V3 row bytes 16 B-aligned");
        check(3200 % 16 == 0, "K3 tile bytes 16 B-aligned (V bank base aligned)");
    }

    std::printf(failures == 0 ? "ALL PASS\n" : "FAILURES: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
