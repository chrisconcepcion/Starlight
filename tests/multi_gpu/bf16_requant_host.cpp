#include "targets/qwen3_6_27b/impl/load/tp_load.h"

#include "bf16_requant_fixture.h"

#include <cstdio>
#include <vector>
#include <stdexcept>

using starlight::targets::qwen3_6_27b::detail::requant_bf16_row_to_w8g32;

int main() {
    int failures = 0;
    for (unsigned i = 0; i < kRequantFixtureRows; ++i) {
        const RequantFixtureRow& row = kRequantFixture[i];
        std::vector<std::uint8_t>  codes(row.columns, 0xAA);
        std::vector<std::uint16_t> scales(row.columns / 32, 0xFFFF);
        bool threw = false;
        try {
            requant_bf16_row_to_w8g32(row.src, row.columns, codes.data(), scales.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (row.expect_throw) {
            if (!threw) {
                std::printf("FAIL [%s]: expected throw, encoded silently\n", row.name);
                ++failures;
            } else {
                std::printf("ok   [%s]: threw as expected\n", row.name);
            }
            continue;
        }
        if (threw) {
            std::printf("FAIL [%s]: unexpected throw\n", row.name);
            ++failures;
            continue;
        }
        int bad = 0;
        for (unsigned j = 0; j < row.columns; ++j) {
            if (codes[j] != row.codes[j]) {
                if (bad < 4) {
                    std::printf("FAIL [%s]: code[%u] got 0x%02x want 0x%02x\n", row.name, j,
                                codes[j], row.codes[j]);
                }
                ++bad;
            }
        }
        for (unsigned g = 0; g < row.columns / 32; ++g) {
            if (scales[g] != row.scales[g]) {
                std::printf("FAIL [%s]: scale[%u] got 0x%04x want 0x%04x\n", row.name, g,
                            scales[g], row.scales[g]);
                ++bad;
            }
        }
        if (bad == 0) {
            std::printf("ok   [%s]: %u codes + %u scales byte-exact\n", row.name, row.columns,
                        row.columns / 32);
        } else {
            std::printf("FAIL [%s]: %d mismatches\n", row.name, bad);
            ++failures;
        }
    }
    if (failures != 0) {
        std::printf("bf16_requant_host: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("bf16_requant_host: PASS (%u rows)\n", kRequantFixtureRows);
    return 0;
}
