#include "ops/kernel/i4_kv_codec_host.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using starlight::ops::i4_host::dequantize_group;
using starlight::ops::i4_host::float_to_half_rn;
using starlight::ops::i4_host::half_to_float;
using starlight::ops::i4_host::kCodeMax;
using starlight::ops::i4_host::kCodeMin;
using starlight::ops::i4_host::kGroupSize;
using starlight::ops::i4_host::nibble_hi;
using starlight::ops::i4_host::nibble_lo;
using starlight::ops::i4_host::pack_pair;
using starlight::ops::i4_host::quantize_code;
using starlight::ops::i4_host::quantize_group;
using starlight::ops::i4_host::QuantizedGroup;

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++failures;
    }
}

int test_half_exact() {
    int local = 0;
    const auto expect = [&](float f, std::uint16_t want, const char* what) {
        const std::uint16_t got = float_to_half_rn(f);
        if (got != want) {
            std::fprintf(stderr, "FAIL half(%s): got 0x%04x want 0x%04x\n", what, got, want);
            ++local;
        }
        const float back = half_to_float(want);
        if (float_to_half_rn(back) != want) {
            std::fprintf(stderr, "FAIL half idempotence(%s): got 0x%04x want 0x%04x\n",
                         what, float_to_half_rn(back), want);
            ++local;
        }
    };
    expect(1.0f, 0x3C00u, "1.0");
    expect(-2.0f, 0xC000u, "-2.0");
    expect(0.5f, 0x3800u, "0.5");
    expect(0.0f, 0x0000u, "+0");
    expect(-0.0f, 0x8000u, "-0");
    expect(65504.0f, 0x7BFFu, "max");
    expect(7.0f, 0x4700u, "7.0");
    expect(1.0f / 7.0f, 0x3092u, "1/7");
    expect(0.0625f, 0x2C00u, "2^-4");
    check(float_to_half_rn(1e10f) == 0x7C00u, "overflow -> +inf");
    check(float_to_half_rn(-1e10f) == 0xFC00u, "overflow -> -inf");
    check(float_to_half_rn(2.00048828125f) == 0x4000u, "RNE tie picks even");
    check(float_to_half_rn(2.00146484375f) == 0x4001u, "RNE above tie rounds up");
    failures += local;
    return local;
}

int test_scalar() {
    int local = 0;
    for (const float x : {0.0f, 1.5f, -100.0f}) {
        if (quantize_code(x, 0.0f) != 0) {
            std::fprintf(stderr, "FAIL zero-scale maps %f to nonzero\n",
                         static_cast<double>(x));
            ++local;
        }
    }
    if (quantize_code(3.0f, 1.0f) != 3) { ++local; std::fprintf(stderr, "FAIL code(3)\n"); }
    if (quantize_code(-7.0f, 1.0f) != -7) { ++local; std::fprintf(stderr, "FAIL code(-7)\n"); }
    if (quantize_code(100.0f, 1.0f) != kCodeMax) {
        ++local;
        std::fprintf(stderr, "FAIL code clamps high\n");
    }
    if (quantize_code(-100.0f, 1.0f) != kCodeMin) {
        ++local;
        std::fprintf(stderr, "FAIL code clamps low\n");
    }
    if (quantize_code(0.5f, 1.0f) != 0) { ++local; std::fprintf(stderr, "FAIL RNE 0.5\n"); }
    if (quantize_code(1.5f, 1.0f) != 2) { ++local; std::fprintf(stderr, "FAIL RNE 1.5\n"); }
    if (quantize_code(2.5f, 1.0f) != 2) { ++local; std::fprintf(stderr, "FAIL RNE 2.5\n"); }
    const std::uint8_t p = pack_pair(-7, 5);
    if (p != 0x59u) {
        ++local;
        std::fprintf(stderr, "FAIL pack_pair(-7,5)=0x%02x want 0x59\n", p);
    }
    if (nibble_lo(p) != -7 || nibble_hi(p) != 5) {
        ++local;
        std::fprintf(stderr, "FAIL nibble roundtrip: lo=%d hi=%d\n", nibble_lo(p),
                     nibble_hi(p));
    }
    for (unsigned n = 0; n < 16; ++n) {
        const int want = static_cast<int>(n) - ((n & 8u) ? 16 : 0);
        const std::uint8_t b = static_cast<std::uint8_t>(n | (n << 4));
        if (nibble_lo(b) != want || nibble_hi(b) != want) {
            ++local;
            std::fprintf(stderr, "FAIL nibble sweep %u: lo=%d hi=%d want=%d\n", n,
                         nibble_lo(b), nibble_hi(b), want);
            break;
        }
    }
    failures += local;
    return local;
}

int test_group() {
    int local = 0;
    {
        float vals[kGroupSize];
        for (int d = 0; d < kGroupSize; ++d) { vals[d] = static_cast<float>((d % 15) - 7); }
        const QuantizedGroup g = quantize_group(vals);
        if (g.scale_half != 0x3C00u) {
            ++local;
            std::fprintf(stderr, "FAIL absmax7 scale=0x%04x want 0x3c00\n", g.scale_half);
        }
        float back[kGroupSize];
        dequantize_group(g, back);
        for (int d = 0; d < kGroupSize; ++d) {
            if (back[d] != vals[d]) {
                ++local;
                std::fprintf(stderr, "FAIL absmax7 roundtrip d=%d: %f != %f\n", d,
                             static_cast<double>(back[d]), static_cast<double>(vals[d]));
                break;
            }
        }
    }
    {
        float vals[kGroupSize] = {};
        const QuantizedGroup g = quantize_group(vals);
        if (g.scale_half != 0x0000u) {
            ++local;
            std::fprintf(stderr, "FAIL zero group scale=0x%04x\n", g.scale_half);
        }
        for (const auto b : g.packed) {
            if (b != 0u) {
                ++local;
                std::fprintf(stderr, "FAIL zero group nonzero code\n");
                break;
            }
        }
    }
    {
        std::mt19937 rng(0x1F4u);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        double worst = 0.0;
        for (int trial = 0; trial < 200; ++trial) {
            float vals[kGroupSize];
            for (auto& v : vals) { v = dist(rng); }
            const QuantizedGroup g = quantize_group(vals);
            const float scale = half_to_float(g.scale_half);
            for (const auto b : g.packed) {
                const int lo = nibble_lo(b), hi = nibble_hi(b);
                if (lo < kCodeMin || lo > kCodeMax || hi < kCodeMin || hi > kCodeMax) {
                    ++local;
                    std::fprintf(stderr, "FAIL code out of [-7,7]\n");
                    break;
                }
            }
            float back[kGroupSize];
            dequantize_group(g, back);
            for (int d = 0; d < kGroupSize; ++d) {
                const double err = std::fabs(static_cast<double>(back[d] - vals[d]));
                if (err > worst) { worst = err; }
                if (err > static_cast<double>(scale) * 0.5 + 1e-3) {
                    ++local;
                    std::fprintf(stderr, "FAIL roundtrip bound d=%d err=%f scale=%f\n", d,
                                 err, static_cast<double>(scale));
                    break;
                }
            }
            if (local > 0) { break; }
        }
        std::fprintf(stderr, "info: worst roundtrip err over 200 groups: %f\n", worst);
    }
    failures += local;
    return local;
}

}

int main() {
    test_half_exact();
    test_scalar();
    test_group();
    if (failures == 0) { std::puts("ok"); }
    return failures == 0 ? 0 : 1;
}
