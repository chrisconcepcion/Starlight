#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>

namespace {
using starlight::ops::detail::q3_decode_one;
using starlight::ops::detail::q3_sign_extend3;

double e4m3_dec(std::uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if ((b & 0x7F) == 0x7F) return std::nan("");
    double v = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(double(8 + m), e - 10);
    return (b & 0x80) ? -v : v;
}
const std::uint8_t kQ3CodeE4M3[8] = {
    0x00, 0x38, 0x40, 0x44, 0xC8, 0xC4, 0xC0, 0xB8,
};

inline std::uint32_t unpack_e0_4(const std::uint8_t* codes24, int first_code) {
    const int w = int(codes24[0]) | (int(codes24[1]) << 8) | (int(codes24[2]) << 16);
    std::uint32_t out = 0;
    for (int q = 0; q < 4; ++q) {
        const int v = (w >> (3 * (first_code + q))) & 7;
        out |= std::uint32_t(kQ3CodeE4M3[v]) << (8 * q);
    }
    return out;
}
}

int main() {
    int bad = 0;
    for (int v = 0; v < 8; ++v) {
        const double want = (v ^ 4) - 4;
        const double got = e4m3_dec(kQ3CodeE4M3[v]);
        if (got != want) { ++bad; std::printf("  LUT v=%d got %f want %f\n", v, got, want); }
    }
    std::printf("  [%s] q3 LUT8 == (v^4)-4 TRUE sign-extend law for all 8 codes (NOT the q4/q5 offset-bias pattern — A6-281 trap)\n",
                bad ? "FAIL" : "PASS");
    long long checked = 0, mism = 0;
    std::uint8_t c[3];
    for (long long p = 0; p < (1LL << 24); ++p) {
        c[0] = std::uint8_t(p & 0xFF); c[1] = std::uint8_t((p >> 8) & 0xFF); c[2] = std::uint8_t(p >> 16);
        const std::uint32_t e0 = unpack_e0_4(c, 0);
        const std::uint32_t e1 = unpack_e0_4(c, 4);
        for (int i = 0; i < 4; ++i) {
            const double got = e4m3_dec(std::uint8_t((e0 >> (8 * i)) & 0xFF));
            const double ref = q3_decode_one(c, i, 1.0f);
            ++checked;
            if (got != ref) { ++mism; if (mism < 4) std::printf("  MISMATCH p=%llx i=%d got %f ref %f\n", (unsigned long long)p, i, got, ref); }
        }
        for (int i = 0; i < 4; ++i) {
            const double got = e4m3_dec(std::uint8_t((e1 >> (8 * i)) & 0xFF));
            const double ref = q3_decode_one(c, 4 + i, 1.0f);
            ++checked;
            if (got != ref) { ++mism; if (mism < 4) std::printf("  MISMATCH p=%llx i=%d got %f ref %f\n", (unsigned long long)p, i, 4 + i, got, ref); }
        }
    }
    std::printf("  [%s] exhaustive codes24 unpack == q3_decode_one: %lld/%lld value-equal over ALL 2^24 packs x 8 positions (values exact in e4m3: |v|<=4)\n",
                mism ? "FAIL" : "PASS", checked - mism, checked);
    {
        const std::uint8_t wrong[8] = {0xC8, 0xC4, 0xC0, 0xB8, 0x00, 0x38, 0x40, 0x44};
        long long diff = 0;
        for (long long p = 0; p < 100000; ++p) {
            c[0] = std::uint8_t(p & 0xFF); c[1] = std::uint8_t((p >> 8) & 0xFF); c[2] = std::uint8_t(p >> 16);
            for (int i = 0; i < 8; ++i) {
                const int w = int(c[0]) | (int(c[1]) << 8) | (int(c[2]) << 16);
                const int v = (w >> (3 * i)) & 7;
                if (e4m3_dec(wrong[v]) != e4m3_dec(kQ3CodeE4M3[v])) { ++diff; break; }
            }
            if (diff && p > 50000) break;
        }
        std::printf("  [%s] can-fail: offset-bias paste onto q3 diverges (first-of-100k scan hit %lld rows) — a wrong-grammar table CANNOT pass silently\n",
                    diff ? "PASS" : "FAIL", diff);
    }
    std::printf("%s 282_GATE1_Q3_UNPACK (%lld mismatches of %lld)\n", (bad || mism) ? "FAIL" : "OK", mism, checked);
    return (bad || mism) ? 1 : 0;
}
