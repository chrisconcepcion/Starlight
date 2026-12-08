#include "ops/linear/q2/q2_rowsplit_gemm_mma.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include <cstdio>
#include <cstdlib>
using namespace starlight::ops::detail;
int main() {
#ifndef __CUDA_ARCH__
    std::uint8_t codes[16];
    unsigned seed = 20260913; int checks = 0, fails = 0;
    for (int b = 0; b < 256; ++b) {
        for (int i = 0; i < 16; ++i) codes[i] = (i == 0) ? (std::uint8_t)b : 0;
        for (int sub = 0; sub < 4; ++sub) {
            int i0 = sub;
            float s = 1.0f;
            float a = q2_decode_one(codes, i0, s), e = a; (void)e;
            int L = i0 / 2, which = i0 % 2;
            float w0, w1;
            Q2MmaDecodeAtomHostTwin::decode_pair(codes, 0x3c00 , 0, L, w0, w1);
            float got = which == 0 ? w0 : w1;
            ++checks; if (got != a) { if (++fails < 4) printf("FAIL b=%d sub=%d i=%d got=%f want=%f\n", b, sub, i0, got, a); }
        }
    }
    for (int t = 0; t < 5000; ++t) {
        for (int i = 0; i < 16; ++i) codes[i] = (std::uint8_t)(rand_r(&seed) & 0xFF);
        std::uint16_t su = (std::uint16_t)(rand_r(&seed) % 0x7BFF);
        if (su == 0) su = 0x3c00;
        float s = __half2float(__ushort_as_half(su));
        for (int L = 0; L < 32; ++L) {
            float w0, w1;
            Q2MmaDecodeAtomHostTwin::decode_pair(codes, su, 0, L, w0, w1);
            float d0 = q2_decode_one(codes, 2 * L, s), d1 = q2_decode_one(codes, 2 * L + 1, s);
            checks += 2;
            if (w0 != d0 || w1 != d1) { if (++fails < 8) printf("FAIL t=%d L=%d w0=%f d0=%f w1=%f d1=%f\n", t, L, w0, d0, w1, d1); }
        }
    }
    printf("EQUIV-SMOKE checks=%d fails=%d -> %s\n", checks, fails, fails ? "RED" : "GREEN");
    return fails;
#else
    return 0;
#endif
}
