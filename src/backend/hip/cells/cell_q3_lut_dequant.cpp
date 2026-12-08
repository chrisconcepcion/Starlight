#define STARLIGHT_Q3_LUT_MUTANTS 1
#include "backend/hip/q3_linear_swiglu.cpp"
#include "cell_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace cell;
namespace dd = starlight::ops::detail;

namespace {

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

constexpr std::uint16_t kEdgeScales[16] = {0x2800, 0x2C00, 0x3C00, 0x0001, 0x03FF, 0x0400, 0x0000, 0x8000,
                                           0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x7C01, 0x5640};

template <int Mut>
__global__ void lut_group_kernel(int mode, const std::uint8_t* groups, const std::uint16_t* sbits, unsigned long long n,
                                 unsigned long long* mismatches, unsigned long long* first_bad) {
    const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    std::uint8_t g[24];
    unsigned scale_bits;
    if (mode == 0) {
        for (int b = 0; b < 24; ++b) { g[b] = groups[i * 24 + b]; }
        scale_bits = sbits[i];
    } else if (mode == 1) {
        const unsigned pos = static_cast<unsigned>(i >> 24);
        const unsigned v = static_cast<unsigned>(i & 0xFFFFFFull);
        std::uint64_t h = mix64(i);
        for (int b = 0; b < 24; ++b) {
            if ((b & 7) == 7) { h = mix64(h); }
            g[b] = static_cast<std::uint8_t>(h >> (8 * (b & 7)));
        }
        g[3 * pos + 0] = static_cast<std::uint8_t>(v);
        g[3 * pos + 1] = static_cast<std::uint8_t>(v >> 8);
        g[3 * pos + 2] = static_cast<std::uint8_t>(v >> 16);
        scale_bits = kEdgeScales[(v + pos) & 15];
    } else {
        const unsigned s = static_cast<unsigned>(i >> 3);
        const unsigned rot = static_cast<unsigned>(i & 7);
        for (int b = 0; b < 24; ++b) { g[b] = 0; }
        for (int e = 0; e < 64; ++e) {
            const unsigned code = (static_cast<unsigned>(e) + rot) & 7u;
            const int bit = (e >> 3) * 24 + (e & 7) * 3;
            for (int k = 0; k < 3; ++k) {
                if ((code >> k) & 1u) { g[(bit + k) >> 3] |= static_cast<std::uint8_t>(1u << ((bit + k) & 7)); }
            }
        }
        scale_bits = s;
    }
    const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(scale_bits)));
    unsigned long long bad = 0;
    for (int h = 0; h < 2; ++h) {
        unsigned c[3];
        for (int w = 0; w < 3; ++w) {
            c[w] = static_cast<unsigned>(g[12 * h + 4 * w]) | (static_cast<unsigned>(g[12 * h + 4 * w + 1]) << 8) |
                   (static_cast<unsigned>(g[12 * h + 4 * w + 2]) << 16) | (static_cast<unsigned>(g[12 * h + 4 * w + 3]) << 24);
        }
        unsigned v[8];
        dd::q3_lut_dequant32<Mut>(c[0], c[1], c[2], scale_bits, v);
        for (int d = 0; d < 8; ++d) {
            for (int j = 0; j < 4; ++j) {
                const int e = 32 * h + 4 * d + j;
                const unsigned got = (v[d] >> (8 * j)) & 0xffu;
                const unsigned want = dd::q3_float_to_fp8(dd::q3_decode_one(g, e, scale));
                bad += (got != want) ? 1u : 0u;
            }
        }
    }
    if (bad != 0) {
        atomicAdd(mismatches, bad);
        atomicMin(first_bad, i);
    }
}

struct Outcome {
    unsigned long long groups = 0, mismatches = 0, first_bad = ~0ull;
};

template <int Mut>
Outcome run_mode(int mode, const std::vector<std::uint8_t>& groups, const std::vector<std::uint16_t>& sbits, unsigned long long n) {
    std::uint8_t* d_g = nullptr;
    std::uint16_t* d_s = nullptr;
    if (mode == 0) {
        d_g = dev_upload(groups);
        d_s = dev_upload(sbits);
    }
    unsigned long long* d_cnt = nullptr;
    CELL_HIP(hipMalloc(&d_cnt, 16));
    unsigned long long init[2] = {0ull, ~0ull};
    CELL_HIP(hipMemcpy(d_cnt, init, 16, hipMemcpyHostToDevice));
    const unsigned long long block = 256;
    const unsigned long long grid = (n + block - 1) / block;
    hipLaunchKernelGGL((lut_group_kernel<Mut>), dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(block)), 0, nullptr, mode, d_g, d_s,
                       n, d_cnt, d_cnt + 1);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    unsigned long long out[2];
    CELL_HIP(hipMemcpy(out, d_cnt, 16, hipMemcpyDeviceToHost));
    dfree(d_cnt);
    dfree(d_g);
    dfree(d_s);
    return Outcome{n, out[0], out[1]};
}

}

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::puts("no HIP device: SKIP");
        return 77;
    }
    char msg[320];

    std::vector<std::uint8_t> groups;
    std::vector<std::uint16_t> sbits;
    {
        Rng r(0x19dec0de);
        const std::size_t n = 65536u * 24u;
        groups.resize(n * 24);
        sbits.resize(n);
        for (auto& b : groups) { b = static_cast<std::uint8_t>(r.next()); }
        for (std::size_t i = 0; i < n; ++i) { sbits[i] = static_cast<std::uint16_t>(i / 24); }
    }
    const unsigned long long n1 = 65536ull * 24ull;
    const std::vector<std::uint8_t> none8;
    const std::vector<std::uint16_t> none16;

    const Outcome t1 = run_mode<0>(0, groups, sbits, n1);
    std::snprintf(msg, sizeof msg, "T1 every fp16 scale pattern (65,536) x 24 random groups: %llu groups, %llu bytes, %llu mismatches",
                  t1.groups, t1.groups * 64ull, t1.mismatches);
    check(t1.mismatches == 0, msg);

    const Outcome t2 = run_mode<0>(2, none8, none16, 65536ull * 8ull);
    std::snprintf(msg, sizeof msg, "T2 every fp16 scale pattern x all 8 code rotations (every scale meets every code at every position): %llu groups, %llu bytes, %llu mismatches",
                  t2.groups, t2.groups * 64ull, t2.mismatches);
    check(t2.mismatches == 0, msg);

    const Outcome t3 = run_mode<0>(1, none8, none16, 8ull << 24);
    std::snprintf(msg, sizeof msg, "T3 every 24-bit pack value at each of the 8 pack positions (16 edge scales): %llu groups, %llu bytes, %llu mismatches",
                  t3.groups, t3.groups * 64ull, t3.mismatches);
    check(t3.mismatches == 0, msg);

    const Outcome m1 = run_mode<1>(0, groups, sbits, n1);
    const Outcome m2 = run_mode<2>(0, groups, sbits, n1);
    const Outcome m3 = run_mode<3>(0, groups, sbits, n1);
    const Outcome m6 = run_mode<6>(0, groups, sbits, n1);
    std::snprintf(msg, sizeof msg, "WITNESS mutant M1 (one table entry an fp8 step off) is caught (%llu mismatching bytes)", m1.mismatches);
    check(m1.mismatches > 0, msg);
    std::snprintf(msg, sizeof msg, "WITNESS mutant M2 (table halves swapped: sign extension wrong) is caught (%llu mismatching bytes)", m2.mismatches);
    check(m2.mismatches > 0, msg);
    std::snprintf(msg, sizeof msg, "WITNESS mutant M3 (pack 2 assembled with the wrong shift) is caught (%llu mismatching bytes)", m3.mismatches);
    check(m3.mismatches > 0, msg);
    std::snprintf(msg, sizeof msg, "WITNESS mutant M6 (fourth selector byte on the third) is caught (%llu mismatching bytes)", m6.mismatches);
    check(m6.mismatches > 0, msg);
    const Outcome m3x = run_mode<3>(1, none8, none16, 8ull << 24);
    std::snprintf(msg, sizeof msg, "WITNESS the pack-exhaustive mode catches M3 too (%llu mismatching bytes)", m3x.mismatches);
    check(m3x.mismatches > 0, msg);
    const Outcome m2r = run_mode<2>(2, none8, none16, 65536ull * 8ull);
    std::snprintf(msg, sizeof msg, "WITNESS the scale x rotation mode catches M2 too (%llu mismatching bytes)", m2r.mismatches);
    check(m2r.mismatches > 0, msg);

    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
