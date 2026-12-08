#include "backend/hip/mxfp4_quant.cpp"
#include "cell_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

using namespace cell;
namespace dd = starlight::ops::detail;

namespace {

__global__ void cvt_symmetry_kernel(unsigned long long* bad_sym, unsigned long long* bad_slot,
                                    unsigned long long* nan_count, unsigned long long* first_bad)
{
    const unsigned long long tid = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long nthreads = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    unsigned long long bs = 0, bl = 0, nn = 0;
    for (unsigned long long p = tid; p < (1ull << 32); p += nthreads) {
        const unsigned bits = static_cast<unsigned>(p);
        const float x = __uint_as_float(bits);
        const float nx = __uint_as_float(bits ^ 0x80000000u);
        const bool is_nan = ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0);
        const unsigned a = __builtin_amdgcn_cvt_pk_fp8_f32(x, x, 0u, false);
        const unsigned b = __builtin_amdgcn_cvt_pk_fp8_f32(nx, nx, 0u, false);
        unsigned w = __builtin_amdgcn_cvt_pk_fp8_f32(x, x, 0u, false);
        w = __builtin_amdgcn_cvt_pk_fp8_f32(x, x, w, true);
        const unsigned a0 = a & 0xffu;
        const unsigned b0 = b & 0xffu;
        const bool slots_equal = (w & 0xffu) == ((w >> 8) & 0xffu) && (w & 0xffu) == ((w >> 16) & 0xffu) &&
                                 (w & 0xffu) == ((w >> 24) & 0xffu) && ((a >> 8) & 0xffu) == a0;
        if (is_nan) {
            ++nn;
            continue;
        }
        if (b0 != (a0 ^ 0x80u)) {
            ++bs;
            if (bs == 1) { atomicMin(first_bad, p); }
        }
        if (!slots_equal) { ++bl; }
    }
    atomicAdd(bad_sym, bs);
    atomicAdd(bad_slot, bl);
    atomicAdd(nan_count, nn);
}

template <int MUT>
__device__ __forceinline__ dd::U32x4 dequant16_copy(unsigned long long packed, float wscale)
{
    dd::U32x4 r;
    if (MUT != 5 && (__float_as_uint(wscale) & 0x7f800000u) == 0x7f800000u) {
        std::uint8_t tmp[16];
        dd::pack_nvfp4_folded_16(packed, wscale, tmp);
        r = *reinterpret_cast<const dd::U32x4*>(tmp);
        return r;
    }
    unsigned t0, t1;
    dd::w4a8_pipe_lut8<0>(wscale, t0, t1);
    if constexpr (MUT == 2) { t1 += 0x00000100u; }
    unsigned outw[4];
    for (int h = 0; h < 2; ++h) {
        const unsigned w = static_cast<unsigned>(packed >> (32 * h));
        unsigned ev = w & 0x0F0F0F0Fu;
        unsigned od = (w >> 4) & 0x0F0F0F0Fu;
        if constexpr (MUT == 3) { const unsigned t = ev; ev = od; od = t; }
        unsigned be, bo;
        if constexpr (MUT == 1) {
            be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
            bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
        } else {
            be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) ^ ((ev & 0x08080808u) << 4);
            bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) ^ ((od & 0x08080808u) << 4);
        }
        outw[2 * h] = __builtin_amdgcn_perm(bo, be, 0x05010400u);
        outw[2 * h + 1] = __builtin_amdgcn_perm(bo, be, 0x07030602u);
    }
    r[0] = outw[0]; r[1] = outw[1]; r[2] = outw[2]; r[3] = outw[3];
    return r;
}

struct Case {
    unsigned long long packed;
    unsigned scale_bits;
};

template <int MODE>
__global__ void dequant_compare_kernel(const Case* cases, int n, unsigned long long* mismatches,
                                       unsigned long long* first_bad_idx)
{
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float s = __uint_as_float(cases[i].scale_bits);
    std::uint8_t ref[16];
    dd::pack_nvfp4_folded_16(cases[i].packed, s, ref);
    const dd::U32x4 refw = *reinterpret_cast<const dd::U32x4*>(ref);
    dd::U32x4 got;
    if constexpr (MODE == 0) { got = dd::w4a8_pipe_dequant16<0>(cases[i].packed, s); }
    else if constexpr (MODE == 4) { got = dequant16_copy<0>(cases[i].packed, s); }
    else { got = dequant16_copy<MODE>(cases[i].packed, s); }
    if (refw[0] != got[0] || refw[1] != got[1] || refw[2] != got[2] || refw[3] != got[3]) {
        atomicAdd(mismatches, 1ull);
        atomicMin(first_bad_idx, static_cast<unsigned long long>(i));
    }
}

__global__ void scale_decode_kernel(unsigned* mismatches)
{
    const int b = static_cast<int>(threadIdx.x);
    const float inv_divs[3] = {1.0f / 64.0f, 1.0f, 1.0f / 1024.0f};
    unsigned bad = 0;
    for (int per32 = 0; per32 < 2; ++per32) {
        for (int d = 0; d < 3; ++d) {
            std::uint8_t local[16];
            for (int i = 0; i < 16; ++i) { local[i] = 0; }
            local[0] = static_cast<std::uint8_t>(b);
            const float want = dd::decode_mxfp4_scale_at(local, 0, 0, 128, per32, inv_divs[d]);
            const float got = dd::w4a8_pipe_scale_from_byte<0>(static_cast<unsigned>(b), per32, inv_divs[d]);
            if (__float_as_uint(want) != __float_as_uint(got)) { ++bad; }
        }
    }
    atomicAdd(mismatches, bad);
}

std::vector<Case> make_scale_pattern_cases()
{
    std::vector<Case> cs;
    const unsigned tails[3] = {0x0000u, 0x5555u, 0xffffu};
    cs.reserve(3u * 65536u * 16u);
    for (unsigned t = 0; t < 3; ++t) {
        for (unsigned hi = 0; hi < 65536; ++hi) {
            const unsigned bits = (hi << 16) | tails[t];
            for (unsigned rot = 0; rot < 16; ++rot) {
                unsigned long long packed = 0;
                for (unsigned p = 0; p < 16; ++p) {
                    packed |= static_cast<unsigned long long>((p + rot) & 15u) << (4u * p);
                }
                cs.push_back({packed, bits});
            }
        }
    }
    return cs;
}

__global__ void scale_byte_cases_kernel(Case* out)
{
    const int b = blockIdx.x;
    const int m = threadIdx.x / 16;
    const int rot = threadIdx.x % 16;
    const float divs[7] = {1.0f / 64.0f, 1.0f, 1.0f / 1024.0f, -1.0f / 64.0f, 0.0f, __builtin_inff(), __builtin_nanf("")};
    const float s = (m < 7) ? dd::w4a8_pipe_scale_from_byte<0>(static_cast<unsigned>(b), 0, divs[m])
                            : dd::w4a8_pipe_scale_from_byte<0>(static_cast<unsigned>(b), 1, 1.0f);
    unsigned long long packed = 0;
    for (unsigned p = 0; p < 16; ++p) { packed |= static_cast<unsigned long long>((p + rot) & 15u) << (4u * p); }
    out[(b * 8 + m) * 16 + rot] = {packed, __float_as_uint(s)};
}

std::vector<Case> make_random_cases(int n)
{
    Rng r(0x18d0);
    std::vector<Case> cs(n);
    for (auto& c : cs) {
        const unsigned long long hi = r.next(), lo = r.next();
        c.packed = (hi << 32) ^ (lo * 0x9e3779b97f4a7c15ull);
        c.scale_bits = r.next() ^ (r.next() << 16);
    }
    return cs;
}

template <int MODE>
std::pair<unsigned long long, unsigned long long> run_compare(const std::vector<Case>& cs)
{
    Case* d = dev_upload(cs);
    unsigned long long* d_mis = nullptr;
    unsigned long long* d_first = nullptr;
    CELL_HIP(hipMalloc(&d_mis, 8));
    CELL_HIP(hipMalloc(&d_first, 8));
    unsigned long long zero = 0, ff = ~0ull;
    CELL_HIP(hipMemcpy(d_mis, &zero, 8, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d_first, &ff, 8, hipMemcpyHostToDevice));
    const int n = static_cast<int>(cs.size());
    hipLaunchKernelGGL(dequant_compare_kernel<MODE>, dim3((n + 255) / 256), dim3(256), 0, 0, d, n, d_mis, d_first);
    CELL_HIP(hipDeviceSynchronize());
    unsigned long long mis = 0, first = 0;
    CELL_HIP(hipMemcpy(&mis, d_mis, 8, hipMemcpyDeviceToHost));
    CELL_HIP(hipMemcpy(&first, d_first, 8, hipMemcpyDeviceToHost));
    dfree(d);
    dfree(d_mis);
    dfree(d_first);
    return {mis, first};
}

}

int main()
{
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::puts("no HIP device: SKIP");
        return 77;
    }

    {
        unsigned long long* d = nullptr;
        CELL_HIP(hipMalloc(&d, 32));
        unsigned long long init[4] = {0, 0, 0, ~0ull};
        CELL_HIP(hipMemcpy(d, init, 32, hipMemcpyHostToDevice));
        hipLaunchKernelGGL(cvt_symmetry_kernel, dim3(16384), dim3(256), 0, 0, d, d + 1, d + 2, d + 3);
        CELL_HIP(hipDeviceSynchronize());
        unsigned long long out[4];
        CELL_HIP(hipMemcpy(out, d, 32, hipMemcpyDeviceToHost));
        dfree(d);
        char msg[200];
        std::snprintf(msg, sizeof msg,
                      "cvt_pk_fp8_f32 sign-symmetric for ALL 2^32 non-NaN patterns (%llu violations; %llu NaN patterns skipped; first bad 0x%llx)",
                      out[0], out[2], out[3] == ~0ull ? 0ull : out[3]);
        check(out[0] == 0, msg);
        check(out[2] == 2ull * ((1ull << 23) - 1), "NaN pattern count is 2*(2^23-1) (the enumeration covered every pattern)");
        std::snprintf(msg, sizeof msg,
                      "the four byte slots of cvt(v, v) (word_sel 0 and 1) agree for ALL 2^32 non-NaN patterns (%llu violations)", out[1]);
        check(out[1] == 0, msg);
    }

    {
        unsigned* d = nullptr;
        CELL_HIP(hipMalloc(&d, 4));
        CELL_HIP(hipMemset(d, 0, 4));
        hipLaunchKernelGGL(scale_decode_kernel, dim3(1), dim3(256), 0, 0, d);
        CELL_HIP(hipDeviceSynchronize());
        unsigned bad = 0;
        CELL_HIP(hipMemcpy(&bad, d, 4, hipMemcpyDeviceToHost));
        dfree(d);
        char msg[160];
        std::snprintf(msg, sizeof msg,
                      "w4a8_pipe_scale_from_byte == decode_mxfp4_scale_at for all 256 bytes x {per16 x 3 divisors, per32} (%u mismatches)", bad);
        check(bad == 0, msg);
    }

    const std::vector<Case> pat = make_scale_pattern_cases();
    std::vector<Case> byte_cases(256u * 8u * 16u);
    {
        Case* d = nullptr;
        CELL_HIP(hipMalloc(&d, byte_cases.size() * sizeof(Case)));
        hipLaunchKernelGGL(scale_byte_cases_kernel, dim3(256), dim3(128), 0, 0, d);
        CELL_HIP(hipDeviceSynchronize());
        CELL_HIP(hipMemcpy(byte_cases.data(), d, byte_cases.size() * sizeof(Case), hipMemcpyDeviceToHost));
        dfree(d);
    }
    const std::vector<Case> rnd = make_random_cases(1 << 20);

    struct Set { const char* name; const std::vector<Case>* cs; };
    const Set sets[] = {{"3 x 65536 scale patterns x 16 rotated packed words", &pat},
                        {"256 scale bytes x {7 per16 divisors, per32} x 16 rotated packed words", &byte_cases},
                        {"2^20 random (scale, packed) draws", &rnd}};
    for (const auto& s : sets) {
        const auto r0 = run_compare<0>(*s.cs);
        char msg[200];
        std::snprintf(msg, sizeof msg, "w4a8_pipe_dequant16 == pack_nvfp4_folded_16: %s (%zu cases, %llu mismatches)", s.name,
                      s.cs->size(), r0.first);
        check(r0.first == 0, msg);
        const auto r4 = run_compare<4>(*s.cs);
        std::snprintf(msg, sizeof msg, "unmutated COPY of the dequant == incumbent: %s (%llu mismatches)", s.name, r4.first);
        check(r4.first == 0, msg);
    }
    {
        const auto m1 = run_compare<1>(pat);
        const auto m2 = run_compare<2>(pat);
        const auto m3 = run_compare<3>(pat);
        const auto m5 = run_compare<5>(pat);
        char msg[160];
        std::snprintf(msg, sizeof msg, "WITNESS mutant 1 (OR instead of XOR sign flip) is caught (%llu mismatching cases)", m1.first);
        check(m1.first > 0, msg);
        std::snprintf(msg, sizeof msg, "WITNESS mutant 2 (LUT magnitude 5 one fp8 ulp up) is caught (%llu mismatching cases)", m2.first);
        check(m2.first > 0, msg);
        std::snprintf(msg, sizeof msg, "WITNESS mutant 3 (even/odd nibble swap) is caught (%llu mismatching cases)", m3.first);
        check(m3.first > 0, msg);
        std::snprintf(msg, sizeof msg, "WITNESS mutant 4 (no non-finite-scale fallback: the NaN-product sign flips) is caught (%llu mismatching cases)", m5.first);
        check(m5.first > 0, msg);
    }
    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
