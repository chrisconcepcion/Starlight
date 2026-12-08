#include "backend/hip/q3_linear_swiglu.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail {
namespace {
namespace k19 {

enum : int { kPad16 = 1, kPfA = 2, kPfW = 4, kLut = 8, kWaves = 16, kLegA = 32 };

template <int V>
__device__ __forceinline__ void q3_probe_body(const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
                                              const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                                              std::uint16_t* __restrict__ out, int tokens) {
    constexpr bool P16 = (V & kPad16) != 0;
    constexpr bool PFA = (V & kPfA) != 0;
    constexpr bool PFW = (V & kPfW) != 0;
    constexpr bool LEGA = (V & kLegA) != 0;
    constexpr int BM = 256, BN = 64, BK = 64;
    constexpr int PAD = P16 ? 16 : 8;
    constexpr int ASTR = BK + PAD, WSTR = BK + PAD;

    __shared__ __attribute__((aligned(16))) std::uint8_t sA[BM * ASTR];
    __shared__ __attribute__((aligned(16))) std::uint8_t sGate[BN * WSTR];
    __shared__ __attribute__((aligned(16))) std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[4][2];
    F32x8 up_acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    const int a_live = tokens - t0;
    const int a_rc = a_live > 0 ? (tid < a_live ? tid : a_live - 1) : 0;
    const std::uint8_t* a_src = a_fp8 + static_cast<std::int64_t>(t0 + a_rc) * kK;
    const int la_r0 = tid >> 1, la_r1 = (tid >> 1) + 128, la_off = (tid & 1) * 32;
    const int la_c0 = a_live > 0 ? (la_r0 < a_live ? la_r0 : a_live - 1) : 0;
    const int la_c1 = a_live > 0 ? (la_r1 < a_live ? la_r1 : a_live - 1) : 0;
    const std::uint8_t* la_src0 = a_fp8 + static_cast<std::int64_t>(t0 + la_c0) * kK + la_off;
    const std::uint8_t* la_src1 = a_fp8 + static_cast<std::int64_t>(t0 + la_c1) * kK + la_off;

    const int plane = tid >> 7;
    const int wr = (tid >> 1) & 63;
    const int half = tid & 1;
    const int live_n = kIntermediate - r0;
    const int rc = live_n > 0 ? (wr < live_n ? wr : live_n - 1) : 0;
    const int out_row = r0 + rc + plane * kIntermediate;
    const std::uint8_t* w_src = codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup + half * 12;
    const std::uint8_t* s_src = scales + static_cast<std::int64_t>(out_row) * kGroups * 2;
    std::uint8_t* sW = plane ? sUp : sGate;

    U32x4 ar[4];
    unsigned c0 = 0, c1 = 0, c2 = 0, sc = 0;

    auto load_a = [&](int k0) {
        if constexpr (LEGA) {
            ar[0] = *reinterpret_cast<const U32x4*>(la_src0 + k0);
            ar[1] = *reinterpret_cast<const U32x4*>(la_src0 + k0 + 16);
            ar[2] = *reinterpret_cast<const U32x4*>(la_src1 + k0);
            ar[3] = *reinterpret_cast<const U32x4*>(la_src1 + k0 + 16);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) { ar[i] = *reinterpret_cast<const U32x4*>(a_src + k0 + 16 * i); }
        }
    };
    auto load_w = [&](int g) {
        const unsigned* p = reinterpret_cast<const unsigned*>(w_src + g * kCodeBytesPerGroup);
        c0 = p[0];
        c1 = p[1];
        c2 = p[2];
        sc = *reinterpret_cast<const unsigned short*>(s_src + g * 2);
    };
    auto stage_a = [&]() {
        if constexpr (LEGA) {
            *reinterpret_cast<U32x4*>(&sA[la_r0 * ASTR + la_off]) = ar[0];
            *reinterpret_cast<U32x4*>(&sA[la_r0 * ASTR + la_off + 16]) = ar[1];
            *reinterpret_cast<U32x4*>(&sA[la_r1 * ASTR + la_off]) = ar[2];
            *reinterpret_cast<U32x4*>(&sA[la_r1 * ASTR + la_off + 16]) = ar[3];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) { *reinterpret_cast<U32x4*>(&sA[tid * ASTR + 16 * i]) = ar[i]; }
        }
    };
    auto stage_w = [&]() {
        const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc)));
        unsigned t0l, t1l;
        q3_group_lut8(scale, t0l, t1l);
        const unsigned pk[4] = {c0 & 0xFFFFFFu, (c0 >> 24) | ((c1 & 0xFFFFu) << 8), (c1 >> 16) | ((c2 & 0xFFu) << 16), c2 >> 8};
        unsigned v[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned x = pk[p] >> (12 * h);
                const unsigned sel = (x & 7u) | (((x >> 3) & 7u) << 8) | (((x >> 6) & 7u) << 16) | (((x >> 9) & 7u) << 24);
                v[2 * p + h] = __builtin_amdgcn_perm(t1l, t0l, sel);
            }
        }
        std::uint8_t* dst = sW + wr * WSTR + half * 32;
        if constexpr (P16) {
            U32x4 lo = {v[0], v[1], v[2], v[3]};
            U32x4 hi = {v[4], v[5], v[6], v[7]};
            *reinterpret_cast<U32x4*>(dst) = lo;
            *reinterpret_cast<U32x4*>(dst + 16) = hi;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { *reinterpret_cast<unsigned*>(dst + 4 * i) = v[i]; }
        }
    };

    if constexpr (PFA) { load_a(0); }
    if constexpr (PFW) { load_w(0); }
    for (int k0 = 0; k0 < kK; k0 += BK) {
        if constexpr (!PFA) { load_a(k0); }
        if constexpr (!PFW) { load_w(k0 / kGroupK); }
        stage_a();
        stage_w();
        if constexpr (PFA) {
            if (k0 + BK < kK) { load_a(k0 + BK); }
        }
        if constexpr (PFW) {
            if (k0 + BK < kK) { load_w(k0 / kGroupK + 1); }
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[4], gf[2], uf[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* pa = &sA[(wm * 64 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg = &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu = &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], uf[j], up_acc[i][j]);
                }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] = float_to_bf16_rne(silu(g) * u);
            }
}

template <int V>
__launch_bounds__(256, 1) __global__ void q3_probe_kernel(const std::uint8_t* __restrict__ a_fp8,
                                                           const float* __restrict__ a_scales,
                                                           const std::uint8_t* __restrict__ codes,
                                                           const std::uint8_t* __restrict__ scales,
                                                           std::uint16_t* __restrict__ out, int tokens) {
    q3_probe_body<V>(a_fp8, a_scales, codes, scales, out, tokens);
}

template <int V>
__launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(192))) __global__ void q3_probe_kernel_w8(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out, int tokens) {
    q3_probe_body<V>(a_fp8, a_scales, codes, scales, out, tokens);
}

#define K19_CASE(VV)                                                                                                         \
    case VV:                                                                                                                 \
        if constexpr (true) {                                                                                                \
            hipLaunchKernelGGL((q3_probe_kernel<(VV)&15>), grid, dim3(256), 0, st, a, as, codes, scales, out, T);              \
        }                                                                                                                    \
        return true;
#define K19_CASE_L(VV)                                                                                                       \
    case VV:                                                                                                                 \
        hipLaunchKernelGGL((q3_probe_kernel<((VV)&15) | 32>), grid, dim3(256), 0, st, a, as, codes, scales, out, T);        \
        return true;
#define K19_CASE_W8(VV)                                                                                                      \
    case VV:                                                                                                                 \
        hipLaunchKernelGGL((q3_probe_kernel_w8<(VV)&15>), grid, dim3(256), 0, st, a, as, codes, scales, out, T);            \
        return true;

inline bool launch_variant(int v, const std::uint8_t* a, const float* as, const std::uint8_t* codes, const std::uint8_t* scales,
                           std::uint16_t* out, int T, hipStream_t st) {
    const dim3 grid((kIntermediate + 63) / 64, (T + 255) / 256);
    switch (v) {
        case 0:
            hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_bm256_kernel), grid, dim3(256), 0, st, a, as, codes, scales, out, T);
            return true;
            K19_CASE(8) K19_CASE(9) K19_CASE(10) K19_CASE(11) K19_CASE(12) K19_CASE(13) K19_CASE(14) K19_CASE(15)
            K19_CASE_W8(24) K19_CASE_W8(25) K19_CASE_W8(26) K19_CASE_W8(27) K19_CASE_W8(28) K19_CASE_W8(29) K19_CASE_W8(30)
            K19_CASE_W8(31)
            K19_CASE_L(40) K19_CASE_L(41) K19_CASE_L(42) K19_CASE_L(43) K19_CASE_L(44) K19_CASE_L(45) K19_CASE_L(46) K19_CASE_L(47)
        case 100:
            hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_bm256_lut_kernel<0>), grid, dim3(256), 0, st, a, as, codes, scales, out, T);
            return true;
        default: return false;
    }
}

#define K19_OCC(VV) case VV: hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, q3_probe_kernel<(VV)&15>, 256, 0); return n;
#define K19_OCC_L(VV) case VV: hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, q3_probe_kernel<((VV)&15) | 32>, 256, 0); return n;
#define K19_OCC_W8(VV) case VV: hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, q3_probe_kernel_w8<(VV)&15>, 256, 0); return n;
inline int occupancy_variant(int v) {
    int n = -1;
    switch (v) {
        case 0: hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, q3_linear_swiglu_fp8_rad_bm256_kernel, 256, 0); return n;
        K19_OCC(8) K19_OCC(9) K19_OCC(10) K19_OCC(11) K19_OCC(12) K19_OCC(13) K19_OCC(14) K19_OCC(15)
        K19_OCC_W8(24) K19_OCC_W8(25) K19_OCC_W8(26) K19_OCC_W8(27) K19_OCC_W8(28) K19_OCC_W8(29) K19_OCC_W8(30) K19_OCC_W8(31)
        K19_OCC_L(40) K19_OCC_L(41) K19_OCC_L(42) K19_OCC_L(43) K19_OCC_L(44) K19_OCC_L(45) K19_OCC_L(46) K19_OCC_L(47)
        case 100: hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, q3_linear_swiglu_fp8_rad_bm256_lut_kernel<0>, 256, 0); return n;
        default: return -1;
    }
}

}
}
}

namespace dd = starlight::ops::detail;

namespace {

std::vector<int> parse_list(const char* s, const std::vector<int>& dflt) {
    if (s == nullptr || s[0] == '\0') { return dflt; }
    std::vector<int> out;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (!cur.empty()) { out.push_back(std::atoi(cur.c_str())); }
            cur.clear();
            if (*p == '\0') { break; }
        } else {
            cur.push_back(*p);
        }
    }
    return out;
}

}

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::puts("no HIP device: SKIP");
        return 77;
    }
    const int T = std::getenv("Q3_BENCH_T") ? std::atoi(std::getenv("Q3_BENCH_T")) : 1024;
    const int reps = std::getenv("Q3_BENCH_REPS") ? std::atoi(std::getenv("Q3_BENCH_REPS")) : 20;
    const int sets = std::getenv("Q3_BENCH_SETS") ? std::atoi(std::getenv("Q3_BENCH_SETS")) : 3;
    const std::vector<int> variants = parse_list(std::getenv("Q3_BENCH_VARIANTS"), {0, 8, 9, 11, 15, 31});
    constexpr int N = dd::kN, K = dd::kK;
    Rng r(0x19a8);

    std::vector<std::uint8_t*> codes, scl;
    for (int s = 0; s < sets; ++s) {
        std::vector<std::uint8_t> c(static_cast<std::size_t>(N) * dd::kGroups * dd::kCodeBytesPerGroup);
        for (auto& b : c) { b = static_cast<std::uint8_t>(r.next()); }
        std::vector<std::uint16_t> sc(static_cast<std::size_t>(N) * dd::kGroups);
        for (auto& v : sc) {
            const float f = 0.004f + 0.05f * (static_cast<float>(r.next() & 1023) / 1023.f);
            const _Float16 h = static_cast<_Float16>(f);
            std::memcpy(&v, &h, sizeof v);
        }
        codes.push_back(dev_upload(c));
        scl.push_back(reinterpret_cast<std::uint8_t*>(dev_upload(sc)));
    }
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * K);
    for (auto& b : hx) { b = f32_to_bf16(r.pm1()); }
    std::uint16_t* dx = dev_upload(hx);
    std::uint8_t* da = nullptr;
    float* das = nullptr;
    CELL_HIP(hipMalloc(&da, static_cast<std::size_t>(T) * K));
    CELL_HIP(hipMalloc(&das, static_cast<std::size_t>(T) * 4));
    hipStream_t st = nullptr;
    CELL_HIP(hipStreamCreate(&st));
    hipLaunchKernelGGL((dd::q3_bf16_row_quant_fp8_kernel<0>), dim3(T), dim3(256), 0, st, dx, da, das, T);
    CELL_HIP(hipStreamSynchronize(st));

    std::uint16_t* out = nullptr;
    const std::size_t on = static_cast<std::size_t>(T) * dd::kIntermediate;
    CELL_HIP(hipMalloc(&out, on * 2));

    CELL_HIP(hipMemset(out, 0xA5, on * 2));
    dd::k19::launch_variant(0, da, das, codes[0], scl[0], out, T, st);
    CELL_HIP(hipStreamSynchronize(st));
    const std::vector<std::uint16_t> ref = dev_download(out, on);

    for (int i = 0; i < 300; ++i) { dd::k19::launch_variant(0, da, das, codes[i % sets], scl[i % sets], out, T, st); }
    CELL_HIP(hipStreamSynchronize(st));

    const double flops = 2.0 * N * K * T;
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    const int rounds = std::getenv("Q3_BENCH_ROUNDS") ? std::atoi(std::getenv("Q3_BENCH_ROUNDS")) : 7;
    std::vector<int> live;
    std::vector<std::size_t> ndiff;
    for (int v : variants) {
        CELL_HIP(hipMemset(out, 0xA5, on * 2));
        if (!dd::k19::launch_variant(v, da, das, codes[0], scl[0], out, T, st)) {
            std::printf("[q3] variant %d: no such variant\n", v);
            continue;
        }
        CELL_HIP(hipStreamSynchronize(st));
        ndiff.push_back(diff_count(ref, dev_download(out, on)));
        live.push_back(v);
        for (int i = 0; i < 3; ++i) { dd::k19::launch_variant(v, da, das, codes[i % sets], scl[i % sets], out, T, st); }
        CELL_HIP(hipStreamSynchronize(st));
    }
    std::vector<std::vector<float>> times(live.size());
    for (int round = 0; round < rounds; ++round) {
        for (std::size_t vi = 0; vi < live.size(); ++vi) {
            CELL_HIP(hipEventRecord(e0, st));
            for (int i = 0; i < reps; ++i) { dd::k19::launch_variant(live[vi], da, das, codes[i % sets], scl[i % sets], out, T, st); }
            CELL_HIP(hipEventRecord(e1, st));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0.f;
            CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            times[vi].push_back(ms / reps);
        }
    }
    double base_med = 0.0, base_min = 0.0;
    for (std::size_t vi = 0; vi < live.size(); ++vi) {
        auto& t = times[vi];
        std::sort(t.begin(), t.end());
        const double med = t[t.size() / 2], mn = t[0];
        if (live[vi] == 0 && base_med == 0.0) { base_med = med; base_min = mn; }
        char ratio[96] = "";
        if (base_med > 0.0 && live[vi] != 0) {
            std::snprintf(ratio, sizeof ratio, "  x%.3f (med)  x%.3f (min)", base_med / med, base_min / mn);
        }
        std::printf("[q3] T=%-4d variant=%-3d occ=%d blk/mp: min %.4f med %.4f ms  %6.1f TF/s%s   %s\n", T, live[vi],
                    dd::k19::occupancy_variant(live[vi]), mn, med, flops / (med * 1e-3) / 1e12, ratio,
                    ndiff[vi] == 0 ? "bitexact" : ("DIFF " + std::to_string(ndiff[vi]) + " elems").c_str());
    }
    return 0;
}
