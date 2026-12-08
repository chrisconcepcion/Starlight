#include "backend/hip/mxfp4_quant.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;
namespace dd = starlight::ops::detail;

namespace starlight::ops::detail {
template <int P, int WPE>
__launch_bounds__(256)
__global__ void __attribute__((amdgpu_waves_per_eu(WPE))) w4a8_probe_kernel(
    const std::uint8_t* __restrict__ a_frag, const float* __restrict__ a_scales, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out0, int N, int K, int tokens,
    float inv_weight_divisor)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    constexpr int LBK = 64;
    constexpr int PAD = 16;
    constexpr int WSTR = LBK + PAD;
    constexpr int NS = LBK / 16;
    __shared__ std::uint8_t sW[BN * WSTR];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    F32x8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
    const int ksteps = K / 16;
    const int mtiles = (tokens + 15) >> 4;
    const std::uint8_t* abase[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mt = (t0 >> 4) + wm * 4 + i;
        mt = mt < mtiles - 1 ? mt : mtiles - 1;
        abase[i] = a_frag + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(mt * ksteps * 256));
    }
    const unsigned aoff = static_cast<unsigned>(lane) * 8u;
    const int live_n = N - n0;
    const int w_r = tid >> 2;
    const int w_rc = live_n > 0 ? (w_r < live_n ? w_r : live_n - 1) : 0;
    const int w_n = n0 + w_rc;
    const int w_g = tid & 3;
    const std::uint8_t* w_src = codes + (static_cast<std::int64_t>(w_n) * K) / 2 + (tid & 3) * 8;
    unsigned long long wp, wp_n = 0;
    unsigned sb, sb_n = 0;
    auto load_w_to = [&](unsigned long long& dw, unsigned& ds, int k0) {
        dw = *reinterpret_cast<const unsigned long long*>(w_src + (k0 >> 1));
        const int group16 = (k0 >> 4) + w_g;
        const std::int64_t so = nvfp4_scale_offset(w_n, group16, K / 64);
        ds = static_cast<unsigned>(scales[so]);
    };
    auto load_w = [&](int k0) { load_w_to(wp, sb, k0); };
    Fp8x8 af_c[4][NS];
    if constexpr ((P & 1) != 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int st = 0; st < NS; ++st)
                af_c[i][st] = *reinterpret_cast<const Fp8x8*>(abase[i] + (aoff + static_cast<unsigned>(st) * 256u));
    }
    load_w(0);
    if constexpr ((P & 32) != 0) {
        if (LBK < K) { load_w_to(wp_n, sb_n, LBK); }
    }
    for (int k0 = 0; k0 < K; k0 += LBK) {
        Fp8x8 af[4][NS];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int st = 0; st < NS; ++st) {
                if constexpr ((P & 1) != 0) {
                    af[i][st] = af_c[i][st];
                } else {
                    af[i][st] = *reinterpret_cast<const Fp8x8*>(
                        abase[i] + (aoff + static_cast<unsigned>(k0) * 16u + static_cast<unsigned>(st) * 256u));
                }
            }
        if constexpr ((P & 2) != 0) {
            U32x4 raw;
            raw[0] = static_cast<std::uint32_t>(wp);
            raw[1] = static_cast<std::uint32_t>(wp >> 32);
            raw[2] = raw[0] ^ sb;
            raw[3] = raw[1];
            *reinterpret_cast<U32x4*>(&sW[w_r * WSTR + (tid & 3) * 16]) = raw;
        } else {
            const float wscale = w4a8_pipe_scale_from_byte<0>(sb, 0, inv_weight_divisor);
            *reinterpret_cast<U32x4*>(&sW[w_r * WSTR + (tid & 3) * 16]) = w4a8_pipe_dequant16<0>(wp, wscale);
        }
        if constexpr ((P & 32) != 0) {
            wp = wp_n;
            sb = sb_n;
            if (k0 + 2 * LBK < K) { load_w_to(wp_n, sb_n, k0 + 2 * LBK); }
        } else if constexpr ((P & 4) == 0) {
            if (k0 + LBK < K) { load_w(k0 + LBK); }
        }
        if constexpr ((P & 8) == 0) { w4a8_lds_only_barrier(); }
#pragma unroll
        for (int st = 0; st < NS; ++st) {
            const int kk = st * 16 + kb8;
            Fp8x8 wf[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if constexpr ((P & 16) != 0) {
                        const int x = af[i][st][0] ^ wf[j][0] ^ af[i][st][1] ^ wf[j][1];
                        acc[i][j][st] += static_cast<float>(x);
                    } else {
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][st], wf[j], acc[i][j]);
                    }
                }
#endif
        }
        if constexpr ((P & 8) == 0) { w4a8_lds_only_barrier(); }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(acc[i][j][e] * a_scales[out_t]);
            }
}
template <int P, int WPE = 1>
void w4a8_probe_launch(const std::uint8_t* frag, const float* as, const std::uint8_t* codes, const std::uint8_t* scales,
                       std::uint16_t* o0, int N, int K, int T, float inv_div, hipStream_t st) {
    hipLaunchKernelGGL((w4a8_probe_kernel<P, WPE>), dim3((N + 63) / 64, (T + 255) / 256), dim3(256), 0, st, frag, as, codes, scales, o0, N,
                       K, T, inv_div);
}
}

namespace starlight::ops::detail {
template <int ACCS>
__launch_bounds__(256)
__global__ void wmma_peak_kernel(float* out, int iters, int seed) {
    F32x8 acc[ACCS];
#pragma unroll
    for (int i = 0; i < ACCS; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;
    Fp8x8 a, b;
    a[0] = seed + threadIdx.x; a[1] = seed ^ threadIdx.x;
    b[0] = seed * 3 + threadIdx.x; b[1] = seed ^ (threadIdx.x << 3);
    for (int it = 0; it < iters; ++it) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
        for (int i = 0; i < ACCS; ++i) acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[i]);
#endif
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < ACCS; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum += acc[i][e];
    if (sum == 1.2345f) { out[0] = sum; }
}
}
static void wmma_peak_report() {
    float* d = nullptr;
    CELL_HIP(hipMalloc(&d, 64));
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    for (int ctas_per_cu : {1, 2, 3}) {
        for (int accs : {4, 8}) {
            const int iters = 20000;
            const int grid = 64 * ctas_per_cu;
            for (int rep = 0; rep < 3; ++rep) {
                CELL_HIP(hipEventRecord(e0, nullptr));
                if (accs == 4) { hipLaunchKernelGGL((dd::wmma_peak_kernel<4>), dim3(grid), dim3(256), 0, nullptr, d, iters, 7); }
                else { hipLaunchKernelGGL((dd::wmma_peak_kernel<8>), dim3(grid), dim3(256), 0, nullptr, d, iters, 7); }
                CELL_HIP(hipEventRecord(e1, nullptr));
                CELL_HIP(hipEventSynchronize(e1));
                float ms = 0.f;
                CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                const double flops = 2.0 * 16 * 16 * 16 * accs * static_cast<double>(iters) * grid * 8 ;
                if (rep == 2) { std::printf("[peak] ctas/cu=%d accs/wave=%d: %.3f ms  %.1f TF/s (fp8 WMMA, registers only)\n", ctas_per_cu, accs, ms, flops / (ms * 1e-3) / 1e12); }
            }
        }
    }
}

namespace starlight::ops::detail {
template <int ACCS>
__launch_bounds__(256)
__global__ void wmma_peak_bf16_kernel(float* out, int iters, int seed) {
    F32x8 acc[ACCS];
#pragma unroll
    for (int i = 0; i < ACCS; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;
    Bf16x8 a, b;
#pragma unroll
    for (int e = 0; e < 8; ++e) { a[e] = static_cast<std::uint16_t>(0x3f00 + ((seed + threadIdx.x + e) & 0x3f)); b[e] = static_cast<std::uint16_t>(0x3f00 + ((seed * 3 + threadIdx.x * 5 + e) & 0x3f)); }
    for (int it = 0; it < iters; ++it) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
        for (int i = 0; i < ACCS; ++i) acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[i]);
#endif
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < ACCS; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum += acc[i][e];
    if (sum == 1.2345f) { out[0] = sum; }
}
}
static void wmma_peak_bf16_report() {
    float* d = nullptr;
    CELL_HIP(hipMalloc(&d, 64));
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    for (int ctas_per_cu : {1, 2, 3}) {
        for (int accs : {8}) {
            const int iters = 20000;
            const int grid = 64 * ctas_per_cu;
            for (int rep = 0; rep < 3; ++rep) {
                CELL_HIP(hipEventRecord(e0, nullptr));
                hipLaunchKernelGGL((dd::wmma_peak_bf16_kernel<8>), dim3(grid), dim3(256), 0, nullptr, d, iters, 7);
                CELL_HIP(hipEventRecord(e1, nullptr));
                CELL_HIP(hipEventSynchronize(e1));
                float ms = 0.f;
                CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                const double flops = 2.0 * 16 * 16 * 16 * accs * static_cast<double>(iters) * grid * 8;
                if (rep == 2) { std::printf("[peak] bf16 ctas/cu=%d accs/wave=%d: %.3f ms  %.1f TF/s (bf16 WMMA, registers only)\n", ctas_per_cu, accs, ms, flops / (ms * 1e-3) / 1e12); }
            }
        }
    }
}

namespace {

using EK = dd::Mxfp4Fp8EpilogueKind;

struct Fixture {
    int N, K, sets;
    std::vector<std::uint8_t*> codes, scales;
    std::uint16_t* x = nullptr;
};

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

bool name_selected(const char* list, const char* name) {
    if (list == nullptr || list[0] == '\0') { return true; }
    const std::string l = std::string(",") + list + ",";
    return l.find(std::string(",") + name + ",") != std::string::npos;
}

template <EK E>
void launch_gemm(int arm, const std::uint8_t* a, const std::uint8_t* frag, const float* as, const std::uint8_t* codes,
                 const std::uint8_t* scales, std::uint16_t* o0, std::uint16_t* o1, std::uint16_t* o2, std::uint16_t* o3, int N,
                 int K, int T, float inv_div, hipStream_t st) {
    if (arm >= 8) {
        const int pp = (arm - 8) & 63;
        const int wc = (arm - 8) >> 6;
#define W4A8_PROBE_CASE(PP) case PP: \
            if (wc == 0) { dd::w4a8_probe_launch<PP, 1>(frag, as, codes, scales, o0, N, K, T, inv_div, st); } \
            else if (wc == 1) { dd::w4a8_probe_launch<PP, 12>(frag, as, codes, scales, o0, N, K, T, inv_div, st); } \
            else if (wc == 2) { dd::w4a8_probe_launch<PP, 8>(frag, as, codes, scales, o0, N, K, T, inv_div, st); } \
            else { dd::w4a8_probe_launch<PP, 10>(frag, as, codes, scales, o0, N, K, T, inv_div, st); } break;
        switch (pp) {
            W4A8_PROBE_CASE(0) W4A8_PROBE_CASE(1) W4A8_PROBE_CASE(2) W4A8_PROBE_CASE(3) W4A8_PROBE_CASE(4) W4A8_PROBE_CASE(7)
            W4A8_PROBE_CASE(8) W4A8_PROBE_CASE(15) W4A8_PROBE_CASE(16) W4A8_PROBE_CASE(32) W4A8_PROBE_CASE(33) W4A8_PROBE_CASE(34)
            W4A8_PROBE_CASE(35)
#undef W4A8_PROBE_CASE
            default: break;
        }
    } else if (arm == 2) {
        dd::launch_mxfp4_fp8_bm256_atiled_pipe<E, 64>(frag, as, codes, scales, o0, o1, o2, o3, N, K, T, inv_div, 0, st);
    } else if (arm == 3) {
        dd::launch_mxfp4_fp8_bm256_atiled_pipe<E, 128>(frag, as, codes, scales, o0, o1, o2, o3, N, K, T, inv_div, 0, st);
    } else if (arm != 0) {
        dd::launch_mxfp4_fp8_bm256_pipe<E>(a, as, codes, scales, o0, o1, o2, o3, N, K, T, inv_div, 0, st);
    } else {
        hipLaunchKernelGGL((dd::mxfp4_fp8_wmma_rad_bm256_kernel<E>), dim3((N + 63) / 64, (T + 255) / 256), dim3(256), 0, st,
                           a, as, codes, scales, o0, o1, o2, o3, N, K, T, inv_div, 0);
    }
}

template <EK E>
void run_shape(const char* name, int N, int K, int T, const std::vector<int>& variants, int reps, int sets) {
    Rng r(0x18a8 + N + K);
    const std::size_t scale_bytes = static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
    Fixture f{N, K, sets, {}, {}, nullptr};
    for (int s = 0; s < sets; ++s) {
        std::vector<std::uint8_t> c(static_cast<std::size_t>(N) * (K / 2));
        for (auto& b : c) { b = static_cast<std::uint8_t>(r.next()); }
        std::vector<std::uint8_t> sc(scale_bytes);
        for (auto& b : sc) { b = static_cast<std::uint8_t>(0x30 + (r.next() % 0x19)); }
        f.codes.push_back(dev_upload(c));
        f.scales.push_back(dev_upload(sc));
    }
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * K);
    for (auto& b : hx) { b = f32_to_bf16(r.pm1()); }
    f.x = dev_upload(hx);
    const float inv_div = 1.0f / 64.0f;

    hipStream_t st = nullptr;
    CELL_HIP(hipStreamCreate(&st));
    dd::mxfp4_fp8_ensure_act_scratch(static_cast<std::size_t>(T) * K, static_cast<std::size_t>(T) * 4);
    auto& scratch = dd::mxfp4_fp8_act_scratch();
    dd::mxfp4_bf16_row_quant_fp8_launch(f.x, scratch.a, scratch.scales, T, K, st);
    CELL_HIP(hipStreamSynchronize(st));
    dd::mxfp4_fp8_ensure_frag_scratch(static_cast<std::size_t>((T + 15) / 16) * static_cast<std::size_t>(K / 16) * 256u);
    const std::uint8_t* frag = dd::mxfp4_fp8_frag_scratch().frag;
    dd::mxfp4_fp8_pack_a_fragments_launch(scratch.a, dd::mxfp4_fp8_frag_scratch().frag, T, K, st);
    CELL_HIP(hipStreamSynchronize(st));

    std::uint16_t *o0 = nullptr, *o1 = nullptr, *o2 = nullptr, *o3 = nullptr;
    std::size_t n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if constexpr (E == EK::AttnInput) {
        n0 = static_cast<std::size_t>(T) * 6144; n1 = static_cast<std::size_t>(T) * 6144;
        n2 = static_cast<std::size_t>(T) * 1024; n3 = static_cast<std::size_t>(T) * 1024;
    } else if constexpr (E == EK::GdnInput) {
        n0 = static_cast<std::size_t>(T) * 10240; n1 = static_cast<std::size_t>(T) * 6144;
    } else {
        n0 = static_cast<std::size_t>(T) * N;
    }
    CELL_HIP(hipMalloc(&o0, n0 * 2));
    if (n1) { CELL_HIP(hipMalloc(&o1, n1 * 2)); }
    if (n2) { CELL_HIP(hipMalloc(&o2, n2 * 2)); }
    if (n3) { CELL_HIP(hipMalloc(&o3, n3 * 2)); }
    std::vector<std::uint16_t> resid(n0);
    for (auto& b : resid) { b = f32_to_bf16(r.pm1()); }
    auto reset_outputs = [&] {
        if constexpr (E == EK::AddResidual) {
            CELL_HIP(hipMemcpy(o0, resid.data(), n0 * 2, hipMemcpyHostToDevice));
        } else {
            CELL_HIP(hipMemset(o0, 0xA5, n0 * 2));
            if (o1) { CELL_HIP(hipMemset(o1, 0xA5, n1 * 2)); }
            if (o2) { CELL_HIP(hipMemset(o2, 0xA5, n2 * 2)); }
            if (o3) { CELL_HIP(hipMemset(o3, 0xA5, n3 * 2)); }
        }
    };
    auto download_all = [&]() {
        std::vector<std::uint16_t> all = dev_download(o0, n0);
        if (o1) { auto v = dev_download(o1, n1); all.insert(all.end(), v.begin(), v.end()); }
        if (o2) { auto v = dev_download(o2, n2); all.insert(all.end(), v.begin(), v.end()); }
        if (o3) { auto v = dev_download(o3, n3); all.insert(all.end(), v.begin(), v.end()); }
        return all;
    };

    reset_outputs();
    launch_gemm<E>(0, scratch.a, frag, scratch.scales, f.codes[0], f.scales[0], o0, o1, o2, o3, N, K, T, inv_div, st);
    CELL_HIP(hipStreamSynchronize(st));
    const std::vector<std::uint16_t> ref = download_all();

    static bool warmed = false;
    if (!warmed) {
        warmed = true;
        for (int i = 0; i < 400; ++i) {
            launch_gemm<E>(0, scratch.a, frag, scratch.scales, f.codes[i % sets], f.scales[i % sets], o0, o1, o2, o3, N, K, T,
                           inv_div, st);
        }
        CELL_HIP(hipStreamSynchronize(st));
    }

    const double flops = 2.0 * N * K * T;
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    std::vector<std::size_t> ndiff(variants.size(), 0);
    for (std::size_t vi = 0; vi < variants.size(); ++vi) {
        reset_outputs();
        launch_gemm<E>(variants[vi], scratch.a, frag, scratch.scales, f.codes[0], f.scales[0], o0, o1, o2, o3, N, K, T, inv_div, st);
        CELL_HIP(hipStreamSynchronize(st));
        ndiff[vi] = diff_count(ref, download_all());
        for (int i = 0; i < 3; ++i) {
            launch_gemm<E>(variants[vi], scratch.a, frag, scratch.scales, f.codes[i % sets], f.scales[i % sets], o0, o1, o2, o3, N, K,
                           T, inv_div, st);
        }
        CELL_HIP(hipStreamSynchronize(st));
    }
    const int rounds = std::getenv("W4A8_BENCH_ROUNDS") ? std::atoi(std::getenv("W4A8_BENCH_ROUNDS")) : 7;
    std::vector<std::vector<float>> trials(variants.size());
    for (int round = 0; round < rounds; ++round) {
        for (std::size_t vi = 0; vi < variants.size(); ++vi) {
            CELL_HIP(hipEventRecord(e0, st));
            for (int i = 0; i < reps; ++i) {
                launch_gemm<E>(variants[vi], scratch.a, frag, scratch.scales, f.codes[i % sets], f.scales[i % sets], o0, o1, o2, o3, N,
                               K, T, inv_div, st);
            }
            CELL_HIP(hipEventRecord(e1, st));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0.f;
            CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            trials[vi].push_back(ms / reps);
        }
    }
    double base_med = 0.0, base_min = 0.0;
    for (std::size_t vi = 0; vi < variants.size(); ++vi) {
        std::sort(trials[vi].begin(), trials[vi].end());
        const double mn = trials[vi].front();
        const double med = trials[vi][trials[vi].size() / 2];
        if (variants[vi] == 0) { base_med = med; base_min = mn; }
        std::string rel;
        if (base_med > 0.0 && variants[vi] != 0) {
            char b[64];
            std::snprintf(b, sizeof b, "  x%.3f (med)  x%.3f (min)", base_med / med, base_min / mn);
            rel = b;
        }
        std::printf("[w4a8] %-9s N=%-5d K=%-5d T=%-4d arm=%d: min %.4f med %.4f ms  %6.1f TF/s%s   %s\n", name, N, K, T,
                    variants[vi], mn, med, flops / (med * 1e-3) / 1e12, rel.c_str(),
                    ndiff[vi] == 0 ? "bitexact" : ("DIFF " + std::to_string(ndiff[vi]) + " elems").c_str());
    }
    CELL_HIP(hipEventDestroy(e0));
    CELL_HIP(hipEventDestroy(e1));
    for (auto* p : f.codes) { dfree(p); }
    for (auto* p : f.scales) { dfree(p); }
    dfree(f.x);
    dfree(o0);
    if (o1) { dfree(o1); }
    if (o2) { dfree(o2); }
    if (o3) { dfree(o3); }
    CELL_HIP(hipStreamDestroy(st));
}

}

int main() {
    if (std::getenv("W4A8_BENCH_PEAK")) { wmma_peak_report(); wmma_peak_bf16_report(); return 0; }
    const int T = std::getenv("W4A8_BENCH_T") ? std::atoi(std::getenv("W4A8_BENCH_T")) : 1024;
    const int reps = std::getenv("W4A8_BENCH_REPS") ? std::atoi(std::getenv("W4A8_BENCH_REPS")) : 20;
    const int sets = std::getenv("W4A8_BENCH_SETS") ? std::atoi(std::getenv("W4A8_BENCH_SETS")) : 4;
    const auto variants = parse_list(std::getenv("W4A8_BENCH_VARIANTS"), {0, 1});
    const char* shapes = std::getenv("W4A8_BENCH_SHAPES");
    if (name_selected(shapes, "attn_in")) { run_shape<EK::AttnInput>("attn_in", 14336, 5120, T, variants, reps, sets); }
    if (name_selected(shapes, "gdn_in")) { run_shape<EK::GdnInput>("gdn_in", 16384, 5120, T, variants, reps, sets); }
    if (name_selected(shapes, "store")) { run_shape<EK::Store>("store", 14336, 5120, T, variants, reps, sets); }
    if (name_selected(shapes, "out_proj")) { run_shape<EK::AddResidual>("out_proj", 5120, 6144, T, variants, reps, sets); }
    if (name_selected(shapes, "ffn_down")) { run_shape<EK::AddResidual>("ffn_down", 5120, 17408, T, variants, reps, sets); }
    return 0;
}
