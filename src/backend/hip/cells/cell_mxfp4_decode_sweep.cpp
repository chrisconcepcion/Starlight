#include "backend/hip/mxfp4_quant.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>

using namespace cell;
namespace dd = starlight::ops::detail;


namespace starlight::ops::detail {

template <int DWN, int DBK, int DKS, int DTM, int PD, class Epilogue, bool kPlaneWs = false,
          bool kPlaneWsPer32 = false>
__global__ __launch_bounds__(DWN* 32) void mxfp4_mxfp4_decode_pipe_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ w_codes, const std::uint8_t* __restrict__ ws,
    const std::uint8_t* __restrict__ wplane, const std::uint8_t* __restrict__ wref,
    float* __restrict__ partials, int* __restrict__ cnt, Epilogue epilogue, int M, int N, int K, int nt,
    int abl)
{
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kMxDecPad;
    constexpr int DWSTR = DBK + kMxDecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kMxDecMtile * DTM;
    constexpr int NITW = BND * DBK / 2 / (DNTHREADS * 8);
    constexpr int NA = (MTILES * DBK + DNTHREADS * 16 - 1) / (DNTHREADS * 16);
    __shared__ std::uint8_t sA[MTILES * DASTR];
    __shared__ std::uint8_t sW[BND * DWSTR];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int n0 = static_cast<int>(blockIdx.x) * BND;
    const int ks = static_cast<int>(blockIdx.z);

    const int slabs = (K + DBK - 1) / DBK;
    const int spb = (slabs + DKS - 1) / DKS;
    const int s_lo = ks * spb;
    const int s_hi = (abl & 2) ? s_lo : min(slabs, s_lo + spb);

    F32x8 acc[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc[i][e] = 0.f; }
    }

    int gcv[NITW], cv[NITW], wrv[NITW];
#pragma unroll
    for (int it = 0; it < NITW; ++it) {
        const int idx = it * DNTHREADS * 8 + tid * 8;
        const int r = idx / (DBK / 2);
        cv[it] = idx % (DBK / 2);
        const int gn = n0 + r;
        gcv[it] = gn < N - 1 ? gn : N - 1;
        wrv[it] = static_cast<int>(wref[gcv[it]]);
    }

    struct Bundle {
        unsigned long long pk[NITW];
        int wsb[NITW];
        U32x4 av[NA];
    };

    auto load_bundle = [&](Bundle& b, int k0) {
#pragma unroll
        for (int it = 0; it < NITW; ++it) {
            const int gc = gcv[it];
            const int c = cv[it];
            const std::size_t w_off = (static_cast<std::size_t>(gc) * K + k0) / 2 + c;
            b.pk[it] = nt ? __builtin_nontemporal_load(
                                reinterpret_cast<const unsigned long long*>(w_codes + w_off))
                          : *reinterpret_cast<const unsigned long long*>(w_codes + w_off);
            const int blk = (k0 + c * 2) / 32;
            b.wsb[it] = kPlaneWs
                ? (kPlaneWsPer32
                       ? static_cast<int>(wplane[ue8m0_scale_offset(gc, blk, K / 128)])
                       : static_cast<int>(wplane[nvfp4_scale_offset(gc, blk * 2, K / 64)] >> 3) - 13 + 127)
                : static_cast<int>(ws[static_cast<std::size_t>(blk) * N + gc]);
        }
#pragma unroll
        for (int a = 0; a < NA; ++a) {
            const int idx = a * DNTHREADS * 16 + tid * 16;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                const int rc = r < M - 1 ? r : M - 1;
                b.av[a] = *reinterpret_cast<const U32x4*>(a_fp8 + static_cast<std::int64_t>(rc) * K + k0 + c);
            }
        }
    };

    auto store_bundle = [&](const Bundle& b) {
#pragma unroll
        for (int a = 0; a < NA; ++a) {
            const int idx = a * DNTHREADS * 16 + tid * 16;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                *reinterpret_cast<U32x4*>(&sA[r * DASTR + c]) = b.av[a];
            }
        }
#pragma unroll
        for (int it = 0; it < NITW; ++it) {
            const int idx = it * DNTHREADS * 8 + tid * 8;
            const int r = idx / (DBK / 2);
            const int c = cv[it];
            int dsh = wrv[it] - b.wsb[it];
            dsh = dsh < 0 ? 0 : (dsh > 15 ? 15 : dsh);
            const unsigned int t0 = kMag[dsh][0];
            const unsigned int t1 = kMag[dsh][1];
            unsigned int outw[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int wv = static_cast<unsigned int>(b.pk[it] >> (32 * h));
                const unsigned int ev = wv & 0x0F0F0F0Fu;
                const unsigned int od = (wv >> 4) & 0x0F0F0F0Fu;
                const unsigned int be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) |
                                        ((ev & 0x08080808u) << 4);
                const unsigned int bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) |
                                        ((od & 0x08080808u) << 4);
                outw[2 * h] = __builtin_amdgcn_perm(bo, be, 0x05010400u);
                outw[2 * h + 1] = __builtin_amdgcn_perm(bo, be, 0x07030602u);
            }
            *reinterpret_cast<U32x4*>(&sW[r * DWSTR + c * 2]) = U32x4{outw[0], outw[1], outw[2], outw[3]};
        }
    };

    auto mma_slab = [&]() {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[DTM];
            Fp8x8 wf;
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::uint8_t* pa = &sA[(i * 16 + col) * DASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
            const std::uint8_t* pw = &sW[(wave * 16 + col) * DWSTR + kk];
            wf[0] = *reinterpret_cast<const int*>(pw);
            wf[1] = *reinterpret_cast<const int*>(pw + 4);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], wf, acc[i]);
            }
        }
        __syncthreads();
    };

    Bundle ring[PD];
#pragma unroll
    for (int j = 0; j < PD; ++j) {
        if (s_lo + j < s_hi) { load_bundle(ring[j], (s_lo + j) * DBK); }
    }
    for (int s = s_lo; s < s_hi; s += PD) {
#pragma unroll
        for (int j = 0; j < PD; ++j) {
            const int sj = s + j;
            if (sj < s_hi) {
                store_bundle(ring[j]);
                if (sj + PD < s_hi) { load_bundle(ring[j], (sj + PD) * DBK); }
                mma_slab();
            }
        }
    }

    const int n = n0 + wave * 16 + col;
    if (n >= N) { return; }
    const float wref_factor = [](std::uint8_t b) {
        std::uint32_t bits = static_cast<std::uint32_t>(b) << 23;
        float f;
        __builtin_memcpy(&f, &bits, 4);
        return f;
    }(wref[n]);

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) { epilogue.apply(n, m, acc[i][e] * wref_factor * a_scales[m]); }
            }
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = i * 16 + kb8 + e;
            if (m < M) { partials[(static_cast<std::size_t>(ks) * M + m) * N + n] = acc[i][e]; }
        }
    }

    if (abl & 1) { return; }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = (atomicAdd(&cnt[blockIdx.x], 1) == DKS - 1);
    }
    __syncthreads();
    if (!s_last) { return; }
    if (tid == 0) { cnt[blockIdx.x] = 0; }

    const int nhi = min(n0 + BND, N);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        const float rf2 = [](std::uint8_t b) {
            std::uint32_t bits = static_cast<std::uint32_t>(b) << 23;
            float f;
            __builtin_memcpy(&f, &bits, 4);
            return f;
        }(wref[nn]);
        for (int m = 0; m < M; ++m) {
            float sum = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sum += partials[(static_cast<std::size_t>(k) * M + m) * N + nn];
            }
            epilogue.apply(nn, m, sum * rf2 * a_scales[m]);
        }
    }
}

}

namespace {

__global__ void touch_kernel(const uint4* __restrict__ p, std::size_t n16, unsigned* __restrict__ sink,
                             std::size_t stride16 = 1) {
    unsigned acc = 0;
    const std::size_t n = (n16 + stride16 - 1) / stride16;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = p[i * stride16];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345679u) { sink[0] = acc; }
}


__global__ void tiny_kernel(unsigned* __restrict__ p, int salt) {
    unsigned v = salt + threadIdx.x;
    for (int i = 0; i < 64; ++i) { v = v * 1664525u + 1013904223u; }
    if (v == 0xdeadbeefu) { p[0] = v; }
}

struct Shape {
    const char* name;
    int N, K;
    int calls;
};
const Shape kShapes[] = {
    {"out", 5120, 6144, 64},
    {"down", 5120, 17408, 64},
    {"attn", 14336, 5120, 16},
    {"gdn", 16384, 5120, 48},
    {"head", 141312, 5120, 2},
};

struct Weights {
    std::uint8_t* codes = nullptr;
    std::uint8_t* plane = nullptr;
    std::uint8_t* wref = nullptr;
};

bool g_per32 = false;

std::size_t plane_bytes(int N, int K) {
    return g_per32 ? std::size_t(N) * K / 32 : std::size_t(N) * K / 16;
}

Weights make_weights(Rng& r, int N, int K) {
    Weights w;
    const std::size_t nc = std::size_t(N) * K / 2;
    const std::size_t np = plane_bytes(N, K);
    std::vector<std::uint8_t> h(std::max(nc, np));
    for (std::size_t i = 0; i < nc; ++i) { h[i] = static_cast<std::uint8_t>(r.next() & 0xff); }
    CELL_HIP(hipMalloc(&w.codes, nc));
    CELL_HIP(hipMemcpy(w.codes, h.data(), nc, hipMemcpyHostToDevice));
    for (std::size_t i = 0; i < np; ++i) {
        const int k = -static_cast<int>(r.next() % 9);
        h[i] = g_per32 ? static_cast<std::uint8_t>(k + 127) : static_cast<std::uint8_t>((k + 13) << 3);
    }
    CELL_HIP(hipMalloc(&w.plane, np));
    CELL_HIP(hipMemcpy(w.plane, h.data(), np, hipMemcpyHostToDevice));
    std::vector<std::uint8_t> wr(N, 127);
    CELL_HIP(hipMalloc(&w.wref, N));
    CELL_HIP(hipMemcpy(w.wref, wr.data(), N, hipMemcpyHostToDevice));
    return w;
}

struct Ctx {
    int N, K, T;
    std::vector<Weights> sets;
    std::uint16_t* x = nullptr;
    std::uint16_t* resid0 = nullptr;
    std::uint16_t* resid = nullptr;
    float* partials = nullptr;
    int* cnt = nullptr;
    const std::uint8_t* act_a = nullptr;
    const float* act_s = nullptr;
};

template <int DWN, int DBK, bool PER32>
void launch_variant(const Ctx& c, int set, int nt) {
    const int bnd = DWN * 16;
    const int blocks = (c.N + bnd - 1) / bnd;
    dd::Mxfp4AddResidualEpilogue ep{c.resid, c.N};
    hipLaunchKernelGGL((dd::mxfp4_mxfp4_decode_kernel<DWN, DBK, 4, 1, dd::Mxfp4AddResidualEpilogue, true, PER32>),
                       dim3(blocks, 1, 4), dim3(DWN * 32), 0, 0, c.act_a, c.act_s, c.sets[set].codes,
                       static_cast<const std::uint8_t*>(nullptr), c.sets[set].plane, c.sets[set].wref, c.partials,
                       c.cnt, ep, c.T, c.N, c.K, nt);
}

template <int DWN, int DBK, int PD, bool PER32>
void launch_pipe(const Ctx& c, int set, int nt, int abl = 0) {
    const int bnd = DWN * 16;
    const int blocks = (c.N + bnd - 1) / bnd;
    dd::Mxfp4AddResidualEpilogue ep{c.resid, c.N};
    hipLaunchKernelGGL(
        (dd::mxfp4_mxfp4_decode_pipe_kernel<DWN, DBK, 4, 1, PD, dd::Mxfp4AddResidualEpilogue, true, PER32>),
        dim3(blocks, 1, 4), dim3(DWN * 32), 0, 0, c.act_a, c.act_s, c.sets[set].codes,
        static_cast<const std::uint8_t*>(nullptr), c.sets[set].plane, c.sets[set].wref, c.partials, c.cnt, ep,
        c.T, c.N, c.K, nt, abl);
}

void launch_production(const Ctx& c, int set) {
    dd::Mxfp4AddResidualEpilogue ep{c.resid, c.N};
    const bool ok = dd::launch_mxfp4_mxfp4_decode<dd::Mxfp4AddResidualEpilogue>(
        c.sets[set].codes, nullptr, c.sets[set].wref, c.sets[set].plane, c.x, c.N, c.K, c.T, ep, 0, g_per32);
    if (!ok) {
        std::printf("production launcher refused the shape\n");
        std::exit(2);
    }
}

template <typename F>
double time_once_us(F&& launch, const Ctx& c, int iters) {
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    const int nsets = static_cast<int>(c.sets.size());
    CELL_HIP(hipEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i) { launch(i % nsets); }
    CELL_HIP(hipEventRecord(e1, 0));
    CELL_HIP(hipEventSynchronize(e1));
    float ms = 0.f;
    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
    CELL_HIP(hipEventDestroy(e0));
    CELL_HIP(hipEventDestroy(e1));
    return 1000.0 * ms / iters;
}

template <typename F>
double time_us(F&& launch, const Ctx& c, int iters) {
    const int nsets = static_cast<int>(c.sets.size());
    for (int i = 0; i < 24; ++i) { launch(i % nsets); }
    CELL_HIP(hipDeviceSynchronize());
    const int reps = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 3;
    double best = 1e30;
    for (int r = 0; r < reps; ++r) { best = std::min(best, time_once_us(launch, c, iters)); }
    return best;
}

std::vector<std::uint16_t> run_once(const Ctx& c, const std::function<void()>& fn) {
    CELL_HIP(hipMemcpy(c.resid, c.resid0, std::size_t(c.T) * c.N * 2, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemset(c.cnt, 0, std::size_t(c.N / 16 + 64) * sizeof(int)));
    fn();
    CELL_HIP(hipDeviceSynchronize());
    return dev_download(c.resid, std::size_t(c.T) * c.N);
}

}

int main(int argc, char** argv) {
    g_per32 = std::getenv("PLANE") != nullptr && std::string(std::getenv("PLANE")) == "per32";
    const int T = std::getenv("TOK") ? std::atoi(std::getenv("TOK")) : 4;
    const int iters = std::getenv("ITERS") ? std::atoi(std::getenv("ITERS")) : 240;
    std::vector<std::string> want;
    for (int i = 1; i < argc; ++i) { want.push_back(argv[i]); }
    if (want.empty()) { want = {"out", "down", "attn", "gdn"}; }
    std::printf("K8 decode-band sweep: plane=%s T=%d iters=%d (cold weights, rotating sets)\n",
                g_per32 ? "per32" : "v1", T, iters);

    int failures = 0;
    double weighted_base = 0.0, weighted_best = 0.0;
    for (const auto& nm : want) {
        const Shape* sh = nullptr;
        for (const auto& s : kShapes) { if (nm == s.name) { sh = &s; } }
        if (sh == nullptr) { std::printf("unknown shape %s\n", nm.c_str()); return 2; }
        Rng r(0x8d3c0de5ull + sh->N + sh->K);
        Ctx c;
        c.N = sh->N; c.K = sh->K; c.T = T;
        const std::size_t set_bytes = std::size_t(sh->N) * sh->K / 2 + plane_bytes(sh->N, sh->K);
        const int nsets = static_cast<int>(std::max<std::size_t>(1, (160ull << 20) / set_bytes + 1));
        for (int i = 0; i < nsets; ++i) { c.sets.push_back(make_weights(r, sh->N, sh->K)); }
        std::vector<std::uint16_t> hx(std::size_t(T) * sh->K), hr(std::size_t(T) * sh->N);
        for (auto& v : hx) { v = f32_to_bf16(r.pm1() * 2.0f); }
        for (auto& v : hr) { v = f32_to_bf16(r.pm1()); }
        c.x = dev_upload(hx);
        c.resid0 = dev_upload(hr);
        CELL_HIP(hipMalloc(&c.resid, hr.size() * 2));
        CELL_HIP(hipMalloc(&c.partials, std::size_t(4) * T * sh->N * sizeof(float)));
        CELL_HIP(hipMalloc(&c.cnt, std::size_t(sh->N / 16 + 64) * sizeof(int)));
        CELL_HIP(hipMemset(c.cnt, 0, std::size_t(sh->N / 16 + 64) * sizeof(int)));
        {
            auto& act = dd::mxfp4_act_quant_memo(c.x, T, sh->K, 0);
            c.act_a = act.a;
            c.act_s = act.scales;
        }
        CELL_HIP(hipDeviceSynchronize());

        {
            const double t0 = time_once_us([&](int s2) { launch_production(c, s2); }, c, 1500);
            (void)t0;
        }
        const auto base = run_once(c, [&] { launch_production(c, 0); });
        const double bytes = double(set_bytes);
        const double t_prod = time_us([&](int s) { launch_production(c, s); }, c, iters);
        std::printf("\n== %-5s N=%-6d K=%-5d T=%d  set=%.1f MB x%d  (%d calls/round)\n", sh->name, sh->N, sh->K, T,
                    bytes / 1e6, nsets, sh->calls);
        std::printf("   %-24s %8s %9s %8s  %s\n", "variant (DWN,DBK,nt)", "us/call", "eff GB/s", "vs prod", "bit-exact");
        std::printf("   %-24s %8.2f %9.0f %8s  %s\n", "production", t_prod, bytes / t_prod / 1e3, "1.000x", "(ref)");
        double best = t_prod;
        std::string best_name = "production";


        auto sweep = [&](auto dwn_c, auto dbk_c, int nt) {
            constexpr int DWN = decltype(dwn_c)::value;
            constexpr int DBK = decltype(dbk_c)::value;
            if (sh->K % (DBK * 4) != 0 || sh->N % (DWN * 16) != 0) { return; }
            auto fire = [&](int s) {
                if (g_per32) { launch_variant<DWN, DBK, true>(c, s, nt); }
                else { launch_variant<DWN, DBK, false>(c, s, nt); }
            };
            const auto out = run_once(c, [&] { fire(0); });
            const std::size_t nd = diff_count(base, out);
            const double t = time_us(fire, c, iters);
            char nmv[40];
            std::snprintf(nmv, sizeof nmv, "(%d,%d,nt=%d)", DWN, DBK, nt);
            std::printf("   %-24s %8.2f %9.0f %7.3fx  %s\n", nmv, t, bytes / t / 1e3, t_prod / t,
                        nd == 0 ? "OK" : "DIFF");
            if (nd != 0) { ++failures; }
            if (nd == 0 && t < best) { best = t; best_name = nmv; }
        };
#define V(D, B, NT) sweep(std::integral_constant<int, D>{}, std::integral_constant<int, B>{}, NT)
        V(8, 128, 0);
        V(8, 128, 1);
        V(4, 128, 0);
        V(2, 128, 0);
        V(16, 128, 0);
        V(8, 64, 0);
        V(4, 64, 0);
        V(8, 256, 0);
        V(4, 256, 0);
        V(16, 64, 0);
        V(12, 128, 0);
        V(4, 128, 1);
        V(4, 256, 1);
        V(8, 256, 1);
        V(2, 256, 0);
        V(2, 256, 1);
#undef V

        auto sweep_pipe = [&](auto dwn_c, auto dbk_c, auto pd_c, int nt) {
            constexpr int DWN = decltype(dwn_c)::value;
            constexpr int DBK = decltype(dbk_c)::value;
            constexpr int PD = decltype(pd_c)::value;
            if (sh->K % (DBK * 4) != 0 || sh->N % (DWN * 16) != 0) { return; }
            auto fire = [&](int s) {
                if (g_per32) { launch_pipe<DWN, DBK, PD, true>(c, s, nt); }
                else { launch_pipe<DWN, DBK, PD, false>(c, s, nt); }
            };
            const auto out = run_once(c, [&] { fire(0); });
            const std::size_t nd = diff_count(base, out);
            const double t = time_us(fire, c, iters);
            char nmv[40];
            std::snprintf(nmv, sizeof nmv, "pipe(%d,%d,PD%d,nt=%d)", DWN, DBK, PD, nt);
            std::printf("   %-24s %8.2f %9.0f %7.3fx  %s\n", nmv, t, bytes / t / 1e3, t_prod / t,
                        nd == 0 ? "OK" : "DIFF");
            if (nd != 0) { ++failures; }
            if (nd == 0 && t < best) { best = t; best_name = nmv; }
        };
#define VP(D, B, P, NT) sweep_pipe(std::integral_constant<int, D>{}, std::integral_constant<int, B>{}, std::integral_constant<int, P>{}, NT)
        VP(8, 128, 1, 0);
        VP(8, 128, 2, 0);
        VP(8, 128, 3, 0);
        VP(4, 128, 1, 0);
        VP(4, 128, 2, 0);
        VP(4, 128, 3, 0);
        VP(8, 128, 2, 1);
        VP(4, 128, 2, 1);
        VP(8, 256, 1, 0);
        VP(4, 256, 1, 0);
        VP(4, 256, 2, 0);
#undef VP

        if (std::getenv("ABLATE") != nullptr) {
            const char* nm_abl[] = {"full", "no-tail (partials only)", "no-main-loop (tail only)", "neither (launch only)"};
            for (int a = 0; a < 4; ++a) {
                auto fire = [&](int s2) {
                    if (g_per32) { launch_pipe<8, 128, 1, true>(c, s2, 0, a); }
                    else { launch_pipe<8, 128, 1, false>(c, s2, 0, a); }
                };
                const double t = time_us(fire, c, iters);
                std::printf("   ABLATE %-28s %8.2f us\n", nm_abl[a], t);
            }
        }

        if (std::getenv("PREFETCH") != nullptr) {
            unsigned* sink = nullptr;
            CELL_HIP(hipMalloc(&sink, 64));
            const int nsets2 = static_cast<int>(c.sets.size());
            const int gap_chain = std::getenv("CHAIN") ? std::atoi(std::getenv("CHAIN")) : 44;
            for (int mode = 0; mode < 9; ++mode) {
                double tot = 0.0;
                const int reps2 = 60;
                for (int i = 0; i < reps2; ++i) {
                    const int s2 = i % nsets2;
                    if (mode == 6) {
                        const int other = (s2 + 1) % nsets2;
                        const std::size_t nb = static_cast<std::size_t>(double(sh->N) * sh->K / 2) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(256), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[other].codes), nb / 16, sink, std::size_t(1));
                        const std::size_t pb = plane_bytes(sh->N, sh->K) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(64), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[other].plane), pb / 16, sink, std::size_t(1));
                    }
                    if (mode == 7 || mode == 8) {
                        const int tgt = (mode == 7) ? s2 : (s2 + 1) % nsets2;
                        const std::size_t nb = static_cast<std::size_t>(double(sh->N) * sh->K / 2) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(256), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[tgt].codes), nb / 16, sink, std::size_t(1));
                        const std::size_t pb = plane_bytes(sh->N, sh->K) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(64), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[tgt].plane), pb / 16, sink, std::size_t(1));
                        for (int k = 0; k < gap_chain; ++k) { hipLaunchKernelGGL(tiny_kernel, dim3(32), dim3(64), 0, 0, sink, k); }
                    }
                    if (mode >= 1 && mode <= 5) {
                        const double frac = (mode == 2) ? 0.5 : 1.0;
                        const std::size_t stride16 = (mode == 3) ? 256 : (mode == 4) ? 4096 : (mode == 5) ? 131072 : 1;
                        const std::size_t nb = static_cast<std::size_t>(double(sh->N) * sh->K / 2 * frac) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(256), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[s2].codes), nb / 16, sink, stride16);
                        const std::size_t pb = plane_bytes(sh->N, sh->K) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(64), dim3(256), 0, 0,
                                           reinterpret_cast<const uint4*>(c.sets[s2].plane), pb / 16, sink, stride16);
                    }
                    CELL_HIP(hipDeviceSynchronize());
                    hipEvent_t e0, e1;
                    CELL_HIP(hipEventCreate(&e0));
                    CELL_HIP(hipEventCreate(&e1));
                    CELL_HIP(hipEventRecord(e0, 0));
                    if (g_per32) { launch_pipe<8, 128, 1, true>(c, s2, 0); } else { launch_pipe<8, 128, 1, false>(c, s2, 0); }
                    CELL_HIP(hipEventRecord(e1, 0));
                    CELL_HIP(hipEventSynchronize(e1));
                    float ms = 0.f;
                    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                    tot += 1000.0 * ms;
                    CELL_HIP(hipEventDestroy(e0));
                    CELL_HIP(hipEventDestroy(e1));
                }
                const char* nm2[] = {"GEMM alone, weights cold (HBM)", "GEMM after touching ALL weights (MALL)",
                                     "GEMM after touching first HALF", "GEMM after SPARSE touch 1 line/4 KB (TLB)",
                                     "GEMM after SPARSE touch 1 line/64 KB", "GEMM after SPARSE touch 1 line/2 MB",
                                     "CONTROL: GEMM after touching an UNRELATED set", "GEMM after touch(own)+chain(gap)",
                                     "CONTROL: GEMM after touch(unrelated)+chain"};
                std::printf("   PREFETCH %-40s %8.2f us (isolated, event-timed)\n", nm2[mode], tot / reps2);
            }
            CELL_HIP(hipFree(sink));
        }

        if (std::getenv("STREAMX") != nullptr) {
            unsigned* sink = nullptr;
            CELL_HIP(hipMalloc(&sink, 64));
            hipStream_t side;
            CELL_HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
            hipEvent_t ev_done;
            CELL_HIP(hipEventCreateWithFlags(&ev_done, hipEventDisableTiming));
            const int nsets2 = static_cast<int>(c.sets.size());
            const char* nm3[] = {"touch main stream (256x256) -> GEMM", "touch side stream (256x256) -> event -> GEMM",
                                 "touch side stream (64x512) -> event -> GEMM", "no touch -> GEMM"};
            for (int arm = 0; arm < 4; ++arm) {
                double tot = 0.0;
                const int reps2 = 60;
                for (int i = 0; i < reps2; ++i) {
                    const int s2 = i % nsets2;
                    hipStream_t ts = (arm == 0) ? hipStream_t(0) : side;
                    if (arm != 3) {
                        const std::size_t nb = static_cast<std::size_t>(double(sh->N) * sh->K / 2) & ~std::size_t(15);
                        const dim3 g = (arm == 2) ? dim3(64) : dim3(256);
                        const dim3 b = (arm == 2) ? dim3(512) : dim3(256);
                        hipLaunchKernelGGL(touch_kernel, g, b, 0, ts,
                                           reinterpret_cast<const uint4*>(c.sets[s2].codes), nb / 16, sink, std::size_t(1));
                        const std::size_t pb = plane_bytes(sh->N, sh->K) & ~std::size_t(15);
                        hipLaunchKernelGGL(touch_kernel, dim3(64), dim3(256), 0, ts,
                                           reinterpret_cast<const uint4*>(c.sets[s2].plane), pb / 16, sink, std::size_t(1));
                        if (arm != 0) {
                            CELL_HIP(hipEventRecord(ev_done, side));
                            CELL_HIP(hipStreamWaitEvent(0, ev_done, 0));
                        }
                    }
                    CELL_HIP(hipDeviceSynchronize());
                    hipEvent_t e0, e1;
                    CELL_HIP(hipEventCreate(&e0));
                    CELL_HIP(hipEventCreate(&e1));
                    CELL_HIP(hipEventRecord(e0, 0));
                    if (g_per32) { launch_pipe<8, 128, 1, true>(c, s2, 0); } else { launch_pipe<8, 128, 1, false>(c, s2, 0); }
                    CELL_HIP(hipEventRecord(e1, 0));
                    CELL_HIP(hipEventSynchronize(e1));
                    float ms = 0.f;
                    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                    tot += 1000.0 * ms;
                    CELL_HIP(hipEventDestroy(e0));
                    CELL_HIP(hipEventDestroy(e1));
                }
                std::printf("   STREAMX %-48s %8.2f us (GEMM only, event-timed)\n", nm3[arm], tot / reps2);
            }
            CELL_HIP(hipEventDestroy(ev_done));
            CELL_HIP(hipStreamDestroy(side));
            CELL_HIP(hipFree(sink));
        }

        if (std::getenv("OVERLAP") != nullptr) {
            unsigned* sink = nullptr;
            CELL_HIP(hipMalloc(&sink, 64));
            hipStream_t side;
            CELL_HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
            hipEvent_t ev_go;
            CELL_HIP(hipEventCreateWithFlags(&ev_go, hipEventDisableTiming));
            const int chain = std::getenv("CHAIN") ? std::atoi(std::getenv("CHAIN")) : 6;
            const int filler = std::getenv("FILLER") ? std::atoi(std::getenv("FILLER")) : 0;
            const int touch_ctas = std::getenv("TCTAS") ? std::atoi(std::getenv("TCTAS")) : 64;
            const int touch_thr = std::getenv("TTHR") ? std::atoi(std::getenv("TTHR")) : 512;
            const double fracs[] = {0.0, 0.25, 0.5, 1.0};
            const int nsets2 = static_cast<int>(c.sets.size());
            std::printf("   OVERLAP chain=%d tiny kernels then GEMM; side-stream touch of a weight prefix:\n", chain);
            for (double frac : fracs) {
                double tot = 0.0, t_ts = 0.0, t_te = 0.0, t_gs = 0.0, t_gd = 0.0;
                const int reps2 = 80;
                for (int i = 0; i < reps2 + 10; ++i) {
                    const int s2 = i % nsets2;
                    CELL_HIP(hipDeviceSynchronize());
                    hipEvent_t e0, e1, et0, et1, eg0;
                    CELL_HIP(hipEventCreate(&e0));
                    CELL_HIP(hipEventCreate(&e1));
                    CELL_HIP(hipEventCreate(&et0));
                    CELL_HIP(hipEventCreate(&et1));
                    CELL_HIP(hipEventCreate(&eg0));
                    CELL_HIP(hipEventRecord(e0, 0));
                    if (frac > 0.0) {
                        CELL_HIP(hipEventRecord(ev_go, 0));
                        CELL_HIP(hipStreamWaitEvent(side, ev_go, 0));
                        const std::size_t nb = static_cast<std::size_t>(double(sh->N) * sh->K / 2 * frac) & ~std::size_t(15);
                        CELL_HIP(hipEventRecord(et0, side));
                        hipLaunchKernelGGL(touch_kernel, dim3(touch_ctas), dim3(touch_thr), 0, side,
                                           reinterpret_cast<const uint4*>(c.sets[s2].codes), nb / 16, sink, std::size_t(1));
                        CELL_HIP(hipEventRecord(et1, side));
                    }
                    if (filler > 0) {
                        for (int k = 0; k < filler; ++k) {
                            const int other = (s2 + 1 + k) % nsets2;
                            if (g_per32) { launch_pipe<8, 128, 1, true>(c, other, 0); } else { launch_pipe<8, 128, 1, false>(c, other, 0); }
                        }
                    } else {
                        for (int k = 0; k < chain; ++k) { hipLaunchKernelGGL(tiny_kernel, dim3(32), dim3(64), 0, 0, sink, k); }
                    }
                    CELL_HIP(hipEventRecord(eg0, 0));
                    if (g_per32) { launch_pipe<8, 128, 1, true>(c, s2, 0); } else { launch_pipe<8, 128, 1, false>(c, s2, 0); }
                    CELL_HIP(hipEventRecord(e1, 0));
                    CELL_HIP(hipEventSynchronize(e1));
                    CELL_HIP(hipDeviceSynchronize());
                    float ms = 0.f;
                    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                    if (i >= 10) {
                        tot += 1000.0 * ms;
                        float g = 0.f, gd = 0.f;
                        CELL_HIP(hipEventElapsedTime(&g, e0, eg0));
                        CELL_HIP(hipEventElapsedTime(&gd, eg0, e1));
                        t_gs += 1000.0 * g; t_gd += 1000.0 * gd;
                        if (frac > 0.0) {
                            float a = 0.f, b = 0.f;
                            CELL_HIP(hipEventElapsedTime(&a, e0, et0));
                            CELL_HIP(hipEventElapsedTime(&b, e0, et1));
                            t_ts += 1000.0 * a; t_te += 1000.0 * b;
                        }
                    }
                    CELL_HIP(hipEventDestroy(e0));
                    CELL_HIP(hipEventDestroy(e1));
                    CELL_HIP(hipEventDestroy(et0));
                    CELL_HIP(hipEventDestroy(et1));
                    CELL_HIP(hipEventDestroy(eg0));
                }
                std::printf("   OVERLAP prefix %.2f of codes: chain+GEMM %8.2f us  [chain end (GEMM enqueue point) %.1f us, "
                            "GEMM incl. launch %.1f us", frac, tot / reps2, t_gs / reps2, t_gd / reps2);
                if (frac > 0.0) {
                    std::printf(", touch start %.1f end %.1f us", t_ts / reps2, t_te / reps2);
                }
                std::printf("]\n");
            }
            CELL_HIP(hipEventDestroy(ev_go));
            CELL_HIP(hipStreamDestroy(side));
            CELL_HIP(hipFree(sink));
        }
        const double t_prod2 = time_us([&](int s) { launch_production(c, s); }, c, iters);
        std::printf("   %-24s %8.2f %9.0f %7.3fx  (re-time: noise/drift probe)\n", "production (again)", t_prod2,
                    bytes / t_prod2 / 1e3, t_prod / t_prod2);
        std::printf("   best bit-exact: %s  %.2f us  (%.3fx vs production)\n", best_name.c_str(), best, t_prod / best);
        weighted_base += t_prod * sh->calls;
        weighted_best += best * sh->calls;

        for (auto& w : c.sets) { dfree(w.codes); dfree(w.plane); dfree(w.wref); }
        dfree(c.x); dfree(c.resid0); dfree(c.resid); dfree(c.partials); dfree(c.cnt);
    }
    std::printf("\nper-round weighted (calls/round x us): production %.2f ms  best-per-shape %.2f ms  (-%.2f ms)\n",
                weighted_base / 1e3, weighted_best / 1e3, (weighted_base - weighted_best) / 1e3);
    std::puts(failures == 0 ? "PASS (every swept variant bit-exact)" : "FAIL (a variant is not bit-exact)");
    return failures == 0 ? 0 : 1;
}
