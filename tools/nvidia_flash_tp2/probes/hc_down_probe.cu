#include "../../nvidia_flash/hc_fp8.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace starlight::flash_next::k {
namespace {

template <int NCH, bool INJ, int ROWS, int TG, int PF, int MODE>
__device__ __forceinline__ void down_body_tg(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                             const float* __restrict__ scale, float* __restrict__ out, int ostride, float* __restrict__ inv_out, int D, int blk, bool write_inv,
                                             float eps, float alpha, int tok0, int ntok, const uint8_t* pf0, unsigned nl0, const uint8_t* pf1, unsigned nl1) {
    const int S = 4 * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint2 wq[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint32_t sb[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint4 wb[INJ ? ROWS : 1][INJ ? NCH : 1];
    if constexpr (!INJ) {
        const uint8_t* wbase = Wq + static_cast<size_t>(blk) * ROWS * S;
        const uint8_t* sbase = Wsc + static_cast<size_t>(blk) * ROWS * (S / 32);
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int e = (i * kThreads + tid) * 8;
                wq[r][i] = *reinterpret_cast<const uint2*>(wbase + static_cast<size_t>(r) * S + e);
                sb[r][i] = sbase[static_cast<size_t>(r) * (S / 32) + (e >> 5)];
            }
    } else {
        const uint16_t* wbase = Wi + static_cast<size_t>(blk) * ROWS * S;
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) wb[r][i] = *reinterpret_cast<const uint4*>(wbase + static_cast<size_t>(r) * S + static_cast<size_t>(i * kThreads + tid) * 8);
    }
    __shared__ float red[2][TG][kThreads / 32][4];
    __shared__ float inv_s[2][TG][4];
    __shared__ float red2[2][TG][kThreads / 32][ROWS];
    if constexpr (!INJ) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wq[r][i].x), "r"(wq[r][i].y), "r"(sb[r][i]));
    } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wb[r][i].x), "r"(wb[r][i].y), "r"(wb[r][i].z), "r"(wb[r][i].w));
    }
    if constexpr (PF == 1) {
        const unsigned nth = gridDim.x * blockDim.x, gt = blockIdx.x * blockDim.x + threadIdx.x;
        for (unsigned l = gt; l < nl0; l += nth) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf0 + static_cast<size_t>(l) * 128));
        for (unsigned l = gt; l < nl1; l += nth) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf1 + static_cast<size_t>(l) * 128));
    } else if constexpr (PF == 2) {
        if (threadIdx.x == 0) {
            const unsigned nb = gridDim.x;
            const unsigned b = blockIdx.x;
            const unsigned l0 = static_cast<unsigned>((static_cast<unsigned long long>(nl0) * b) / nb), l1 = static_cast<unsigned>((static_cast<unsigned long long>(nl0) * (b + 1)) / nb);
            if (l1 > l0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf0 + static_cast<size_t>(l0) * 128), "r"((l1 - l0) * 128) : "memory");
            const unsigned m0 = static_cast<unsigned>((static_cast<unsigned long long>(nl1) * b) / nb), m1 = static_cast<unsigned>((static_cast<unsigned long long>(nl1) * (b + 1)) / nb);
            if (m1 > m0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf1 + static_cast<size_t>(m0) * 128), "r"((m1 - m0) * 128) : "memory");
        }
    }
    hc_pdl_wait();
    asm volatile("" : "+l"(x));
    if constexpr (MODE & 16) x += static_cast<size_t>(blockIdx.x % 8) * 8 * S;
    int par = 0;
#pragma unroll 1
    for (int g0 = 0; g0 < ntok; g0 += TG, par ^= 1) {
        const int ng = min(TG, ntok - g0);
        const float* xt[TG];
#pragma unroll
        for (int t = 0; t < TG; ++t) xt[t] = x + static_cast<size_t>(tok0 + g0 + min(t, ng - 1)) * S;
        if constexpr (!(MODE & 4)) {
            float ss[TG][4];
#pragma unroll
            for (int t = 0; t < TG; ++t)
#pragma unroll
                for (int k = 0; k < 4; ++k) ss[t][k] = 0.f;
#pragma unroll
            for (int i = 0; i < ((MODE & 32) ? 1 : NCH); ++i) {
                const int e = (i * kThreads + tid) * 8;
                const int g = e / D;
#pragma unroll
                for (int t = 0; t < TG; ++t) {
                    const float4 a = *reinterpret_cast<const float4*>(xt[t] + e);
                    const float4 b = *reinterpret_cast<const float4*>(xt[t] + e + 4);
                    float q = 0.f;
                    q = fmaf(a.x, a.x, q); q = fmaf(a.y, a.y, q); q = fmaf(a.z, a.z, q); q = fmaf(a.w, a.w, q);
                    q = fmaf(b.x, b.x, q); q = fmaf(b.y, b.y, q); q = fmaf(b.z, b.z, q); q = fmaf(b.w, b.w, q);
#pragma unroll
                    for (int k = 0; k < 4; ++k) ss[t][k] += (g == k) ? q : 0.f;
                }
            }
#pragma unroll
            for (int t = 0; t < TG; ++t)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = warp_sum32(ss[t][k]);
                    if (lane == 0) red[par][t][warp][k] = v;
                }
            __syncthreads();
            if (tid < 4 * TG) {
                const int t = tid >> 2, k = tid & 3;
                float sum = 0.f;
                for (int w = 0; w < kThreads / 32; ++w) sum += red[par][t][w][k];
                const float inv = 1.f / sqrtf(sum / static_cast<float>(D) + eps);
                inv_s[par][t][k] = inv;
                if (write_inv && t < ng) inv_out[(tok0 + g0 + t) * 4 + k] = inv;
            }
            __syncthreads();
        } else {
            if (tid < 4 * TG) inv_s[par][tid >> 2][tid & 3] = 1.f;
            __syncthreads();
        }
        float part[TG][ROWS];
#pragma unroll
        for (int t = 0; t < TG; ++t)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) part[t][r] = 0.f;
        if constexpr (!(MODE & 8)) {
            float nkeep[TG][8];
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int e = (((MODE & 32) ? 0 : i) * kThreads + tid) * 8;
                const int gi = e / D;
                float4 sa = make_float4(0.f, 0.f, 0.f, 0.f), sc4 = sa;
                if (!((MODE & 32) && i > 0)) {
                    sa = *reinterpret_cast<const float4*>(scale + e);
                    sc4 = *reinterpret_cast<const float4*>(scale + e + 4);
                }
                float n[TG][8];
#pragma unroll
                for (int t = 0; t < TG; ++t) {
                  if ((MODE & 32) && i > 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) n[t][j] = nkeep[t][j];
                  } else {
                    const float inv = inv_s[par][t][gi];
                    const float4 a = *reinterpret_cast<const float4*>(xt[t] + e);
                    const float4 b = *reinterpret_cast<const float4*>(xt[t] + e + 4);
                    if constexpr (MODE & 2) {
                        n[t][0] = a.x; n[t][1] = a.y; n[t][2] = a.z; n[t][3] = a.w; n[t][4] = b.x; n[t][5] = b.y; n[t][6] = b.z; n[t][7] = b.w;
                    } else {
                        n[t][0] = a.x * inv * sa.x; n[t][1] = a.y * inv * sa.y; n[t][2] = a.z * inv * sa.z; n[t][3] = a.w * inv * sa.w;
                        n[t][4] = b.x * inv * sc4.x; n[t][5] = b.y * inv * sc4.y; n[t][6] = b.z * inv * sc4.z; n[t][7] = b.w * inv * sc4.w;
                    }
                    if constexpr (MODE & 32) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) nkeep[t][j] = n[t][j];
                    }
                  }
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float wf[8];
                    if constexpr (!INJ) {
                        if constexpr (MODE & 1) {
                            wf[0] = wf[1] = wf[2] = wf[3] = __uint_as_float(wq[r][i].x);
                            wf[4] = wf[5] = wf[6] = wf[7] = __uint_as_float(wq[r][i].y);
                        } else {
                            fp8x4(wq[r][i].x, wf);
                            fp8x4(wq[r][i].y, wf + 4);
                        }
#pragma unroll
                        for (int t = 0; t < TG; ++t) {
                            float sacc = 0.f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) sacc = fmaf(wf[j], n[t][j], sacc);
                            part[t][r] = fmaf(sacc, ue8m0(sb[r][i]), part[t][r]);
                        }
                    } else {
                        const uint4 w4 = wb[r][i];
                        wf[0] = bf_lo(w4.x); wf[1] = bf_hi(w4.x); wf[2] = bf_lo(w4.y); wf[3] = bf_hi(w4.y);
                        wf[4] = bf_lo(w4.z); wf[5] = bf_hi(w4.z); wf[6] = bf_lo(w4.w); wf[7] = bf_hi(w4.w);
#pragma unroll
                        for (int t = 0; t < TG; ++t) {
                            float sacc = part[t][r];
#pragma unroll
                            for (int j = 0; j < 8; ++j) sacc = fmaf(wf[j], n[t][j], sacc);
                            part[t][r] = sacc;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TG; ++t)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float v = warp_sum32(part[t][r]);
                if (lane == 0) red2[par][t][warp][r] = v;
            }
        __syncthreads();
        if (tid < TG * ROWS) {
            const int t = tid / ROWS, r = tid - t * ROWS;
            if (t < ng) {
                float sum = 0.f;
                for (int w = 0; w < kThreads / 32; ++w) sum += red2[par][t][w][r];
                out[static_cast<size_t>(tok0 + g0 + t) * ostride + blk * ROWS + r] = INJ ? apply_act<3>(alpha * sum) : apply_act<1>(alpha * sum);
            }
        }
    }
}

template <int NCH, int kRows, int TG, int PF = 0, int MODE = 0, int MINB = 2>
__global__ void __launch_bounds__(kThreads, MINB) hc_down_tg_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                                              const float* __restrict__ scale, float* __restrict__ a_out, float* __restrict__ inj_out, float* __restrict__ inv_out, int D, int R,
                                                              float eps, float alpha_d, float alpha_i, int T, const uint8_t* pf0, unsigned nl0, const uint8_t* pf1, unsigned nl1) {
    const int down_blocks = R / kRows;
    hc_pdl_trigger();
    if (static_cast<int>(blockIdx.x) < down_blocks)
        down_body_tg<NCH, false, kRows, TG, PF, MODE>(Wq, Wsc, nullptr, x, scale, a_out, R, inv_out, D, blockIdx.x, blockIdx.x == 0, eps, alpha_d, 0, T, pf0, nl0, pf1, nl1);
    else
        down_body_tg<NCH, true, 1, TG, PF, MODE>(nullptr, nullptr, Wi, x, scale, inj_out, 4, inv_out, D, blockIdx.x - down_blocks, false, eps, alpha_i, 0, T, pf0, nl0, pf1, nl1);
}

template <int RANK, int NW, int CPW, int TM, int MODE, int MINB = 2>
__global__ void __launch_bounds__(NW * 32, MINB) hc_up_x_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const float* __restrict__ a_in, const float* __restrict__ x,
                                                       const float* __restrict__ scale, const float* __restrict__ inv_in, float* __restrict__ mixed, int D, int T) {
    constexpr int PER = RANK / 8;
    constexpr int NQ = PER / 8;
    constexpr int NB = RANK / 32;
    constexpr int APAD = (MODE & 8) ? 4 : 0;
    extern __shared__ __align__(16) float a_sm[];
    constexpr int ASTR = RANK + 8 * APAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, j = lane & 7;
    uint2 wq[CPW][NQ];
    uint32_t sb[CPW][NQ];
    float sc[CPW];
    size_t row[CPW];
#pragma unroll
    for (int cc = 0; cc < CPW; ++cc) {
        const int c = blockIdx.x * (NW * CPW) + cc * NW + warp;
        row[cc] = static_cast<size_t>(s) * D + c;
        const uint8_t* wp = Wq + row[cc] * RANK + static_cast<size_t>(j) * PER;
        const uint8_t* sp = Wsc + row[cc] * NB;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            wq[cc][q] = *reinterpret_cast<const uint2*>(wp + q * 8);
            sb[cc][q] = sp[(j * PER + q * 8) >> 5];
        }
        sc[cc] = scale[row[cc]];
    }
    hc_pdl_trigger();
    if constexpr (!(MODE & 16)) hc_pdl_wait();
    asm volatile("" : "+l"(a_in), "+l"(x), "+l"(inv_in));
    float xsv[TM][CPW];
    float invv[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < T) {
            invv[i] = inv_in[i * 4 + s];
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) xsv[i][cc] = x[static_cast<size_t>(i) * 4 * D + row[cc]];
        }
    }
    for (int i = threadIdx.x; i < T * (RANK / 4); i += NW * 32) {
        const int tk = i / (RANK / 4), r4 = i - tk * (RANK / 4);
        const int e = r4 * 4;
        *reinterpret_cast<float4*>(a_sm + tk * ASTR + e + (e / PER) * APAD) = reinterpret_cast<const float4*>(a_in)[i];
    }
    __syncthreads();
    float acc[TM][CPW];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) acc[i][cc] = 0.f;
    if constexpr (!(MODE & 4)) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float wf[CPW][8];
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) {
                if constexpr (MODE & 1) {
                    wf[cc][0] = wf[cc][1] = wf[cc][2] = wf[cc][3] = __uint_as_float(wq[cc][q].x);
                    wf[cc][4] = wf[cc][5] = wf[cc][6] = wf[cc][7] = __uint_as_float(wq[cc][q].y);
                } else {
                    fp8x4(wq[cc][q].x, wf[cc]);
                    fp8x4(wq[cc][q].y, wf[cc] + 4);
                }
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i < T) {
                    const float* as = a_sm + i * ASTR;
                    const float4 a0 = *reinterpret_cast<const float4*>(as + j * (PER + APAD) + q * 8);
                    const float4 a1 = *reinterpret_cast<const float4*>(as + j * (PER + APAD) + q * 8 + 4);
#pragma unroll
                    for (int cc = 0; cc < CPW; ++cc) {
                        float d = 0.f;
                        d = fmaf(wf[cc][0], a0.x, d);
                        d = fmaf(wf[cc][1], a0.y, d);
                        d = fmaf(wf[cc][2], a0.z, d);
                        d = fmaf(wf[cc][3], a0.w, d);
                        d = fmaf(wf[cc][4], a1.x, d);
                        d = fmaf(wf[cc][5], a1.y, d);
                        d = fmaf(wf[cc][6], a1.z, d);
                        d = fmaf(wf[cc][7], a1.w, d);
                        acc[i][cc] = fmaf(d, ue8m0(sb[cc][q]), acc[i][cc]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < T) {
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) {
                float a = acc[i][cc];
                if constexpr (MODE & 2) {
                    if (lane == 0) mixed[static_cast<size_t>(i) * D + blockIdx.x * (NW * CPW) + cc * NW + warp] = a + xsv[i][cc] * invv[i] * sc[cc];
                } else {
                    a += __shfl_xor_sync(0xffffffffu, a, 1);
                    a += __shfl_xor_sync(0xffffffffu, a, 2);
                    a += __shfl_xor_sync(0xffffffffu, a, 4);
                    float p = apply_act<2>(a) * (xsv[i][cc] * invv[i] * sc[cc]);
                    p += __shfl_xor_sync(0xffffffffu, p, 8);
                    p += __shfl_xor_sync(0xffffffffu, p, 16);
                    if (lane == 0) mixed[static_cast<size_t>(i) * D + blockIdx.x * (NW * CPW) + cc * NW + warp] = 0.25f * p;
                }
            }
        }
    }
}

}
}

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static const int D = 2560, S = 4 * D, R = 320, kTmax = 8, kLayers = 48;
static const float kEps = 1e-6f, kAlphaD = 0.5f, kAlphaI = 0.25f;

struct Set {
    std::uint8_t *Wdq, *Wds, *Wuq, *Wus;
    std::uint16_t* Wi;
};
struct Io {
    float *scale, *x, *a, *inj, *inv, *mixed, *xbig;
    k::Q81* q8;
};
template <class T> static T* upload(const std::vector<T>& h) {
    void* p = nullptr;
    CK(cudaMalloc(&p, h.size() * sizeof(T)));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(p);
}
template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
static Set make_set(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) {
            c = std::uint8_t(rng() & 0xff);
            if ((c & 0x7f) == 0x7f) c &= 0xbf;
        }
        return v;
    };
    auto scales = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) c = std::uint8_t(108 + (rng() % 8));
        return v;
    };
    Set w{};
    w.Wdq = upload(codes(std::size_t(R) * S));
    w.Wds = upload(scales(std::size_t(R) * (S / 32)));
    w.Wuq = upload(codes(std::size_t(4) * D * R));
    w.Wus = upload(scales(std::size_t(4) * D * (R / 32)));
    std::vector<std::uint16_t> wi(std::size_t(4) * S);
    for (auto& u : wi) {
        const float f = nd(rng) * 0.02f;
        std::uint32_t b;
        std::memcpy(&b, &f, 4);
        u = std::uint16_t(b >> 16);
    }
    w.Wi = upload(wi);
    return w;
}

static void run_up_x(int uv, const Set& w, const Io& o, int T, bool q8, cudaStream_t s);
static void run(int variant, int part, const Set& w, const Io& o, int T, bool q8, cudaStream_t s) {
    if (variant >= 100) { run_up_x(variant, w, o, T, q8, s); return; }
    if (variant == 0 || part == 2) {
        k::hc_fp8_set_tf(1);
        if (!k::hc_pre_fused_fp8(w.Wdq, w.Wds, w.Wuq, w.Wus, w.Wi, o.scale, o.x, o.mixed, o.inj, o.a, o.inv, T, D, R, kEps, kAlphaD, kAlphaI, s, q8 ? static_cast<void*>(o.q8) : nullptr, part)) {
            std::fprintf(stderr, "launcher refused T=%d\n", T);
            std::exit(2);
        }
        return;
    }
    const dim3 grid(R / 5 + 4, 1);
    const unsigned nl0 = unsigned((std::size_t(4) * D * R) / 128), nl1 = unsigned((std::size_t(4) * D * (R / 32)) / 128);
#define DOWN_TG(TGV, PFV, MODEV) k::hc_launch(k::hc_down_tg_k<5, 5, TGV, PFV, MODEV>, grid, dim3(k::kThreads), 0, s, w.Wdq, w.Wds, w.Wi, ((MODEV) & 16) ? o.xbig : o.x, o.scale, o.a, o.inj, o.inv, D, R, kEps, kAlphaD, kAlphaI, T, \
                                       static_cast<const std::uint8_t*>(w.Wuq), nl0, static_cast<const std::uint8_t*>(w.Wus), nl1)
    if (variant == 1) DOWN_TG(1, 0, 0);
    else if (variant == 2) DOWN_TG(2, 0, 0);
    else if (variant == 3) DOWN_TG(4, 0, 0);
    else if (variant == 4) DOWN_TG(1, 1, 0);
    else if (variant == 10) DOWN_TG(1, 2, 0);
    else if (variant == 5) DOWN_TG(1, 0, 1);
    else if (variant == 6) DOWN_TG(1, 0, 2);
    else if (variant == 7) DOWN_TG(1, 0, 4);
    else if (variant == 8) DOWN_TG(1, 0, 8);
    else if (variant == 9) DOWN_TG(2, 0, 1);
    else if (variant == 11) DOWN_TG(1, 0, 16);
    else if (variant == 12) DOWN_TG(1, 0, 32);
    else if (variant == 13) DOWN_TG(2, 0, 32);
    else if (variant == 14) DOWN_TG(1, 0, 6);
    else if (variant == 15) DOWN_TG(2, 0, 6);
    else { std::fprintf(stderr, "no such variant\n"); std::exit(2); }
#undef DOWN_TG
    if (part & 2) {
        k::hc_fp8_set_tf(1);
        k::hc_pre_fused_fp8(w.Wdq, w.Wds, w.Wuq, w.Wus, w.Wi, o.scale, o.x, o.mixed, o.inj, o.a, o.inv, T, D, R, kEps, kAlphaD, kAlphaI, s, q8 ? static_cast<void*>(o.q8) : nullptr, 2);
    }
}
static void run_up_x(int uv, const Set& w, const Io& o, int T, bool q8, cudaStream_t s) {
    const std::size_t smem2 = std::size_t(T) * 320 * sizeof(float);
    const std::size_t smem_ship = k::hc_up_smem_bytes(T);
    if (uv == 101) {
        if (q8) {
            if (T <= 2) k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 4, true, false, 2, 3>, dim3(D / 32), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, o.q8, D, T);
            else if (T <= 4) k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 4, true, false, 4, 3>, dim3(D / 32), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, o.q8, D, T);
            else k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 4, true, false, 8, 3>, dim3(D / 32), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, o.q8, D, T);
        } else {
            if (T <= 2) k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 2, false, false, 2, 3>, dim3(D / 16), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, static_cast<k::Q81*>(nullptr), D, T);
            else if (T <= 4) k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 2, false, false, 4, 3>, dim3(D / 16), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, static_cast<k::Q81*>(nullptr), D, T);
            else k::hc_launch(k::hc_up_fp8_v2_k<320, 8, 2, false, false, 8, 3>, dim3(D / 16), dim3(256), smem_ship, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, static_cast<k::Q81*>(nullptr), D, T);
        }
    } else if (uv >= 102 && uv <= 107) {
        const int tm4 = T <= 4;
#define UPX(MODEV) do { if (tm4) k::hc_launch(k::hc_up_x_k<320, 8, 2, 4, MODEV>, dim3(D / 16), dim3(256), smem2 + 8 * 4 * sizeof(float) * T, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T); \
                       else k::hc_launch(k::hc_up_x_k<320, 8, 2, 8, MODEV>, dim3(D / 16), dim3(256), smem2 + 8 * 4 * sizeof(float) * T, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T); } while (0)
        if (uv == 102) UPX(0);
        else if (uv == 103) UPX(8);
        else if (uv == 104) UPX(1);
        else if (uv == 105) UPX(2);
        else if (uv == 106) UPX(4);
        else if (uv == 107) UPX(16);
#undef UPX
    } else if (uv >= 108 && uv <= 112) {
        const std::size_t sm = std::size_t(T) * (320 + 32) * sizeof(float);
        const int tm4 = T <= 4;
        if (uv == 108) {
            if (tm4) k::hc_launch(k::hc_up_x_k<320, 8, 2, 4, 8, 3>, dim3(D / 16), dim3(256), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
            else k::hc_launch(k::hc_up_x_k<320, 8, 2, 8, 8, 3>, dim3(D / 16), dim3(256), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
        } else if (uv == 109) {
            if (tm4) k::hc_launch(k::hc_up_x_k<320, 8, 4, 4, 8, 2>, dim3(D / 32), dim3(256), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
            else k::hc_launch(k::hc_up_x_k<320, 8, 4, 8, 8, 1>, dim3(D / 32), dim3(256), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
        } else if (uv == 110) {
            if (tm4) k::hc_launch(k::hc_up_x_k<320, 4, 2, 4, 8, 4>, dim3(D / 8), dim3(128), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
            else k::hc_launch(k::hc_up_x_k<320, 4, 2, 8, 8, 2>, dim3(D / 8), dim3(128), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
        } else if (uv == 111) {
            if (tm4) k::hc_launch(k::hc_up_x_k<320, 4, 4, 4, 8, 4>, dim3(D / 16), dim3(128), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
            else k::hc_launch(k::hc_up_x_k<320, 4, 4, 8, 8, 2>, dim3(D / 16), dim3(128), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
        } else {
            if (tm4) k::hc_launch(k::hc_up_x_k<320, 16, 2, 4, 8, 2>, dim3(D / 32), dim3(512), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
            else k::hc_launch(k::hc_up_x_k<320, 16, 2, 8, 8, 1>, dim3(D / 32), dim3(512), sm, s, w.Wuq, w.Wus, o.a, o.x, o.scale, o.inv, o.mixed, D, T);
        }
    } else {
        std::fprintf(stderr, "no such up variant\n");
        std::exit(2);
    }
}
static const char* kName[] = {"shipped tf", "tg=1", "tg=2", "tg=4", "tg1 +pf", "tg1 noconv", "tg1 no n*", "tg1 no ph1", "tg1 no dot", "tg2 noconv", "tg1 +bulk", "tg1 8 x copies", "tg1 1 chunk x", "tg2 1 chunk x", "tg1 n ready", "tg2 n ready"};
static const int kVariants = 15;
static const int kExact = 3;

static std::vector<unsigned char> snap(const Io& o, int T, bool q8, bool all) {
    std::vector<unsigned char> out;
    auto add = [&](const void* d, std::size_t bytes) {
        std::vector<unsigned char> h(bytes);
        CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
        out.insert(out.end(), h.begin(), h.end());
    };
    if (all) {
        add(o.mixed, sizeof(float) * std::size_t(T) * D);
        if (q8) add(o.q8, sizeof(k::Q81) * std::size_t(T) * D / 32);
    }
    add(o.inj, sizeof(float) * std::size_t(T) * 4);
    add(o.a, sizeof(float) * std::size_t(T) * R);
    add(o.inv, sizeof(float) * std::size_t(T) * 4);
    return out;
}
static void clear(const Io& o) {
    CK(cudaMemset(o.mixed, 0xff, sizeof(float) * std::size_t(kTmax) * D));
    CK(cudaMemset(o.q8, 0xff, sizeof(k::Q81) * std::size_t(kTmax) * D / 32));
    CK(cudaMemset(o.inj, 0xff, sizeof(float) * std::size_t(kTmax) * 4));
    CK(cudaMemset(o.a, 0xff, sizeof(float) * std::size_t(kTmax) * R));
    CK(cudaMemset(o.inv, 0xff, sizeof(float) * std::size_t(kTmax) * 4));
    CK(cudaDeviceSynchronize());
}

int main(int argc, char** argv) {
    int sets = 3;
    bool time_it = false, hot = false, nocheck = false;
    int cell_v = -1, cell_part = 1, cell_T = 4, cell_q8 = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--sets" && i + 1 < argc) sets = std::atoi(argv[++i]);
        else if (a == "--time") time_it = true;
        else if (a == "--hot") hot = true;
        else if (a == "--nocheck") nocheck = true;
        else if (a == "--cell" && i + 1 < argc) { if (std::sscanf(argv[++i], "%d,%d,%d,%d", &cell_v, &cell_part, &cell_T, &cell_q8) < 3) return 2; nocheck = true; }
        else { std::fprintf(stderr, "usage: hc_down_probe [--sets N] [--time]\n"); return 2; }
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("hc_down_probe: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    Io o{};
    {
        std::vector<float> sc(S);
        for (auto& f : sc) f = 0.8f + 0.4f * (rng() % 1000) / 1000.f;
        o.scale = upload(sc);
        o.x = dalloc<float>(std::size_t(kTmax) * S);
        o.xbig = dalloc<float>(std::size_t(68) * kTmax * S);
        o.a = dalloc<float>(std::size_t(kTmax) * R);
        o.inj = dalloc<float>(std::size_t(kTmax) * 4);
        o.inv = dalloc<float>(std::size_t(kTmax) * 4);
        o.mixed = dalloc<float>(std::size_t(kTmax) * D);
        o.q8 = dalloc<k::Q81>(std::size_t(kTmax) * D / 32);
    }
    int cells = 0, bad = 0;
    for (int si = 0; si < (nocheck ? 0 : sets); ++si) {
        const Set w = make_set(rng);
        std::vector<float> x(std::size_t(kTmax) * S);
        for (auto& f : x) f = nd(rng) * (1.0f + 0.5f * si);
        CK(cudaMemcpy(o.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int T = 1; T <= kTmax; ++T)
            for (int q8 = 0; q8 < 2; ++q8) {
                clear(o);
                run(0, 3, w, o, T, q8 != 0, st);
                CK(cudaStreamSynchronize(st));
                const auto ref = snap(o, T, q8 != 0, true);
                for (int v = 1; v <= kExact + 1; ++v) {
                    clear(o);
                    if (v == kExact + 1) {
                        run(0, 1, w, o, T, q8 != 0, st);
                        run(101, 2, w, o, T, q8 != 0, st);
                    } else run(v, 3, w, o, T, q8 != 0, st);
                    CK(cudaStreamSynchronize(st));
                    const auto got = snap(o, T, q8 != 0, true);
                    const bool eq = got == ref;
                    ++cells;
                    if (!eq) {
                        ++bad;
                        std::size_t first = 0;
                        while (first < got.size() && first < ref.size() && got[first] == ref[first]) ++first;
                        std::printf("  DIFFERS set %d T=%d q8=%d %s (first difference at byte %zu of %zu)\n", si, T, q8, v == kExact + 1 ? "up minb3" : kName[v], first, ref.size());
                    }
                }
            }
    }
    if (!nocheck) {
        int upcells = 0, upbad = 0;
        const Set w = make_set(rng);
        std::vector<float> x(std::size_t(kTmax) * S);
        for (auto& f : x) f = nd(rng);
        CK(cudaMemcpy(o.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int T = 1; T <= kTmax; ++T) {
            clear(o);
            run(0, 3, w, o, T, false, st);
            CK(cudaStreamSynchronize(st));
            const auto ref = snap(o, T, false, true);
            for (int uv : {102, 103, 108, 109, 110, 111, 112}) {
                clear(o);
                run(0, 1, w, o, T, false, st);
                run(uv, 2, w, o, T, false, st);
                CK(cudaStreamSynchronize(st));
                const auto got = snap(o, T, false, true);
                ++upcells;
                if (got != ref) { ++upbad; std::printf("  DIFFERS up variant %d T=%d\n", uv, T); }
            }
        }
        std::printf("%d up cells compared, %d differ\n", upcells, upbad);
        bad += upbad;
    }
    std::printf("%d cells compared, %d differ\n", cells, bad);
    if (cell_v >= 0) {
        std::vector<Set> ws;
        for (int l = 0; l < 12; ++l) ws.push_back(make_set(rng));
        std::vector<float> x(std::size_t(kTmax) * S);
        for (auto& f : x) f = nd(rng);
        CK(cudaMemcpy(o.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < kLayers; ++l) run(cell_v, cell_part, ws[hot ? 0 : l % 12], o, cell_T, cell_q8 != 0, st);
            CK(cudaStreamSynchronize(st));
        }
        std::printf("cell v=%d part=%d T=%d q8=%d done\n", cell_v, cell_part, cell_T, cell_q8);
        return 0;
    }
    if (time_it) {
        std::vector<Set> ws;
        for (int l = 0; l < 12; ++l) ws.push_back(make_set(rng));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int part : {1, 2, 3}) {
            for (int qm = 0; qm < (part == 1 ? 1 : 2); ++qm) {
                std::printf("us per layer, %s%s (weights %s, median of 30 chains of 48 layers)\n  T            1      2      3      4      8\n",
                            part == 1 ? "DOWN only" : part == 2 ? "UP only (shipped)" : "PAIR (down + shipped up)", part == 1 ? "" : qm ? ", Q8 output" : ", plain output", hot ? "L2-HOT: one set" : "L2-cold: 12 sets in rotation");
                static const int kUpVars[] = {0, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112};
                static const char* kUpNames[] = {"shipped", "up minb3", "copy", "padded a", "noconv", "no epilog", "no dot", "no wait", "pad 8x2 b3", "pad 8x4", "pad 4x2", "pad 4x4", "pad 16x2"};
                const int nvar = part == 2 ? (qm ? 2 : 13) : kVariants + 1;
                for (int vi = 0; vi < nvar; ++vi) {
                    const int v = part == 2 ? kUpVars[vi] : vi;
                    std::printf("  %-10s", part == 2 ? kUpNames[vi] : kName[v]);
                    for (int T : {1, 2, 3, 4, 8}) {
                        if (v == 3 && T > 4) { std::printf("      -"); continue; }
                        std::vector<double> t;
                        for (int r = 0; r < 32; ++r) {
                            CK(cudaEventRecord(e0, st));
                            for (int l = 0; l < kLayers; ++l) run(v, part, ws[hot ? 0 : l % 12], o, T, qm != 0, st);
                            CK(cudaEventRecord(e1, st));
                            CK(cudaEventSynchronize(e1));
                            float ms = 0;
                            CK(cudaEventElapsedTime(&ms, e0, e1));
                            if (r >= 2) t.push_back(double(ms) * 1000.0 / kLayers);
                        }
                        std::sort(t.begin(), t.end());
                        std::printf(" %6.2f", t[t.size() / 2]);
                    }
                    std::printf("\n");
                }
            }
        }
    }
    std::printf(bad ? "hc_down_probe: RED (%d of %d cells differ)\n" : "hc_down_probe: GREEN (%d cells, every byte equal)\n", bad ? bad : cells, cells);
    return bad ? 1 : 0;
}
