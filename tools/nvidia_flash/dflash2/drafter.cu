#include "drafter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace starlight::flash_next::dfdraft {
namespace {

constexpr float kEps = 1e-6f;
constexpr int kCH = 64;
constexpr int kMaxChunks = (kWin + kBlock + kCH - 1) / kCH;
constexpr int kPartStride = 130;
constexpr int kKp = 640;
constexpr int kPass = 64;

#define DF_CHECK(call)                                                                                                          \
    do {                                                                                                                        \
        const cudaError_t e_ = (call);                                                                                          \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("dflash drafter: ") + #call + ": " + cudaGetErrorString(e_)); \
    } while (0)

__device__ __forceinline__ float bf16f(std::uint16_t u) { return __uint_as_float(std::uint32_t(u) << 16); }
__device__ __forceinline__ std::uint16_t f2bf16(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int NT>
__device__ __forceinline__ float bsum(float v, float* sm) {
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += sm[i];
    return s;
}

__global__ void __launch_bounds__(256) tap_k(const float* __restrict__ x, int HC, int skip, int pos0, int slot, std::uint16_t* __restrict__ ring, const float* __restrict__ pend_y,
                                             const float* __restrict__ pend_inj, const float* __restrict__ abl_r) {
    __shared__ float sm[8];
    const int row = skip + blockIdx.x;
    const float* xr = x + std::size_t(row) * HC * kD;
    const float* yr = pend_y ? pend_y + std::size_t(row) * kD : nullptr;
    float dot = 0.f;
    if (yr && abl_r) {
        float p = 0.f;
        for (int c = threadIdx.x; c < kD; c += 256) p = fmaf(yr[c], abl_r[c], p);
        dot = bsum<256>(p, sm);
    }
    float g[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) g[s] = (yr && s < HC) ? pend_inj[std::size_t(row) * HC + s] : 0.f;
    std::uint16_t* dst = ring + std::size_t((pos0 + row) % kTapCap) * kFeat + std::size_t(slot) * kD;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float yy = yr ? (abl_r ? yr[c] - dot * abl_r[c] : yr[c]) : 0.f;
        float acc = 0.f;
        for (int s = 0; s < HC; ++s) acc += yr ? xr[std::size_t(s) * kD + c] + yy * g[s] : xr[std::size_t(s) * kD + c];
        dst[c] = f2bf16(acc * (1.f / float(HC)));
    }
}

__global__ void ring_f32_k(const std::uint16_t* __restrict__ ring, int pos0, float* __restrict__ out) {
    const int r = blockIdx.y;
    const std::uint16_t* src = ring + std::size_t((pos0 + r) % kTapCap) * kFeat;
    for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * 2; c < kFeat; c += gridDim.x * blockDim.x * 2) {
        const std::uint32_t two = *reinterpret_cast<const std::uint32_t*>(src + c);
        out[std::size_t(r) * kFeat + c] = __uint_as_float(two << 16);
        out[std::size_t(r) * kFeat + c + 1] = __uint_as_float(two & 0xffff0000u);
    }
}

__global__ void __launch_bounds__(256) add_rms_k(const float* __restrict__ a, const float* __restrict__ b, float* sum_out, const std::uint16_t* __restrict__ w, float* __restrict__ y) {
    __shared__ float sm[8];
    const std::size_t base = std::size_t(blockIdx.x) * kD;
    float v[kD / 256];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kD / 256; ++i) {
        const int c = threadIdx.x + i * 256;
        float t = a[base + c];
        if (b) t += b[base + c];
        v[i] = t;
        ss = fmaf(t, t, ss);
    }
    ss = bsum<256>(ss, sm);
    const float inv = 1.f / sqrtf(ss * (1.f / float(kD)) + kEps);
#pragma unroll
    for (int i = 0; i < kD / 256; ++i) {
        const int c = threadIdx.x + i * 256;
        if (sum_out) sum_out[base + c] = v[i];
        y[base + c] = v[i] * inv * (w ? bf16f(w[c]) : 1.f);
    }
}

__global__ void __launch_bounds__(64) ctx_kv_k(const float* __restrict__ ckv, int pos0, const std::uint16_t* __restrict__ k_norm_all, __half* __restrict__ kring, __half* __restrict__ vring) {
    __shared__ float sm[2];
    const int r = blockIdx.x, l = blockIdx.y / kNKV, g = blockIdx.y % kNKV, i = threadIdx.x;
    const float* kin = ckv + std::size_t(r) * (kNL * 2048) + std::size_t(l) * 2048 + std::size_t(g) * kHD;
    const float* vin = kin + 1024;
    const float a = kin[i], b = kin[i + 64];
    const float ss = bsum<64>(a * a + b * b, sm);
    const float inv = 1.f / sqrtf(ss * (1.f / float(kHD)) + kEps);
    const std::uint16_t* kn = k_norm_all + l * kHD;
    const float an = a * inv * bf16f(kn[i]), bn = b * inv * bf16f(kn[i + 64]);
    const int pos = pos0 + r;
    const double ang = double(pos) * pow(10000.0, -double(i) / 64.0);
    double sd, cd;
    sincos(ang, &sd, &cd);
    const float c = float(cd), s = float(sd);
    const std::size_t o = ((std::size_t(l) * kWin + pos % kWin) * kNKV + g) * kHD;
    kring[o + i] = __float2half_rn(an * c - bn * s);
    kring[o + i + 64] = __float2half_rn(bn * c + an * s);
    vring[o + i] = __float2half_rn(vin[i]);
    vring[o + i + 64] = __float2half_rn(vin[i + 64]);
}

__global__ void fill_block_k(const float* __restrict__ anchor, const float* __restrict__ mask_row, float* __restrict__ x) {
    for (int c = threadIdx.x + blockIdx.x * blockDim.x; c < kBlock * kD; c += gridDim.x * blockDim.x) x[c] = (c < kD) ? anchor[c] : mask_row[c % kD];
}

__global__ void __launch_bounds__(256) conv_k(const float* __restrict__ x, const float* __restrict__ kp, const std::uint16_t* __restrict__ base, int side, float* __restrict__ out) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x + blockIdx.y * blockDim.x; c < kD; c += gridDim.y * blockDim.x) {
        const int g = c >> 4;
        const float* kr = kp + std::size_t(r) * kKp + side * 2 * 160;
        const float c0 = bf16f(base[(side * 2 + 0) * kD + c]) + kr[g];
        float v = c0 * x[std::size_t(r) * kD + c];
        if (r > 0) v += (bf16f(base[(side * 2 + 1) * kD + c]) + kr[160 + g]) * x[std::size_t(r - 1) * kD + c];
        out[std::size_t(r) * kD + c] = v;
    }
}

struct BlockParams {
    int P;
    int nctx;
    int nchunk;
    int pad;
};

__global__ void __launch_bounds__(64) qk_prep_k(const float* __restrict__ q, const float* __restrict__ kv, const std::uint16_t* __restrict__ qn, const std::uint16_t* __restrict__ kn, const BlockParams* __restrict__ bp,
                                                float* __restrict__ qr, float* __restrict__ kr, float* __restrict__ vr) {
    __shared__ float sm[2];
    const int P = bp->P;
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (h >= kNH + kNKV) {
        const int g = h - kNH - kNKV;
        const float* v = kv + std::size_t(r) * 2048 + 1024 + g * kHD;
        float* o = vr + (std::size_t(r) * kNKV + g) * kHD;
        o[i] = v[i];
        o[i + 64] = v[i + 64];
        return;
    }
    const bool isq = h < kNH;
    const float* src = isq ? q + std::size_t(r) * (kNH * kHD) + h * kHD : kv + std::size_t(r) * 2048 + (h - kNH) * kHD;
    const std::uint16_t* w = isq ? qn : kn;
    const float a = src[i], b = src[i + 64];
    const float ss = bsum<64>(a * a + b * b, sm);
    const float inv = 1.f / sqrtf(ss * (1.f / float(kHD)) + kEps);
    const float an = a * inv * bf16f(w[i]), bn = b * inv * bf16f(w[i + 64]);
    const double ang = double(P + r) * pow(10000.0, -double(i) / 64.0);
    double sd, cd;
    sincos(ang, &sd, &cd);
    const float c = float(cd), s = float(sd);
    float* dst = isq ? qr + (std::size_t(r) * kNH + h) * kHD : kr + (std::size_t(r) * kNKV + (h - kNH)) * kHD;
    dst[i] = an * c - bn * s;
    dst[i + 64] = bn * c + an * s;
}

constexpr int kQS = kHD + 4;
constexpr std::size_t kAttnSmem = (32 * kQS + kCH * kQS + kCH * kHD + 32 * (kCH + 1)) * sizeof(float);

__device__ __forceinline__ void half8_to_f32(const uint4 u, float* f) {
    const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
        f[2 * i] = v.x;
        f[2 * i + 1] = v.y;
    }
}

__global__ void __launch_bounds__(256) attn_part_k(const float* __restrict__ qr, const float* __restrict__ kb, const float* __restrict__ vb, const __half* __restrict__ kring,
                                                   const __half* __restrict__ vring, int layer, const BlockParams* __restrict__ bp, float* __restrict__ part) {
    const int P = bp->P, nctx = bp->nctx, nchunk = bp->nchunk;
    if (int(blockIdx.x) >= nchunk) return;
    extern __shared__ __align__(16) float smem[];
    float* sq = smem;
    float* sk = sq + 32 * kQS;
    float* sv = sk + kCH * kQS;
    float* ss = sv + kCH * kHD;
    __shared__ float s_m[32], s_l[32];
    const int c = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const int j0 = c * kCH, nk = min(kCH, nctx + kBlock - j0);
    for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int qi = idx >> 5, d4 = idx & 31, hl = qi >> 3, r = qi & 7;
        *reinterpret_cast<float4*>(sq + qi * kQS + d4 * 4) = *reinterpret_cast<const float4*>(qr + (std::size_t(r) * kNH + g * 4 + hl) * kHD + d4 * 4);
    }
#pragma unroll
    for (int it = 0; it < kCH * 16 / 256; ++it) {
        const int idx = tid + it * 256;
        if (idx < nk * 16) {
            const int j = idx >> 4, d8 = idx & 15, jg = j0 + j;
            float kf[8], vf[8];
            if (jg < nctx) {
                const int slot = (P - nctx + jg) % kWin;
                const std::size_t o = ((std::size_t(layer) * kWin + slot) * kNKV + g) * kHD + d8 * 8;
                half8_to_f32(*reinterpret_cast<const uint4*>(kring + o), kf);
                half8_to_f32(*reinterpret_cast<const uint4*>(vring + o), vf);
            } else {
                const std::size_t o = (std::size_t(jg - nctx) * kNKV + g) * kHD + d8 * 8;
                const float4 k0 = *reinterpret_cast<const float4*>(kb + o), k1 = *reinterpret_cast<const float4*>(kb + o + 4);
                const float4 v0 = *reinterpret_cast<const float4*>(vb + o), v1 = *reinterpret_cast<const float4*>(vb + o + 4);
                kf[0] = k0.x; kf[1] = k0.y; kf[2] = k0.z; kf[3] = k0.w; kf[4] = k1.x; kf[5] = k1.y; kf[6] = k1.z; kf[7] = k1.w;
                vf[0] = v0.x; vf[1] = v0.y; vf[2] = v0.z; vf[3] = v0.w; vf[4] = v1.x; vf[5] = v1.y; vf[6] = v1.z; vf[7] = v1.w;
            }
            *reinterpret_cast<float4*>(sk + j * kQS + d8 * 8) = make_float4(kf[0], kf[1], kf[2], kf[3]);
            *reinterpret_cast<float4*>(sk + j * kQS + d8 * 8 + 4) = make_float4(kf[4], kf[5], kf[6], kf[7]);
            *reinterpret_cast<float4*>(sv + j * kHD + d8 * 8) = make_float4(vf[0], vf[1], vf[2], vf[3]);
            *reinterpret_cast<float4*>(sv + j * kHD + d8 * 8 + 4) = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
    }
    __syncthreads();
    {
        const int tq = tid & 15, tk = tid >> 4;
        const float* q0 = sq + (2 * tq) * kQS;
        const float* k0 = sk + (4 * tk) * kQS;
        float a[2][4] = {};
#pragma unroll 4
        for (int d = 0; d < kHD; d += 4) {
            const float4 x0 = *reinterpret_cast<const float4*>(q0 + d), x1 = *reinterpret_cast<const float4*>(q0 + kQS + d);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float4 y = *reinterpret_cast<const float4*>(k0 + kk * kQS + d);
                a[0][kk] += x0.x * y.x + x0.y * y.y + x0.z * y.z + x0.w * y.w;
                a[1][kk] += x1.x * y.x + x1.y * y.y + x1.z * y.z + x1.w * y.w;
            }
        }
        const float scale = rsqrtf(float(kHD));
#pragma unroll
        for (int qq = 0; qq < 2; ++qq)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) ss[(2 * tq + qq) * (kCH + 1) + 4 * tk + kk] = (4 * tk + kk < nk) ? a[qq][kk] * scale : -INFINITY;
    }
    __syncthreads();
    {
        const int q = tid >> 3, part8 = tid & 7;
        float* row = ss + q * (kCH + 1) + part8 * 8;
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, row[i]);
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float l = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = __expf(row[i] - m);
            row[i] = p;
            l += p;
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (part8 == 0) {
            s_m[q] = m;
            s_l[q] = l;
        }
    }
    __syncthreads();
    {
        const int d4 = tid & 31, qg = tid >> 5;
        float4 acc[4] = {};
        for (int j = 0; j < nk; ++j) {
            const float4 v = *reinterpret_cast<const float4*>(sv + j * kHD + d4 * 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p = ss[(4 * qg + i) * (kCH + 1) + j];
                acc[i].x += p * v.x;
                acc[i].y += p * v.y;
                acc[i].z += p * v.z;
                acc[i].w += p * v.w;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* o = part + ((std::size_t(g) * nchunk + c) * 32 + 4 * qg + i) * kPartStride + 2 + d4 * 4;
            o[0] = acc[i].x;
            o[1] = acc[i].y;
            o[2] = acc[i].z;
            o[3] = acc[i].w;
        }
    }
    if (tid < 32) {
        part[((std::size_t(g) * nchunk + c) * 32 + tid) * kPartStride + 0] = s_m[tid];
        part[((std::size_t(g) * nchunk + c) * 32 + tid) * kPartStride + 1] = s_l[tid];
    }
}

__global__ void __launch_bounds__(128) attn_comb_k(const float* __restrict__ part, const BlockParams* __restrict__ bp, float* __restrict__ ao) {
    const int nchunk = bp->nchunk;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int g = h >> 2, qi = (h & 3) * 8 + r;
    float M = -INFINITY;
    for (int c = 0; c < nchunk; ++c) M = fmaxf(M, part[((std::size_t(g) * nchunk + c) * 32 + qi) * kPartStride]);
    float den = 0.f, acc = 0.f;
    for (int c = 0; c < nchunk; ++c) {
        const float* p = part + ((std::size_t(g) * nchunk + c) * 32 + qi) * kPartStride;
        const float e = __expf(p[0] - M);
        den += p[1] * e;
        acc += p[2 + d] * e;
    }
    ao[std::size_t(r) * (kNH * kHD) + h * kHD + d] = acc / den;
}

__global__ void silu_mul_k(const float* __restrict__ gu, float* __restrict__ out) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kBlock * kFF; i += gridDim.x * blockDim.x) {
        const int r = i / kFF, c = i - r * kFF;
        const float g = gu[std::size_t(r) * 2 * kFF + c], u = gu[std::size_t(r) * 2 * kFF + kFF + c];
        out[i] = g / (1.f + expf(-g)) * u;
    }
}

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 deq8(std::uint32_t lo, std::uint32_t hi, float d) {
    auto b = [](std::uint32_t w, int i) { return float(static_cast<int>(w << (24 - 8 * i)) >> 24); };
    return make_uint4(pack_bf16(b(lo, 0) * d, b(lo, 1) * d), pack_bf16(b(lo, 2) * d, b(lo, 3) * d), pack_bf16(b(hi, 0) * d, b(hi, 1) * d), pack_bf16(b(hi, 2) * d, b(hi, 3) * d));
}
__device__ __forceinline__ uint4 deq4(std::uint32_t w, float d) {
    auto n = [](std::uint32_t x, int j) { return float(static_cast<int>((x >> (4 * j)) & 0xF) - 8); };
    return make_uint4(pack_bf16(n(w, 0) * d, n(w, 1) * d), pack_bf16(n(w, 2) * d, n(w, 3) * d), pack_bf16(n(w, 4) * d, n(w, 5) * d), pack_bf16(n(w, 6) * d, n(w, 7) * d));
}
__device__ __forceinline__ float scale_half(std::uint32_t two, int which) { return __half2float(__ushort_as_half(static_cast<unsigned short>(two >> (16 * which)))); }

template <int WB>
__device__ __forceinline__ void load_frags(uint4 (&f)[2][4], const std::uint8_t* wa, const std::uint8_t* wb, const std::uint16_t* sa, const std::uint16_t* sb, int s) {
    if constexpr (WB == 16) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            f[0][u] = ldg_stream(wa + s * 256 + u * 64);
            f[1][u] = ldg_stream(wb + s * 256 + u * 64);
        }
    } else if constexpr (WB == 8) {
        const uint4 r[2][2] = {{ldg_stream(wa + s * 128), ldg_stream(wa + s * 128 + 16)}, {ldg_stream(wb + s * 128), ldg_stream(wb + s * 128 + 16)}};
        const std::uint32_t sc[2] = {*reinterpret_cast<const std::uint32_t*>(sa + 2 * s), *reinterpret_cast<const std::uint32_t*>(sb + 2 * s)};
#pragma unroll
        for (int row = 0; row < 2; ++row)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 rr = r[row][u >> 1];
                f[row][u] = (u & 1) ? deq8(rr.z, rr.w, scale_half(sc[row], u >> 1)) : deq8(rr.x, rr.y, scale_half(sc[row], u >> 1));
            }
    } else {
        const uint4 r[2] = {ldg_stream(wa + s * 64), ldg_stream(wb + s * 64)};
        const std::uint32_t sc[2] = {*reinterpret_cast<const std::uint32_t*>(sa + 2 * s), *reinterpret_cast<const std::uint32_t*>(sb + 2 * s)};
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            f[row][0] = deq4(r[row].x, scale_half(sc[row], 0));
            f[row][1] = deq4(r[row].y, scale_half(sc[row], 0));
            f[row][2] = deq4(r[row].z, scale_half(sc[row], 1));
            f[row][3] = deq4(r[row].w, scale_half(sc[row], 1));
        }
    }
}

template <int NT, int WB>
__global__ void __launch_bounds__(128) gemm_k(const std::uint8_t* __restrict__ W, const std::uint16_t* __restrict__ Sc, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    if (row0 >= n_out) return;
    const int ks = n_in / int(gridDim.y), k_lo = int(blockIdx.y) * ks;
    const std::size_t row_bytes = std::size_t(n_in) * WB / 8;
    const std::uint8_t* wa = W + std::size_t(row0 + g) * row_bytes + std::size_t(k_lo) * WB / 8 + (WB == 16 ? 16 : WB == 8 ? 32 : 16) * t;
    const std::uint8_t* wb = wa + 8 * row_bytes;
    const std::uint16_t* sa = Sc ? Sc + std::size_t(row0 + g) * (n_in / 64) + k_lo / 64 : nullptr;
    const std::uint16_t* sb = Sc ? sa + 8 * (n_in / 64) : nullptr;
    const float* xa = x + std::size_t(g) * n_in + k_lo + 8 * t;
    float c[NT][4] = {};
    for (int s = 0; s < ks / 128; ++s) {
        uint4 f[2][4];
        load_frags<WB>(f, wa, wb, sa, sb, s);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float* xp = xa + std::size_t(nt) * 8 * n_in + s * 128 + 32 * u;
                const float4 l0 = *reinterpret_cast<const float4*>(xp), h0 = *reinterpret_cast<const float4*>(xp + 4);
                mma_bf16(c[nt], f[0][u].x, f[1][u].x, f[0][u].y, f[1][u].y, pack_bf16(l0.x, l0.y), pack_bf16(l0.z, l0.w));
                mma_bf16(c[nt], f[0][u].z, f[1][u].z, f[0][u].w, f[1][u].w, pack_bf16(h0.x, h0.y), pack_bf16(h0.z, h0.w));
            }
        }
    }
    float* yo = y + std::size_t(blockIdx.y) * (8 * NT) * n_out;
    const int r = row0 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float* yn = yo + std::size_t(nt) * 8 * n_out;
        yn[std::size_t(2 * t) * n_out + r] = c[nt][0];
        yn[std::size_t(2 * t + 1) * n_out + r] = c[nt][1];
        yn[std::size_t(2 * t) * n_out + r + 8] = c[nt][2];
        yn[std::size_t(2 * t + 1) * n_out + r + 8] = c[nt][3];
    }
}

__global__ void splitk_sum_k(const float* __restrict__ part, float* __restrict__ y, int split, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < split; ++k) s += part[std::size_t(k) * n + i];
    y[i] = s;
}

constexpr std::size_t kSplitFloats = std::size_t(1) << 20;

enum class WFmt { bf16 = 16, q8 = 8, q4 = 4 };

struct Mat {
    const void* w = nullptr;
    const std::uint16_t* sc = nullptr;
    WFmt f = WFmt::bf16;
};

Mat mat_rows(const Mat& m, int n_in, int row0) {
    const std::size_t r = static_cast<std::size_t>(row0), bytes = static_cast<std::size_t>(n_in) * static_cast<std::size_t>(m.f) / 8;
    return {static_cast<const std::uint8_t*>(m.w) + r * bytes, m.sc ? m.sc + r * (n_in / 64) : nullptr, m.f};
}

template <int WB>
void launch_gemm(const Mat& W, const float* x, float* dst, int n_in, int n_out, int rows, dim3 grid, cudaStream_t st) {
    const auto* w = static_cast<const std::uint8_t*>(W.w);
    switch (rows) {
        case 8: gemm_k<1, WB><<<grid, 128, 0, st>>>(w, W.sc, x, dst, n_in, n_out); break;
        case 16: gemm_k<2, WB><<<grid, 128, 0, st>>>(w, W.sc, x, dst, n_in, n_out); break;
        case 32: gemm_k<4, WB><<<grid, 128, 0, st>>>(w, W.sc, x, dst, n_in, n_out); break;
        case 64: gemm_k<8, WB><<<grid, 128, 0, st>>>(w, W.sc, x, dst, n_in, n_out); break;
        default: throw std::runtime_error("dflash gemm: rows must be 8, 16, 32 or 64");
    }
}

void gemm(const Mat& W, const float* x, float* y, float* part, int n_in, int n_out, int rows, cudaStream_t st) {
    const int tiles = n_out / 16;
    int split = 1;
    while (split < 8 && tiles * split < 512 && n_in % (split * 2 * 128) == 0 && std::size_t(split) * 2 * rows * n_out <= kSplitFloats) split *= 2;
    float* dst = split == 1 ? y : part;
    const dim3 grid((tiles + 3) / 4, split);
    switch (W.f) {
        case WFmt::bf16: launch_gemm<16>(W, x, dst, n_in, n_out, rows, grid, st); break;
        case WFmt::q8: launch_gemm<8>(W, x, dst, n_in, n_out, rows, grid, st); break;
        case WFmt::q4: launch_gemm<4>(W, x, dst, n_in, n_out, rows, grid, st); break;
    }
    if (split > 1) splitk_sum_k<<<(rows * n_out + 255) / 256, 256, 0, st>>>(part, y, split, rows * n_out);
}

__device__ __forceinline__ unsigned long long splitmix64_d(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct SelParams {
    int anchor, key_stride, coupled, gumbel, top_k;
    float temperature, top_p;
    unsigned long long seed, index0;
    double u[kSlots];
};

__global__ void __launch_bounds__(512) select_k(const std::uint16_t* __restrict__ pred_cb, const std::uint16_t* __restrict__ succ_cb, const float* __restrict__ hp, const unsigned long long* __restrict__ keys,
                                                SelParams sp, int* __restrict__ out) {
    __shared__ float s_a[kRank], s_score[kTopk], s_un[kTopk];
    __shared__ int s_id[kTopk], s_pick;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int pred = sp.anchor;
    for (int l = 0; l < kSlots; ++l) {
        if (tid < kTopk) {
            const unsigned long long key = keys[std::size_t(l) * sp.key_stride + tid];
            if (key) {
                const unsigned uu = static_cast<unsigned>(key >> 32);
                const unsigned bits = (uu & 0x80000000u) ? (uu & 0x7fffffffu) : ~uu;
                s_un[tid] = __uint_as_float(bits);
                s_id[tid] = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(key & 0xFFFFFFFFull));
            } else {
                s_un[tid] = -INFINITY;
                s_id[tid] = -1;
            }
        }
        if (tid < kRank) s_a[tid] = bf16f(pred_cb[std::size_t(pred) * kRank + tid]) * hp[(l + 1) * kRank + tid];
        __syncthreads();
        {
            const int id = s_id[w];
            float e = 0.f;
            if (id >= 0) {
                const uint4 bv = *reinterpret_cast<const uint4*>(succ_cb + std::size_t(id) * kRank + lane * 8);
                const std::uint32_t wd[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    e = fmaf(s_a[lane * 8 + 2 * j], __uint_as_float(wd[j] << 16), e);
                    e = fmaf(s_a[lane * 8 + 2 * j + 1], __uint_as_float(wd[j] & 0xffff0000u), e);
                }
                e = wsum(e);
            }
            if (lane == 0) s_score[w] = id >= 0 ? s_un[w] + e : -INFINITY;
        }
        __syncthreads();
        if (tid == 0) {
            int pick = 0;
            int ord[kTopk], m = 0;
            for (int c = 0; c < kTopk; ++c)
                if (s_id[c] >= 0) ord[m++] = c;
            if (m > 0 && !sp.coupled) {
                int bi = ord[0];
                for (int i = 1; i < m; ++i)
                    if (s_score[ord[i]] > s_score[bi]) bi = ord[i];
                pick = s_id[bi];
            } else if (m > 0) {
                for (int i = 1; i < m; ++i) {
                    const int c = ord[i];
                    int j = i - 1;
                    while (j >= 0 && (s_score[ord[j]] < s_score[c] || (s_score[ord[j]] == s_score[c] && s_id[ord[j]] > s_id[c]))) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = c;
                }
                const int n = min(m, sp.top_k);
                double p[kTopk];
                const double mx = static_cast<double>(s_score[ord[0]]);
                double sum = 0;
                for (int j = 0; j < n; ++j) {
                    p[j] = exp((static_cast<double>(s_score[ord[j]]) - mx) / static_cast<double>(sp.temperature));
                    sum += p[j];
                }
                double cum = 0;
                int keep = n;
                for (int j = 0; j < n; ++j) {
                    cum += p[j] / sum;
                    if (cum >= static_cast<double>(sp.top_p)) {
                        keep = j + 1;
                        break;
                    }
                }
                if (sp.gumbel) {
                    int best = s_id[ord[0]];
                    double best_key = __longlong_as_double(0x7FF0000000000000ll);
                    const unsigned long long ih = (sp.index0 + static_cast<unsigned long long>(l)) * 0xD6E8FEB86659FD93ull + 0x2545F4914F6CDD1Dull;
                    const unsigned long long sh = splitmix64_d(sp.seed);
                    for (int j = 0; j < keep; ++j) {
                        const int id = s_id[ord[j]];
                        const unsigned long long h = splitmix64_d(sh ^ ih ^ splitmix64_d(static_cast<unsigned long long>(id) + 0xA24BAED4963EE407ull));
                        const double uj = (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                        const double key = -log(uj) / p[j];
                        if (key < best_key) {
                            best_key = key;
                            best = id;
                        }
                    }
                    pick = best;
                } else {
                    double s2 = 0;
                    for (int j = 0; j < keep; ++j) s2 += p[j];
                    double r = sp.u[l] * s2;
                    pick = s_id[ord[keep - 1]];
                    for (int j = 0; j < keep; ++j) {
                        r -= p[j];
                        if (r < 0) {
                            pick = s_id[ord[j]];
                            break;
                        }
                    }
                }
            }
            s_pick = pick;
            out[l] = pick;
        }
        __syncthreads();
        pred = s_pick;
    }
}

struct TensorInfo {
    std::string dtype;
    std::vector<long long> dims;
    std::size_t off = 0, nbytes = 0;
};

std::uint64_t hash_ids(const std::vector<std::int64_t>& ids) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (std::int64_t v : ids) {
        const std::uint64_t u = static_cast<std::uint64_t>(v);
        for (int b = 0; b < 8; ++b) h = (h ^ ((u >> (8 * b)) & 0xff)) * 0x100000001B3ull;
    }
    return h;
}

}

std::uint64_t vocab_hash(const std::vector<std::int64_t>& old_ids) { return hash_ids(old_ids); }

struct Drafter::Impl {
    cudaStream_t st = nullptr;
    int vrows = 0;
    char* wbuf = nullptr;
    std::size_t wbytes = 0, sbytes = 0;
    int n_mat[3] = {0, 0, 0};
    struct Layer {
        Mat q, o, gu, down, attn_kp, mlp_kp;
        const std::uint16_t *attn_base, *mlp_base, *ln_in, *ln_post, *q_norm, *k_norm;
    } L[kNL] = {};
    Mat fc, hproj, kv_all;
    const std::uint16_t *hidden_norm = nullptr, *norm = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
    const float* mask_row = nullptr;
    std::uint16_t* kn_all = nullptr;
    char* sbuf = nullptr;
    std::uint16_t* tap_ring = nullptr;
    __half *kring = nullptr, *vring = nullptr;
    float *x0, *x1, *res, *h, *hi, *kp, *kp2, *qb, *kvb, *qr, *kr, *vr, *part, *ao, *ob, *ao2, *h2, *hi2, *gub, *mb, *db, *fin, *hp, *cf, *fcout, *ctxn, *ckv, *splitk;
    int* sel_out = nullptr;
    BlockParams* dpar = nullptr;
    cudaGraphExec_t gexec = nullptr;
    const float* g_anchor = nullptr;
    bool use_graph = true;
    int tap_lo = 0, tap_hi = 0, ctx_lo = 0, ctx_end = 0;
    Stats stats;
    bool sab_keep_stale = false, sab_skip_hash = false;

    ~Impl() {
        if (wbuf) cudaFree(wbuf);
        if (sbuf) cudaFree(sbuf);
        if (kn_all) cudaFree(kn_all);
        if (gexec) cudaGraphExecDestroy(gexec);
    }

    template <class T>
    const T* wp(const std::map<std::string, TensorInfo>& t, const char* name, std::size_t expect_bytes) const {
        const auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error(std::string("dflash sidecar: tensor missing: ") + name);
        if (it->second.nbytes != expect_bytes) throw std::runtime_error(std::string("dflash sidecar: tensor ") + name + " has " + std::to_string(it->second.nbytes) + " bytes, expected " + std::to_string(expect_bytes));
        return reinterpret_cast<const T*>(wbuf + it->second.off);
    }
    Mat mat(const std::map<std::string, TensorInfo>& t, const std::string& name, int n_out, int n_in) {
        const auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("dflash sidecar: tensor missing: " + name);
        Mat m;
        m.f = it->second.dtype == "BF16" ? WFmt::bf16 : it->second.dtype == "Q8G64" ? WFmt::q8 : it->second.dtype == "Q4G64" ? WFmt::q4 : WFmt(0);
        if (int(m.f) == 0) throw std::runtime_error("dflash sidecar: tensor " + name + " has dtype " + it->second.dtype + " (this build reads BF16, Q8G64, Q4G64 matrices)");
        const std::size_t cells = std::size_t(n_out) * std::size_t(n_in);
        m.w = wp<std::uint8_t>(t, name.c_str(), cells * std::size_t(m.f) / 8);
        if (m.f != WFmt::bf16) m.sc = wp<std::uint16_t>(t, (name + ".scale").c_str(), cells / 64 * 2);
        n_mat[m.f == WFmt::bf16 ? 0 : m.f == WFmt::q8 ? 1 : 2] += 1;
        return m;
    }
    void mm(const Mat& W, const float* x, float* y, int n_in, int n_out, int rows = 8) const { gemm(W, x, y, splitk, n_in, n_out, rows, st); }
};

Drafter::Drafter(const std::string& path, std::uint64_t expect_hash, int vocab_rows, cudaStream_t stream) : p_(new Impl) {
    Impl& I = *p_;
    I.st = stream;
    I.vrows = vocab_rows;
    if (const char* sb = std::getenv("STARLIGHT_FN_DFLASH_SABOTAGE")) {
        I.sab_keep_stale = std::strstr(sb, "keep_stale") != nullptr;
        I.sab_skip_hash = std::strstr(sb, "skip_hash") != nullptr;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("dflash sidecar: cannot open " + path);
    std::map<std::string, std::string> meta;
    std::map<std::string, TensorInfo> ten;
    std::string line;
    std::getline(f, line);
    if (line != "DF2SIDE1") throw std::runtime_error("dflash sidecar: " + path + " is not a DF2SIDE1 file");
    while (std::getline(f, line) && line != "end") {
        std::istringstream is(line);
        std::string kind, name;
        is >> kind >> name;
        if (kind == "meta") {
            std::string rest;
            std::getline(is, rest);
            meta[name] = rest.empty() ? rest : rest.substr(1);
        } else if (kind == "tensor") {
            TensorInfo t;
            int nd = 0;
            is >> t.dtype >> nd;
            t.dims.resize(static_cast<std::size_t>(nd));
            for (auto& d : t.dims) is >> d;
            is >> t.off >> t.nbytes;
            if (!is) throw std::runtime_error("dflash sidecar: malformed tensor line: " + line);
            ten[name] = t;
        }
    }
    auto need = [&](const char* key) -> std::string {
        const auto it = meta.find(key);
        if (it == meta.end()) throw std::runtime_error(std::string("dflash sidecar: header lacks ") + key);
        return it->second;
    };
    const std::string kind_str = need("kind");
    if (need("version") != "1" || kind_str.rfind("dflash2-sidecar-", 0) != 0) throw std::runtime_error("dflash sidecar: unsupported version / kind " + kind_str);
    if (std::stoi(need("block")) != kBlock || std::stoi(need("window")) != kWin || std::stoi(need("topk")) != kTopk || std::stoi(need("rank")) != kRank)
        throw std::runtime_error("dflash sidecar: geometry differs from this build (block / window / topk / rank)");
    if (need("tap_layers") != "5,15,25,35,45") throw std::runtime_error("dflash sidecar: tap layers " + need("tap_layers") + " differ from this build");
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(expect_hash));
    if (!I.sab_skip_hash && (std::stoi(need("vocab_rows")) != vocab_rows || need("vocab_hash") != hex))
        throw std::runtime_error("dflash sidecar: baked for another vocabulary (sidecar: " + need("vocab_rows") + " rows, hash " + need("vocab_hash") + "; served: " + std::to_string(vocab_rows) + " rows, hash " + hex +
                                 ") -- its codebooks would score candidates with other tokens' rows; re-run convert_sidecar.py against the served GGUF");

    std::size_t first = ~std::size_t(0), last = 0;
    for (const auto& kv : ten) {
        first = std::min(first, kv.second.off);
        last = std::max(last, kv.second.off + kv.second.nbytes);
    }
    I.wbytes = last - first;
    DF_CHECK(cudaMalloc(reinterpret_cast<void**>(&I.wbuf), I.wbytes));
    for (auto& kv : ten) kv.second.off -= first;
    {
        constexpr std::size_t kChunk = 32u << 20;
        char* stage = nullptr;
        DF_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stage), kChunk));
        try {
            for (const auto& kv : ten) {
                f.clear();
                f.seekg(static_cast<std::streamoff>(kv.second.off + first));
                for (std::size_t done = 0; done < kv.second.nbytes;) {
                    const std::size_t c = std::min(kChunk, kv.second.nbytes - done);
                    f.read(stage, static_cast<std::streamsize>(c));
                    if (!f) throw std::runtime_error("dflash sidecar: short read of " + kv.first);
                    DF_CHECK(cudaMemcpy(I.wbuf + kv.second.off + done, stage, c, cudaMemcpyHostToDevice));
                    done += c;
                }
            }
        } catch (...) {
            cudaFreeHost(stage);
            throw;
        }
        cudaFreeHost(stage);
    }
    const std::size_t V = static_cast<std::size_t>(vocab_rows);
    I.fc = I.mat(ten, "fc", kD, kFeat);
    I.hidden_norm = I.wp<std::uint16_t>(ten, "hidden_norm", kD * 2);
    I.norm = I.wp<std::uint16_t>(ten, "norm", kD * 2);
    I.hproj = I.mat(ten, "hproj", kRank, kD);
    I.pred_cb = I.wp<std::uint16_t>(ten, "pred_cb", V * kRank * 2);
    I.succ_cb = I.wp<std::uint16_t>(ten, "succ_cb", V * kRank * 2);
    I.mask_row = I.wp<float>(ten, "mask_row", kD * 4);
    I.kv_all = I.mat(ten, "kv_all", kNL * 2048, kD);
    for (int l = 0; l < kNL; ++l) {
        const std::string pre = "l" + std::to_string(l) + ".";
        auto nm = [&](const char* s) { return pre + s; };
        Impl::Layer& y = I.L[l];
        y.q = I.mat(ten, nm("q"), kNH * kHD, kD);
        y.o = I.mat(ten, nm("o"), kD, kNH * kHD);
        y.gu = I.mat(ten, nm("gu"), 2 * kFF, kD);
        y.down = I.mat(ten, nm("down"), kD, kFF);
        y.attn_kp = I.mat(ten, nm("attn_kp"), kKp, kD);
        y.mlp_kp = I.mat(ten, nm("mlp_kp"), kKp, kD);
        y.attn_base = I.wp<std::uint16_t>(ten, nm("attn_base").c_str(), std::size_t(4) * kD * 2);
        y.mlp_base = I.wp<std::uint16_t>(ten, nm("mlp_base").c_str(), std::size_t(4) * kD * 2);
        y.ln_in = I.wp<std::uint16_t>(ten, nm("ln_in").c_str(), kD * 2);
        y.ln_post = I.wp<std::uint16_t>(ten, nm("ln_post").c_str(), kD * 2);
        y.q_norm = I.wp<std::uint16_t>(ten, nm("q_norm").c_str(), kHD * 2);
        y.k_norm = I.wp<std::uint16_t>(ten, nm("k_norm").c_str(), kHD * 2);
    }
    DF_CHECK(cudaMalloc(reinterpret_cast<void**>(&I.kn_all), std::size_t(kNL) * kHD * 2));
    for (int l = 0; l < kNL; ++l) DF_CHECK(cudaMemcpy(I.kn_all + l * kHD, I.L[l].k_norm, kHD * 2, cudaMemcpyDeviceToDevice));

    auto align = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) {
        const std::size_t o = off;
        off += align(bytes);
        return o;
    };
    const std::size_t o_tap = take(std::size_t(kTapCap) * kFeat * 2), o_k = take(std::size_t(kNL) * kWin * kNKV * kHD * 2), o_v = take(std::size_t(kNL) * kWin * kNKV * kHD * 2);
    std::size_t o_x0, o_x1, o_res, o_h, o_hi, o_kp, o_kp2, o_qb, o_kvb, o_qr, o_kr, o_vr, o_part, o_ao, o_ob, o_ao2, o_h2, o_hi2, o_gub, o_mb, o_db, o_fin, o_hp, o_cf, o_fcout, o_ctxn, o_ckv, o_sel, o_split;
    const std::size_t R = kBlock * sizeof(float);
    o_x0 = take(R * kD); o_x1 = take(R * kD); o_res = take(R * kD); o_h = take(R * kD); o_hi = take(R * kD);
    o_kp = take(R * kKp); o_kp2 = take(R * kKp);
    o_qb = take(R * kNH * kHD); o_kvb = take(R * 2048); o_qr = take(R * kNH * kHD); o_kr = take(R * kNKV * kHD); o_vr = take(R * kNKV * kHD);
    o_part = take(std::size_t(kNKV) * kMaxChunks * 32 * kPartStride * sizeof(float));
    o_ao = take(R * kNH * kHD); o_ob = take(R * kD); o_ao2 = take(R * kD); o_h2 = take(R * kD); o_hi2 = take(R * kD);
    o_gub = take(R * 2 * kFF); o_mb = take(R * kFF); o_db = take(R * kD); o_fin = take(R * kD);
    o_hp = take(R * kRank);
    const std::size_t RP = kPass * sizeof(float);
    o_cf = take(RP * kFeat); o_fcout = take(RP * kD); o_ctxn = take(RP * kD); o_ckv = take(RP * kNL * 2048);
    o_sel = take(kSlots * sizeof(int));
    o_split = take(kSplitFloats * sizeof(float));
    const std::size_t o_par = take(sizeof(BlockParams));
    I.sbytes = off;
    DF_CHECK(cudaMalloc(reinterpret_cast<void**>(&I.sbuf), I.sbytes));
    DF_CHECK(cudaMemset(I.sbuf, 0, I.sbytes));
    auto F = [&](std::size_t o) { return reinterpret_cast<float*>(I.sbuf + o); };
    I.tap_ring = reinterpret_cast<std::uint16_t*>(I.sbuf + o_tap);
    I.kring = reinterpret_cast<__half*>(I.sbuf + o_k);
    I.vring = reinterpret_cast<__half*>(I.sbuf + o_v);
    I.x0 = F(o_x0); I.x1 = F(o_x1); I.res = F(o_res); I.h = F(o_h); I.hi = F(o_hi); I.kp = F(o_kp); I.kp2 = F(o_kp2);
    I.qb = F(o_qb); I.kvb = F(o_kvb); I.qr = F(o_qr); I.kr = F(o_kr); I.vr = F(o_vr); I.part = F(o_part);
    I.ao = F(o_ao); I.ob = F(o_ob); I.ao2 = F(o_ao2); I.h2 = F(o_h2); I.hi2 = F(o_hi2);
    I.gub = F(o_gub); I.mb = F(o_mb); I.db = F(o_db); I.fin = F(o_fin); I.hp = F(o_hp);
    I.cf = F(o_cf); I.fcout = F(o_fcout); I.ctxn = F(o_ctxn); I.ckv = F(o_ckv); I.splitk = F(o_split);
    I.sel_out = reinterpret_cast<int*>(I.sbuf + o_sel);
    I.dpar = reinterpret_cast<BlockParams*>(I.sbuf + o_par);
    if (const char* e = std::getenv("STARLIGHT_FN_DFLASH_GRAPH")) I.use_graph = e[0] != '0';
    DF_CHECK(cudaFuncSetAttribute(attn_part_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kAttnSmem)));
    std::fprintf(stderr, "dflash: drafter loaded from %s: weights %.1f MiB + rings/scratch %.1f MiB on the device (%d bf16 + %d q8g64 + %d q4g64 matrices; vocabulary %d rows, hash %016llx)\n", path.c_str(), double(I.wbytes) / 1048576.0,
                 double(I.sbytes) / 1048576.0, I.n_mat[0], I.n_mat[1], I.n_mat[2], vocab_rows, static_cast<unsigned long long>(expect_hash));
}

Drafter::~Drafter() = default;

std::size_t Drafter::device_bytes() const { return p_->wbytes + p_->sbytes + std::size_t(kNL) * kHD * 2; }
int Drafter::vocab_rows() const { return p_->vrows; }
const float* Drafter::slots() const { return p_->fin + kD; }
Drafter::Stats Drafter::stats() const { return p_->stats; }
void Drafter::state(int* a, int* b, int* c, int* d) const {
    *a = p_->tap_lo;
    *b = p_->tap_hi;
    *c = p_->ctx_lo;
    *d = p_->ctx_end;
}

void Drafter::forget() {
    p_->tap_lo = p_->tap_hi = p_->ctx_lo = p_->ctx_end = 0;
}

void Drafter::tap_rows(int slot, const float* x, int rows, int pos0, int HC, const float* pend_y, const float* pend_inj, const float* abl_r) {
    Impl& I = *p_;
    if (slot < 0 || slot >= kNTap || rows < 1 || HC < 1 || HC > 8) throw std::runtime_error("dflash tap_rows: bad arguments");
    const int skip = std::max(0, rows - kTapCap);
    if (slot == 0) {
        const int pos = pos0 + skip, n = rows - skip, end = pos + n;
        if (I.tap_hi == I.tap_lo || pos > I.tap_hi || pos < I.tap_lo) I.tap_lo = pos;
        I.tap_hi = end;
        if (pos < I.ctx_end && !I.sab_keep_stale) {
            if (pos <= I.ctx_lo) I.ctx_lo = I.ctx_end = pos;
            else I.ctx_end = pos;
        }
        I.stats.taps += static_cast<std::uint64_t>(n);
    }
    tap_k<<<rows - skip, 256, 0, I.st>>>(x, HC, skip, pos0, slot, I.tap_ring, pend_y, pend_inj, abl_r);
    DF_CHECK(cudaGetLastError());
}

int Drafter::prepare(int P) {
    Impl& I = *p_;
    if (P < 0 || P > I.tap_hi || I.tap_hi == I.tap_lo) return -1;
    if (I.ctx_end > P) {
        I.ctx_end = P;
        I.ctx_lo = std::min(I.ctx_lo, I.ctx_end);
    }
    const int attend_lo = std::max(0, P - kWin);
    const int tap_ok_lo = std::max(I.tap_lo, I.tap_hi - kTapCap);
    const int a = std::max({I.ctx_end, attend_lo, tap_ok_lo});
    if (a > P) return -1;
    if (a > I.ctx_end) I.ctx_lo = I.ctx_end = a;
    for (int p0 = a; p0 < P; p0 += kPass) {
        const int n = std::min(kPass, P - p0);
        const int rows = n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : 64;
        ring_f32_k<<<dim3(16, n), 256, 0, I.st>>>(I.tap_ring, p0, I.cf);
        I.mm(I.fc, I.cf, I.fcout, kFeat, kD, rows);
        add_rms_k<<<n, 256, 0, I.st>>>(I.fcout, nullptr, nullptr, I.hidden_norm, I.ctxn);
        I.mm(I.kv_all, I.ctxn, I.ckv, kD, kNL * 2048, rows);
        ctx_kv_k<<<dim3(n, kNL * kNKV), 64, 0, I.st>>>(I.ckv, p0, I.kn_all, I.kring, I.vring);
        DF_CHECK(cudaGetLastError());
        I.stats.ctx_rows += static_cast<std::uint64_t>(n);
    }
    I.ctx_end = P;
    I.ctx_lo = std::max(I.ctx_lo, P - kWin);
    return I.ctx_lo;
}

static void block_launches(Drafter::Impl& I, const float* anchor_row) {
    const cudaStream_t st = I.st;
    fill_block_k<<<8, 256, 0, st>>>(anchor_row, I.mask_row, I.x0);
    const float* xin = I.x0;
    for (int l = 0; l < kNL; ++l) {
        const Drafter::Impl::Layer& w = I.L[l];
        add_rms_k<<<kBlock, 256, 0, st>>>(xin, l == 0 ? nullptr : I.res, I.res, w.ln_in, I.h);
        I.mm(w.attn_kp, I.h, I.kp, kD, kKp);
        conv_k<<<dim3(kBlock, 2), 256, 0, st>>>(I.h, I.kp, w.attn_base, 0, I.hi);
        I.mm(w.q, I.hi, I.qb, kD, kNH * kHD);
        I.mm(mat_rows(I.kv_all, kD, l * 2048), I.hi, I.kvb, kD, 2048);
        qk_prep_k<<<dim3(kBlock, kNH + 2 * kNKV), 64, 0, st>>>(I.qb, I.kvb, w.q_norm, w.k_norm, I.dpar, I.qr, I.kr, I.vr);
        attn_part_k<<<dim3(kMaxChunks, kNKV), 256, kAttnSmem, st>>>(I.qr, I.kr, I.vr, I.kring, I.vring, l, I.dpar, I.part);
        attn_comb_k<<<dim3(kBlock, kNH), 128, 0, st>>>(I.part, I.dpar, I.ao);
        I.mm(w.o, I.ao, I.ob, kNH * kHD, kD);
        conv_k<<<dim3(kBlock, 2), 256, 0, st>>>(I.ob, I.kp, w.attn_base, 1, I.ao2);
        add_rms_k<<<kBlock, 256, 0, st>>>(I.ao2, I.res, I.res, w.ln_post, I.h2);
        I.mm(w.mlp_kp, I.h2, I.kp2, kD, kKp);
        conv_k<<<dim3(kBlock, 2), 256, 0, st>>>(I.h2, I.kp2, w.mlp_base, 0, I.hi2);
        I.mm(w.gu, I.hi2, I.gub, kD, 2 * kFF);
        silu_mul_k<<<64, 256, 0, st>>>(I.gub, I.mb);
        I.mm(w.down, I.mb, I.db, kFF, kD);
        conv_k<<<dim3(kBlock, 2), 256, 0, st>>>(I.db, I.kp2, w.mlp_base, 1, I.x1);
        xin = I.x1;
    }
    add_rms_k<<<kBlock, 256, 0, st>>>(xin, I.res, nullptr, I.norm, I.fin);
    DF_CHECK(cudaGetLastError());
}

void Drafter::block(const float* anchor_row, int P, int lo) {
    Impl& I = *p_;
    const int nctx = P - lo;
    if (nctx < 0 || nctx > kWin) throw std::runtime_error("dflash block: window out of range");
    const BlockParams bp{P, nctx, (nctx + kBlock + kCH - 1) / kCH, 0};
    DF_CHECK(cudaMemcpyAsync(I.dpar, &bp, sizeof(bp), cudaMemcpyHostToDevice, I.st));
    if (!I.use_graph) {
        block_launches(I, anchor_row);
    } else {
        if (!I.gexec || I.g_anchor != anchor_row) {
            if (I.gexec) DF_CHECK(cudaGraphExecDestroy(I.gexec));
            I.gexec = nullptr;
            cudaGraph_t g = nullptr;
            DF_CHECK(cudaStreamBeginCapture(I.st, cudaStreamCaptureModeThreadLocal));
            block_launches(I, anchor_row);
            DF_CHECK(cudaStreamEndCapture(I.st, &g));
            const cudaError_t e = cudaGraphInstantiate(&I.gexec, g, 0);
            cudaGraphDestroy(g);
            DF_CHECK(e);
            I.g_anchor = anchor_row;
        }
        DF_CHECK(cudaGraphLaunch(I.gexec, I.st));
    }
    I.stats.blocks += 1;
}

void Drafter::select(const unsigned long long* keys, int key_stride, int anchor_id, const Select& sel, int* out) {
    Impl& I = *p_;
    if (anchor_id < 0 || anchor_id >= I.vrows) throw std::runtime_error("dflash select: anchor id outside the served vocabulary");
    I.mm(I.hproj, I.fin, I.hp, kD, kRank);
    SelParams sp{};
    sp.anchor = anchor_id;
    sp.key_stride = key_stride;
    sp.coupled = sel.coupled ? 1 : 0;
    sp.gumbel = sel.gumbel ? 1 : 0;
    sp.top_k = std::max(1, std::min(sel.top_k, kTopk));
    sp.temperature = sel.temperature;
    sp.top_p = sel.top_p;
    sp.seed = sel.seed;
    sp.index0 = sel.index0;
    for (int i = 0; i < kSlots; ++i) sp.u[i] = sel.u[i];
    select_k<<<1, 512, 0, I.st>>>(I.pred_cb, I.succ_cb, I.hp, keys, sp, out);
    DF_CHECK(cudaGetLastError());
    I.stats.selects += 1;
}

}
