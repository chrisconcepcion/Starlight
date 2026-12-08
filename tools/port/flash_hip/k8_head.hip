#include "k8_head.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace starlight::flash_next::k {
namespace {

struct Q81Blk {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36, "Q8_1 block");

constexpr int kRowsPerTile = 32;
constexpr int kSteps = 40;
constexpr int kGroups = 80;
constexpr int kNb = 10;
constexpr int kQ6Bytes = 210;

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}
__device__ __forceinline__ uint32_t ld16(const char* p, uint32_t o) { return *reinterpret_cast<const uint16_t*>(p + o); }
__device__ __forceinline__ float h2f(uint32_t h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }
__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key2f(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

__device__ __forceinline__ float q6k_elem(const char* b, int e) {
    const int n = e >> 7, r = e & 127, l = r & 31, qd = r >> 5;
    const uint32_t qlb = static_cast<uint8_t>(b[n * 64 + l + (qd & 1) * 32]);
    const int lo = (qd >> 1) ? static_cast<int>(qlb >> 4) : static_cast<int>(qlb & 0xF);
    const int hb = (static_cast<uint8_t>(b[128 + n * 32 + l]) >> (2 * qd)) & 3;
    const int q = (lo | (hb << 4)) - 32;
    const int sc = static_cast<int8_t>(b[192 + n * 8 + (l >> 4) + 2 * qd]);
    return h2f(ld16(b, 208)) * static_cast<float>(sc) * static_cast<float>(q);
}

__global__ void __launch_bounds__(256) k8_build_k(const char* __restrict__ w6, uint32_t* __restrict__ codes, uint16_t* __restrict__ scl, int n_out, long long n_groups) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= n_groups) return;
    const int row = static_cast<int>(gid / kGroups), g = static_cast<int>(gid % kGroups);
    float w[32];
    if (row < n_out) {
        const char* b = w6 + (static_cast<size_t>(row) * kNb + (g >> 3)) * kQ6Bytes;
#pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = q6k_elem(b, (g & 7) * 32 + i);
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += w[i] * w[i];
    const float rms = sqrtf(ss * (1.f / 32.f));
    float best_err = INFINITY, best_d = 0.f;
    int c[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) c[i] = 2;
    if (rms > 0.f) {
        const float mult[5] = {0.8f, 0.9f, 1.0f, 1.1f, 1.25f};
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            const float d = __half2float(__float2half_rn((rms + 1e-12f) * (0.996f * mult[m])));
            if (!(d > 0.f)) continue;
            float err = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float q = fminf(1.f, fmaxf(-2.f, floorf(w[i] / d)));
                const float e = (q + 0.5f) * d - w[i];
                err += e * e;
            }
            if (err < best_err) { best_err = err; best_d = d; }
        }
        if (best_d > 0.f) {
#pragma unroll
            for (int i = 0; i < 32; ++i) c[i] = static_cast<int>(fminf(1.f, fmaxf(-2.f, floorf(w[i] / best_d)))) + 2;
        }
    }
    const int tile = row / kRowsPerTile, lane = row % kRowsPerTile, j = g >> 1, hf = g & 1;
    const size_t cell = (static_cast<size_t>(tile) * kSteps + j) * kRowsPerTile + lane;
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        uint32_t dw = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int q = 0; q < 4; ++q) dw |= static_cast<uint32_t>(c[16 * mm + 4 * q + b]) << (8 * b + 2 * q);
        codes[cell * 4 + 2 * hf + mm] = dw;
    }
    scl[cell * 2 + hf] = __half_as_ushort(__float2half_rn(best_d));
}

__device__ __forceinline__ int dot16(uint32_t w, int4 a, int acc) {
    acc = dp4a_s8(static_cast<int>(w & 0x03030303u), a.x, acc);
    acc = dp4a_s8(static_cast<int>((w >> 2) & 0x03030303u), a.y, acc);
    acc = dp4a_s8(static_cast<int>((w >> 4) & 0x03030303u), a.z, acc);
    acc = dp4a_s8(static_cast<int>((w >> 6) & 0x03030303u), a.w, acc);
    return acc;
}

__global__ void __launch_bounds__(128) k8_scan_k(const uint4* __restrict__ codes, const uint32_t* __restrict__ scl, const Q81Blk* __restrict__ x, float* __restrict__ scores,
                                                  unsigned long long* __restrict__ gmax, unsigned epoch, int n_out, const unsigned char* __restrict__ valid, K8Excl excl) {
    __shared__ __attribute__((aligned(16))) int aq[kSteps * 16];
    __shared__ __attribute__((aligned(16))) float4 am[kSteps];
    __shared__ uint32_t wk[4];
    for (int i = threadIdx.x; i < kSteps * 16; i += 128) aq[i] = reinterpret_cast<const int*>(x[i >> 3].qs)[i & 7];
    if (threadIdx.x < kSteps) {
        const Q81Blk& b0 = x[2 * threadIdx.x];
        const Q81Blk& b1 = x[2 * threadIdx.x + 1];
        am[threadIdx.x] = make_float4(__half2float(b0.d), -1.5f * __half2float(b0.s), __half2float(b1.d), -1.5f * __half2float(b1.s));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
    const int row = tile * kRowsPerTile + lane;
    float acc = 0.f;
    if (tile * kRowsPerTile < n_out) {
        const uint4* cp = codes + static_cast<size_t>(tile) * (kSteps * kRowsPerTile) + lane;
        const uint32_t* sp = scl + static_cast<size_t>(tile) * (kSteps * kRowsPerTile) + lane;
#pragma unroll 1
        for (int jb = 0; jb < kSteps; jb += 8) {
            uint4 c[8];
            uint32_t s2[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                c[k] = cp[(jb + k) * kRowsPerTile];
                s2[k] = sp[(jb + k) * kRowsPerTile];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j = jb + k;
                const int4* a4 = reinterpret_cast<const int4*>(aq) + 4 * j;
                int i0 = dot16(c[k].x, a4[0], 0);
                i0 = dot16(c[k].y, a4[1], i0);
                int i1 = dot16(c[k].z, a4[2], 0);
                i1 = dot16(c[k].w, a4[3], i1);
                const float4 m = am[j];
                acc = fmaf(h2f(s2[k] & 0xffffu), fmaf(m.x, static_cast<float>(i0), m.y), acc);
                acc = fmaf(h2f(s2[k] >> 16), fmaf(m.z, static_cast<float>(i1), m.w), acc);
            }
        }
        if (row < n_out) scores[row] = acc;
    }
    bool ok = row < n_out;
    if (ok && valid != nullptr && valid[row] == 0) ok = false;
    for (int e = 0; e < excl.n; ++e)
        if (excl.id[e] == row) ok = false;
    const float mx = warp_max32(ok ? acc : -INFINITY);
    if (lane == 0) wk[warp] = f2key(mx);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t kk = wk[0];
        for (int w = 1; w < 4; ++w) kk = kk > wk[w] ? kk : wk[w];
        atomicMax(gmax, (static_cast<unsigned long long>(epoch) << 32) | kk);
    }
}

__device__ __forceinline__ float k8_exact_row(const char* __restrict__ w6, const Q81Blk* __restrict__ x, int row, int lane) {
    const int iqs = lane;
    const int bq8 = 4 * (iqs / 16) + (iqs % 16) / 8;
    const uint32_t sc_off = 192u + 8u * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const uint32_t vl_off = 4u * iqs;
    const uint32_t vh_off = 128u + 4u * (8 * (iqs / 16) + iqs % 8);
    const char* wrow = w6 + static_cast<size_t>(row) * (kNb * kQ6Bytes);
    float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kbx = 0; kbx < kNb; ++kbx) {
        const char* wb = wrow + kbx * kQ6Bytes;
        const Q81Blk* xb = x + kbx * 8;
        const uint32_t vl = ld16(wb, vl_off) | (ld16(wb, vl_off + 2) << 16);
        const uint32_t vh = (ld16(wb, vh_off) | (ld16(wb, vh_off + 2) << 16)) >> vh_shift;
        const int s0 = static_cast<int8_t>(wb[sc_off]), s1 = static_cast<int8_t>(wb[sc_off + 4]);
        const float d = h2f(ld16(wb, 208));
        const int u0 = reinterpret_cast<const int*>(xb[bq8].qs)[iqs % 8];
        const int u1 = reinterpret_cast<const int*>(xb[bq8 + 2].qs)[iqs % 8];
        const float d0 = __half2float(xb[bq8].d), d1 = __half2float(xb[bq8 + 2].d);
        const int vi0 = static_cast<int>(__vsubss4(((vl >> 0) & 0x0f0f0f0fu) | ((((vh >> 0)) << 4) & 0x30303030u), 0x20202020u));
        const int vi1 = static_cast<int>(__vsubss4(((vl >> 4) & 0x0f0f0f0fu) | ((((vh >> 4)) << 4) & 0x30303030u), 0x20202020u));
        float sumf = 0.0f;
        sumf += d0 * static_cast<float>(dp4a_s8(vi0, u0, 0) * s0);
        sumf += d1 * static_cast<float>(dp4a_s8(vi1, u1, 0) * s1);
        t[kbx & 3] += d * sumf;
    }
    float tot = t[0];
    tot += t[1];
    tot += t[2];
    tot += t[3];
    return warp_sum32(tot);
}

__global__ void __launch_bounds__(128) k8_rescore_k(const char* __restrict__ w6, const Q81Blk* __restrict__ x, float* __restrict__ logits, const unsigned long long* __restrict__ gmax, unsigned epoch,
                                                     float delta, int n_out) {
    __shared__ int cand[256];
    __shared__ int ncand;
    if (threadIdx.x == 0) ncand = 0;
    __syncthreads();
    const unsigned long long gw = *gmax;
    float thr = INFINITY;
    if (static_cast<unsigned>(gw >> 32) == epoch) {
        const float gm = key2f(static_cast<uint32_t>(gw));
        if (gm > -INFINITY) thr = gm - delta;
    }
    const int base = blockIdx.x * 256;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int r = base + e * 128 + threadIdx.x;
        if (r < n_out) {
            const float sv = logits[r];
            if (sv >= thr) {
                const int p = atomicAdd(&ncand, 1);
                cand[p] = r;
            } else {
                logits[r] = -INFINITY;
            }
        }
    }
    __syncthreads();
    const int nc = ncand;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int c = warp; c < nc; c += 4) {
        const int row = cand[c];
        const float v = k8_exact_row(w6, x, row, lane);
        if (lane == 0) logits[row] = v;
    }
}

}

bool k8_supported(int n_in, int n_out) { return n_in == kSteps * 64 && n_out > 0; }

std::size_t k8_shadow_bytes(int n_in, int n_out) {
    (void)n_in;
    const std::size_t tiles = (static_cast<std::size_t>(n_out) + kRowsPerTile - 1) / kRowsPerTile;
    return tiles * kSteps * kRowsPerTile * (16 + 4);
}

void k8_build_shadow(const void* q6k_rows, void* shadow, int n_in, int n_out, hipStream_t s) {
    (void)n_in;
    const std::size_t tiles = (static_cast<std::size_t>(n_out) + kRowsPerTile - 1) / kRowsPerTile;
    uint32_t* codes = static_cast<uint32_t*>(shadow);
    uint16_t* scl = reinterpret_cast<uint16_t*>(static_cast<char*>(shadow) + tiles * kSteps * kRowsPerTile * 16);
    const long long n_groups = static_cast<long long>(tiles) * kRowsPerTile * kGroups;
    k8_build_k<<<dim3(static_cast<unsigned>((n_groups + 255) / 256)), dim3(256), 0, s>>>(static_cast<const char*>(q6k_rows), codes, scl, n_out, n_groups);
}

void k8_scan(const void* shadow, const void* x_q8_1, float* scores, unsigned long long* gmax, unsigned epoch, int n_in, int n_out, const unsigned char* valid, const K8Excl& excl, hipStream_t s) {
    (void)n_in;
    const std::size_t tiles = (static_cast<std::size_t>(n_out) + kRowsPerTile - 1) / kRowsPerTile;
    const uint4* codes = static_cast<const uint4*>(shadow);
    const uint32_t* scl = reinterpret_cast<const uint32_t*>(static_cast<const char*>(shadow) + tiles * kSteps * kRowsPerTile * 16);
    k8_scan_k<<<dim3(static_cast<unsigned>((tiles + 3) / 4)), dim3(128), 0, s>>>(codes, scl, static_cast<const Q81Blk*>(x_q8_1), scores, gmax, epoch, n_out, valid, excl);
}

void k8_rescore(const void* q6k_rows, const void* x_q8_1, float* logits, const unsigned long long* gmax, unsigned epoch, float delta, int n_in, int n_out, hipStream_t s) {
    (void)n_in;
    k8_rescore_k<<<dim3(static_cast<unsigned>((n_out + 255) / 256)), dim3(128), 0, s>>>(static_cast<const char*>(q6k_rows), static_cast<const Q81Blk*>(x_q8_1), logits, gmax, epoch, delta, n_out);
}

}
