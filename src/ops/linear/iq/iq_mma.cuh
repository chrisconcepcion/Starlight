#pragma once

#include "core/pdl.cuh"
#include "ops/linear/iq/iq_gemv.cuh"

#include <atomic>
#include <cstdlib>

namespace starlight::ops::detail::iq {

constexpr int kMmaMaxColumns = 64;
constexpr int kMmaMaxWarps   = 8;

constexpr int kRefSms = 70;

__host__ __device__ constexpr int scale_to_sms(int at_ref, int sms) {
    return sms <= 0 ? at_ref : (at_ref * sms + kRefSms / 2) / kRefSms;
}

inline int device_sms() {
    static std::atomic<int> cache[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { return kRefSms; }
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) { return kRefSms; }
        cache[dev].store(sms, std::memory_order_relaxed);
        v = sms;
    }
    return v;
}

inline int plan_sms() {
    static const int forced = [] {
        const char* e = std::getenv("STARLIGHT_IQ_PLAN_SMS");
        const int v   = (e != nullptr && *e != '\0') ? std::atoi(e) : 0;
        return (v > 0 && v <= 1024) ? v : 0;
    }();
    return forced > 0 ? forced : device_sms();
}

__host__ __device__ constexpr int mma_min_tokens_for(int fmt, int sms, bool fused_swiglu = false) {
    return fmt == kFmtIq4Xs ? ((!fused_swiglu && sms > 0 && sms < kRefSms) ? 3 : 5) : (fmt == kFmtIq3Xxs ? 3 : 2);
}

constexpr int kAttrDevices = 16;
inline int attr_device() {
    int dev = 0;
    return (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kAttrDevices) ? dev : -1;
}

#ifndef STARLIGHT_IQ_MMA_ABL
#define STARLIGHT_IQ_MMA_ABL 0
#endif
#ifndef STARLIGHT_IQ_MMA_ST4
#define STARLIGHT_IQ_MMA_ST4 2
#endif
#ifndef STARLIGHT_IQ_MMA_ST3
#define STARLIGHT_IQ_MMA_ST3 2
#endif
#ifndef STARLIGHT_IQ_MMA_SIGN_TABLE
#define STARLIGHT_IQ_MMA_SIGN_TABLE 0
#endif
constexpr bool kMmaSignTable = STARLIGHT_IQ_MMA_SIGN_TABLE != 0;

template <int FMT>
struct MmaCfg;
template <>
struct MmaCfg<kFmtIq4Xs> {
    static constexpr int kStages = STARLIGHT_IQ_MMA_ST4, kSrb = 136, kGran = 17, kCp = 8;
};
template <>
struct MmaCfg<kFmtIq3S> {
    static constexpr int kStages = STARLIGHT_IQ_MMA_ST3, kSrb = 112, kGran = 28, kCp = 4;
};
template <>
struct MmaCfg<kFmtIq3Xxs> {
    static constexpr int kStages = STARLIGHT_IQ_MMA_ST3, kSrb = 100, kGran = 25, kCp = 4;
};

template <int FMT>
__host__ __device__ constexpr int mma_table_bytes() {
    return FMT == kFmtIq4Xs ? 0
           : (kMmaSignTable ? table_entries<FMT>() * 4 : (FMT == kFmtIq3S ? 512 : 256) * 4);
}

template <int FMT>
__host__ __device__ constexpr std::size_t mma_smem_bytes(int ns, int warps, int nt) {
    const std::size_t ring = static_cast<std::size_t>(mma_table_bytes<FMT>()) +
                             static_cast<std::size_t>(warps) * MmaCfg<FMT>::kStages * ns * 16 * MmaCfg<FMT>::kSrb;
    const std::size_t red = static_cast<std::size_t>(warps) * ns * nt * 4 * 32 * sizeof(float);
    return ring > red ? ring : red;
}

__host__ __device__ constexpr std::size_t mma_act_bytes(int tokpad, int k) {
    return static_cast<std::size_t>(k >> 5) * tokpad * 32 + static_cast<std::size_t>(k >> 5) * tokpad * sizeof(float);
}

__device__ __forceinline__ void mma_s8(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

template <int BYTES>
__device__ __forceinline__ void cp_async_bytes(void* smem_dst, const void* gsrc, bool valid = true) {
    const std::uint32_t d = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_size    = valid ? BYTES : 0;
    static_assert(BYTES == 16 || BYTES == 8 || BYTES == 4, "cp.async granule");
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gsrc), "r"(src_size));
    } else if constexpr (BYTES == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(gsrc), "r"(src_size));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(gsrc), "r"(src_size));
    }
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

constexpr int kAct8SbBytes = 2304;

template <bool kTiledV, int kPerm>
__global__ __launch_bounds__(64) void iq_quantize_act_mma_kernel(const std::uint16_t* __restrict__ x,
                                                                std::uint8_t* __restrict__ out, int K, int T_valid,
                                                                int k_heads) {
    pdl::trigger_dependents();
#ifdef STARLIGHT_IQ_PDL_DELAY
    for (int i = 0; i < 300; ++i) { __nanosleep(100); }
#endif
    const int nb = K >> 5;
    const int b  = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (b >= nb) { return; }
    const int tp = gridDim.y;
    const std::size_t sb_base = static_cast<std::size_t>(b >> 3) * kAct8SbBytes;
    const int sb8             = b & 7;
#ifdef STARLIGHT_ACT8_BREAK
    constexpr int kScaleSwap = 1;
#else
    constexpr int kScaleSwap = 0;
#endif
    float* od = tp == 8 ? reinterpret_cast<float*>(out + sb_base + 2048 + (sb8 >> 1) * 64 + (t >> 1) * 16 + (sb8 & 1) * 8 + ((t & 1) ^ kScaleSwap) * 4)
                        : reinterpret_cast<float*>(out + static_cast<std::size_t>(nb) * tp * 32) + static_cast<std::size_t>(b) * tp + t;
    uint4* oq = reinterpret_cast<uint4*>(out + (static_cast<std::size_t>(b) * tp + t) * 32);
    auto store8 = [&](const std::uint32_t (&w)[8]) {
        std::uint8_t* dst = out + sb_base + (sb8 >> 1) * 512 + t * 64 + (sb8 & 1) * 8;
#pragma unroll
        for (int g = 0; g < 4; ++g) { *reinterpret_cast<uint2*>(dst + g * 16) = make_uint2(w[2 * g], w[2 * g + 1]); }
    };
    if (t >= T_valid) {
        *od = 0.0f;
        if (tp == 8) {
            const std::uint32_t z[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
            store8(z);
        } else {
            oq[0] = make_uint4(0U, 0U, 0U, 0U);
            oq[1] = make_uint4(0U, 0U, 0U, 0U);
        }
        return;
    }
    int src_b = b;
    if constexpr (kTiledV) {
        const int head_g  = b >> 2;
        const int v_per_k = (K >> 7) / k_heads;
        const int head_e  = (head_g % k_heads) * v_per_k + head_g / k_heads;
        src_b             = (head_e << 2) | (b & 3);
    }
    const uint4* p =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * K + static_cast<std::size_t>(src_b) * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 v                  = p[c];
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[c * 8 + 2 * i]     = __uint_as_float(words[i] << 16);
            f[c * 8 + 2 * i + 1] = __uint_as_float(words[i] & 0xffff0000U);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) { amax = fmaxf(amax, fabsf(f[i])); }
    const float d = amax / 127.0f;
    *od           = d;
    std::uint32_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        std::uint32_t pk = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(f[4 * i + j] / d));
            pk |= static_cast<std::uint32_t>(q & 0xFF) << (8 * j);
        }
        packed[i] = pk;
    }
    if (tp == 8) {
        if constexpr (kPerm == 1) {
            const std::uint32_t w[8] = {packed[0], packed[4], packed[1], packed[5], packed[2], packed[6], packed[3], packed[7]};
            store8(w);
        } else {
            store8(packed);
        }
    } else if constexpr (kPerm == 1) {
        oq[0] = make_uint4(packed[0], packed[4], packed[1], packed[5]);
        oq[1] = make_uint4(packed[2], packed[6], packed[3], packed[7]);
    } else {
        oq[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        oq[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

template <int FMT>
struct MmaRow;
template <>
struct MmaRow<kFmtIq4Xs> {
    std::uint32_t sh, sl;
    float d;
};
template <>
struct MmaRow<kFmtIq3S> {
    float d;
};
template <>
struct MmaRow<kFmtIq3Xxs> {
    float d;
};

template <int FMT>
__device__ __forceinline__ MmaRow<FMT> mma_row_load(const std::uint8_t* bp) {
    MmaRow<FMT> r;
    if constexpr (FMT == kFmtIq4Xs) {
        const uint2 h = *reinterpret_cast<const uint2*>(bp);
        r.d           = half_bits_to_float(h.x & 0xFFFFU);
        r.sh          = h.x >> 16;
        r.sl          = h.y;
    } else {
        r.d = half_bits_to_float(*reinterpret_cast<const std::uint16_t*>(bp));
    }
    return r;
}

template <int FMT>
__device__ __forceinline__ void mma_stage_table(std::uint32_t* s_tab, int tid, int nthreads) {
    if constexpr (FMT != kFmtIq4Xs) {
        if constexpr (kMmaSignTable) {
            constexpr int kEntries   = table_entries<FMT>();
            constexpr int kGridMask  = FMT == kFmtIq3S ? 511 : 255;
            constexpr int kShift     = FMT == kFmtIq3S ? 9 : 8;
            const std::uint32_t* src = FMT == kFmtIq3S ? tables::kIq3sGridDev : tables::kIq3xxsGridDev;
            for (int i = tid; i < kEntries; i += nthreads) {
                const std::uint32_t g = src[i & kGridMask];
                const std::uint32_t x = ((static_cast<std::uint32_t>(i) >> kShift) * 0x00204081U) & 0x01010101U;
                s_tab[i]              = (g ^ (x * 0xFFU)) + x;
            }
        } else {
            constexpr int kEntries   = FMT == kFmtIq3S ? 512 : 256;
            const std::uint32_t* src = FMT == kFmtIq3S ? tables::kIq3sGridDev : tables::kIq3xxsGridDev;
            for (int i = tid; i < kEntries; i += nthreads) { s_tab[i] = src[i]; }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ std::uint32_t apply_signs(std::uint32_t g, std::uint32_t nib) {
    const std::uint32_t x = (nib * 0x00204081U) & 0x01010101U;
    return (g ^ (x * 0xFFU)) + x;
}

template <int FMT>
__device__ __forceinline__ void mma_decode(const std::uint8_t* __restrict__ bp, const MmaRow<FMT>& r,
                                           const std::uint32_t* __restrict__ tab, int sb, int tig, int& lo, int& hi,
                                           float& ws) {
    if constexpr (FMT == kFmtIq4Xs) {
        const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(bp + 8 + 16 * sb + 4 * tig);
        const int2 v          = table16(static_cast<int>(w));
        lo                    = v.x;
        hi                    = v.y;
        const int lsx = static_cast<int>(((r.sl >> (4 * sb)) & 0x0FU) | (((r.sh >> (2 * sb)) & 0x03U) << 4));
#ifdef STARLIGHT_IQ_CELL_BREAK
        ws = r.d * static_cast<float>((sb & 1) ? 32 - lsx : lsx - 32);
#else
        ws = r.d * static_cast<float>(lsx - 32);
#endif
    } else if constexpr (FMT == kFmtIq3S) {
        const std::uint32_t qs2 = *reinterpret_cast<const std::uint16_t*>(bp + 2 + 8 * sb + 2 * tig);
        const std::uint32_t qhb = bp[66 + sb];
        const std::uint32_t sg  = bp[74 + 4 * sb + tig];
        const int g0            = 2 * tig;
        const std::uint32_t h0  = (qhb << (8 - g0)) & 0x100U;
        const std::uint32_t h1  = (qhb << (7 - g0)) & 0x100U;
        if constexpr (kMmaSignTable) {
            lo = static_cast<int>(tab[(qs2 & 0xFFU) | h0 | ((sg & 0x0FU) << 9)]);
            hi = static_cast<int>(tab[(qs2 >> 8) | h1 | ((sg >> 4) << 9)]);
        } else {
            lo = static_cast<int>(apply_signs(tab[(qs2 & 0xFFU) | h0], sg & 0x0FU));
            hi = static_cast<int>(apply_signs(tab[(qs2 >> 8) | h1], sg >> 4));
        }
        ws = r.d * static_cast<float>(1 + 2 * static_cast<int>((bp[106 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0FU));
    } else {
        const std::uint32_t qs2 = *reinterpret_cast<const std::uint16_t*>(bp + 2 + 8 * sb + 2 * tig);
        const std::uint32_t aux = ld32_u16(bp + 66 + 4 * sb);
        const std::uint32_t s7  = (aux >> (7 * tig)) & 0x7FU;
        const std::uint32_t s8  = s7 | ((static_cast<std::uint32_t>(__popc(s7)) & 1U) << 7);
        if constexpr (kMmaSignTable) {
            lo = static_cast<int>(tab[(qs2 & 0xFFU) | ((s8 & 0x0FU) << 8)]);
            hi = static_cast<int>(tab[(qs2 >> 8) | ((s8 >> 4) << 8)]);
        } else {
            lo = static_cast<int>(apply_signs(tab[qs2 & 0xFFU], s8 & 0x0FU));
            hi = static_cast<int>(apply_signs(tab[qs2 >> 8], s8 >> 4));
        }
        ws = r.d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    }
}

template <int FMT, int NT, int NS, class Epilogue>
__global__ __launch_bounds__(32 * kMmaMaxWarps) void iq_mma_kernel(const std::uint8_t* __restrict__ W,
                                                                const std::uint8_t* __restrict__ act, int N, int K,
                                                                int t_valid, int ks, Epilogue ep) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    constexpr int TP        = NT * 8;
    constexpr int BS        = block_bytes(FMT);
    constexpr int kStages   = MmaCfg<FMT>::kStages;
    constexpr int CPB       = MmaCfg<FMT>::kCp;
    constexpr int kGran     = MmaCfg<FMT>::kGran;
    constexpr int SRB       = MmaCfg<FMT>::kSrb;
    constexpr int STAGE     = NS * 16 * SRB;
    constexpr int kTabBytes = mma_table_bytes<FMT>();
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nwarps          = blockDim.x >> 5;
    const int tiles_per_block = nwarps / ks;
    const int tile            = blockIdx.x * tiles_per_block + wid / ks;
    const int kpart           = wid % ks;
    const int ntiles          = N >> 4;
    const bool live           = tile < ntiles;

    const std::uint32_t* s_tab = reinterpret_cast<const std::uint32_t*>(smem);
    mma_stage_table<FMT>(reinterpret_cast<std::uint32_t*>(smem), threadIdx.x, blockDim.x);
    std::uint8_t* wsm = smem + kTabBytes + static_cast<std::size_t>(wid) * kStages * STAGE;

    const int nblk   = K >> 8;
    const int cnt    = live ? (nblk - kpart + ks - 1) / ks : 0;
    const float* asc = reinterpret_cast<const float*>(act + static_cast<std::size_t>(K >> 5) * TP * 32);
    const std::size_t wbytes = static_cast<std::size_t>(N) * NS * nblk * BS;

    auto shim_of = [](int chunk) { return FMT == kFmtIq4Xs ? 0 : ((chunk & 1) << 1); };
    auto issue = [&](int stage, int chunk) {
#if STARLIGHT_IQ_MMA_ABL == 1
        return;
#endif
        std::uint8_t* dst0 = wsm + stage * STAGE;
        const int shim     = shim_of(chunk);
        for (int i = lane; i < NS * 16 * kGran; i += 32) {
            const int row  = i / kGran;
            const int c    = i - row * kGran;
            const int grow = (row >> 4) * N + tile * 16 + (row & 15);
            const std::size_t addr =
                (static_cast<std::size_t>(grow) * nblk + static_cast<std::size_t>(chunk)) * BS - shim + c * CPB;
            cp_async_bytes<CPB>(dst0 + row * SRB + c * CPB, W + addr, addr < wbytes);
        }
    };

    float acc[NS][NT][4];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[s][nt][i] = 0.0f; }
        }
    }

    uint4 bqr[NT == 1 ? 4 : 1];
    float4 asr[NT == 1 ? 4 : 1];
    auto load_b = [&](int q, int chunk) {
        if constexpr (NT == 1) {
            const std::uint8_t* ab = act + static_cast<std::size_t>(chunk) * kAct8SbBytes;
            bqr[q]                 = *reinterpret_cast<const uint4*>(ab + q * 512 + lane * 16);
            asr[q]                 = *reinterpret_cast<const float4*>(ab + 2048 + q * 64 + tig * 16);
        }
    };
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < cnt) { issue(s, kpart + s * ks); }
        cp_async_commit();
    }
#ifndef STARLIGHT_IQ_PDL_BREAK
    pdl::wait_for_dependencies();
#endif
    if constexpr (NT == 1) {
        if (cnt > 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { load_b(q, kpart); }
        }
    }
    for (int it = 0; it < cnt; ++it) {
        cp_async_wait<kStages - 2>();
        __syncwarp();
        if (it + kStages - 1 < cnt) { issue((it + kStages - 1) % kStages, kpart + (it + kStages - 1) * ks); }
        cp_async_commit();
        const std::uint8_t* st = wsm + (it % kStages) * STAGE;
        const int chunk        = kpart + it * ks;
#if STARLIGHT_IQ_MMA_ABL == 2
        acc[0][0][0] += static_cast<float>(*reinterpret_cast<const int*>(st + lane * 4));
        continue;
#endif
        const int shim = shim_of(chunk);
        const std::uint8_t* rp[NS][2];
        MmaRow<FMT> rr[NS][2];
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            rp[s][0] = st + (s * 16 + gid) * SRB + shim;
            rp[s][1] = st + (s * 16 + gid + 8) * SRB + shim;
            rr[s][0] = mma_row_load<FMT>(rp[s][0]);
            rr[s][1] = mma_row_load<FMT>(rp[s][1]);
        }
        const int sbg0 = chunk * 8;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            std::uint32_t a[NS][4];
            float ws[NS][2];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                int lo0, hi0, lo1, hi1;
                mma_decode<FMT>(rp[s][0], rr[s][0], s_tab, sb, tig, lo0, hi0, ws[s][0]);
                mma_decode<FMT>(rp[s][1], rr[s][1], s_tab, sb, tig, lo1, hi1, ws[s][1]);
                a[s][0] = static_cast<std::uint32_t>(lo0);
                a[s][1] = static_cast<std::uint32_t>(lo1);
                a[s][2] = static_cast<std::uint32_t>(hi0);
                a[s][3] = static_cast<std::uint32_t>(hi1);
            }
            const int sbg = sbg0 + sb;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint2 bq;
                float2 as;
                if constexpr (NT == 1) {
                    const uint4 bv = bqr[sb >> 1];
                    const float4 av = asr[sb >> 1];
                    bq              = (sb & 1) ? make_uint2(bv.z, bv.w) : make_uint2(bv.x, bv.y);
                    as              = (sb & 1) ? make_float2(av.z, av.w) : make_float2(av.x, av.y);
                } else {
                    bq = *reinterpret_cast<const uint2*>(act + (static_cast<std::size_t>(sbg) * TP + nt * 8 + gid) * 32 + tig * 8);
                    as = *reinterpret_cast<const float2*>(asc + static_cast<std::size_t>(sbg) * TP + nt * 8 + 2 * tig);
                }
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    int c[4];
                    mma_s8(c, a[s], bq.x, bq.y);
                    acc[s][nt][0] += static_cast<float>(c[0]) * (ws[s][0] * as.x);
                    acc[s][nt][1] += static_cast<float>(c[1]) * (ws[s][0] * as.y);
                    acc[s][nt][2] += static_cast<float>(c[2]) * (ws[s][1] * as.x);
                    acc[s][nt][3] += static_cast<float>(c[3]) * (ws[s][1] * as.y);
                }
            }
            if constexpr (NT == 1) {
                if ((sb & 1) && it + 1 < cnt) { load_b(sb >> 1, kpart + (it + 1) * ks); }
            }
        }
    }
    cp_async_wait<0>();

    if (ks > 1) {
        __syncthreads();
        float* red    = reinterpret_cast<float*>(smem);
        const int tib = wid / ks;
        if (kpart > 0) {
#pragma unroll
            for (int s = 0; s < NS; ++s) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        red[((((tib * ks + kpart) * NS + s) * NT + nt) * 4 + i) * 32 + lane] = acc[s][nt][i];
                    }
                }
            }
        }
        __syncthreads();
        if (kpart > 0) { return; }
        for (int kp = 1; kp < ks; ++kp) {
#pragma unroll
            for (int s = 0; s < NS; ++s) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[s][nt][i] += red[((((tib * ks + kp) * NS + s) * NT + nt) * 4 + i) * 32 + lane];
                    }
                }
            }
        }
    }
    if (!live) { return; }
    const int row0 = tile * 16 + gid;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tk = nt * 8 + 2 * tig;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = tk + h;
#ifdef STARLIGHT_IQ_CELL_BREAK_PAD
            if (true) {
#else
            if (tok < t_valid) {
#endif
                if constexpr (NS == 1) {
                    ep.apply(row0, tok, acc[0][nt][h]);
                    ep.apply(row0 + 8, tok, acc[0][nt][2 + h]);
                } else {
                    ep.apply2(row0, tok, acc[0][nt][h], acc[1][nt][h]);
                    ep.apply2(row0 + 8, tok, acc[0][nt][2 + h], acc[1][nt][2 + h]);
                }
            }
        }
    }
}

struct SwigluMmaEpilogue {
    std::uint16_t* out;
    int ni;
    __device__ __forceinline__ void apply2(int row, int token, float g, float u) const {
        out[static_cast<std::size_t>(token) * ni + row] = float_to_bf16_rne(g / (1.0f + expf(-g)) * u);
    }
};

inline int mma_tokpad(int t) { return t <= 8 ? 8 : (t <= 16 ? 16 : (t <= 32 ? 32 : 64)); }

inline bool mma_supported(int , int n, int k, int t) {
    return t >= 1 && t <= kMmaMaxColumns && (n % 16) == 0 && (k % 512) == 0;
}

struct MmaShape {
    int warps;
    int ks;
};
inline MmaShape mma_shape(int fmt, int ns, int ntiles, int nt) {
    static const int env_w = [] { const char* e = std::getenv("STARLIGHT_IQ_MMA_WARPS"); return e ? std::atoi(e) : 0; }();
    static const int env_k = [] { const char* e = std::getenv("STARLIGHT_IQ_MMA_KS"); return e ? std::atoi(e) : 0; }();
    const bool small = ntiles * ns < 512;
    MmaShape sh{4, 4};
    if (nt >= 4) {
        const int work = ntiles * ns;
        if (work < 1536 || (fmt == kFmtIq3S && ns == 1 && work < 4096)) {
            sh = MmaShape{4, 4};
        } else {
            sh = MmaShape{4, 2};
        }
    } else if (fmt == kFmtIq4Xs) {
        sh = small ? MmaShape{6, 6} : MmaShape{4, 4};
    } else if (fmt == kFmtIq3S) {
        sh = small ? MmaShape{4, 4} : MmaShape{6, 3};
    }
    if (env_w > 0) { sh.warps = env_w; }
    if (env_k > 0) { sh.ks = env_k; }
    if (sh.ks > sh.warps) { sh.ks = sh.warps; }
    while (sh.warps % sh.ks != 0) { --sh.ks; }
    return sh;
}

inline void launch_quantize_mma(const std::uint16_t* x, std::uint8_t* act, int K, int t_valid, int tokpad, bool tiled_v,
                                int k_heads, int fmt, cudaStream_t stream) {
    const int nb = K >> 5;
    const dim3 grid((nb + 63) / 64, tokpad);
    if (fmt == kFmtIq4Xs) {
        if (tiled_v) {
            iq_quantize_act_mma_kernel<true, 1><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        } else {
            iq_quantize_act_mma_kernel<false, 1><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        }
    } else {
        if (tiled_v) {
            iq_quantize_act_mma_kernel<true, 0><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        } else {
            iq_quantize_act_mma_kernel<false, 0><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        }
    }
}

namespace {
template <int FMT, int NT, int NS, class Epilogue>
bool* mma_attr_done() {
    static bool done[kAttrDevices] = {};
    return done;
}
}

template <int FMT, int NT, int NS, class Epilogue>
inline void mma_configure() {
    bool* configured = mma_attr_done<FMT, NT, NS, Epilogue>();
    const int dev    = attr_device();
    if (dev < 0 || !configured[dev]) {
        const std::size_t want = mma_smem_bytes<FMT>(NS, kMmaMaxWarps, NT);
        cudaFuncSetAttribute(iq_mma_kernel<FMT, NT, NS, Epilogue>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(want < 99 * 1024 ? want : 99 * 1024));
        if (dev >= 0) { configured[dev] = true; }
    }
}

template <int FMT, int NT>
inline void mma_configure_nt() {
    mma_configure<FMT, NT, 1, StoreEpilogue>();
    mma_configure<FMT, NT, 1, AddResidualEpilogue>();
    mma_configure<FMT, NT, 1, AttnInputEpilogue>();
    mma_configure<FMT, NT, 1, GdnInputEpilogue>();
    mma_configure<FMT, NT, 2, SwigluMmaEpilogue>();
}

template <int FMT>
inline void mma_configure_fmt() {
    mma_configure_nt<FMT, 1>();
    mma_configure_nt<FMT, 2>();
    mma_configure_nt<FMT, 4>();
    mma_configure_nt<FMT, 8>();
}

inline void mma_configure_all() {
    mma_configure_fmt<kFmtIq4Xs>();
    mma_configure_fmt<kFmtIq3S>();
    mma_configure_fmt<kFmtIq3Xxs>();
}

inline bool iq_pdl_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_IQ_PDL");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

template <int FMT, int NT, int NS, class Epilogue>
inline void launch_mma_t(const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid, const Epilogue& ep,
                         cudaStream_t stream) {
    const int ntiles       = N >> 4;
    const MmaShape sh      = mma_shape(FMT, NS, ntiles, NT);
    const std::size_t smem = mma_smem_bytes<FMT>(NS, sh.warps, NT);
    mma_configure<FMT, NT, NS, Epilogue>();
    const int tpb  = sh.warps / sh.ks;
    const int grid = (ntiles + tpb - 1) / tpb;
    if (iq_pdl_enabled()) {
        (void)pdl::launch_dependent(pdl::LaunchConfig{dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * sh.warps)), smem, stream},
                                    iq_mma_kernel<FMT, NT, NS, Epilogue>, W, act, N, K, t_valid, sh.ks, ep);
        return;
    }
    iq_mma_kernel<FMT, NT, NS, Epilogue><<<grid, 32 * sh.warps, smem, stream>>>(W, act, N, K, t_valid, sh.ks, ep);
}

template <int FMT, int NS, class Epilogue>
inline void launch_mma_fmt(int tokpad, const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid,
                           const Epilogue& ep, cudaStream_t stream) {
    if (tokpad == 8) {
        launch_mma_t<FMT, 1, NS>(W, act, N, K, t_valid, ep, stream);
    } else if (tokpad == 16) {
        launch_mma_t<FMT, 2, NS>(W, act, N, K, t_valid, ep, stream);
    } else if (tokpad == 32) {
        launch_mma_t<FMT, 4, NS>(W, act, N, K, t_valid, ep, stream);
    } else {
        launch_mma_t<FMT, 8, NS>(W, act, N, K, t_valid, ep, stream);
    }
}

template <int NS, class Epilogue>
inline void launch_mma(int fmt, int tokpad, const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid,
                       const Epilogue& ep, cudaStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_mma_fmt<kFmtIq4Xs, NS>(tokpad, W, act, N, K, t_valid, ep, stream); break;
    case kFmtIq3S: launch_mma_fmt<kFmtIq3S, NS>(tokpad, W, act, N, K, t_valid, ep, stream); break;
    default: launch_mma_fmt<kFmtIq3Xxs, NS>(tokpad, W, act, N, K, t_valid, ep, stream); break;
    }
}

}
