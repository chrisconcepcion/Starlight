#pragma once

#include "ops/linear/iq/iq_mma.cuh"

#include <atomic>
#include <cstdlib>

namespace starlight::ops::detail::iq {

constexpr int kWideMaxColumns = 128;
constexpr int kWideMaxSlabs   = 4;
constexpr int kWideAStages    = 2;

__host__ __device__ constexpr std::size_t wide_act_bytes(int tok, int k) {
    return static_cast<std::size_t>(k >> 5) * tok * 32 + static_cast<std::size_t>(k >> 8) * tok * sizeof(float);
}
#ifndef STARLIGHT_WIDE_WST
#define STARLIGHT_WIDE_WST 2
#endif
constexpr int kWideWStages = STARLIGHT_WIDE_WST;
static_assert(kWideWStages >= 2, "ring depth");

inline std::atomic<int>& wide_min_tiles_override_ref() {
    static std::atomic<int> v{[] {
        const char* e = std::getenv("STARLIGHT_IQ_WIDE_MIN_TILES");
        return e != nullptr ? std::atoi(e) : 0;
    }()};
    return v;
}
inline int wide_min_tiles(int sms) {
    const int forced = wide_min_tiles_override_ref().load(std::memory_order_relaxed);
    return forced > 0 ? forced : scale_to_sms(640, sms);
}

inline void wide_force(bool on) {
    static const int dflt = wide_min_tiles_override_ref().load();
    wide_min_tiles_override_ref().store(on ? 1 : dflt);
}

constexpr int kWideWarps = 8;

template <int FMT>
__host__ __device__ constexpr std::size_t wide_smem_bytes(int tok) {
    return static_cast<std::size_t>(mma_table_bytes<FMT>()) +
           static_cast<std::size_t>(kWideWarps) * kWideWStages * 16 * MmaCfg<FMT>::kSrb +
           static_cast<std::size_t>(kWideAStages) * (8 * tok * 32 + tok * 4);
}

template <bool kTiledV, int kPerm>
__global__ __launch_bounds__(64) void iq_quantize_act_wide_kernel(const std::uint16_t* __restrict__ x,
                                                                 std::uint8_t* __restrict__ out, int K, int T_valid,
                                                                 int k_heads) {
    const int nb = K >> 5;
    const int b  = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (b >= nb) { return; }
    const int tp = gridDim.y;
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 5
    out += static_cast<std::size_t>(blockIdx.z) * wide_act_bytes(tp, K);
#else
    x   += static_cast<std::size_t>(blockIdx.z) * tp * K;
    out += static_cast<std::size_t>(blockIdx.z) * wide_act_bytes(tp, K);
#endif
    uint4* oq    = reinterpret_cast<uint4*>(out + (static_cast<std::size_t>(b) * tp + t) * 32);
    float* od    = reinterpret_cast<float*>(out + static_cast<std::size_t>(nb) * tp * 32) + static_cast<std::size_t>(b >> 3) * tp + t;
    if (t >= T_valid) {
        if ((b & 7) == 0) { *od = 0.0f; }
        oq[0] = make_uint4(0U, 0U, 0U, 0U);
        oq[1] = make_uint4(0U, 0U, 0U, 0U);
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
    const unsigned live_lanes = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(live_lanes, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(live_lanes, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(live_lanes, amax, 4));
    const float d = amax / 127.0f;
    if ((b & 7) == 0) { *od = d; }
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
    if constexpr (kPerm == 1) {
        oq[0] = make_uint4(packed[0], packed[4], packed[1], packed[5]);
        oq[1] = make_uint4(packed[2], packed[6], packed[3], packed[7]);
    } else {
        oq[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        oq[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

template <int FMT>
__device__ __forceinline__ void wide_decode(const std::uint8_t* __restrict__ bp, const MmaRow<FMT>& r,
                                            const std::uint32_t* __restrict__ tab, int sb, int tig, int& lo, int& hi, int& ls) {
    if constexpr (FMT == kFmtIq4Xs) {
        const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(bp + 8 + 16 * sb + 4 * tig);
        const int2 v          = table16(static_cast<int>(w));
        lo                    = v.x;
        hi                    = v.y;
        ls = static_cast<int>(((r.sl >> (4 * sb)) & 0x0FU) | (((r.sh >> (2 * sb)) & 0x03U) << 4)) - 32;
    } else if constexpr (FMT == kFmtIq3S) {
        const std::uint32_t qs2 = *reinterpret_cast<const std::uint16_t*>(bp + 2 + 8 * sb + 2 * tig);
        const std::uint32_t qhb = bp[66 + sb];
        const std::uint32_t sg  = bp[74 + 4 * sb + tig];
        const int g0            = 2 * tig;
        const std::uint32_t h0  = (qhb << (8 - g0)) & 0x100U;
        const std::uint32_t h1  = (qhb << (7 - g0)) & 0x100U;
        lo = static_cast<int>(apply_signs(tab[(qs2 & 0xFFU) | h0], sg & 0x0FU));
        hi = static_cast<int>(apply_signs(tab[(qs2 >> 8) | h1], sg >> 4));
        ls = 1 + 2 * static_cast<int>((bp[106 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0FU);
    } else {
        const std::uint32_t qs2 = *reinterpret_cast<const std::uint16_t*>(bp + 2 + 8 * sb + 2 * tig);
        const std::uint32_t aux = ld32_u16(bp + 66 + 4 * sb);
        const std::uint32_t s7  = (aux >> (7 * tig)) & 0x7FU;
        const std::uint32_t s8  = s7 | ((static_cast<std::uint32_t>(__popc(s7)) & 1U) << 7);
        lo = static_cast<int>(apply_signs(tab[qs2 & 0xFFU], s8 & 0x0FU));
        hi = static_cast<int>(apply_signs(tab[qs2 >> 8], s8 >> 4));
        ls = 1 + 2 * static_cast<int>(aux >> 28);
    }
}

template <int FMT, int TOK, bool PAIR, bool SPLIT, bool MULTI, class Epilogue>
__global__ __launch_bounds__(32 * kWideWarps) void iq_wide_kernel(const std::uint8_t* __restrict__ W,
                                                                  const std::uint8_t* __restrict__ act, int N, int K,
                                                                  int t_valid, Epilogue ep, float* __restrict__ ws, int nslab) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    constexpr int NWARPS    = kWideWarps;
    constexpr int NT        = TOK / 8;
    constexpr int TP        = TOK;
    constexpr int BS        = block_bytes(FMT);
    constexpr int CPB       = MmaCfg<FMT>::kCp;
    constexpr int kGran     = MmaCfg<FMT>::kGran;
    constexpr int SRB       = MmaCfg<FMT>::kSrb;
    constexpr int STAGE     = 16 * SRB;
    constexpr int kTabBytes = mma_table_bytes<FMT>();
    constexpr int kActCodes = 8 * TP * 32;
    constexpr int kActStage = kActCodes + TP * 4;
    constexpr int kThreads  = 32 * NWARPS;
    constexpr int WST       = kWideWStages;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int ntiles = N >> 4;
    const int strm   = PAIR ? (wid & 1) : 0;
    const int tb     = PAIR ? (wid >> 1) : wid;
    int slab = 0;
    int rbx  = static_cast<int>(blockIdx.x);
    int tok0 = 0;
    if constexpr (MULTI) {
        slab = static_cast<int>(blockIdx.x) % nslab;
        rbx  = static_cast<int>(blockIdx.x) / nslab;
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 1
#else
        act += static_cast<std::size_t>(slab) * wide_act_bytes(TP, K);
#endif
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 2
        tok0 = slab * (t_valid - 1);
#else
        tok0 = slab * t_valid;
#endif
    }
    const int tile   = rbx * (PAIR ? NWARPS / 2 : NWARPS) + tb;
    const bool live  = tile < ntiles;

    const std::uint32_t* s_tab = reinterpret_cast<const std::uint32_t*>(smem);
    mma_stage_table<FMT>(reinterpret_cast<std::uint32_t*>(smem), tid, kThreads);
    std::uint8_t* wsm = smem + kTabBytes + static_cast<std::size_t>(wid) * WST * STAGE;
    std::uint8_t* asm_ = smem + kTabBytes + static_cast<std::size_t>(NWARPS) * WST * STAGE;

    const int nblk = K >> 8;
    const int c_begin = SPLIT ? (static_cast<int>(blockIdx.y) * nblk) / static_cast<int>(gridDim.y) : 0;
    const int c_end   = SPLIT ? ((static_cast<int>(blockIdx.y) + 1) * nblk) / static_cast<int>(gridDim.y) : nblk;
    const int cnt     = c_end - c_begin;
    const std::size_t wbytes = static_cast<std::size_t>(N) * (PAIR ? 2 : 1) * nblk * BS;
    const float* asc = reinterpret_cast<const float*>(act + static_cast<std::size_t>(K >> 5) * TP * 32);

    auto issue_w = [&](int lchunk) {
#if defined(STARLIGHT_WIDE_ABL) && STARLIGHT_WIDE_ABL == 5
        const int chunk    = c_begin + (lchunk & 1);
#else
        const int chunk    = c_begin + lchunk;
#endif
        std::uint8_t* dst0 = wsm + (lchunk % WST) * STAGE;
        const int shim     = FMT == kFmtIq4Xs ? 0 : ((chunk & 1) << 1);
        for (int i = lane; i < 16 * kGran; i += 32) {
            const int row  = i / kGran;
            const int c    = i - row * kGran;
            const int grow = strm * N + tile * 16 + row;
            const std::size_t addr =
                (static_cast<std::size_t>(grow) * nblk + static_cast<std::size_t>(chunk)) * BS - shim + c * CPB;
            cp_async_bytes<CPB>(dst0 + row * SRB + c * CPB, W + addr, addr < wbytes);
        }
    };
    auto issue_a = [&](int stage, int lchunk) {
#if defined(STARLIGHT_WIDE_ABL) && STARLIGHT_WIDE_ABL == 6
        const int chunk = c_begin + (lchunk & 1);
#else
        const int chunk = c_begin + lchunk;
#endif
        std::uint8_t* dst = asm_ + stage * kActStage;
        const std::uint8_t* src = act + static_cast<std::size_t>(chunk) * kActCodes;
        for (int i = tid; i < kActCodes / 16; i += kThreads) { cp_async_bytes<16>(dst + i * 16, src + i * 16); }
        const std::uint8_t* ssrc = reinterpret_cast<const std::uint8_t*>(asc + static_cast<std::size_t>(chunk) * TP);
        for (int i = tid; i < TP * 4 / 16; i += kThreads) { cp_async_bytes<16>(dst + kActCodes + i * 16, ssrc + i * 16); }
    };

    float accf[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { accf[nt][i] = 0.0f; }
    }

    for (int p = 0; p < WST - 2; ++p) {
        if (live && p < cnt) { issue_w(p); }
        cp_async_commit();
    }
    issue_a(0, 0);
    cp_async_commit();
    if (live && WST - 2 < cnt) { issue_w(WST - 2); }
    cp_async_commit();
    for (int it = 0; it < cnt; ++it) {
        cp_async_wait<WST - 2>();
        __syncthreads();
#if defined(STARLIGHT_WIDE_ABL) && (STARLIGHT_WIDE_ABL == 1 || STARLIGHT_WIDE_ABL == 4)
#else
        if (it + 1 < cnt) { issue_a((it + 1) % kWideAStages, it + 1); }
#endif
        cp_async_commit();
#if defined(STARLIGHT_WIDE_ABL) && (STARLIGHT_WIDE_ABL == 1 || STARLIGHT_WIDE_ABL == 3)
#else
        if (live && it + WST - 1 < cnt) { issue_w(it + WST - 1); }
#endif
        cp_async_commit();
        if (!live) { continue; }
#if defined(STARLIGHT_WIDE_ABL) && STARLIGHT_WIDE_ABL == 2
        continue;
#endif
        const std::uint8_t* wst = wsm + (it % WST) * STAGE;
        const std::uint8_t* ast = asm_ + (it % kWideAStages) * kActStage;
        const int shim = FMT == kFmtIq4Xs ? 0 : (((c_begin + it) & 1) << 1);
        const std::uint8_t* rp[2];
        rp[0] = wst + gid * SRB + shim;
        rp[1] = wst + (gid + 8) * SRB + shim;
        const MmaRow<FMT> rr[2] = {mma_row_load<FMT>(rp[0]), mma_row_load<FMT>(rp[1])};
        int acci[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acci[nt][i] = 0; }
        }
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            std::uint32_t a[4];
            int ls[2];
            int lo0, hi0, lo1, hi1;
#if defined(STARLIGHT_WIDE_BREAK) || (defined(STARLIGHT_WIDE_ABL2) && (STARLIGHT_WIDE_ABL2 & 1))
            lo0 = __float_as_int(rr[0].d) * (sb + 1); hi0 = __float_as_int(rr[1].d) + sb;
            lo1 = __float_as_int(rr[0].d) + sb; hi1 = __float_as_int(rr[1].d) * (sb + 3);
            ls[0] = 3 + sb; ls[1] = 5 + sb;
#else
            wide_decode<FMT>(rp[0], rr[0], s_tab, sb, tig, lo0, hi0, ls[0]);
            wide_decode<FMT>(rp[1], rr[1], s_tab, sb, tig, lo1, hi1, ls[1]);
#endif
            a[0] = static_cast<std::uint32_t>(lo0);
            a[1] = static_cast<std::uint32_t>(lo1);
            a[2] = static_cast<std::uint32_t>(hi0);
            a[3] = static_cast<std::uint32_t>(hi1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#if defined(STARLIGHT_WIDE_ABL2) && (STARLIGHT_WIDE_ABL2 & 2)
                const uint2 bq = make_uint2(0x01020304U * (nt + 1) + sb, 0x05060708U * (sb + 1) + nt);
#else
                const uint2 bq = *reinterpret_cast<const uint2*>(ast + (sb * TP + nt * 8 + gid) * 32 + tig * 8);
#endif
                int c[4];
                mma_s8(c, a, bq.x, bq.y);
#if defined(STARLIGHT_WIDE_ABL2) && (STARLIGHT_WIDE_ABL2 & 4)
                acci[nt][0] += c[0]; acci[nt][1] += c[1]; acci[nt][2] += c[2]; acci[nt][3] += c[3];
#else
                acci[nt][0] += c[0] * ls[0];
                acci[nt][1] += c[1] * ls[0];
                acci[nt][2] += c[2] * ls[1];
                acci[nt][3] += c[3] * ls[1];
#endif
            }
        }
        float dsc[2];
        dsc[0] = rr[0].d * (FMT == kFmtIq3Xxs ? 0.25f : 1.0f);
        dsc[1] = rr[1].d * (FMT == kFmtIq3Xxs ? 0.25f : 1.0f);
        const float* sct = reinterpret_cast<const float*>(ast + kActCodes);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#if defined(STARLIGHT_WIDE_ABL2) && (STARLIGHT_WIDE_ABL2 & 8)
            accf[nt][0] += static_cast<float>(acci[nt][0]);
            accf[nt][1] += static_cast<float>(acci[nt][1]);
            accf[nt][2] += static_cast<float>(acci[nt][2]);
            accf[nt][3] += static_cast<float>(acci[nt][3]);
#else
            const float2 as = *reinterpret_cast<const float2*>(sct + nt * 8 + 2 * tig);
            accf[nt][0] += static_cast<float>(acci[nt][0]) * (dsc[0] * as.x);
            accf[nt][1] += static_cast<float>(acci[nt][1]) * (dsc[0] * as.y);
            accf[nt][2] += static_cast<float>(acci[nt][2]) * (dsc[1] * as.x);
            accf[nt][3] += static_cast<float>(acci[nt][3]) * (dsc[1] * as.y);
#endif
        }
    }
    cp_async_wait<0>();
    const int row0 = tile * 16 + gid;
    if constexpr (SPLIT) {
        if (!live) { return; }
        std::size_t part = blockIdx.y;
        if constexpr (MULTI) {
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 3
#else
            part += static_cast<std::size_t>(slab) * gridDim.y;
#endif
        }
        float* wsp = ws + part * t_valid * N;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tk = nt * 8 + 2 * tig;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok = tk + h;
                if (tok < t_valid) {
                    wsp[static_cast<std::size_t>(tok) * N + row0]     = accf[nt][h];
                    wsp[static_cast<std::size_t>(tok) * N + row0 + 8] = accf[nt][2 + h];
                }
            }
        }
    } else if constexpr (!PAIR) {
        if (!live) { return; }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tk = nt * 8 + 2 * tig;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok = tk + h;
                if (tok < t_valid) {
                    ep.apply(row0, tok0 + tok, accf[nt][h]);
                    ep.apply(row0 + 8, tok0 + tok, accf[nt][2 + h]);
                }
            }
        }
    } else {
        __syncthreads();
        float* xchg = reinterpret_cast<float*>(asm_) + static_cast<std::size_t>(tb) * NT * 4 * 32;
        if (live && strm == 1) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { xchg[(nt * 4 + i) * 32 + lane] = accf[nt][i]; }
            }
        }
        __syncthreads();
        if (live && strm == 0) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tk = nt * 8 + 2 * tig;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tok = tk + h;
                    if (tok < t_valid) {
                        ep.apply2(row0, tok0 + tok, accf[nt][h], xchg[(nt * 4 + h) * 32 + lane]);
                        ep.apply2(row0 + 8, tok0 + tok, accf[nt][2 + h], xchg[(nt * 4 + 2 + h) * 32 + lane]);
                    }
                }
            }
        }
    }
}

inline std::atomic<int>& wide_split_override_ref() {
    static std::atomic<int> v{[] {
        const char* e = std::getenv("STARLIGHT_IQ_WIDE_KS");
        return e != nullptr ? std::atoi(e) : 0;
    }()};
    return v;
}
inline bool wide_split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_IQ_WIDE_SPLIT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
inline int wide_default_split(int n, int k, int sms) {
    const int row_blocks = ((n >> 4) + kWideWarps - 1) / kWideWarps;
    const int nblk       = k >> 8;
    const int target     = scale_to_sms(4 * kRefSms, sms);
    int ks               = (target + row_blocks - 1) / row_blocks;
    if (ks > nblk / 8) { ks = nblk / 8; }
    if (ks > 8) { ks = 8; }
    return ks < 1 ? 1 : ks;
}
inline int wide_short_k_split(int n, int k, int sms) {
    const int row_blocks = ((n >> 4) + kWideWarps - 1) / kWideWarps;
    const int nblk       = k >> 8;
    const int target     = scale_to_sms(4 * kRefSms, sms);
    int ks               = (target + row_blocks - 1) / row_blocks;
    if (ks > nblk / 3) { ks = nblk / 3; }
    if (ks > 8) { ks = 8; }
    return ks < 1 ? 1 : ks;
}
inline int wide_plan(int ns, int n, int k, int sms) {
    if ((n % 16) != 0 || (k % 512) != 0) { return 0; }
    const int tiles = (n >> 4) * ns;
    if (tiles >= wide_min_tiles(sms)) { return 1; }
    if (ns != 1 || !wide_split_enabled()) { return 0; }
    const int forced = wide_split_override_ref().load(std::memory_order_relaxed);
    if (forced > 0) { return forced > (k >> 8) ? (k >> 8) : forced; }
    if (tiles < scale_to_sms(160, sms)) { return 0; }
    const int ks = wide_default_split(n, k, sms);
    if (ks >= 2) { return ks; }
    if (sms < kRefSms) {
        const int ks_short = wide_short_k_split(n, k, sms);
        if (ks_short >= 2) { return ks_short; }
    }
    return 0;
}
inline bool wide_shape_ok(int ns, int n, int k, int sms) { return wide_plan(ns, n, k, sms) > 0; }
inline int wide_slice_width(int ns, int n, int k, int sms) { return wide_shape_ok(ns, n, k, sms) ? kWideMaxColumns : kMmaMaxColumns; }
inline bool wide_selected(int fmt, int ns, int n, int k, int t, int sms) {
    (void)fmt;
    return t > 32 && t <= kWideMaxColumns && wide_shape_ok(ns, n, k, sms);
}
inline int wide_tok(int t) { return t <= 64 ? 64 : 128; }
inline std::size_t wide_ws_bytes(int ks, int t, int n) { return static_cast<std::size_t>(ks) * t * n * sizeof(float); }

inline void wide_force_split(int ks) { wide_split_override_ref().store(ks); }

constexpr int kWideDefaultSlabs = kWideMaxSlabs;
inline std::atomic<int>& wide_slab_override_ref() {
    static std::atomic<int> v{0};
    return v;
}
inline int wide_slab_limit() {
    static const int from_env = [] {
        const char* e = std::getenv("STARLIGHT_IQ_WIDE_SLABS");
        const int n   = e != nullptr ? std::atoi(e) : kWideDefaultSlabs;
        return n < 1 ? 1 : (n > kWideMaxSlabs ? kWideMaxSlabs : n);
    }();
    const int forced = wide_slab_override_ref().load(std::memory_order_relaxed);
    return forced > 0 ? (forced > kWideMaxSlabs ? kWideMaxSlabs : forced) : from_env;
}
inline void wide_force_slabs(int n) { wide_slab_override_ref().store(n); }
inline int wide_slab_group(int tokens_left, int max_slabs, int ks, int n, std::size_t ws_cap) {
#if defined(STARLIGHT_WIDE_BREAK_GROUP)
    int ns = (tokens_left + kWideMaxColumns - 1) / kWideMaxColumns;
    if (ns > max_slabs) { ns = max_slabs; }
    (void)ks; (void)n; (void)ws_cap;
    return ns < 1 ? 1 : ns;
#else
    int ns = tokens_left / kWideMaxColumns;
    if (ns > max_slabs) { ns = max_slabs; }
    if (ns > kWideMaxSlabs) { ns = kWideMaxSlabs; }
    if (ks > 1) {
        const std::size_t per_slab = wide_ws_bytes(ks, kWideMaxColumns, n);
        while (ns > 1 && static_cast<std::size_t>(ns) * per_slab > ws_cap) { --ns; }
    }
    return ns < 1 ? 1 : ns;
#endif
}

inline void launch_quantize_wide(const std::uint16_t* x, std::uint8_t* act, int K, int t_valid, bool tiled_v, int k_heads, int fmt,
                                 cudaStream_t stream, int nslab = 1) {
    const int nb  = K >> 5;
    const int tok = wide_tok(t_valid);
    const dim3 grid((nb + 63) / 64, tok, nslab);
    if (fmt == kFmtIq4Xs) {
        if (tiled_v) {
            iq_quantize_act_wide_kernel<true, 1><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        } else {
            iq_quantize_act_wide_kernel<false, 1><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        }
    } else {
        if (tiled_v) {
            iq_quantize_act_wide_kernel<true, 0><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        } else {
            iq_quantize_act_wide_kernel<false, 0><<<grid, dim3(64), 0, stream>>>(x, act, K, t_valid, k_heads);
        }
    }
}

namespace {
template <int FMT, int TOK, bool PAIR, bool SPLIT, bool MULTI, class Epilogue>
bool* wide_attr_done() {
    static bool done[kAttrDevices] = {};
    return done;
}
}

template <int FMT, int TOK, bool PAIR, bool SPLIT, bool MULTI, class Epilogue>
inline void wide_configure() {
    bool* configured = wide_attr_done<FMT, TOK, PAIR, SPLIT, MULTI, Epilogue>();
    const int dev    = attr_device();
    if (dev < 0 || !configured[dev]) {
        cudaFuncSetAttribute(iq_wide_kernel<FMT, TOK, PAIR, SPLIT, MULTI, Epilogue>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(wide_smem_bytes<FMT>(TOK)));
        if (dev >= 0) { configured[dev] = true; }
    }
}

template <class Epilogue>
__global__ __launch_bounds__(256) void iq_wide_finalize_kernel(const float* __restrict__ ws, int N, int t_valid, int ks, Epilogue ep) {
    const unsigned stride = static_cast<unsigned>(t_valid) * static_cast<unsigned>(N);
    const unsigned bps    = (stride + 255U) >> 8;
    const unsigned slab   = blockIdx.x / bps;
    const unsigned idx    = (blockIdx.x - slab * bps) * 256U + threadIdx.x;
    if (idx >= stride) { return; }
    const unsigned tok = idx / static_cast<unsigned>(N);
    const int row      = static_cast<int>(idx - tok * static_cast<unsigned>(N));
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 4
    const float* wsl = ws;
#else
    const float* wsl = ws + static_cast<std::size_t>(slab) * ks * stride;
#endif
    float v = 0.0f;
#if defined(STARLIGHT_WIDE_BREAK_SPLIT)
    for (int sp = 0; sp < ks - 1; ++sp) { v += wsl[sp * static_cast<std::size_t>(stride) + idx]; }
#else
    for (int sp = 0; sp < ks; ++sp) { v += wsl[sp * static_cast<std::size_t>(stride) + idx]; }
#endif
#if defined(STARLIGHT_WIDE_BREAK_SLAB) && STARLIGHT_WIDE_BREAK_SLAB == 6
    ep.apply(row, static_cast<int>(slab) * (t_valid - 1) + static_cast<int>(tok), v);
#else
    ep.apply(row, static_cast<int>(slab) * t_valid + static_cast<int>(tok), v);
#endif
}

template <int FMT, int TOK, bool MULTI>
inline void wide_configure_set() {
    wide_configure<FMT, TOK, false, false, MULTI, StoreEpilogue>();
    wide_configure<FMT, TOK, false, false, MULTI, AddResidualEpilogue>();
    wide_configure<FMT, TOK, false, false, MULTI, AttnInputEpilogue>();
    wide_configure<FMT, TOK, false, false, MULTI, GdnInputEpilogue>();
    wide_configure<FMT, TOK, true, false, MULTI, SwigluMmaEpilogue>();
    wide_configure<FMT, TOK, false, true, MULTI, StoreEpilogue>();
    wide_configure<FMT, TOK, false, true, MULTI, AddResidualEpilogue>();
    wide_configure<FMT, TOK, false, true, MULTI, AttnInputEpilogue>();
    wide_configure<FMT, TOK, false, true, MULTI, GdnInputEpilogue>();
}
template <int FMT, int TOK>
inline void wide_configure_tok() {
    wide_configure_set<FMT, TOK, false>();
    if constexpr (TOK == 128) { wide_configure_set<FMT, TOK, true>(); }
}

template <int FMT>
inline void wide_configure_fmt() {
    wide_configure_tok<FMT, 64>();
    wide_configure_tok<FMT, 128>();
}

inline void wide_configure_all() {
    wide_configure_fmt<kFmtIq4Xs>();
    wide_configure_fmt<kFmtIq3S>();
    wide_configure_fmt<kFmtIq3Xxs>();
}

template <int FMT, int TOK, bool PAIR, bool SPLIT, bool MULTI, class Epilogue>
inline void launch_wide_t(const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid, const Epilogue& ep, float* ws,
                          int ks, int nslab, cudaStream_t stream) {
    static_assert(MULTI ? TOK == 128 : true, "a multi-slab group is made of full 128-column slabs");
    wide_configure<FMT, TOK, PAIR, SPLIT, MULTI, Epilogue>();
    const int tiles  = N >> 4;
    const int tpb    = PAIR ? kWideWarps / 2 : kWideWarps;
    const int slabs  = MULTI ? nslab : 1;
    const dim3 grid(((tiles + tpb - 1) / tpb) * slabs, SPLIT ? ks : 1);
    const std::size_t smem = wide_smem_bytes<FMT>(TOK);
    iq_wide_kernel<FMT, TOK, PAIR, SPLIT, MULTI, Epilogue><<<grid, 32 * kWideWarps, smem, stream>>>(W, act, N, K, t_valid, ep, ws, slabs);
    if constexpr (SPLIT) {
        const unsigned per_slab = (static_cast<unsigned>(t_valid) * static_cast<unsigned>(N) + 255U) / 256U;
        iq_wide_finalize_kernel<Epilogue><<<per_slab * static_cast<unsigned>(slabs), 256, 0, stream>>>(ws, N, t_valid, ks, ep);
    }
}

template <int FMT, bool PAIR, bool SPLIT, class Epilogue>
inline void launch_wide_fmt(const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid, const Epilogue& ep, float* ws,
                            int ks, int nslab, cudaStream_t stream) {
    if (wide_tok(t_valid) == 128) {
        if (nslab > 1) { launch_wide_t<FMT, 128, PAIR, SPLIT, true>(W, act, N, K, t_valid, ep, ws, ks, nslab, stream); }
        else { launch_wide_t<FMT, 128, PAIR, SPLIT, false>(W, act, N, K, t_valid, ep, ws, ks, 1, stream); }
    } else {
        launch_wide_t<FMT, 64, PAIR, SPLIT, false>(W, act, N, K, t_valid, ep, ws, ks, 1, stream);
    }
}

template <int NS, class Epilogue>
inline void launch_wide(int fmt, const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid, const Epilogue& ep,
                        cudaStream_t stream, float* ws = nullptr, int ks = 1, int nslab = 1) {
    constexpr bool PAIR = NS == 2;
    if constexpr (PAIR) {
        switch (fmt) {
        case kFmtIq4Xs: launch_wide_fmt<kFmtIq4Xs, true, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        case kFmtIq3S: launch_wide_fmt<kFmtIq3S, true, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        default: launch_wide_fmt<kFmtIq3Xxs, true, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        }
    } else if (ks > 1) {
        switch (fmt) {
        case kFmtIq4Xs: launch_wide_fmt<kFmtIq4Xs, false, true>(W, act, N, K, t_valid, ep, ws, ks, nslab, stream); break;
        case kFmtIq3S: launch_wide_fmt<kFmtIq3S, false, true>(W, act, N, K, t_valid, ep, ws, ks, nslab, stream); break;
        default: launch_wide_fmt<kFmtIq3Xxs, false, true>(W, act, N, K, t_valid, ep, ws, ks, nslab, stream); break;
        }
    } else {
        switch (fmt) {
        case kFmtIq4Xs: launch_wide_fmt<kFmtIq4Xs, false, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        case kFmtIq3S: launch_wide_fmt<kFmtIq3S, false, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        default: launch_wide_fmt<kFmtIq3Xxs, false, false>(W, act, N, K, t_valid, ep, ws, 1, nslab, stream); break;
        }
    }
}

}
