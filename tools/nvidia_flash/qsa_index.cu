#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

inline int qsa_fault() {
    static const int f = [] {
        const char* e = std::getenv("STARLIGHT_QSA_FAULT");
        return e ? std::atoi(e) : 0;
    }();
    return f;
}

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kMaxN = 256;

__device__ __forceinline__ float bf2f(std::uint16_t h) { return __uint_as_float(static_cast<std::uint32_t>(h) << 16); }
__device__ __forceinline__ std::uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

constexpr int kWorkThreads = 128;
constexpr int kMaxSeq = 256;

__global__ void __launch_bounds__(kWorkThreads) qsa_work_k(const std::uint16_t* __restrict__ k, const std::int32_t* __restrict__ pos, const std::int32_t* __restrict__ cu,
                                                           const std::uint16_t* __restrict__ state, const std::int32_t* __restrict__ sidx, const std::int32_t* __restrict__ bt,
                                                           std::uint16_t* __restrict__ stage, std::int32_t* __restrict__ page, std::int32_t* __restrict__ bpos,
                                                           std::int32_t* __restrict__ nc, int n, int ratio, int ring, int seqs, int max_work, int k_ld, int s_slot, int s_row,
                                                           int sidx_ld, int bt_ld, int g_ld) {
    const int w = static_cast<int>(blockIdx.x);
    if (w < seqs && threadIdx.x == 0) {
        const int t1 = cu[w + 1];
        nc[w] = t1 > cu[w] ? (pos[t1 - 1] + 1) / ratio : 0;
    }
    if (w >= max_work) return;

    int s = -1, j = 0, run = 0;
    for (int i = 0; i < seqs && i < kMaxSeq; ++i) {
        const int t0 = cu[i], t1 = cu[i + 1];
        if (t1 <= t0) continue;
        const int p0 = pos[t0], p1 = pos[t1 - 1];
        const int lo = p0 / ratio;
        const int hi = (p1 + 1) / ratio - 1;
        const int cnt = hi >= lo ? hi - lo + 1 : 0;
        if (w < run + cnt) {
            s = i;
            j = w - run + lo;
            break;
        }
        run += cnt;
    }
    if (s < 0) {
        if (threadIdx.x == 0) {
            page[w] = -1;
            bpos[w] = 0;
        }
        return;
    }

    const int b = j;
    const int t0 = cu[s];
    const int p0 = pos[t0];
    const int si = sidx[static_cast<std::size_t>(s) * sidx_ld];
    if (threadIdx.x == 0) {
        page[w] = si < 0 ? -1 : bt[static_cast<std::size_t>(s) * bt_ld + b];
        bpos[w] = b * ratio;
    }
    if (si < 0) return;

    for (int i = 0; i < ratio; ++i) {
        const int q = b * ratio + i;
        const std::uint16_t* src = q >= p0 ? k + static_cast<std::size_t>(t0 + (q - p0)) * k_ld : state + static_cast<std::size_t>(si) * s_slot + static_cast<std::size_t>(q % ring) * s_row;
        std::uint16_t* dst = stage + static_cast<std::size_t>(w * ratio + i) * g_ld;
        for (int d = static_cast<int>(threadIdx.x); d < n; d += kWorkThreads) dst[d] = src[d];
    }
}

constexpr int kTailThreads = 256;

__global__ void __launch_bounds__(kTailThreads) qsa_tail_store_k(const std::uint16_t* __restrict__ k, const std::int32_t* __restrict__ pos, const std::int32_t* __restrict__ cu,
                                                                 const std::int32_t* __restrict__ sidx, std::uint16_t* __restrict__ state, int T, int n, int ring, int seqs,
                                                                 int k_ld, int s_slot, int s_row, int sidx_ld, int fault) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    int s = -1;
    for (int i = 0; i < seqs; ++i)
        if (t >= cu[i] && t < cu[i + 1]) {
            s = i;
            break;
        }
    if (s < 0) return;
    if (t < cu[s + 1] - (fault == 4 ? 2 : ring)) return;
    const int si = sidx[static_cast<std::size_t>(s) * sidx_ld];
    if (si < 0) return;
    const int row = pos[t] % ring;
    const std::size_t src = static_cast<std::size_t>(t) * k_ld;
    const std::size_t dst = static_cast<std::size_t>(si) * s_slot + static_cast<std::size_t>(row) * s_row;
    for (int d = static_cast<int>(threadIdx.x); d < n; d += kTailThreads) state[dst + d] = k[src + d];
}

__global__ void __launch_bounds__(kMaxN) qsa_block_key_k(const std::uint16_t* __restrict__ k, const float* __restrict__ w, const std::int32_t* __restrict__ page,
                                                         const std::int32_t* __restrict__ bpos, std::uint16_t* __restrict__ out, int n, int ratio, int rot, float eps, float wadd,
                                                         float theta, float rscale, long long pos0, int k_ld, int o_ld, int fault) {
    __shared__ float sh[kMaxN];
    __shared__ float red[kMaxN / 32];
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    if (t < n) {
        const std::size_t base = static_cast<std::size_t>(b) * ratio;
        for (int j = 0; j < ratio; ++j) acc += bf2f(k[(base + j) * k_ld + t]);
        acc = bf2f(f2bf(acc / static_cast<float>(ratio)));
    }
    float ss = t < n ? acc * acc : 0.0f;
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
    const int nw = (static_cast<int>(blockDim.x) + 31) / 32;
    for (int i = 0; i < nw; ++i) sum += red[i];
    const float inv = rsqrtf(sum / static_cast<float>(n) + eps);
    if (t < n) sh[t] = acc * inv * (wadd + w[t]);
    __syncthreads();
    if (t >= n) return;
    float res = sh[t];
    if (t < rot) {
        const int half = rot >> 1;
        const bool first = t < half;
        const int pt = first ? t + half : t - half;
        const int ci = first ? t : t - half;
        const long long bp = (bpos ? static_cast<long long>(bpos[b]) : (pos0 + static_cast<long long>(b) * ratio)) + (fault == 5 ? 1 : 0);
        const float p = static_cast<float>(bp) / (rscale != 0.0f ? rscale : 1.0f);
        const float iv = 1.0f / powf(theta, static_cast<float>(2 * ci) / static_cast<float>(rot));
        float s, c;
        sincosf(p * iv, &s, &c);
        const float xp = sh[pt];
        res = first ? (res * c - xp * s) : (xp * s + res * c);
    }
    long long orow = b;
    if (page) {
        const std::int32_t pg = page[b];
        if (pg < 0) return;
        orow = pg;
    }
    out[static_cast<std::size_t>(orow) * o_ld + t] = f2bf(res);
}

__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int kScoreWarps = 4;

template <int NT>
__global__ void __launch_bounds__(kScoreWarps * 32) qsa_score_k(const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ bk, const std::int32_t* __restrict__ nc,
                                                                float* __restrict__ out, int M, int nb, int tpw, int q_ld, int bk_ld, int out_ld, int fault) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int ncv = nc[0];
    const int nbs = ncv < nb ? ncv : nb;
    const int ntiles = (nbs + 15) >> 4;
    const int tile0 = (blockIdx.x * kScoreWarps + warp) * tpw;
    if (tile0 >= ntiles) return;
    const int m0 = blockIdx.y * (8 * NT);

    std::uint32_t qf[NT][kHeads][4][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int row = m0 + nt * 8 + g;
        if (row > M - 1) row = M - 1;
        const std::uint16_t* qr = q + static_cast<std::size_t>(row) * q_ld + c * 8;
#pragma unroll
        for (int h = 0; h < kHeads; ++h)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint4 v = *reinterpret_cast<const uint4*>(qr + h * kDim + p * 32);
                qf[nt][h][p][0] = v.x;
                qf[nt][h][p][1] = v.y;
                qf[nt][h][p][2] = v.z;
                qf[nt][h][p][3] = v.w;
            }
    }

    const float inv = rsqrtf(static_cast<float>(kDim));
    const int tend = tile0 + tpw < ntiles ? tile0 + tpw : ntiles;
    for (int tile = tile0; tile < tend; ++tile) {
        const int blk0 = tile * 16 + g, blk1 = blk0 + 8;
        const std::uint16_t* r0 = bk + static_cast<std::size_t>(blk0 < nbs ? blk0 : nbs - 1) * bk_ld + c * 8;
        const std::uint16_t* r1 = bk + static_cast<std::size_t>(blk1 < nbs ? blk1 : nbs - 1) * bk_ld + c * 8;
        float acc[NT][kHeads][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < kHeads; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[nt][h][e] = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 lo = *reinterpret_cast<const uint4*>(r0 + p * 32);
            const uint4 hi = *reinterpret_cast<const uint4*>(r1 + p * 32);
            const std::uint32_t a0[4] = {lo.x, hi.x, lo.y, hi.y};
            const std::uint32_t a1[4] = {lo.z, hi.z, lo.w, hi.w};
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    mma_bf16_16816(acc[nt][h], a0, qf[nt][h][p][0], qf[nt][h][p][1]);
                    if (fault == 3) mma_bf16_16816(acc[nt][h], a1, qf[nt][h][p][3], qf[nt][h][p][2]);
                    else mma_bf16_16816(acc[nt][h], a1, qf[nt][h][p][2], qf[nt][h][p][3]);
                }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int h = 0; h < kHeads; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[e] += fmaxf(acc[nt][h][e], 0.f);
            const int qa = m0 + nt * 8 + 2 * c;
            if (blk0 < nbs) {
                if (qa < M) out[static_cast<std::size_t>(qa) * out_ld + blk0] = s[0] * inv;
                if (qa + 1 < M) out[static_cast<std::size_t>(qa + 1) * out_ld + blk0] = s[1] * inv;
            }
            if (blk1 < nbs) {
                if (qa < M) out[static_cast<std::size_t>(qa) * out_ld + blk1] = s[2] * inv;
                if (qa + 1 < M) out[static_cast<std::size_t>(qa + 1) * out_ld + blk1] = s[3] * inv;
            }
        }
    }
}

constexpr int kSelThr = 512;
constexpr int kNW = kSelThr / 32;
constexpr int kBins = 256;
constexpr int kCap = 4096;
constexpr int kSamp = 2048;
constexpr int kSampRun = 32;
constexpr int kSampRuns = kSamp / kSampRun;
constexpr int kPer = 8;
static_assert(kBins <= kSelThr && kSamp <= kCap, "the digit's bins and the sample fit the CTA's shared lists");

__device__ __forceinline__ std::uint32_t key_of(float v) { return v > -1e30f ? __float_as_uint(fmaxf(v, 0.0f)) + 1u : 0u; }

struct ListSrc {
    const std::uint32_t* key;
    const std::uint32_t* blk;
    __device__ __forceinline__ std::uint32_t k(int i) const { return key[i]; }
    __device__ __forceinline__ int b(int i) const { return static_cast<int>(blk[i]); }
};
struct GlobSrc {
    const float* sc;
    __device__ __forceinline__ std::uint32_t k(int i) const { return key_of(sc[i]); }
    __device__ __forceinline__ int b(int i) const { return i; }
};

__device__ __forceinline__ std::uint32_t warp_incl(std::uint32_t x, int lane) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    return x;
}

__device__ __forceinline__ void bin_suffix(const std::uint32_t* hist, std::uint32_t* suf, std::uint32_t* wt) {
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, wave = t >> 5;
    std::uint32_t x = 0;
    if (t < kBins) {
        x = hist[t];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t y = __shfl_down_sync(0xffffffffu, x, o);
            if (lane + o < 32) x += y;
        }
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kBins) {
        std::uint32_t above = 0;
        for (int w = wave + 1; w < kBins / 32; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

template <class Src>
__device__ uint2 kth(const Src& src, int cnt, std::uint32_t want, std::uint32_t* hist, std::uint32_t* suf, std::uint32_t* wsum, std::uint32_t* sh_T, std::uint32_t* sh_need,
                     int last_shift = 0) {
    const int t = static_cast<int>(threadIdx.x);
    std::uint32_t fixed = 0;
    for (int shift = 24; shift >= last_shift; shift -= 8) {
        if (t < kBins) hist[t] = 0;
        __syncthreads();
        const std::uint32_t mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = t; i < cnt; i += kSelThr) {
            const std::uint32_t k = src.k(i);
            if (k != 0u && (k & mask) == (fixed & mask)) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        bin_suffix(hist, suf, wsum);
        if (t == 0) {
            *sh_T = fixed;
            *sh_need = want - suf[0];
        }
        __syncthreads();
        if (t < kBins) {
            const std::uint32_t after = t + 1 < kBins ? suf[t + 1] : 0u;
            if (suf[t] >= want && after < want) {
                *sh_T = fixed | (static_cast<std::uint32_t>(t) << shift);
                *sh_need = want - after;
            }
        }
        __syncthreads();
        fixed = *sh_T;
        want = *sh_need;
    }
    __syncthreads();
    return make_uint2(fixed, want);
}

template <class Src>
__device__ std::uint32_t emit_pass(const Src& src, int cnt, bool all_hi, int topk, std::uint32_t T, std::uint32_t need, std::int32_t* ou, std::uint32_t* wsum, std::uint32_t* wsum2) {
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, wave = t >> 5;
    std::uint32_t hbase = 0, ebase = 0;
    for (int i0 = 0; i0 < cnt; i0 += kSelThr) {
        const int i = i0 + t;
        const std::uint32_t k = i < cnt ? src.k(i) : 0u;
        const bool hi = k != 0u && (all_hi || k > T);
        const bool eq = k != 0u && !all_hi && k == T;
        const std::uint32_t mh = __ballot_sync(0xffffffffu, hi), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            wsum[wave] = static_cast<std::uint32_t>(__popc(mh));
            wsum2[wave] = static_cast<std::uint32_t>(__popc(me));
        }
        __syncthreads();
        std::uint32_t bh = 0, be = 0, th = 0, te = 0;
#pragma unroll
        for (int w = 0; w < kNW; ++w) {
            const std::uint32_t a = wsum[w], b = wsum2[w];
            if (w < wave) {
                bh += a;
                be += b;
            }
            th += a;
            te += b;
        }
        const std::uint32_t lm = (1u << lane) - 1u;
        const std::uint32_t hp = hbase + bh + static_cast<std::uint32_t>(__popc(mh & lm));
        const std::uint32_t ep = ebase + be + static_cast<std::uint32_t>(__popc(me & lm));
        if (hi && hp < static_cast<std::uint32_t>(topk)) ou[hp] = src.b(i);
        if (eq && ep < need) ou[static_cast<std::uint32_t>(topk) - need + ep] = src.b(i);
        hbase += th;
        ebase += te;
        __syncthreads();
    }
    return hbase;
}

__global__ void __launch_bounds__(kSelThr) qsa_select_k(const float* __restrict__ score, const std::int32_t* __restrict__ bt, const std::int32_t* __restrict__ nc,
                                                        const std::int32_t* __restrict__ pos, std::int32_t* __restrict__ sel, std::int32_t* __restrict__ nsel,
                                                        std::int32_t* __restrict__ seqused, int nb, int topk, int ratio, int s_ld, int o_ld, int fault) {
    __shared__ std::uint32_t s_key[kCap];
    __shared__ std::uint32_t s_blk[kCap];
    __shared__ std::uint32_t hist[kBins], suf[kBins];
    __shared__ std::uint32_t wsum[kNW], wsum2[kNW], wsc[2][kNW];
    __shared__ std::uint32_t sh_T, sh_need;

    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, wave = t >> 5;
    const int p = pos[m];
    const int own = (p + 1) / ratio;
    int n = nc[0] < nb ? nc[0] : nb;
    if (own < n) n = own;
    const float* sc = score + static_cast<std::size_t>(m) * s_ld;
    std::int32_t* ou = sel + static_cast<std::size_t>(m) * o_ld;

    for (int i = t; i < topk + 1; i += kSelThr) ou[i] = -1;

    std::uint32_t out = 0;
    if (n <= kCap) {
        for (int b = t; b < n; b += kSelThr) {
            s_key[b] = key_of(sc[b]);
            s_blk[b] = static_cast<std::uint32_t>(b);
        }
        __syncthreads();
        std::uint32_t T = 0, need = 0;
        if (n > topk) {
            const uint2 r = kth(ListSrc{s_key, s_blk}, n, static_cast<std::uint32_t>(topk), hist, suf, wsum, &sh_T, &sh_need, fault == 1 ? 8 : 0);
            T = r.x;
            need = r.y;
        }
        out = emit_pass(ListSrc{s_key, s_blk}, n, n <= topk, topk, T, need, ou, wsum, wsum2);
        if (n > topk) out = static_cast<std::uint32_t>(topk);
    } else {
        for (int i = t; i < kSamp; i += kSelThr) {
            const int r = i / kSampRun, j = i % kSampRun;
            const long b = static_cast<long>(r) * (n - kSampRun) / (kSampRuns - 1) + j;
            s_blk[i] = key_of(sc[b]);
        }
        __syncthreads();
        std::uint32_t mm = static_cast<std::uint32_t>((static_cast<std::uint64_t>(topk) * 2u * kSamp + static_cast<std::uint64_t>(n) - 1u) / static_cast<std::uint64_t>(n)) + 8u;
        if (mm > static_cast<std::uint32_t>(kSamp)) mm = kSamp;
        std::uint32_t lo = kth(ListSrc{s_blk, nullptr}, kSamp, mm, hist, suf, wsum, &sh_T, &sh_need).x;
        if (fault == 2) lo += lo >> 4;

        std::uint32_t cnt = 0;
        int round = 0;
        for (int b0 = 0; b0 < n; b0 += kSelThr * kPer, ++round) {
            const int bb = b0 + t * kPer;
            std::uint32_t kk[kPer];
            std::uint32_t mine = 0;
#pragma unroll
            for (int e = 0; e < kPer; ++e) {
                const std::uint32_t k = bb + e < n ? key_of(sc[bb + e]) : 0u;
                kk[e] = k;
                mine += (k != 0u && k >= lo) ? 1u : 0u;
            }
            const std::uint32_t inc = warp_incl(mine, lane);
            std::uint32_t* ws = wsc[round & 1];
            if (lane == 31) ws[wave] = inc;
            __syncthreads();
            std::uint32_t before = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < kNW; ++w) {
                const std::uint32_t v = ws[w];
                if (w < wave) before += v;
                tot += v;
            }
            std::uint32_t j = cnt + before + inc - mine;
#pragma unroll
            for (int e = 0; e < kPer; ++e) {
                if (kk[e] != 0u && kk[e] >= lo) {
                    if (j < static_cast<std::uint32_t>(kCap)) {
                        s_key[j] = kk[e];
                        s_blk[j] = static_cast<std::uint32_t>(bb + e);
                    }
                    ++j;
                }
            }
            cnt += tot;
        }
        __syncthreads();

        if ((fault == 2 || cnt >= static_cast<std::uint32_t>(topk)) && cnt <= static_cast<std::uint32_t>(kCap)) {
            const uint2 r = kth(ListSrc{s_key, s_blk}, static_cast<int>(cnt), static_cast<std::uint32_t>(topk), hist, suf, wsum, &sh_T, &sh_need, fault == 1 ? 8 : 0);
            emit_pass(ListSrc{s_key, s_blk}, static_cast<int>(cnt), false, topk, r.x, r.y, ou, wsum, wsum2);
        } else {
            const uint2 r = kth(GlobSrc{sc}, n, static_cast<std::uint32_t>(topk), hist, suf, wsum, &sh_T, &sh_need, fault == 1 ? 8 : 0);
            emit_pass(GlobSrc{sc}, n, false, topk, r.x, r.y, ou, wsum, wsum2);
        }
        out = static_cast<std::uint32_t>(topk);
    }

    __syncthreads();
    if (t == 0) {
        const std::int32_t part = (fault != 7 && n < nb && (p + 1) % ratio != 0) ? bt[n] : -1;
        if (part >= 0) ou[out++] = part;
        nsel[m] = static_cast<std::int32_t>(out);
        if (seqused) seqused[m] = static_cast<std::int32_t>(out == 0 ? 0u : (out - 1) * static_cast<std::uint32_t>(ratio) + static_cast<std::uint32_t>(p % ratio) + 1u);
    }
}

inline cudaStream_t as_stream(long s) { return reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(s)); }
inline const void* P(long a) { return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)); }
inline void* W(long a) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)); }

}

struct RadArgs;

extern "C" {

int r4d_qsa_work_bf16_emit(long k, long pos, long cu, long state, long sidx, long bt, long stage, long page, long bpos, long nc, int n, int ratio, int ring, int seqs, int max_work, int k_ld,
                           int s_slot, int s_row, int sidx_ld, int bt_ld, int g_ld, long stream) {
    if (!k || !pos || !cu || !state || !sidx || !bt || !stage || !page || !bpos || !nc) return -1;
    if (n <= 0 || ratio <= 0 || ring < ratio || seqs <= 0 || max_work <= 0) return -2;
    if (seqs > kMaxSeq) return -5;
    if (!k_ld) k_ld = n;
    if (!s_row) s_row = n;
    if (!g_ld) g_ld = n;
    if (!sidx_ld) sidx_ld = 1;
    qsa_work_k<<<static_cast<unsigned>(max_work), kWorkThreads, 0, as_stream(stream)>>>(static_cast<const std::uint16_t*>(P(k)), static_cast<const std::int32_t*>(P(pos)),
                                                                                    static_cast<const std::int32_t*>(P(cu)), static_cast<const std::uint16_t*>(P(state)),
                                                                                    static_cast<const std::int32_t*>(P(sidx)), static_cast<const std::int32_t*>(P(bt)),
                                                                                    static_cast<std::uint16_t*>(W(stage)), static_cast<std::int32_t*>(W(page)),
                                                                                    static_cast<std::int32_t*>(W(bpos)), static_cast<std::int32_t*>(W(nc)), n, ratio, ring, seqs,
                                                                                    max_work, k_ld, s_slot, s_row, sidx_ld, bt_ld, g_ld);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int r4d_qsa_tail_store_bf16_emit(long k, long pos, long cu, long sidx, long state, int T, int n, int ring, int seqs, int k_ld, int s_slot, int s_row, int sidx_ld, long stream) {
    if (!k || !pos || !cu || !sidx || !state) return -1;
    if (T <= 0 || n <= 0 || ring <= 0 || seqs <= 0) return -2;
    if (!k_ld) k_ld = n;
    if (!s_row) s_row = n;
    if (!sidx_ld) sidx_ld = 1;
    qsa_tail_store_k<<<static_cast<unsigned>(T), kTailThreads, 0, as_stream(stream)>>>(static_cast<const std::uint16_t*>(P(k)), static_cast<const std::int32_t*>(P(pos)),
                                                                                   static_cast<const std::int32_t*>(P(cu)), static_cast<const std::int32_t*>(P(sidx)),
                                                                                   static_cast<std::uint16_t*>(W(state)), T, n, ring, seqs, k_ld, s_slot, s_row, sidx_ld, qsa_fault());
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int r4d_qsa_block_key_bf16_emit(long k, long w, long page, long bpos, long out, int M, int n, int ratio, int rot, float eps, float wadd, float theta, float rscale, long long pos0, int k_ld,
                                int o_ld, long stream) {
    if (!k || !w || !out) return -1;
    if (M <= 0 || n <= 0 || n > kMaxN || ratio <= 0) return -2;
    if (rot < 0 || rot > n || (rot & 1)) return -3;
    if (pos0 < 0 && !bpos) return -5;
    if (!k_ld) k_ld = n;
    if (!o_ld) o_ld = n;
    const int thr = ((n + 31) / 32) * 32;
    qsa_block_key_k<<<static_cast<unsigned>(M), static_cast<unsigned>(thr), 0, as_stream(stream)>>>(static_cast<const std::uint16_t*>(P(k)), static_cast<const float*>(P(w)),
                                                                                                static_cast<const std::int32_t*>(P(page)), static_cast<const std::int32_t*>(P(bpos)),
                                                                                                static_cast<std::uint16_t*>(W(out)), n, ratio, rot, eps, wadd, theta, rscale, pos0,
                                                                                                k_ld, o_ld, qsa_fault());
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int r4d_qsa_score_bf16_emit(long q, long bk, long bt, long cu, long nc, long out, int M, int n, int heads, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld, long stream) {
    (void) bt;
    (void) cu;
    (void) bt_ld;
    if (!q || !bk || !nc || !out) return -1;
    if (M <= 0 || nb <= 0 || out_ld < nb) return -2;
    if (n != kDim || heads != kHeads || nseq != 1) return -3;
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (q_ld % 8 != 0 || bk_ld % 8 != 0 || (q & 15) || (bk & 15)) return -6;
    const int ntiles = (nb + 15) / 16;
    cudaStream_t st = as_stream(stream);
    const std::uint16_t* qp = static_cast<const std::uint16_t*>(P(q));
    const std::uint16_t* bp = static_cast<const std::uint16_t*>(P(bk));
    const std::int32_t* ncp = static_cast<const std::int32_t*>(P(nc));
    float* op = static_cast<float*>(W(out));
    if (M <= 8) {
        const int tpw = 1;
        const dim3 grid(static_cast<unsigned>((ntiles + kScoreWarps * tpw - 1) / (kScoreWarps * tpw)), static_cast<unsigned>((M + 7) / 8));
        qsa_score_k<1><<<grid, kScoreWarps * 32, 0, st>>>(qp, bp, ncp, op, M, nb, tpw, q_ld, bk_ld, out_ld, qsa_fault());
    } else {
        const int tpw = 4;
        const dim3 grid(static_cast<unsigned>((ntiles + kScoreWarps * tpw - 1) / (kScoreWarps * tpw)), static_cast<unsigned>((M + 15) / 16));
        qsa_score_k<2><<<grid, kScoreWarps * 32, 0, st>>>(qp, bp, ncp, op, M, nb, tpw, q_ld, bk_ld, out_ld, qsa_fault());
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int r4d_qsa_select_bf16_emit(long score, long bt, long nc, long pos, long cu, long sel, long nsel, long seqused, int M, int nb, int topk, int ratio, int nseq, int s_ld, int t_ld, int o_ld,
                             void* scratch, long long scratch_bytes, long stream) {
    (void) cu;
    (void) t_ld;
    (void) scratch;
    (void) scratch_bytes;
    if (!score || !bt || !nc || !pos || !sel || !nsel) return -1;
    if (M <= 0 || nb <= 0 || topk < 1 || topk > kCap || ratio <= 0) return -2;
    if (nseq != 1 || s_ld < nb || o_ld < topk + 1) return -3;
    qsa_select_k<<<static_cast<unsigned>(M), kSelThr, 0, as_stream(stream)>>>(static_cast<const float*>(P(score)), static_cast<const std::int32_t*>(P(bt)), static_cast<const std::int32_t*>(P(nc)),
                                                                          static_cast<const std::int32_t*>(P(pos)), static_cast<std::int32_t*>(W(sel)), static_cast<std::int32_t*>(W(nsel)),
                                                                          static_cast<std::int32_t*>(W(seqused)), nb, topk, ratio, s_ld, o_ld, qsa_fault());
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

std::int64_t r4d_rad_qsa_select_scratch(const RadArgs*) { return 0; }

}

namespace starlight::flash_next {
void qsa_flash_sel_q4(const float*, const float*, const void*, const void*, const void*, const void*, const int*, const int*, const unsigned*, int, int, float*, int, int, int, int, int, void*) {
    std::fprintf(stderr, "flash_next: qsa_flash_sel_q4: the union-tile kernel is HIP-only (CUDA: STARLIGHT_FN_SEL_WMMA=0, the per-row gathered kernel)\n");
    std::abort();
}
}
