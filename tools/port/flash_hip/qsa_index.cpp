#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qsa_index.h"
#include "rad_abi.h"

extern "C" {
int r4d_qsa_work_bf16_emit(long k, long pos, long cu, long state, long sidx, long bt, long stage, long page, long bpos, long nc, int n, int ratio, int ring, int seqs, int max_work, int k_ld,
                           int s_slot, int s_row, int sidx_ld, int bt_ld, int g_ld, long stream);
int r4d_qsa_tail_store_bf16_emit(long k, long pos, long cu, long sidx, long state, int T, int n, int ring, int seqs, int k_ld, int s_slot, int s_row, int sidx_ld, long stream);
int r4d_qsa_block_key_bf16_emit(long k, long w, long page, long bpos, long out, int M, int n, int ratio, int rot, float eps, float wadd, float theta, float rscale, long long pos0, int k_ld, int o_ld,
                                long stream);
int r4d_qsa_score_bf16_emit(long q, long bk, long bt, long cu, long nc, long out, int M, int n, int heads, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld, long stream);
int r4d_qsa_select_bf16_emit(long score, long bt, long nc, long pos, long cu, long sel, long nsel, long seqused, int M, int nb, int topk, int ratio, int nseq, int s_ld, int t_ld, int o_ld,
                             void* scratch, long long scratch_bytes, long stream);
int64_t r4d_rad_qsa_select_scratch(const RadArgs* a);
}

namespace starlight::flash_next::qidx {
namespace {

constexpr std::size_t align256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

__device__ __forceinline__ std::uint16_t f2bf(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}
__device__ __forceinline__ float bf2f(std::uint16_t h) { return __uint_as_float(static_cast<std::uint32_t>(h) << 16); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(128) prep_k(const float* __restrict__ qk, const float* __restrict__ qn, std::uint16_t* __restrict__ qi, std::uint16_t* __restrict__ kraw,
                                               std::int32_t* __restrict__ pos, std::int32_t* __restrict__ cu, int T, int pos0, float eps, float theta, int y0) {
    __shared__ float sh[kDim];
    __shared__ float red[kDim / 32];
    const int t = blockIdx.x, h = blockIdx.y + y0, d = threadIdx.x;
    if (blockIdx.y == 0 && d == 0) {
        pos[t] = pos0 + t;
        if (t == 0) {
            cu[0] = 0;
            cu[1] = T;
        }
    }
    const float x = bf2f(f2bf(qk[static_cast<std::size_t>(t) * kQkW + h * kDim + d]));
    if (h == kHeads) {
        kraw[static_cast<std::size_t>(t) * kDim + d] = f2bf(x);
        return;
    }
    const float ss = wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < kDim / 32; ++i) sum += red[i];
    const float inv = rsqrtf(sum / static_cast<float>(kDim) + eps);
    sh[d] = x * inv * qn[d];
    __syncthreads();
    float res = sh[d];
    if (d < kRot) {
        const int half = kRot >> 1;
        const bool first = d < half;
        const int pt = first ? d + half : d - half;
        const int ci = first ? d : d - half;
        const float p = static_cast<float>(pos0 + t);
        const float iv = 1.0f / powf(theta, static_cast<float>(2 * ci) / static_cast<float>(kRot));
        float s, c;
        sincosf(p * iv, &s, &c);
        const float xp = sh[pt];
        res = first ? (res * c - xp * s) : (xp * s + res * c);
    }
    qi[(static_cast<std::size_t>(t) * kHeads + h) * kDim + d] = f2bf(res);
}

template <int TT>
__global__ void __launch_bounds__(256) proj_k(const std::uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int o_base) {
    const int o = o_base + blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(o) * n_in);
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int i = ln; i < n_in / 8; i += 32) {
        const uint4 u = wr[i];
        const float wf[8] = {bf2f(static_cast<std::uint16_t>(u.x & 0xffffu)), bf2f(static_cast<std::uint16_t>(u.x >> 16)), bf2f(static_cast<std::uint16_t>(u.y & 0xffffu)),
                             bf2f(static_cast<std::uint16_t>(u.y >> 16)),     bf2f(static_cast<std::uint16_t>(u.z & 0xffffu)), bf2f(static_cast<std::uint16_t>(u.z >> 16)),
                             bf2f(static_cast<std::uint16_t>(u.w & 0xffffu)), bf2f(static_cast<std::uint16_t>(u.w >> 16))};
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4* xr = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * n_in) + 2 * i;
            const float4 a = xr[0], b = xr[1];
            const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[t] = fmaf(wf[j], bf2f(f2bf(xv[j])), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = wave_sum(acc[t]);
    if (ln == 0) {
#pragma unroll
        for (int t = 0; t < TT; ++t) y[static_cast<std::size_t>(t) * kQkW + o] = acc[t];
    }
}

__global__ void sel_setup_k(std::int32_t* cu_sel, int n) {
    cu_sel[0] = 0;
    cu_sel[1] = n;
}
__global__ void iota_k(std::int32_t* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = i;
}

std::size_t select_scratch_need() {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key = "topk";
    p.kind = RAD_P_INT;
    p.ival = kTopk;
    RadArgs a;
    std::memset(&a, 0, sizeof a);
    a.p = &p;
    a.n_p = 1;
    const std::int64_t need = r4d_rad_qsa_select_scratch(&a);
    return need > 0 ? static_cast<std::size_t>(need) : 0;
}

inline int work_items(int rows) { return (rows + kRatio - 1) / kRatio + 1; }

}

namespace {
std::size_t layout(Scratch& s, std::uintptr_t base, int rows, int srows, int max_ctx) {
    s = Scratch{};
    s.rows = rows;
    s.srows = srows;
    s.work = work_items(rows);
    s.blocks_cap = max_ctx / kRatio + 4;
    std::size_t off = 0;
    auto take = [&](std::size_t n) {
        void* p = reinterpret_cast<void*>(base + off);
        off += align256(n);
        return p;
    };
    s.qk = static_cast<float*>(take(std::size_t(rows) * kQkW * 4));
    s.kraw = static_cast<std::uint16_t*>(take(std::size_t(rows) * kDim * 2));
    s.qi = static_cast<std::uint16_t*>(take(std::size_t(rows) * kHeads * kDim * 2));
    s.stage = static_cast<std::uint16_t*>(take(std::size_t(s.work) * kRatio * kDim * 2));
    s.pos = static_cast<std::int32_t*>(take(std::size_t(rows) * 4));
    s.cu = static_cast<std::int32_t*>(take(64));
    s.cu_sel = static_cast<std::int32_t*>(take(64));
    s.nc = static_cast<std::int32_t*>(take(64));
    s.sidx = static_cast<std::int32_t*>(take(64));
    s.bt = static_cast<std::int32_t*>(take(std::size_t(s.blocks_cap) * 4));
    s.page = static_cast<std::int32_t*>(take(std::size_t(s.work) * 4));
    s.bpos = static_cast<std::int32_t*>(take(std::size_t(s.work) * 4));
    s.score = static_cast<float*>(take(std::size_t(srows) * s.blocks_cap * 4));
    s.sel = static_cast<std::int32_t*>(take(std::size_t(rows) * kSelW * 4));
    s.nsel = static_cast<std::int32_t*>(take(std::size_t(rows) * 4));
    s.seqused = static_cast<std::int32_t*>(take(std::size_t(rows) * 4));
    s.utiles = (rows + kUnionTile - 1) / kUnionTile + 1;
    s.mw = (s.blocks_cap + 1) / 2;
    s.ublk = static_cast<std::int32_t*>(take(std::size_t(s.utiles) * kUnionCap * 4));
    s.nU = static_cast<std::int32_t*>(take(std::size_t(s.utiles) * 8));
    s.rmask = static_cast<std::uint32_t*>(take(std::size_t(s.utiles) * s.mw * 4));
    s.sel_scratch_bytes = select_scratch_need();
    s.sel_scratch = take(s.sel_scratch_bytes);
    return off;
}
}

std::size_t scratch_bytes(int rows, int srows, int max_ctx) {
    Scratch tmp;
    return layout(tmp, 0, rows, srows, max_ctx);
}

void scratch_init(Scratch& s, void* base, int rows, int srows, int max_ctx, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    layout(s, reinterpret_cast<std::uintptr_t>(base), rows, srows, max_ctx);
    iota_k<<<(s.blocks_cap + 255) / 256, 256, 0, st>>>(s.bt, s.blocks_cap);
    (void)cudaMemsetAsync(s.sidx, 0, 64, st);
    (void)cudaMemsetAsync(s.nc, 0, 64, st);
}

void project(const std::uint16_t* w, const float* x, int T, int n_in, Scratch& s, void* stream, bool keys_only) {
    if (T < 1 || T > 8 || T > s.rows || n_in % 256 != 0) {
        std::fprintf(stderr, "qidx::project: T=%d n_in=%d rows=%d\n", T, n_in, s.rows);
        std::abort();
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int o_base = keys_only ? kHeads * kDim : 0;
    const dim3 grid((kQkW - o_base) / 8);
#define QIDX_PROJ(TT) \
    case TT: proj_k<TT><<<grid, 256, 0, st>>>(w, x, s.qk, n_in, o_base); break
    switch (T) {
        QIDX_PROJ(1);
        QIDX_PROJ(2);
        QIDX_PROJ(3);
        QIDX_PROJ(4);
        QIDX_PROJ(5);
        QIDX_PROJ(6);
        QIDX_PROJ(7);
        default: proj_k<8><<<grid, 256, 0, st>>>(w, x, s.qk, n_in, o_base); break;
    }
#undef QIDX_PROJ
}

void prep(const float* qnorm, int T, int pos0, float eps, float theta, Scratch& s, void* stream, bool keys_only) {
    if (T < 1 || T > s.rows) {
        std::fprintf(stderr, "qidx::prep: T=%d rows=%d\n", T, s.rows);
        std::abort();
    }
    prep_k<<<dim3(T, keys_only ? 1 : kHeads + 1), 128, 0, static_cast<cudaStream_t>(stream)>>>(s.qk, qnorm, s.qi, s.kraw, s.pos, s.cu, T, pos0, eps, theta, keys_only ? kHeads : 0);
}

bool update(std::uint16_t* bk, std::uint16_t* ring, const float* knorm, int T, int pos0, float eps, float theta, Scratch& s, void* stream) {
    (void)pos0;
    const int W = work_items(T);
    if (T < 1 || T > s.rows || W > s.work) return false;
    const long st = static_cast<long>(reinterpret_cast<std::uintptr_t>(stream));
    auto L = [](const void* p) { return static_cast<long>(reinterpret_cast<std::uintptr_t>(p)); };
    int rc = r4d_qsa_work_bf16_emit(L(s.kraw), L(s.pos), L(s.cu), L(ring), L(s.sidx), L(s.bt), L(s.stage), L(s.page), L(s.bpos), L(s.nc), kDim, kRatio, kRing, 1, W, 0, kRing * kDim, 0, 0,
                                    s.blocks_cap, 0, st);
    rc |= r4d_qsa_tail_store_bf16_emit(L(s.kraw), L(s.pos), L(s.cu), L(s.sidx), L(ring), T, kDim, kRing, 1, 0, kRing * kDim, 0, 0, st);
    rc |= r4d_qsa_block_key_bf16_emit(L(s.stage), L(knorm), L(s.page), L(s.bpos), L(bk), W, kDim, kRatio, kRot, eps, 0.f, theta, 1.f, 0, 0, 0, st);
    return rc == 0;
}

bool select(const std::uint16_t* bk, int row0, int n, int blocks, Scratch& s, void* stream, int out0) {
    if (n < 1 || n > s.srows || row0 < 0 || row0 + n > s.rows || out0 < 0 || out0 + n > s.rows || blocks < 2 || blocks > s.blocks_cap) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const long st = static_cast<long>(reinterpret_cast<std::uintptr_t>(stream));
    auto L = [](const void* p) { return static_cast<long>(reinterpret_cast<std::uintptr_t>(p)); };
    sel_setup_k<<<1, 1, 0, cs>>>(s.cu_sel, n);
    int rc = r4d_qsa_score_bf16_emit(L(s.qi + static_cast<std::size_t>(row0) * kHeads * kDim), L(bk), L(s.bt), L(s.cu_sel), L(s.nc), L(s.score), n, kDim, kHeads, blocks, 1, kHeads * kDim, kDim, 0,
                                     blocks, st);
    rc |= r4d_qsa_select_bf16_emit(L(s.score), L(s.bt), L(s.nc), L(s.pos + row0), L(s.cu_sel), L(s.sel + static_cast<std::size_t>(out0) * kSelW), L(s.nsel + out0), L(s.seqused + out0), n, blocks,
                                   kTopk, kRatio, 1, blocks, 0, kSelW, s.sel_scratch, static_cast<long long>(s.sel_scratch_bytes), st);
    return rc == 0;
}

namespace {
constexpr int kBmWords = kUnionBlocksMax / 32;
constexpr int kBmPerThread = (kBmWords + 1023) / 1024;
__global__ void __launch_bounds__(1024) union_k(const std::int32_t* __restrict__ sel, const std::int32_t* __restrict__ nsel, int n_rows, std::int32_t* __restrict__ ublk,
                                                std::int32_t* __restrict__ nU, std::uint32_t* __restrict__ rmask, int mw) {
    __shared__ std::uint32_t bm[kBmWords];
    __shared__ int scan[1024];
    const int tile = blockIdx.x, tid = threadIdx.x;
    std::uint32_t* rm = rmask + static_cast<std::size_t>(tile) * mw;
    for (int i = tid; i < kBmWords; i += 1024) bm[i] = 0;
    for (int i = tid; i < mw; i += 1024) rm[i] = 0;
    __syncthreads();
    const int r0 = tile * kUnionTile;
    for (int c = 0; c < kUnionTile; ++c) {
        const int r = r0 + c;
        if (r >= n_rows) break;
        const int ns = nsel[r];
        for (int i = tid; i < ns; i += 1024) {
            const int b = sel[static_cast<std::size_t>(r) * kSelW + i];
            atomicOr(&bm[b >> 5], 1u << (b & 31));
            atomicOr(&rm[b >> 1], (1u << c) << (16 * (b & 1)));
        }
    }
    __syncthreads();
    std::uint32_t wv[kBmPerThread];
    int cnt = 0;
#pragma unroll
    for (int k = 0; k < kBmPerThread; ++k) {
        const int wi = tid * kBmPerThread + k;
        wv[k] = wi < kBmWords ? bm[wi] : 0u;
        cnt += __popc(wv[k]);
    }
    scan[tid] = cnt;
    __syncthreads();
    for (int d = 1; d < 1024; d <<= 1) {
        const int v = tid >= d ? scan[tid - d] : 0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    int off = scan[tid] - cnt;
    std::int32_t* out = ublk + static_cast<std::size_t>(tile) * kUnionCap;
#pragma unroll
    for (int k = 0; k < kBmPerThread; ++k)
        for (std::uint32_t b = wv[k]; b; b &= b - 1) out[off++] = (tid * kBmPerThread + k) * 32 + (__ffs(b) - 1);
    if (tid == 1023) nU[tile] = scan[1023];
}

__global__ void order_k(std::int32_t* __restrict__ nU, int tiles) {
    for (int i = threadIdx.x; i < tiles; i += blockDim.x) {
        const int ni = nU[i];
        int rank = 0;
        for (int j = 0; j < tiles; ++j) {
            const int nj = nU[j];
            rank += (nj > ni) | ((nj == ni) & (j < i));
        }
        nU[tiles + rank] = i;
    }
}
}


namespace {
__global__ void __launch_bounds__(256) recall_k(const float* __restrict__ q, const unsigned char* __restrict__ kq, const __half* __restrict__ ks, const std::int32_t* __restrict__ sel,
                                                const std::int32_t* __restrict__ nsel, int first_pos, int H, int max_ctx, float* __restrict__ out) {
    __shared__ float qs[256];
    __shared__ std::uint32_t bm[kBmWords];
    __shared__ float red[8];
    __shared__ int redi[8];
    const int h = blockIdx.x, r = blockIdx.y, g = h / 12, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    qs[tid] = q[(static_cast<std::size_t>(r) * H + h) * 256 + tid] * 0.0625f;
    for (int i = tid; i < kBmWords; i += 256) bm[i] = 0;
    __syncthreads();
    const int ns = nsel[r];
    for (int i = tid; i < ns; i += 256) {
        const int b = sel[static_cast<std::size_t>(r) * kSelW + i];
        atomicOr(&bm[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
    const int pos = first_pos + r;
    const unsigned char* kh = kq + static_cast<std::size_t>(g) * max_ctx * 128;
    const __half* sh = ks + static_cast<std::size_t>(g) * max_ctx * 8;
    auto score = [&](int j) {
        const uint4* row = reinterpret_cast<const uint4*>(kh + static_cast<std::size_t>(j) * 128);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = row[c];
            const float sc = __half2float(sh[static_cast<std::size_t>(j) * 8 + c]);
            const unsigned words[4] = {v.x, v.y, v.z, v.w};
            float a2 = 0.f;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) a2 += qs[32 * c + 8 * wi + ni] * static_cast<float>(static_cast<int>((words[wi] >> (4 * ni)) & 15u) - 8);
            acc += a2 * sc;
        }
        return acc;
    };
    float mx = -1.0e30f;
    int mj = 0;
    for (int j = tid; j <= pos; j += 256) {
        const float v = score(j);
        if (v > mx || (v == mx && j < mj)) { mx = v; mj = j; }
    }
    float m = mx;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[w] = m;
    __syncthreads();
    float mg = red[0];
    for (int i = 1; i < 8; ++i) mg = fmaxf(mg, red[i]);
    __syncthreads();
    float z = 0.f, zs = 0.f;
    for (int j = tid; j <= pos; j += 256) {
        const float e = expf(score(j) - mg);
        z += e;
        const int b = j >> 2;
        if ((bm[b >> 5] >> (b & 31)) & 1u) zs += e;
    }
    for (int o = 16; o > 0; o >>= 1) {
        z += __shfl_xor_sync(0xffffffffu, z, o);
        zs += __shfl_xor_sync(0xffffffffu, zs, o);
    }
    __shared__ float rz[8], rzs[8];
    if (lane == 0) { rz[w] = z; rzs[w] = zs; }
    const int mine = (mx == mg) ? mj : 0x7fffffff;
    int bj = mine;
    for (int o = 16; o > 0; o >>= 1) bj = min(bj, __shfl_xor_sync(0xffffffffu, bj, o));
    if (lane == 0) redi[w] = bj;
    __syncthreads();
    if (tid == 0) {
        float Z = 0.f, ZS = 0.f;
        int J = 0x7fffffff;
        for (int i = 0; i < 8; ++i) { Z += rz[i]; ZS += rzs[i]; J = min(J, redi[i]); }
        const int b = J >> 2;
        float* o = out + (static_cast<std::size_t>(r) * H + h) * 4;
        o[0] = ZS / Z;
        o[1] = static_cast<float>(J);
        o[2] = ((bm[b >> 5] >> (b & 31)) & 1u) ? 1.f : 0.f;
        o[3] = 1.f / Z;
    }
}
}

bool recall(const float* q, const void* kc, const void* ksc, const Scratch& s, int sel_row0, int nrows, int first_pos, int H, int KV, int max_ctx, float* out, void* stream) {
    if (nrows < 1 || H != 12 * KV || max_ctx > kUnionBlocksMax * 4 || sel_row0 < 0 || sel_row0 + nrows > s.rows) return false;
    recall_k<<<dim3(H, nrows), 256, 0, static_cast<cudaStream_t>(stream)>>>(q, static_cast<const unsigned char*>(kc), static_cast<const __half*>(ksc), s.sel + static_cast<std::size_t>(sel_row0) * kSelW,
                                                                              s.nsel + sel_row0, first_pos, H, max_ctx, out);
    return true;
}

bool union_tiles(Scratch& s, int n_rows, int blocks, void* stream) {
    if (n_rows < 1 || n_rows > s.rows || blocks < 2 || blocks > s.blocks_cap || blocks > kUnionBlocksMax) return false;
    const int tiles = (n_rows + kUnionTile - 1) / kUnionTile;
    if (tiles > s.utiles) return false;
    union_k<<<tiles, 1024, 0, static_cast<cudaStream_t>(stream)>>>(s.sel, s.nsel, n_rows, s.ublk, s.nU, s.rmask, s.mw);
    order_k<<<1, 1024, 0, static_cast<cudaStream_t>(stream)>>>(s.nU, tiles);
    return true;
}

}
