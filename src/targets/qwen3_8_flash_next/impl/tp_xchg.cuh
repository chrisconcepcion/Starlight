#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace starlight::flash_next::tpx {

constexpr int kMaxBlocks = 64;
constexpr int kThreads = 256;
constexpr int kBlockElems = kThreads * 8;
constexpr int kBlockHalves = kThreads * 16;
constexpr int kSumBlocks = 144;
constexpr long long kTimeoutCycles = 6000000000LL;
constexpr long long kLongTimeoutCycles = 30LL * kTimeoutCycles;

struct Link {
    float* my_inbox;
    float* peer_inbox;
    uint32_t* my_flags;
    uint32_t* peer_flags;
    uint32_t* err;
    int cap;
    long long timeout;
    int xblocks;
    int poll_relaxed;
    int split;
    int staged;
    size_t staged_min;
    int staged_blocks;
    uint8_t* host_mine;
    uint8_t* host_peer;
    size_t host_slot;
    const uint8_t* host_peer_dev;
    int staged_zc;
    int diag;
    unsigned long long* prof;
    unsigned* prof_n;
    int prof_cap;
    int read_stall_ns;
};
constexpr int kProfWords = 8;

__device__ __forceinline__ uint32_t tpx_ld_acq(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void tpx_st_rel(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t tpx_ld_relaxed(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void tpx_fence_acq() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ unsigned long long tpx_gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void tpx_wait_flag(const uint32_t* flag, uint32_t seq, uint32_t* err, long long timeout, int relaxed) {
    if (relaxed >= 2) return;
    const long long t0 = clock64();
    if (relaxed) {
        while (static_cast<int>(tpx_ld_relaxed(flag) - seq) < 0) {
            if (*reinterpret_cast<volatile uint32_t*>(err) != 0u) return;
            if (clock64() - t0 > timeout) { atomicOr(err, 1u); return; }
        }
        tpx_fence_acq();
    } else {
        while (static_cast<int>(tpx_ld_acq(flag) - seq) < 0) {
            if (*reinterpret_cast<volatile uint32_t*>(err) != 0u) return;
            if (clock64() - t0 > timeout) { atomicOr(err, 1u); return; }
        }
    }
}

constexpr int kTile16 = kThreads * 2;
constexpr int kCopyUnroll = 4;

__device__ __forceinline__ void tpx_copy_tiles(const uint4* __restrict__ mine, uint4* dst, size_t n16, size_t b, size_t X) {
    for (size_t t = b; t * kTile16 < n16; t += X * kCopyUnroll) {
        uint4 v[kCopyUnroll][2];
#pragma unroll
        for (int u = 0; u < kCopyUnroll; ++u) {
            const size_t lo = (t + u * X) * kTile16;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const size_t i = lo + static_cast<size_t>(k) * kThreads + threadIdx.x;
                if (i < n16) v[u][k] = mine[i];
            }
        }
#pragma unroll
        for (int u = 0; u < kCopyUnroll; ++u) {
            const size_t lo = (t + u * X) * kTile16;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const size_t i = lo + static_cast<size_t>(k) * kThreads + threadIdx.x;
                if (i < n16) dst[i] = v[u][k];
            }
        }
    }
}

__device__ __forceinline__ void tpx_unpack8(const uint4& v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&w[j]));
        f[2 * j] = p.x;
        f[2 * j + 1] = p.y;
    }
}

template <int FAULT>
__global__ void __launch_bounds__(kThreads) tp_xchg_sum_k(const float* __restrict__ mine, float* out, int n, uint32_t seq, int rank, Link L) {
    const int b = blockIdx.x, step = gridDim.x * kBlockElems;
    float* dst = L.peer_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap);
    const float* inb = L.my_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap);
    if (FAULT == 1 && threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    for (int lo = b * kBlockElems; lo < n; lo += step) {
        const int hi = min(n, lo + kBlockElems);
        for (int i = lo + threadIdx.x * 4; i < hi; i += kThreads * 4) *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(mine + i);
    }
    if (FAULT != 1) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    } else {
        __syncthreads();
    }
    if (threadIdx.x == 0) tpx_wait_flag(L.my_flags + b, seq, L.err, L.timeout, L.poll_relaxed);
    __syncthreads();
    for (int lo = b * kBlockElems; lo < n; lo += step) {
        const int hi = min(n, lo + kBlockElems);
        for (int i = lo + threadIdx.x * 4; i < hi; i += kThreads * 4) {
            const float4 a = *reinterpret_cast<const float4*>(mine + i);
            const float4 p = __ldcv(reinterpret_cast<const float4*>(inb + i));
            float4 r;
            if (rank == 0) { r.x = a.x + p.x; r.y = a.y + p.y; r.z = a.z + p.z; r.w = a.w + p.w; }
            else           { r.x = p.x + a.x; r.y = p.y + a.y; r.z = p.z + a.z; r.w = p.w + a.w; }
            *reinterpret_cast<float4*>(out + i) = r;
        }
    }
}

template <int FAULT>
__global__ void __launch_bounds__(kThreads) tp_xchg_sum_h_k(const uint16_t* __restrict__ mine, float* __restrict__ out, int n, uint32_t seq, int rank, Link L) {
    constexpr int DIAG = FAULT >= 8 ? (FAULT & 7) : 0;
    const bool P = L.prof != nullptr;
    unsigned long long g0 = 0, g1 = 0, g2 = 0;
    if (P && threadIdx.x == 0) g0 = tpx_gt();
    const int b = blockIdx.x, step = gridDim.x * kBlockHalves;
    uint16_t* dst = reinterpret_cast<uint16_t*>(L.peer_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap));
    const uint16_t* inb = reinterpret_cast<const uint16_t*>(L.my_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap));
    if (FAULT == 1 && threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    if (!(DIAG & 1)) {
        for (int lo = b * kBlockHalves; lo < n; lo += step) {
            const int hi = min(n, lo + kBlockHalves);
            for (int i = lo + threadIdx.x * 8; i < hi; i += kThreads * 8) *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(mine + i);
        }
    }
    if (FAULT != 1) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    } else {
        __syncthreads();
    }
    if (P && threadIdx.x == 0) g1 = tpx_gt();
    if (!(DIAG & 2) && threadIdx.x == 0) tpx_wait_flag(L.my_flags + b, seq, L.err, L.timeout, L.poll_relaxed);
    __syncthreads();
    if (P && threadIdx.x == 0) g2 = tpx_gt();
    if (!(DIAG & 4)) {
        for (int lo = b * kBlockHalves; lo < n; lo += step) {
            const int hi = min(n, lo + kBlockHalves);
            for (int i = lo + threadIdx.x * 8; i < hi; i += kThreads * 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(mine + i);
                const uint4 p = __ldcv(reinterpret_cast<const uint4*>(inb + i));
                float fa[8], fp[8], r[8];
                tpx_unpack8(a, fa);
                tpx_unpack8(p, fp);
#pragma unroll
                for (int j = 0; j < 8; ++j) r[j] = rank == 0 ? fa[j] + fp[j] : fp[j] + fa[j];
                *reinterpret_cast<float4*>(out + i) = make_float4(r[0], r[1], r[2], r[3]);
                *reinterpret_cast<float4*>(out + i + 4) = make_float4(r[4], r[5], r[6], r[7]);
            }
        }
    } else {
        for (int lo = b * kBlockHalves; lo < n; lo += step) {
            const int hi = min(n, lo + kBlockHalves);
            for (int i = lo + threadIdx.x * 8; i < hi; i += kThreads * 8) {
                float fa[8];
                tpx_unpack8(*reinterpret_cast<const uint4*>(mine + i), fa);
                *reinterpret_cast<float4*>(out + i) = make_float4(fa[0], fa[1], fa[2], fa[3]);
                *reinterpret_cast<float4*>(out + i + 4) = make_float4(fa[4], fa[5], fa[6], fa[7]);
            }
        }
    }
    if (P) {
        __syncthreads();
        if (threadIdx.x == 0 && b == 0) {
            const unsigned k = atomicAdd(L.prof_n, 1u);
            if (k < static_cast<unsigned>(L.prof_cap)) {
                unsigned long long* r = L.prof + static_cast<size_t>(k) * kProfWords;
                r[0] = seq;
                r[1] = static_cast<unsigned long long>(n);
                r[2] = g0;
                r[3] = g1 - g0;
                r[4] = g2 - g1;
                r[5] = tpx_gt() - g2;
                r[6] = 0;
                r[7] = 0;
            }
        }
    }
}

template <int FAULT>
__global__ void __launch_bounds__(kThreads) tp_xchg_copy_k(const uint4* __restrict__ mine, size_t n16, uint32_t seq, Link L) {
    const size_t b = blockIdx.x, X = gridDim.x;
    uint4* dst = reinterpret_cast<uint4*>(L.peer_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap));
    if (FAULT == 1 && threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    tpx_copy_tiles(mine, dst, n16, b, X);
    if (FAULT != 1) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) tpx_st_rel(L.peer_flags + b, seq);
    } else {
        __syncthreads();
    }
    if (threadIdx.x == 0) tpx_wait_flag(L.my_flags + b, seq, L.err, L.timeout, L.poll_relaxed);
}

__global__ void __launch_bounds__(kThreads) tpx_sum_k(const float* __restrict__ mine, float* out, int n, uint32_t seq, int rank, Link L) {
    const float* inb = L.my_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap);
    for (int i = (blockIdx.x * kThreads + threadIdx.x) * 4; i < n; i += gridDim.x * kThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(mine + i);
        const float4 p = __ldcv(reinterpret_cast<const float4*>(inb + i));
        float4 r;
        if (rank == 0) { r.x = a.x + p.x; r.y = a.y + p.y; r.z = a.z + p.z; r.w = a.w + p.w; }
        else           { r.x = p.x + a.x; r.y = p.y + a.y; r.z = p.z + a.z; r.w = p.w + a.w; }
        *reinterpret_cast<float4*>(out + i) = r;
    }
}

__global__ void __launch_bounds__(kThreads) tpx_sum_h_k(const uint16_t* __restrict__ mine, float* __restrict__ out, int n, uint32_t seq, int rank, Link L) {
    const uint16_t* inb = reinterpret_cast<const uint16_t*>(L.my_inbox + static_cast<size_t>(seq & 1u) * static_cast<size_t>(L.cap));
    for (int i = (blockIdx.x * kThreads + threadIdx.x) * 8; i < n; i += gridDim.x * kThreads * 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(mine + i);
        const uint4 p = __ldcv(reinterpret_cast<const uint4*>(inb + i));
        float fa[8], fp[8], r[8];
        tpx_unpack8(a, fa);
        tpx_unpack8(p, fp);
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = rank == 0 ? fa[j] + fp[j] : fp[j] + fa[j];
        *reinterpret_cast<float4*>(out + i) = make_float4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<float4*>(out + i + 4) = make_float4(r[4], r[5], r[6], r[7]);
    }
}

__global__ void __launch_bounds__(kThreads) tpx_sum_h_zc_k(const uint16_t* __restrict__ mine, float* __restrict__ out, int n, int rank, const uint16_t* peer, int stall_ns) {
    if (stall_ns > 0) {
        if (threadIdx.x == 0) { const unsigned long long t0 = tpx_gt(); while (tpx_gt() - t0 < static_cast<unsigned long long>(stall_ns)) __nanosleep(200); }
        __syncthreads();
    }
    const int stride = gridDim.x * kThreads * 8;
    for (int i0 = (blockIdx.x * kThreads + threadIdx.x) * 8; i0 < n; i0 += 4 * stride) {
        uint4 a[4], p[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * stride;
            if (i < n) {
                p[u] = __ldcv(reinterpret_cast<const uint4*>(peer + i));
                a[u] = *reinterpret_cast<const uint4*>(mine + i);
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * stride;
            if (i < n) {
                float fa[8], fp[8], r[8];
                tpx_unpack8(a[u], fa);
                tpx_unpack8(p[u], fp);
#pragma unroll
                for (int j = 0; j < 8; ++j) r[j] = rank == 0 ? fa[j] + fp[j] : fp[j] + fa[j];
                *reinterpret_cast<float4*>(out + i) = make_float4(r[0], r[1], r[2], r[3]);
                *reinterpret_cast<float4*>(out + i + 4) = make_float4(r[4], r[5], r[6], r[7]);
            }
        }
    }
}

__global__ void __launch_bounds__(32) tp_stall_k(int ns) {
    if (threadIdx.x == 0) { const unsigned long long t0 = tpx_gt(); while (tpx_gt() - t0 < static_cast<unsigned long long>(ns)) __nanosleep(200); }
}

template <int FAULT>
__global__ void __launch_bounds__(32) tp_stage_flag_k(uint32_t seq, Link L) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    tpx_st_rel(L.peer_flags, seq);
    tpx_wait_flag(L.my_flags, seq, L.err, L.timeout, L.poll_relaxed);
}

template <int FAULT = 0>
inline cudaError_t tp_xchg_staged_h(const uint16_t* mine, float* out, int n, uint32_t seq, int rank, const Link& L, cudaStream_t s) {
    const size_t bytes = static_cast<size_t>(n) * sizeof(uint16_t), slot = FAULT == 3 ? 0 : (seq & 1u);
    uint8_t* hm = L.host_mine + slot * L.host_slot;
    const uint8_t* hp = L.host_peer + slot * L.host_slot;
    uint8_t* inb = reinterpret_cast<uint8_t*>(L.my_inbox) + (seq & 1u) * static_cast<size_t>(L.cap) * sizeof(float);
    cudaError_t e = cudaSuccess;
    if (FAULT == 2) {
        tp_stage_flag_k<FAULT><<<1, 32, 0, s>>>(seq, L);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    if ((e = cudaMemcpyAsync(hm, mine, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return e;
    if (FAULT != 2) {
        tp_stage_flag_k<FAULT><<<1, 32, 0, s>>>(seq, L);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    if (L.staged_zc) {
        tpx_sum_h_zc_k<<<std::min((n / 8 + kThreads - 1) / kThreads, L.staged_blocks), kThreads, 0, s>>>(mine, out, n, rank, reinterpret_cast<const uint16_t*>(L.host_peer_dev + slot * L.host_slot), L.read_stall_ns);
        return cudaGetLastError();
    }
    if (L.read_stall_ns > 0) {
        tp_stall_k<<<1, 32, 0, s>>>(L.read_stall_ns);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    if ((e = cudaMemcpyAsync(inb, hp, bytes, cudaMemcpyHostToDevice, s)) != cudaSuccess) return e;
    tpx_sum_h_k<<<std::min((n / 8 + kThreads - 1) / kThreads, L.staged_blocks), kThreads, 0, s>>>(mine, out, n, seq, rank, L);
    return cudaGetLastError();
}

struct Channel {
    int dev[2] = {-1, -1};
    float* inbox[2] = {nullptr, nullptr};
    uint32_t* flags[2] = {nullptr, nullptr};
    uint32_t* err[2] = {nullptr, nullptr};
    int cap = 0;
    long long timeout_cycles = kTimeoutCycles;
    int xblocks_decode = kMaxBlocks;
    int xblocks_bulk = 1;
    int split_bulk = 0;
    int staged_bulk = 1;
    int staged = 0;
    int staged_zc_req = 1;
    int staged_zc = 0;
    int read_stall_ns = 0;
    const uint8_t* host_peer_dev[2] = {nullptr, nullptr};
    size_t staged_min = 256u << 10;
    int staged_sum_blocks = 8;
    uint8_t* host_buf[2] = {nullptr, nullptr};
    size_t host_slot = 0;
    int diag_bulk = 0;
    int diag = 0;
    int prof_on = 0;
    int prof_cap = 8192;
    unsigned long long* prof[2] = {nullptr, nullptr};
    unsigned* prof_n[2] = {nullptr, nullptr};
    int poll_relaxed = 1;
    int xblocks = kMaxBlocks;
    int split = 0;

    static void ck(cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "tp_xchg: %s: %s\n", what, cudaGetErrorString(e));
            std::exit(2);
        }
    }
    bool init(int d0, int d1, int cap_floats, std::string* why = nullptr) {
        if (const char* e = std::getenv("STARLIGHT_FN_TP_POLL")) poll_relaxed = e[0] == 'n' ? 2 : !(e[0] == 'a');
        if (const char* e = std::getenv("STARLIGHT_FN_TP_XBLOCKS")) xblocks_bulk = std::max(1, std::min(kMaxBlocks, std::atoi(e)));
        if (const char* e = std::getenv("STARLIGHT_FN_TP_XBLOCKS_DECODE")) xblocks_decode = std::max(1, std::min(kMaxBlocks, std::atoi(e)));
        if (const char* e = std::getenv("STARLIGHT_FN_TP_SPLIT")) split_bulk = e[0] == '1';
        if (const char* e = std::getenv("STARLIGHT_FN_TP_DIAG")) {
            diag_bulk = std::atoi(e) & 7;
            if (diag_bulk) std::fprintf(stderr, "flash_next: tensor split: DIAGNOSTIC exchange (STARLIGHT_FN_TP_DIAG=%d:%s%s%s) -- the prefill chunk exchanges are not the real ones: WRONG numerics, timing only\n", diag_bulk, (diag_bulk & 1) ? " no payload" : "", (diag_bulk & 2) ? " no wait" : "", (diag_bulk & 4) ? " no sum" : "");
        }
        if (const char* e = std::getenv("STARLIGHT_FN_TP_PROF")) prof_on = e[0] == '1';
        if (const char* e = std::getenv("STARLIGHT_FN_TP_STAGED")) { staged_bulk = e[0] != '0'; staged_zc_req = staged_bulk && e[0] != '1'; }
        if (const char* e = std::getenv("STARLIGHT_FN_TP_STAGED_ZC")) { if (staged_bulk) staged_zc_req = e[0] == '1'; }
        if (const char* e = std::getenv("STARLIGHT_FN_TP_STAGED_MIN_KIB")) staged_min = static_cast<size_t>(std::max(0, std::atoi(e))) << 10;
        if (const char* e = std::getenv("STARLIGHT_FN_TP_STAGED_SUM")) staged_sum_blocks = std::max(1, std::min(1024, std::atoi(e)));
        select_path(false);
        dev[0] = d0;
        dev[1] = d1;
        cap = cap_floats;
        int prev = 0;
        cudaGetDevice(&prev);
        for (int r = 0; r < 2; ++r) {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, dev[r], dev[1 - r]) != cudaSuccess || !can) {
                if (why) *why = "cudaDeviceCanAccessPeer(" + std::to_string(dev[r]) + ", " + std::to_string(dev[1 - r]) + ") = 0";
                cudaSetDevice(prev);
                return false;
            }
        }
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(dev[r]), "cudaSetDevice");
            const cudaError_t e = cudaDeviceEnablePeerAccess(dev[1 - r], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                if (why) *why = std::string("cudaDeviceEnablePeerAccess: ") + cudaGetErrorString(e);
                cudaSetDevice(prev);
                return false;
            }
            (void)cudaGetLastError();
            ck(cudaMalloc(reinterpret_cast<void**>(&inbox[r]), sizeof(float) * 2 * static_cast<size_t>(cap)), "cudaMalloc inbox");
            ck(cudaMalloc(reinterpret_cast<void**>(&flags[r]), sizeof(uint32_t) * kMaxBlocks), "cudaMalloc flags");
            ck(cudaMalloc(reinterpret_cast<void**>(&err[r]), sizeof(uint32_t)), "cudaMalloc err");
            if (prof_on) {
                ck(cudaMalloc(reinterpret_cast<void**>(&prof[r]), sizeof(unsigned long long) * kProfWords * static_cast<size_t>(prof_cap)), "cudaMalloc prof");
                ck(cudaMalloc(reinterpret_cast<void**>(&prof_n[r]), sizeof(unsigned)), "cudaMalloc prof_n");
                ck(cudaMemset(prof[r], 0, sizeof(unsigned long long) * kProfWords * static_cast<size_t>(prof_cap)), "memset prof");
                ck(cudaMemset(prof_n[r], 0, sizeof(unsigned)), "memset prof_n");
            }
            if (staged_bulk) {
                host_slot = sizeof(float) * static_cast<size_t>(cap);
                const cudaError_t he = cudaHostAlloc(reinterpret_cast<void**>(&host_buf[r]), 2 * host_slot, cudaHostAllocPortable | (staged_zc_req ? cudaHostAllocMapped : 0u));
                if (he != cudaSuccess) {
                    (void)cudaGetLastError();
                    host_buf[r] = nullptr;
                    std::fprintf(stderr, "flash_next: tensor split: STARLIGHT_FN_TP_STAGED=1 but the pinned host slots could not be allocated (%s): staged exchange OFF\n", cudaGetErrorString(he));
                    staged_bulk = 0;
                }
            }
            ck(cudaMemset(inbox[r], 0, sizeof(float) * 2 * static_cast<size_t>(cap)), "memset inbox");
            ck(cudaMemset(flags[r], 0, sizeof(uint32_t) * kMaxBlocks), "memset flags");
            ck(cudaMemset(err[r], 0, sizeof(uint32_t)), "memset err");
            ck(cudaDeviceSynchronize(), "sync");
        }
        if (staged_zc_req && staged_bulk && host_buf[0] && host_buf[1]) {
            for (int r = 0; r < 2; ++r) {
                ck(cudaSetDevice(dev[r]), "cudaSetDevice");
                void* dp = nullptr;
                const cudaError_t ze = cudaHostGetDevicePointer(&dp, host_buf[1 - r], 0);
                if (ze != cudaSuccess || !dp) {
                    (void)cudaGetLastError();
                    host_peer_dev[0] = host_peer_dev[1] = nullptr;
                    std::fprintf(stderr, "flash_next: tensor split: STARLIGHT_FN_TP_STAGED_ZC=1 but the pinned host slots cannot be addressed by the device (%s): zero-copy OFF, the staged form keeps its host-to-device copy\n", cudaGetErrorString(ze));
                    break;
                }
                host_peer_dev[r] = static_cast<const uint8_t*>(dp);
            }
        }
        cudaSetDevice(prev);
        return true;
    }
    void destroy() {
        int prev = 0;
        cudaGetDevice(&prev);
        for (int r = 0; r < 2; ++r) {
            if (dev[r] < 0) continue;
            cudaSetDevice(dev[r]);
            if (inbox[r]) cudaFree(inbox[r]);
            if (flags[r]) cudaFree(flags[r]);
            if (err[r]) cudaFree(err[r]);
            if (prof[r]) cudaFree(prof[r]);
            if (prof_n[r]) cudaFree(prof_n[r]);
            prof[r] = nullptr;
            prof_n[r] = nullptr;
            if (host_buf[r]) cudaFreeHost(host_buf[r]);
            host_buf[r] = nullptr;
            inbox[r] = nullptr;
            flags[r] = nullptr;
            err[r] = nullptr;
        }
        cudaSetDevice(prev);
    }
    void select_path(bool bulk) {
        timeout_cycles = bulk ? kLongTimeoutCycles : kTimeoutCycles;
        xblocks = bulk ? xblocks_bulk : xblocks_decode;
        split = bulk ? split_bulk : 0;
        diag = bulk ? diag_bulk : 0;
        staged = bulk && staged_bulk && host_buf[0] && host_buf[1] ? 1 : 0;
        staged_zc = staged && staged_zc_req && host_peer_dev[0] && host_peer_dev[1] ? 1 : 0;
    }
    Link link(int rank) const { return Link{inbox[rank], inbox[1 - rank], flags[rank], flags[1 - rank], err[rank], cap, timeout_cycles, xblocks, poll_relaxed, split, staged, staged_min, staged_sum_blocks, host_buf[rank], host_buf[1 - rank], host_slot, host_peer_dev[rank], staged_zc, diag, prof_on ? prof[rank] : nullptr, prof_on ? prof_n[rank] : nullptr, prof_cap, rank == 1 ? read_stall_ns : 0}; }
    void clear_error() {
        int prev = 0;
        cudaGetDevice(&prev);
        for (int r = 0; r < 2; ++r) {
            if (dev[r] < 0 || !err[r]) continue;
            ck(cudaSetDevice(dev[r]), "cudaSetDevice");
            ck(cudaMemset(err[r], 0, sizeof(uint32_t)), "memset err");
        }
        cudaSetDevice(prev);
    }
    void prof_report(std::FILE* f) {
        if (!prof_on) return;
        int prev = 0;
        cudaGetDevice(&prev);
        for (int r = 0; r < 2; ++r) {
            if (dev[r] < 0 || !prof[r]) continue;
            ck(cudaSetDevice(dev[r]), "cudaSetDevice");
            ck(cudaDeviceSynchronize(), "prof sync");
            unsigned n = 0;
            ck(cudaMemcpy(&n, prof_n[r], sizeof n, cudaMemcpyDeviceToHost), "prof_n");
            const unsigned m = std::min<unsigned>(n, static_cast<unsigned>(prof_cap));
            if (m == 0) continue;
            std::vector<unsigned long long> rec(static_cast<size_t>(m) * kProfWords);
            ck(cudaMemcpy(rec.data(), prof[r], rec.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "prof records");
            std::vector<unsigned long long> sizes;
            for (unsigned k = 0; k < m; ++k) sizes.push_back(rec[static_cast<size_t>(k) * kProfWords + 1]);
            std::sort(sizes.begin(), sizes.end());
            unsigned long long mode = sizes[0];
            size_t best = 0;
            for (size_t i = 0; i < sizes.size();) {
                size_t j = i;
                while (j < sizes.size() && sizes[j] == sizes[i]) ++j;
                if (j - i > best) { best = j - i; mode = sizes[i]; }
                i = j;
            }
            std::vector<double> st, wt, sm, tot, gap;
            unsigned long long prev_end = 0;
            unsigned long long first = 0, last_end = 0;
            double busy = 0;
            for (unsigned k = 0; k < m; ++k) {
                const unsigned long long* q = rec.data() + static_cast<size_t>(k) * kProfWords;
                const unsigned long long end = q[2] + q[3] + q[4] + q[5];
                if (q[1] == mode) {
                    st.push_back(q[3] * 1e-3);
                    wt.push_back(q[4] * 1e-3);
                    sm.push_back(q[5] * 1e-3);
                    tot.push_back((q[3] + q[4] + q[5]) * 1e-3);
                }
                if (prev_end != 0 && q[2] >= prev_end && q[2] - prev_end < 1000000000ULL) gap.push_back((q[2] - prev_end) * 1e-3);
                if (first == 0) first = q[2];
                busy += (q[3] + q[4] + q[5]) * 1e-3;
                prev_end = end;
                last_end = end;
            }
            auto pct = [](std::vector<double>& v, double p) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))]; };
            auto mean = [](const std::vector<double>& v) { double a = 0; for (double x : v) a += x; return v.empty() ? 0.0 : a / static_cast<double>(v.size()); };
            std::fprintf(f, "flash_next: tp exchange profile, rank %d: %u fp16 launches (%zu of %llu halves), us p50/p90/mean: store %.0f/%.0f/%.0f  wait %.0f/%.0f/%.0f  sum %.0f/%.0f/%.0f  total %.0f/%.0f/%.0f  gap-to-next %.0f/%.0f/%.0f; "
                            "in-kernel time %.0f ms of a %.0f ms span (%.0f%%)\n",
                         r, m, st.size(), mode, pct(st, .5), pct(st, .9), mean(st), pct(wt, .5), pct(wt, .9), mean(wt), pct(sm, .5), pct(sm, .9), mean(sm), pct(tot, .5), pct(tot, .9), mean(tot), pct(gap, .5), pct(gap, .9), mean(gap),
                         busy * 1e-3, (last_end - first) * 1e-6, last_end > first ? 100.0 * busy * 1e-3 / ((last_end - first) * 1e-6) : 0.0);
            ck(cudaMemset(prof_n[r], 0, sizeof(unsigned)), "reset prof_n");
        }
        cudaSetDevice(prev);
    }
};

inline int tpx_blocks(int tiles, const Link& L) { return std::min(tiles, std::max(1, std::min(L.xblocks, kMaxBlocks))); }

template <int FAULT = 0>
inline cudaError_t tp_xchg_sum(const float* mine, float* out, int n, uint32_t seq, int rank, const Link& L, cudaStream_t s) {
    const int blocks = tpx_blocks((n + kBlockElems - 1) / kBlockElems, L);
    if (!L.split) {
        tp_xchg_sum_k<FAULT><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L);
        return cudaGetLastError();
    }
    tp_xchg_copy_k<FAULT><<<blocks, kThreads, 0, s>>>(reinterpret_cast<const uint4*>(mine), static_cast<size_t>(n) / 4, seq, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    tpx_sum_k<<<std::min((n / 4 + kThreads - 1) / kThreads, kSumBlocks), kThreads, 0, s>>>(mine, out, n, seq, rank, L);
    return cudaGetLastError();
}

template <int FAULT = 0>
inline cudaError_t tp_xchg_sum_h(const uint16_t* mine, float* out, int n, uint32_t seq, int rank, const Link& L, cudaStream_t s) {
    if (L.staged && static_cast<size_t>(n) * sizeof(uint16_t) >= L.staged_min && L.diag == 0) return tp_xchg_staged_h<FAULT>(mine, out, n, seq, rank, L, s);
    const int blocks = tpx_blocks((n + kBlockHalves - 1) / kBlockHalves, L);
    if (!L.split) {
        if (FAULT == 0 && L.diag != 0) {
            switch (L.diag & 7) {
                case 1: tp_xchg_sum_h_k<9><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                case 2: tp_xchg_sum_h_k<10><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                case 3: tp_xchg_sum_h_k<11><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                case 4: tp_xchg_sum_h_k<12><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                case 5: tp_xchg_sum_h_k<13><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                case 6: tp_xchg_sum_h_k<14><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
                default: tp_xchg_sum_h_k<15><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L); break;
            }
            return cudaGetLastError();
        }
        tp_xchg_sum_h_k<FAULT><<<blocks, kThreads, 0, s>>>(mine, out, n, seq, rank, L);
        return cudaGetLastError();
    }
    tp_xchg_copy_k<FAULT><<<blocks, kThreads, 0, s>>>(reinterpret_cast<const uint4*>(mine), static_cast<size_t>(n) / 8, seq, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    tpx_sum_h_k<<<std::min((n / 8 + kThreads - 1) / kThreads, kSumBlocks), kThreads, 0, s>>>(mine, out, n, seq, rank, L);
    return cudaGetLastError();
}

}
