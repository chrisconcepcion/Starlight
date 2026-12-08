#include "ops/dflash2/dflash2_topk.cuh"

#include "ops/dflash2/dflash2_attention.cuh"

#include "core/route_print.h"

#include <cuda_runtime.h>

#include <climits>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace starlight::ops::dflash2 {
namespace {

constexpr int THREADS   = 256;
constexpr int SMEM_SLOTS = THREADS * kTopK;

__device__ __forceinline__ unsigned int ordered_float_bits(float v) {
    if (v == 0.0f) { v = 0.0f; }
    const unsigned int bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ unsigned long long sort_key(float v, int idx) {
    if (idx == INT_MAX) { return 0ull; }
    return (static_cast<unsigned long long>(ordered_float_bits(v)) << 32) |
           static_cast<unsigned int>(0xffffffffu - static_cast<unsigned int>(idx));
}

__device__ __forceinline__ int key_index(unsigned long long key) {
    return static_cast<int>(0xffffffffu - static_cast<unsigned int>(key & 0xffffffffull));
}

__global__ void __launch_bounds__(THREADS) top_candidates_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int32_t* __restrict__ cand_ids,
    __nv_bfloat16* __restrict__ unary, int V) {
    const int col = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = logits + static_cast<std::size_t>(col) * V;

    unsigned long long local[kTopK];
#pragma unroll
    for (int i = 0; i < kTopK; ++i) { local[i] = 0ull; }

    for (int v = tid; v < V; v += THREADS) {
        const unsigned long long k = sort_key(__bfloat162float(src[v]), v);
        if (k <= local[kTopK - 1]) { continue; }
        int pos = kTopK - 1;
        while (pos > 0 && local[pos - 1] < k) { local[pos] = local[pos - 1]; --pos; }
        local[pos] = k;
    }

    __shared__ unsigned long long slots[SMEM_SLOTS];
    __shared__ unsigned long long warp_part[THREADS / 32];
    __shared__ unsigned long long round_max;
#pragma unroll
    for (int i = 0; i < kTopK; ++i) { slots[i * THREADS + tid] = local[i]; }
    __syncthreads();

    if (tid == 0) { round_max = 0ull; }
    __syncthreads();

    for (int slot = 0; slot < kTopK; ++slot) {
        unsigned long long best = 0ull;
        for (int e = tid; e < SMEM_SLOTS; e += THREADS) { best = max(best, slots[e]); }
#pragma unroll
        for (int o = 16; o; o >>= 1) { best = max(best, __shfl_down_sync(0xffffffffu, best, o)); }
        if ((tid & 31) == 0) { warp_part[tid >> 5] = best; }
        __syncthreads();
        if (tid == 0) {
            unsigned long long w = 0ull;
#pragma unroll
            for (int i = 0; i < THREADS / 32; ++i) { w = max(w, warp_part[i]); }
            round_max = w;
        }
        __syncthreads();
        const unsigned long long winner = round_max;
        if (tid == 0) {
            const int id = key_index(winner);
            cand_ids[static_cast<std::size_t>(col) * kTopK + slot] = id;
            unary[static_cast<std::size_t>(col) * kTopK + slot]    = src[id];
        }
        for (int e = tid; e < SMEM_SLOTS; e += THREADS) {
            if (slots[e] == winner) { slots[e] = 0ull; break; }
        }
        __syncthreads();
        if (tid == 0) { round_max = 0ull; }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS) top_candidates_split_kernel(
    const __nv_bfloat16* __restrict__ logits,
    unsigned long long* __restrict__ partial_keys,
    int V, int S) {
    const int col   = blockIdx.x;
    const int split = blockIdx.y;
    const int tid   = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = logits + static_cast<std::size_t>(col) * V;

    const int chunk = (V + S - 1) / S;
    const int v_start = split * chunk;
    const int v_end   = (v_start + chunk < V) ? (v_start + chunk) : V;

    unsigned long long* out_part =
        partial_keys + (static_cast<std::size_t>(col) * S + split) * kTopK;

    if (v_start >= V) {
        if (tid < kTopK) { out_part[tid] = 0ull; }
        return;
    }

    unsigned long long local[kTopK];
#pragma unroll
    for (int i = 0; i < kTopK; ++i) { local[i] = 0ull; }

    for (int v = v_start + tid; v < v_end; v += THREADS) {
        const unsigned long long k = sort_key(__bfloat162float(src[v]), v);
        if (k <= local[kTopK - 1]) { continue; }
        int pos = kTopK - 1;
        while (pos > 0 && local[pos - 1] < k) { local[pos] = local[pos - 1]; --pos; }
        local[pos] = k;
    }

    __shared__ unsigned long long slots[SMEM_SLOTS];
    __shared__ unsigned long long warp_part[THREADS / 32];
    __shared__ unsigned long long round_max;
#pragma unroll
    for (int i = 0; i < kTopK; ++i) { slots[i * THREADS + tid] = local[i]; }
    __syncthreads();

    if (tid == 0) { round_max = 0ull; }
    __syncthreads();

    for (int slot = 0; slot < kTopK; ++slot) {
        unsigned long long best = 0ull;
        for (int e = tid; e < SMEM_SLOTS; e += THREADS) { best = max(best, slots[e]); }
#pragma unroll
        for (int o = 16; o; o >>= 1) { best = max(best, __shfl_down_sync(0xffffffffu, best, o)); }
        if ((tid & 31) == 0) { warp_part[tid >> 5] = best; }
        __syncthreads();
        if (tid == 0) {
            unsigned long long w = 0ull;
#pragma unroll
            for (int i = 0; i < THREADS / 32; ++i) { w = max(w, warp_part[i]); }
            round_max = w;
        }
        __syncthreads();
        const unsigned long long winner = round_max;
        if (tid == 0) {
            out_part[slot] = winner;
        }
        for (int e = tid; e < SMEM_SLOTS; e += THREADS) {
            if (slots[e] == winner) { slots[e] = 0ull; break; }
        }
        __syncthreads();
        if (tid == 0) { round_max = 0ull; }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS) top_candidates_reduce_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const unsigned long long* __restrict__ partial_keys,
    std::int32_t* __restrict__ cand_ids,
    __nv_bfloat16* __restrict__ unary,
    int V, int S) {
    const int col = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = logits + static_cast<std::size_t>(col) * V;
    const unsigned long long* in_part =
        partial_keys + static_cast<std::size_t>(col) * S * kTopK;

    __shared__ unsigned long long cand_slots[256];
    __shared__ unsigned long long warp_part[THREADS / 32];
    __shared__ unsigned long long round_max;

    cand_slots[tid] = (tid < S * kTopK) ? in_part[tid] : 0ull;
    if (tid == 0) { round_max = 0ull; }
    __syncthreads();

    for (int slot = 0; slot < kTopK; ++slot) {
        unsigned long long best = cand_slots[tid];
#pragma unroll
        for (int o = 16; o; o >>= 1) { best = max(best, __shfl_down_sync(0xffffffffu, best, o)); }
        if ((tid & 31) == 0) { warp_part[tid >> 5] = best; }
        __syncthreads();
        if (tid == 0) {
            unsigned long long w = 0ull;
#pragma unroll
            for (int i = 0; i < THREADS / 32; ++i) { w = max(w, warp_part[i]); }
            round_max = w;
        }
        __syncthreads();
        const unsigned long long winner = round_max;
        if (tid == 0) {
            const int id = key_index(winner);
            cand_ids[static_cast<std::size_t>(col) * kTopK + slot] = id;
            unary[static_cast<std::size_t>(col) * kTopK + slot]    = src[id];
        }
        if (cand_slots[tid] == winner) {
            cand_slots[tid] = 0ull;
        }
        __syncthreads();
        if (tid == 0) { round_max = 0ull; }
        __syncthreads();
    }
}

constexpr int kV2SplitThreads   = 128;
constexpr int kV2KeysPerThread  = 16;
constexpr int kV2Chunk          = kV2SplitThreads * kV2KeysPerThread;
constexpr int kV2ReduceThreads  = 256;
constexpr int kV2ReduceKeys     = 8;
constexpr int kV2MaxSplits      = kV2ReduceThreads * kV2ReduceKeys / kTopK;

#if !defined(__HIP__)
template <int K>
__device__ __forceinline__ unsigned warp_top16_u32(unsigned (&k)[K], int lane) {
    unsigned mine = 0u;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        unsigned m = k[0];
#pragma unroll
        for (int i = 1; i < K; ++i) { m = max(m, k[i]); }
        const unsigned w = __reduce_max_sync(0xffffffffu, m);
        if (lane == r) { mine = w; }
#pragma unroll
        for (int i = 0; i < K; ++i) { k[i] = (k[i] == w) ? 0u : k[i]; }
    }
    return mine;
}

__device__ __forceinline__ unsigned long long warp_max_u64(unsigned long long key) {
    const unsigned hi = static_cast<unsigned>(key >> 32);
    const unsigned mh = __reduce_max_sync(0xffffffffu, hi);
    const unsigned lo = (hi == mh) ? static_cast<unsigned>(key) : 0u;
    const unsigned ml = __reduce_max_sync(0xffffffffu, lo);
    return (static_cast<unsigned long long>(mh) << 32) | ml;
}

template <int K>
__device__ __forceinline__ unsigned long long warp_top16_u64(unsigned long long (&k)[K], int lane) {
    unsigned long long mine = 0ull;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        unsigned long long m = k[0];
#pragma unroll
        for (int i = 1; i < K; ++i) { m = max(m, k[i]); }
        const unsigned long long w = warp_max_u64(m);
        if (lane == r) { mine = w; }
#pragma unroll
        for (int i = 0; i < K; ++i) { k[i] = (k[i] == w) ? 0ull : k[i]; }
    }
    return mine;
}

__device__ __forceinline__ unsigned v2_chunk_key(unsigned bits16, unsigned local_idx) {
    bits16 = ((bits16 & 0x7fffu) == 0u) ? 0u : bits16;
    const unsigned u = bits16 << 16;
    const unsigned ordered32 = u ^ ((static_cast<unsigned>(static_cast<int>(u) >> 31)) | 0x80000000u);
    return (ordered32 & 0xffff0000u) | (0xffffu - local_idx);
}

__device__ __forceinline__ unsigned long long v2_chunk_key_to_sort_key(unsigned w, int base) {
    if (w == 0u) { return 0ull; }
    const unsigned ordered16 = w >> 16;
    const unsigned ordered32 = (ordered16 << 16) | ((ordered16 & 0x8000u) ? 0u : 0xffffu);
    const unsigned local     = 0xffffu - (w & 0xffffu);
    const unsigned gidx      = static_cast<unsigned>(base) + local;
    return (static_cast<unsigned long long>(ordered32) << 32) | (0xffffffffu - gidx);
}

__global__ void __launch_bounds__(kV2SplitThreads) top_candidates_split_v2_kernel(
    const __nv_bfloat16* __restrict__ logits, unsigned long long* __restrict__ partial_keys, int V, int S) {
    const int col   = blockIdx.x;
    const int split = blockIdx.y;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int base  = split * kV2Chunk;
    const __nv_bfloat16* src = logits + static_cast<std::size_t>(col) * V;

    unsigned k[kV2KeysPerThread];
#pragma unroll
    for (int p = 0; p < kV2KeysPerThread / 8; ++p) {
        const int local0 = p * kV2SplitThreads * 8 + tid * 8;
        if (base + local0 < V) {
            const uint4 raw = *reinterpret_cast<const uint4*>(src + base + local0);
            const unsigned w4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                k[p * 8 + 2 * q + 0] = v2_chunk_key(w4[q] & 0xffffu, static_cast<unsigned>(local0 + 2 * q + 0));
                k[p * 8 + 2 * q + 1] = v2_chunk_key(w4[q] >> 16,     static_cast<unsigned>(local0 + 2 * q + 1));
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) { k[p * 8 + q] = 0u; }
        }
    }

    const unsigned mine = warp_top16_u32<kV2KeysPerThread>(k, lane);

    __shared__ unsigned lists[kV2SplitThreads / 32][kTopK];
    if (lane < kTopK) { lists[warp][lane] = mine; }
    __syncthreads();
    if (warp != 0) { return; }

    unsigned m2[2] = {lists[lane >> 4][lane & 15], lists[2 + (lane >> 4)][lane & 15]};
    const unsigned merged = warp_top16_u32<2>(m2, lane);
    if (lane < kTopK) {
        partial_keys[(static_cast<std::size_t>(col) * S + split) * kTopK + lane] = v2_chunk_key_to_sort_key(merged, base);
    }
}

__global__ void __launch_bounds__(kV2ReduceThreads) top_candidates_reduce_v2_kernel(
    const __nv_bfloat16* __restrict__ logits, const unsigned long long* __restrict__ partial_keys,
    std::int32_t* __restrict__ cand_ids, __nv_bfloat16* __restrict__ unary, int V, int S) {
    const int col  = blockIdx.x;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* src = logits + static_cast<std::size_t>(col) * V;
    const unsigned long long* in_part = partial_keys + static_cast<std::size_t>(col) * S * kTopK;
    const int n = S * kTopK;

    unsigned long long k[kV2ReduceKeys];
#pragma unroll
    for (int i = 0; i < kV2ReduceKeys; ++i) {
        const int e = warp * (32 * kV2ReduceKeys) + i * 32 + lane;
        k[i] = (e < n) ? in_part[e] : 0ull;
    }
    const unsigned long long mine = warp_top16_u64<kV2ReduceKeys>(k, lane);

    __shared__ unsigned long long lists[kV2ReduceThreads / 32][kTopK];
    if (lane < kTopK) { lists[warp][lane] = mine; }
    __syncthreads();
    if (warp != 0) { return; }

    unsigned long long m4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { m4[i] = lists[4 * (lane >> 4) + i][lane & 15]; }
    const unsigned long long winner = warp_top16_u64<4>(m4, lane);
    if (lane < kTopK) {
        const int id = key_index(winner);
        cand_ids[static_cast<std::size_t>(col) * kTopK + lane] = id;
        unary[static_cast<std::size_t>(col) * kTopK + lane]    = src[id];
    }
}

#endif

enum class TopkArm { kV2, kOldSplit, kSingle };

const char* arm_name(TopkArm arm) {
    switch (arm) {
        case TopkArm::kV2:       return "v2_split2048";
        case TopkArm::kOldSplit: return "old_split16";
        default:                 return "single_cta";
    }
}

TopkArm requested_arm() {
    const char* v = std::getenv("STARLIGHT_DFLASH2_SPLIT_TOPK");
    if (v == nullptr) { return TopkArm::kV2; }
    if (v[0] == '0') { return TopkArm::kSingle; }
    if (std::strcmp(v, "old") == 0) { return TopkArm::kOldSplit; }
    return TopkArm::kV2;
}

TopkArm resolve_arm(const void* logits, int V) {
    const TopkArm req = requested_arm();
    if (req == TopkArm::kSingle || V < 4096) { return TopkArm::kSingle; }
#if defined(__HIP__)
    const bool v2_ok = false;
#else
    const bool v2_ok = (V % 8) == 0 && (reinterpret_cast<std::uintptr_t>(logits) % 16) == 0 &&
                       (V + kV2Chunk - 1) / kV2Chunk <= kV2MaxSplits;
#endif
    return (req == TopkArm::kV2 && v2_ok) ? TopkArm::kV2 : TopkArm::kOldSplit;
}

}

namespace {
constexpr int kOldSplits = 16;
constexpr int kSplitMinV = 4096;

std::size_t old_split_workspace_bytes(int C) {
    return static_cast<std::size_t>(C) * kOldSplits * kTopK * sizeof(unsigned long long);
}

std::size_t v2_workspace_bytes(int V, int C) {
    const std::size_t S = static_cast<std::size_t>((V + kV2Chunk - 1) / kV2Chunk);
    return static_cast<std::size_t>(C) * S * kTopK * sizeof(unsigned long long);
}
}

const char* top_candidates_route(const void* logits, int V) { return arm_name(resolve_arm(logits, V)); }

std::size_t top_candidates_workspace_capacity_bytes(int V, int C) {
    if (C < 1 || V < kSplitMinV || requested_arm() == TopkArm::kSingle) { return 0; }
    std::size_t need = old_split_workspace_bytes(C);
#if !defined(__HIP__)
    if ((V + kV2Chunk - 1) / kV2Chunk <= kV2MaxSplits) { need = std::max(need, v2_workspace_bytes(V, C)); }
#endif
    return need;
}

void launch_top_candidates(const __nv_bfloat16* logits, std::int32_t* cand_ids,
                           __nv_bfloat16* unary, int V, int C, cudaStream_t stream,
                           void* workspace, std::size_t workspace_bytes) {
    const int Cmax = kDFlash2MaxBlock * kDFlash2MaxLanes;
    if (C < 1 || C > Cmax) {
        throw std::invalid_argument("dflash2 top_candidates: C (" + std::to_string(C) +
                                    ") outside [1," + std::to_string(Cmax) +
                                    "] (block columns x admitted lanes)");
    }
    if (V < kTopK) {
        throw std::invalid_argument("dflash2 top_candidates: token domain " + std::to_string(V) +
                                    " < kTopK=" + std::to_string(kTopK) +
                                    " — a short domain would put token 0 into the lattice "
                                    "as if it were a candidate");
    }
    if (!logits || !cand_ids || !unary) {
        throw std::invalid_argument("dflash2 top_candidates: null operand");
    }

#if defined(__HIP__)
    static void* s_hip_topk_workspace = nullptr;
    if (workspace == nullptr && C >= 1 && V >= kSplitMinV && requested_arm() != TopkArm::kSingle &&
        old_split_workspace_bytes(C) <= 64 * 1024) {
        if (s_hip_topk_workspace == nullptr) { (void)cudaMalloc(&s_hip_topk_workspace, 64 * 1024); }
        workspace       = s_hip_topk_workspace;
        workspace_bytes = 64 * 1024;
    }
#endif
    const std::size_t need = top_candidates_workspace_capacity_bytes(V, C);
    TopkArm arm            = TopkArm::kSingle;
    if (workspace != nullptr && need != 0) {
        if (workspace_bytes < need) {
            throw std::invalid_argument("dflash2 top_candidates: workspace " +
                                        std::to_string(workspace_bytes) + " B < required " +
                                        std::to_string(need) + " B for C=" + std::to_string(C));
        }
        arm = resolve_arm(logits, V);
    }
    starlight::route_print_once("dflash2 top_candidates: arm=%s", arm_name(arm));
#if !defined(__HIP__)
    if (arm == TopkArm::kV2) {
        const int S = (V + kV2Chunk - 1) / kV2Chunk;
        auto* ws    = static_cast<unsigned long long*>(workspace);
        dim3 split_grid(static_cast<unsigned>(C), static_cast<unsigned>(S));
        top_candidates_split_v2_kernel<<<split_grid, kV2SplitThreads, 0, stream>>>(logits, ws, V, S);
        top_candidates_reduce_v2_kernel<<<C, kV2ReduceThreads, 0, stream>>>(logits, ws, cand_ids, unary, V, S);
    } else
#endif
    if (arm == TopkArm::kOldSplit) {
        constexpr int S = kOldSplits;
        dim3 split_grid(static_cast<unsigned>(C), static_cast<unsigned>(S));
        top_candidates_split_kernel<<<split_grid, THREADS, 0, stream>>>(
            logits, static_cast<unsigned long long*>(workspace), V, S);
        top_candidates_reduce_kernel<<<C, THREADS, 0, stream>>>(
            logits, static_cast<const unsigned long long*>(workspace), cand_ids, unary, V, S);
    } else {
        top_candidates_kernel<<<C, THREADS, 0, stream>>>(logits, cand_ids, unary, V);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("dflash2 top_candidates: ") + cudaGetErrorString(err));
    }
}

}
