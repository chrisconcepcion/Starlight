#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::flash_next {
namespace {

constexpr int kNE = 512;
constexpr int kChunks = kNE / 32;
constexpr int kMaxK = 16;
constexpr int kWavesPerBlock = 8;

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
__device__ __forceinline__ void st_relaxed_sys(int32_t* p, int32_t v) { asm volatile("st.relaxed.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
#endif

template <int FENCE>
__device__ __forceinline__ void topk_row(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ w, int t, int K, int32_t* __restrict__ ids_host, int32_t ids_tag) {
    const int lane = threadIdx.x & 31;
    const float* row = logits + static_cast<size_t>(t) * kNE;
    float v[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) v[c] = row[32 * c + lane];
    float m = v[0];
#pragma unroll
    for (int c = 1; c < kChunks; ++c) m = fmaxf(m, v[c]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) e[c] = expf(v[c] - m);
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) sum += wave_sum(e[c]);
    float p[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) p[c] = e[c] / sum;

    float sel[kMaxK];
    int sid[kMaxK];
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
        if (k >= K) break;
        float bv = p[0];
        int bi = lane;
#pragma unroll
        for (int c = 1; c < kChunks; ++c) {
            if (p[c] > bv) {
                bv = p[c];
                bi = 32 * c + lane;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        sel[k] = bv;
        sid[k] = bi;
        if (lane == (bi & 31)) {
#pragma unroll
            for (int c = 0; c < kChunks; ++c)
                if (c == (bi >> 5)) p[c] = -1.f;
        }
    }
    if (lane == 0) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
            if (k >= K) break;
            s += sel[k];
        }
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
            if (k >= K) break;
            ids[static_cast<size_t>(t) * K + k] = sid[k];
            w[static_cast<size_t>(t) * K + k] = sel[k] / s;
        }
        if (ids_host) {
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
            if (FENCE == 3) {
#pragma unroll
                for (int k = 0; k < kMaxK; ++k) {
                    if (k >= K) break;
                    st_relaxed_sys(&ids_host[static_cast<size_t>(t) * K + k], sid[k] | ids_tag);
                }
            } else {
#endif
#pragma unroll
            for (int k = 0; k < kMaxK; ++k) {
                if (k >= K) break;
                ids_host[static_cast<size_t>(t) * K + k] = sid[k] | ids_tag;
            }
            if (FENCE == 1) __threadfence_system();
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
            }
#endif
        }
    }
}

template <int FENCE>
__global__ void __launch_bounds__(kWavesPerBlock * 32) router_topk_exact_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ w, int T, int K,
                                                                           int32_t* __restrict__ ids_host, int32_t ids_tag) {
    const int t = blockIdx.x * kWavesPerBlock + (threadIdx.x >> 5);
    if (t < T) topk_row<FENCE>(logits, ids, w, t, K, ids_host, ids_tag);
    if (FENCE == 2 && ids_host) {
        __syncthreads();
        if (threadIdx.x == 0) __threadfence_system();
    }
}

}

bool router_topk_exact(const float* logits, int32_t* ids, float* w, int T, int n_exp, int K, void* stream, int32_t* ids_host, int32_t ids_tag, int fence) {
    if (n_exp != kNE || K < 1 || K > kMaxK || T < 1) return false;
    const dim3 grid((T + kWavesPerBlock - 1) / kWavesPerBlock), block(kWavesPerBlock * 32);
    const auto st = static_cast<cudaStream_t>(stream);
    if (fence == 0) router_topk_exact_k<0><<<grid, block, 0, st>>>(logits, ids, w, T, K, ids_host, ids_tag);
    else if (fence == 2) router_topk_exact_k<2><<<grid, block, 0, st>>>(logits, ids, w, T, K, ids_host, ids_tag);
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
    else if (fence == 3) router_topk_exact_k<3><<<grid, block, 0, st>>>(logits, ids, w, T, K, ids_host, ids_tag);
#endif
    else router_topk_exact_k<1><<<grid, block, 0, st>>>(logits, ids, w, T, K, ids_host, ids_tag);
    return true;
}

}
