#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>

namespace starlight::flash_next::k {

namespace {

struct ResBits {
    unsigned w[16];
};

__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax32(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ void st_relaxed_sys(std::int32_t* p, std::int32_t v) {
    asm volatile("st.relaxed.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void __launch_bounds__(32) router_topk_car_k(const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ w, int n_exp, int K,
                                                         std::int32_t* __restrict__ ids_host, std::int32_t ids_tag, ResBits rb, float beta, int keep,
                                                         unsigned long long* __restrict__ stat) {
    __shared__ __align__(16) float sp[512];
    const int t = blockIdx.x, lane = threadIdx.x;
    unsigned wd = rb.w[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) wd = ((lane >> 1) == i) ? rb.w[i] : wd;
    const unsigned rbits = (wd >> ((lane & 1) * 16)) & 0xFFFFu;
    const float* lg = logits + (size_t)t * n_exp;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = lg[lane + 32 * j];
    float m = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) m = fmaxf(m, v[j]);
    m = wmax32(m);
    float e[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) e[j] = expf(v[j] - m);
    float bsum = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) bsum += wsum32(e[j]);
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[lane + 32 * j] = e[j] / bsum;
    __syncwarp();
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) p[j] = sp[lane * 16 + j];

    float my_sel = 0.f, ssum = 0.f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (k == keep) {
#pragma unroll
            for (int j = 0; j < 16; ++j) p[j] = (p[j] >= 0.f && ((rbits >> j) & 1u)) ? p[j] * beta : p[j];
        }
        float bv = p[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
            const bool r = p[j] > bv;
            bv = r ? p[j] : bv;
            bj = r ? j : bj;
        }
        const float mx = wmax32(bv);
        const unsigned mask = __ballot_sync(0xffffffffu, bv == mx);
        const int src = mask ? __ffs(mask) - 1 : 0;
        const int jsrc = __shfl_sync(0xffffffffu, bj, src);
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = (lane == src && j == jsrc) ? -1.f : p[j];
        const float tp = sp[src * 16 + jsrc];
        if (lane == k) {
            my_sel = tp;
            my_id = src * 16 + jsrc;
        }
        ssum += tp;
    }
    if (lane < K) {
        ids[t * K + lane] = my_id;
        w[t * K + lane] = my_sel / ssum;
        if (ids_host) st_relaxed_sys(&ids_host[t * K + lane], my_id | ids_tag);
    }
    if (stat) {
        int swaps = 0;
        float mass = 0.f;
        for (int k = 0; k < K; ++k) {
            const float tpk = __shfl_sync(0xffffffffu, my_sel, k);
            int cnt = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) cnt += (sp[lane * 16 + j] > tpk) ? 1 : 0;
            const int rank = static_cast<int>(wsum32(static_cast<float>(cnt)));
            if (rank >= K) {
                ++swaps;
                mass += tpk;
            }
        }
        if (lane == 0) {
            atomicAdd(stat + 0, static_cast<unsigned long long>(swaps));
            atomicAdd(stat + 1, 1ull);
            atomicAdd(stat + 2, static_cast<unsigned long long>(mass * 1.0e6f));
        }
    }
}


__device__ __forceinline__ void select_row(const float* __restrict__ sp_row, int lane, unsigned rbits, unsigned ubits, float beta, float beta_win, int keep, int K, int& my_id, float& my_sel, float& ssum) {
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) p[j] = sp_row[lane * 16 + j];
    my_sel = 0.f;
    ssum = 0.f;
    my_id = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (k == keep) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float f = p[j];
                if (f >= 0.f) {
                    if ((rbits >> j) & 1u) f *= beta;
                    if ((ubits >> j) & 1u) f *= beta_win;
                }
                p[j] = f;
            }
        }
        float bv = p[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
            const bool r = p[j] > bv;
            bv = r ? p[j] : bv;
            bj = r ? j : bj;
        }
        const float mx = wmax32(bv);
        const unsigned mask = __ballot_sync(0xffffffffu, bv == mx);
        const int src = mask ? __ffs(mask) - 1 : 0;
        const int jsrc = __shfl_sync(0xffffffffu, bj, src);
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = (lane == src && j == jsrc) ? -1.f : p[j];
        const float tp = sp_row[src * 16 + jsrc];
        if (lane == k) {
            my_sel = tp;
            my_id = src * 16 + jsrc;
        }
        ssum += tp;
    }
}

__global__ void __launch_bounds__(256) router_topk_car_win_k(const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ w, int n_exp, int K, int T,
                                                              std::int32_t* __restrict__ ids_host, std::int32_t ids_tag, ResBits rb, float beta, float beta_win, int keep,
                                                              unsigned long long* __restrict__ stat) {
    __shared__ __align__(16) float sp[8][512];
    __shared__ unsigned s1[8][16], s2[8][16];
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane < 16) {
        s1[t][lane] = 0u;
        s2[t][lane] = 0u;
    }
    unsigned wd = rb.w[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) wd = ((lane >> 1) == i) ? rb.w[i] : wd;
    const unsigned rbits = (wd >> ((lane & 1) * 16)) & 0xFFFFu;
    const float* lg = logits + (size_t)t * n_exp;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = lg[lane + 32 * j];
    float m = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) m = fmaxf(m, v[j]);
    m = wmax32(m);
    float e[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) e[j] = expf(v[j] - m);
    float bsum = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) bsum += wsum32(e[j]);
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[t][lane + 32 * j] = e[j] / bsum;
    __syncwarp();

    int my_id;
    float my_sel, ssum;
    select_row(sp[t], lane, rbits, 0u, beta, 1.f, keep, K, my_id, my_sel, ssum);
    if (lane < K) atomicOr(&s1[t][my_id >> 5], 1u << (my_id & 31));
    __syncthreads();
    int fid = my_id;
    float fsel = my_sel, fsum = ssum;
    if (t > 0) {
        unsigned u = 0u;
        for (int i = 0; i < t; ++i) u |= s1[i][lane >> 1];
        const unsigned ubits = (u >> ((lane & 1) * 16)) & 0xFFFFu;
        select_row(sp[t], lane, rbits, ubits, beta, beta_win, keep, K, fid, fsel, fsum);
    }
    if (lane < K) {
        ids[t * K + lane] = fid;
        w[t * K + lane] = fsel / fsum;
        if (ids_host) st_relaxed_sys(&ids_host[t * K + lane], fid | ids_tag);
        atomicOr(&s2[t][fid >> 5], 1u << (fid & 31));
    }
    if (stat) {
        __syncthreads();
        if (t > 0) {
            int n1 = 0, n2 = 0, a1 = 0, a2 = 0;
            if (lane < K) {
                unsigned rbit = 0u;
#pragma unroll
                for (int i = 0; i < 16; ++i) rbit = (i == (my_id >> 5)) ? ((rb.w[i] >> (my_id & 31)) & 1u) : rbit;
                unsigned rbit2 = 0u;
#pragma unroll
                for (int i = 0; i < 16; ++i) rbit2 = (i == (fid >> 5)) ? ((rb.w[i] >> (fid & 31)) & 1u) : rbit2;
                unsigned in1 = 0u, in2 = 0u;
                for (int i = 0; i < t; ++i) {
                    in1 |= (s1[i][my_id >> 5] >> (my_id & 31)) & 1u;
                    in2 |= (s2[i][fid >> 5] >> (fid & 31)) & 1u;
                }
                n1 = (!rbit && !in1) ? 1 : 0;
                n2 = (!rbit2 && !in2) ? 1 : 0;
                a1 = !in1 ? 1 : 0;
                a2 = !in2 ? 1 : 0;
            }
            const int c1 = static_cast<int>(wsum32(static_cast<float>(n1))), c2 = static_cast<int>(wsum32(static_cast<float>(n2)));
            const int d1 = static_cast<int>(wsum32(static_cast<float>(a1))), d2 = static_cast<int>(wsum32(static_cast<float>(a2)));
            if (lane == 0) {
                atomicAdd(stat + 4, 1ull);
                atomicAdd(stat + 5, static_cast<unsigned long long>(c1));
                atomicAdd(stat + 6, static_cast<unsigned long long>(c2));
                atomicAdd(stat + 3, static_cast<unsigned long long>(d1));
                atomicAdd(stat + 7, static_cast<unsigned long long>(d2));
            }
        }
    }
}

}

bool router_topk_wave_car(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, cudaStream_t s, std::int32_t* ids_host, std::int32_t ids_tag,
                          const std::uint32_t* res_bits, float beta, int keep, unsigned long long* stat, int conf, float beta_win) {
    if (n_exp != 512 || K < 1 || K > 16 || T < 1 || !res_bits || conf != 0) return false;
    ResBits rb;
    for (int i = 0; i < 16; ++i) rb.w[i] = res_bits[i];
    if (beta_win > 1.f && T >= 2 && T <= 8) {
        router_topk_car_win_k<<<1, 32 * T, 0, s>>>(logits, ids, w, n_exp, K, T, ids_host, ids_tag, rb, beta, beta_win, keep < 0 ? 0 : keep, stat);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    router_topk_car_k<<<T, 32, 0, s>>>(logits, ids, w, n_exp, K, ids_host, ids_tag, rb, beta, keep < 0 ? 0 : keep, stat);
    return cudaPeekAtLastError() == cudaSuccess;
}

}
