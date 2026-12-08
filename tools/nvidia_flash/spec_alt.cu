#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::flash_next::k {

namespace {

#define SA_CHECK()                                                                                                           \
    do {                                                                                                                      \
        const cudaError_t e_ = cudaGetLastError();                                                                            \
        if (e_ != cudaSuccess) {                                                                                              \
            std::fprintf(stderr, "flash_next spec_alt error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::abort();                                                                                                     \
        }                                                                                                                     \
    } while (0)

__global__ void __launch_bounds__(32) gdn_step_io_k(const float* __restrict__ S_in, float* __restrict__ S_out, const float* __restrict__ qkv, const float* __restrict__ g,
                                                     const float* __restrict__ beta, float* __restrict__ out, int T, int n_k, int n_v, int modulo) {
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = ((blockIdx.x & 3) << 5) + lane;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    const float* Sh_in = S_in + (size_t) h * 128 * 128;
    float* Sh_out = S_out + (size_t) h * 128 * 128;
    float s[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i] = Sh_in[i * 128 + j];
    __shared__ __attribute__((aligned(16))) float sk[2][128];
    __shared__ __attribute__((aligned(16))) float sq[2][128];
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    const std::size_t q_off = ((std::size_t) hk * 128) / 4 + lane, k_off = ((std::size_t) (n_k + hk) * 128) / 4 + lane;
    float4 nq = qkv4[q_off], nk = qkv4[k_off];
    float nv = qkv[(std::size_t) (2 * n_k + h) * 128 + j], ng = g[h], nb = beta[h];
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = expf(ng), bt = nb, vj = nv;
        reinterpret_cast<float4*>(sk[p])[lane] = nk;
        reinterpret_cast<float4*>(sq[p])[lane] = nq;
        if (t + 1 < T) {
            const std::size_t r = (std::size_t) (t + 1) * C;
            nq = qkv4[r / 4 + q_off];
            nk = qkv4[r / 4 + k_off];
            nv = qkv[r + (std::size_t) (2 * n_k + h) * 128 + j];
            ng = g[(t + 1) * n_v + h];
            nb = beta[(t + 1) * n_v + h];
        }
        __syncwarp();
        const float4* k4 = reinterpret_cast<const float4*>(sk[p]);
        const float4* q4 = reinterpret_cast<const float4*>(sq[p]);
        float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) kk[u] = k4[c + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] *= gt;
                s[i + 1] *= gt;
                s[i + 2] *= gt;
                s[i + 3] *= gt;
                kv0 = fmaf(s[i], kk[u].x, kv0);
                kv1 = fmaf(s[i + 1], kk[u].y, kv1);
                kv2 = fmaf(s[i + 2], kk[u].z, kv2);
                kv3 = fmaf(s[i + 3], kk[u].w, kv3);
            }
        }
        const float d = (vj - ((kv0 + kv1) + (kv2 + kv3))) * bt;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8], qq[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                kk[u] = k4[c + u];
                qq[u] = q4[c + u];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] = fmaf(kk[u].x, d, s[i]);
                s[i + 1] = fmaf(kk[u].y, d, s[i + 1]);
                s[i + 2] = fmaf(kk[u].z, d, s[i + 2]);
                s[i + 3] = fmaf(kk[u].w, d, s[i + 3]);
                o0 = fmaf(s[i], qq[u].x, o0);
                o1 = fmaf(s[i + 1], qq[u].y, o1);
                o2 = fmaf(s[i + 2], qq[u].z, o2);
                o3 = fmaf(s[i + 3], qq[u].w, o3);
            }
        }
        out[((size_t) t * n_v + h) * 128 + j] = (o0 + o1) + (o2 + o3);
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh_out[i * 128 + j] = s[i];
}

__global__ void __launch_bounds__(32) gdn_step_io_tbl_k(const unsigned long long* __restrict__ tbl, int T, int n_k, int n_v, int modulo) {
    const unsigned long long* ent = tbl + 5 * (size_t) blockIdx.y;
    const float* __restrict__ S_in = reinterpret_cast<const float*>(ent[0]);
    float* __restrict__ S_out = reinterpret_cast<float*>(ent[1]);
    const float* __restrict__ qkv = reinterpret_cast<const float*>(ent[2]);
    const float* __restrict__ g = reinterpret_cast<const float*>(ent[3]);
    const float* __restrict__ beta = reinterpret_cast<const float*>(ent[4]);
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = ((blockIdx.x & 3) << 5) + lane;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    const float* Sh_in = S_in + (size_t) h * 128 * 128;
    float* Sh_out = S_out + (size_t) h * 128 * 128;
    float s[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i] = Sh_in[i * 128 + j];
    __shared__ __attribute__((aligned(16))) float sk[2][128];
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    const std::size_t k_off = ((std::size_t) (n_k + hk) * 128) / 4 + lane;
    float4 nk = qkv4[k_off];
    float nv = qkv[(std::size_t) (2 * n_k + h) * 128 + j], ng = g[h], nb = beta[h];
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = expf(ng), bt = nb, vj = nv;
        reinterpret_cast<float4*>(sk[p])[lane] = nk;
        if (t + 1 < T) {
            const std::size_t r = (std::size_t) (t + 1) * C;
            nk = qkv4[r / 4 + k_off];
            nv = qkv[r + (std::size_t) (2 * n_k + h) * 128 + j];
            ng = g[(t + 1) * n_v + h];
            nb = beta[(t + 1) * n_v + h];
        }
        __syncwarp();
        const float4* k4 = reinterpret_cast<const float4*>(sk[p]);
        float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) kk[u] = k4[c + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] *= gt;
                s[i + 1] *= gt;
                s[i + 2] *= gt;
                s[i + 3] *= gt;
                kv0 = fmaf(s[i], kk[u].x, kv0);
                kv1 = fmaf(s[i + 1], kk[u].y, kv1);
                kv2 = fmaf(s[i + 2], kk[u].z, kv2);
                kv3 = fmaf(s[i + 3], kk[u].w, kv3);
            }
        }
        const float d = (vj - ((kv0 + kv1) + (kv2 + kv3))) * bt;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) kk[u] = k4[c + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] = fmaf(kk[u].x, d, s[i]);
                s[i + 1] = fmaf(kk[u].y, d, s[i + 1]);
                s[i + 2] = fmaf(kk[u].z, d, s[i + 2]);
                s[i + 3] = fmaf(kk[u].w, d, s[i + 3]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh_out[i * 128 + j] = s[i];
}

__global__ void __launch_bounds__(256) hist_replay_tbl_k(const unsigned long long* __restrict__ tbl, int Tm, int C, int H) {
    const unsigned long long* ent = tbl + 3 * (size_t) blockIdx.y;
    const float* __restrict__ snap = reinterpret_cast<const float*>(ent[0]);
    const float* __restrict__ rows = reinterpret_cast<const float*>(ent[1]);
    float* __restrict__ hist = reinterpret_cast<float*>(ent[2]);
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    for (int i = 0; i < H; ++i) {
        const int j = Tm + i;
        hist[(size_t) ch * H + i] = (j < H) ? snap[(size_t) ch * H + j] : rows[(size_t) (j - H) * C + ch];
    }
}

__global__ void __launch_bounds__(256) copy_batch_k(const unsigned long long* __restrict__ table) {
    const unsigned long long* e = table + 3 * static_cast<size_t>(blockIdx.y);
    uint4* dst = reinterpret_cast<uint4*>(e[0]);
    const uint4* src = reinterpret_cast<const uint4*>(e[1]);
    const size_t n16 = e[2] >> 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n16; i += static_cast<size_t>(gridDim.x) * 256) dst[i] = src[i];
}

}

void gdn_step_io(const float* S_in, float* S_out, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s) {
    if (T < 1) std::abort();
    gdn_step_io_k<<<n_v * 4, 32, 0, s>>>(S_in, S_out, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing ? 1 : 0);
    SA_CHECK();
}

void gdn_step_io_batch(const unsigned long long* tbl, int n_layers, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s) {
    if (T < 1 || n_layers < 1) std::abort();
    gdn_step_io_tbl_k<<<dim3(n_v * 4, n_layers), 32, 0, s>>>(tbl, T, n_k, n_v, modulo_pairing ? 1 : 0);
    SA_CHECK();
}

void hist_replay_batch(const unsigned long long* tbl, int n_layers, int Tm, int C, int H, cudaStream_t s) {
    if (n_layers < 1) std::abort();
    hist_replay_tbl_k<<<dim3((C + 255) / 256, n_layers), 256, 0, s>>>(tbl, Tm, C, H);
    SA_CHECK();
}

void copy_batch(const unsigned long long* table, int n, std::size_t max_bytes, cudaStream_t s) {
    if (n < 1 || max_bytes < 16) return;
    const unsigned gx = static_cast<unsigned>(std::min<std::size_t>(32, (max_bytes / 16 + 255) / 256));
    copy_batch_k<<<dim3(gx, static_cast<unsigned>(n)), 256, 0, s>>>(table);
    SA_CHECK();
}

}
