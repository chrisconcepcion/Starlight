#include "ops/linear_attention/gated_delta_net/launch.h"
#include "starlight/ops/gated_delta_net.h"
#include "core/device.h"
#include "core/layout.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>

namespace starlight::ops::detail::gated_delta_net {
namespace {

constexpr int D = 128;
constexpr int QK_HEADS = 16;
constexpr int V_HEADS = 48;
constexpr int CHUNK = 64;

#ifdef STARLIGHT_GDN_SEQ_WITNESS
inline int g_seq_route_launches[4] = {0, 0, 0, 0};
#endif
#ifdef STARLIGHT_GDN_PREPARE_WITNESS
inline int g_prepare_route_launches[3] = {0, 0, 0};
#endif

struct ChunkedLayout {
    TensorRegion g_cumsum;
    TensorRegion W;
    TensorRegion U;
    TensorRegion v_new;
    TensorRegion h_chunk;
    std::size_t bytes = 0;
};

ChunkedLayout chunked_layout(int value_heads, int tokens) {
    LayoutBuilder builder;
    ChunkedLayout layout{};
    layout.g_cumsum = builder.add_tensor(
        DType::FP32, {value_heads, tokens}, 256, "HIP GDN g_cumsum");
    layout.W = builder.add_tensor(
        DType::BF16, {D, value_heads, tokens}, 256, "HIP GDN W");
    layout.U = builder.add_tensor(
        DType::BF16, {D, value_heads, tokens}, 256, "HIP GDN U");
    layout.v_new = builder.add_tensor(
        DType::BF16, {D, value_heads, tokens}, 256, "HIP GDN v_new");
    layout.h_chunk = builder.add_tensor(
        DType::BF16, {D, D, value_heads, tokens / CHUNK}, 256, "HIP GDN h_chunk");
    layout.bytes = builder.finish(256, "HIP GDN chunked workspace");
    return layout;
}

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x0040U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

template <bool NormalizeQK>
__global__
void gdn_recurrent_t1_kernel(
    const std::uint16_t* __restrict__ q,
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    std::uint16_t* __restrict__ out,
    float scale)
{
    const int hv = int(blockIdx.x);
    const int dv = int(threadIdx.x);

    if (hv >= V_HEADS || dv >= D)
        return;

    constexpr int ratio = V_HEADS / QK_HEADS;
    const int hq = hv / ratio;

    const std::uint16_t* qh =
        q + std::int64_t(hq) * D;

    const std::uint16_t* kh =
        k + std::int64_t(hq) * D;

    const std::uint16_t* vh =
        v + std::int64_t(hv) * D;

    const float* src =
        state_in +
        std::int64_t(hv) * D * D +
        std::int64_t(dv) * D;

    float* dst =
        state_out +
        std::int64_t(hv) * D * D +
        std::int64_t(dv) * D;

    float q_inv = 1.0f;
    float k_inv = 1.0f;

    if constexpr (NormalizeQK) {
        float q2 = 0.0f;
        float k2 = 0.0f;

        for (int c = 0; c < D; ++c) {
            const float qv = bf16_to_float(qh[c]);
            const float kv = bf16_to_float(kh[c]);

            q2 += qv * qv;
            k2 += kv * kv;
        }

        q_inv = rsqrtf(q2 + 1.0e-6f);
        k_inv = rsqrtf(k2 + 1.0e-6f);
    }

    const float alpha = expf(g[hv]);
    const float beta_h = beta[hv];

    float prediction_unscaled = 0.0f;

    for (int c = 0; c < D; ++c) {
        const float kv =
            bf16_to_float(kh[c]) * k_inv;

        prediction_unscaled +=
            src[c] * kv;
    }

    const float vv = bf16_to_float(vh[dv]);

    const float delta =
        beta_h *
        (vv - alpha * prediction_unscaled);

    float result = 0.0f;

    for (int c = 0; c < D; ++c) {
        const float kv =
            bf16_to_float(kh[c]) * k_inv;

        const float qv =
            bf16_to_float(qh[c]) * q_inv;

        const float next =
            alpha * src[c] +
            delta * kv;

        dst[c] = next;

        result += next * qv;
    }

    out[std::int64_t(hv) * D + dv] =
        float_to_bf16_rne(result * scale);
}

template <bool NormalizeQK>
__global__ void gdn_recurrent_sequence_kernel(
    const std::uint16_t* __restrict__ q,
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    std::uint16_t* __restrict__ out,
    int tokens,
    float scale) {
    const int hv = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(threadIdx.x);
    if (hv >= V_HEADS || dv >= D) { return; }    constexpr int ratio = V_HEADS / QK_HEADS;
    const int hq = hv / ratio;
    const std::int64_t state_row =
        static_cast<std::int64_t>(hv) * D * D + static_cast<std::int64_t>(dv) * D;

    for (int token = 0; token < tokens; ++token) {
        const auto* qh = q + static_cast<std::int64_t>(token) * QK_HEADS * D + hq * D;
        const auto* kh = k + static_cast<std::int64_t>(token) * QK_HEADS * D + hq * D;
        const auto* vh = v + static_cast<std::int64_t>(token) * V_HEADS * D + hv * D;
        const float* src = token == 0 ? state_in + state_row : state_out + state_row;
        float* dst = state_out + state_row;
        float q_inv = 1.0f;
        float k_inv = 1.0f;
        if constexpr (NormalizeQK) {
            float q2 = 0.0f;
            float k2 = 0.0f;
            for (int c = 0; c < D; ++c) {
                const float qv = bf16_to_float(qh[c]);
                const float kv = bf16_to_float(kh[c]);
                q2 = fmaf(qv, qv, q2);
                k2 = fmaf(kv, kv, k2);
            }
            q_inv = rsqrtf(q2 + 1.0e-6f);
            k_inv = rsqrtf(k2 + 1.0e-6f);
        }

        const float alpha = expf(g[static_cast<std::int64_t>(token) * V_HEADS + hv]);
        const float beta_h = beta[static_cast<std::int64_t>(token) * V_HEADS + hv];
        float prediction = 0.0f;
        for (int c = 0; c < D; ++c) {
            prediction = fmaf(src[c], bf16_to_float(kh[c]) * k_inv, prediction);
        }
        const float delta = beta_h * (bf16_to_float(vh[dv]) - alpha * prediction);
        float result = 0.0f;
        for (int c = 0; c < D; ++c) {
            const float kv = bf16_to_float(kh[c]) * k_inv;
            const float next = fmaf(alpha, src[c], delta * kv);
            dst[c] = next;
            result = fmaf(next, bf16_to_float(qh[c]) * q_inv, result);
        }
        out[static_cast<std::int64_t>(token) * V_HEADS * D + hv * D + dv] =
            float_to_bf16_rne(result * scale);
    }
}

template <bool NormalizeQK>
__global__ __launch_bounds__(128, 1) void gdn_recurrent_sequence_kernel_v2(
    const std::uint16_t* __restrict__ q,
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    std::uint16_t* __restrict__ out,
    int tokens,
    float scale) {
    const int hv = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(threadIdx.x);
    if (hv >= V_HEADS || dv >= D) { return; }
    constexpr int ratio = V_HEADS / QK_HEADS;
    const int hq = hv / ratio;
    extern __shared__ float s_state[];
    const std::int64_t state_base = static_cast<std::int64_t>(hv) * D * D;
    for (int item = dv; item < D * D; item += D) {
        s_state[item] = state_in[state_base + item];
    }
    __syncthreads();
    float* dst = s_state + static_cast<std::int64_t>(dv) * D;
    const float* src = dst;

    for (int token = 0; token < tokens; ++token) {
        const auto* qh = q + static_cast<std::int64_t>(token) * QK_HEADS * D + hq * D;
        const auto* kh = k + static_cast<std::int64_t>(token) * QK_HEADS * D + hq * D;
        const auto* vh = v + static_cast<std::int64_t>(token) * V_HEADS * D + hv * D;
        float q_inv = 1.0f;
        float k_inv = 1.0f;
        if constexpr (NormalizeQK) {
            float q2 = 0.0f;
            float k2 = 0.0f;
            for (int c = 0; c < D; ++c) {
                const float qv = bf16_to_float(qh[c]);
                const float kv = bf16_to_float(kh[c]);
                q2 = fmaf(qv, qv, q2);
                k2 = fmaf(kv, kv, k2);
            }
            q_inv = rsqrtf(q2 + 1.0e-6f);
            k_inv = rsqrtf(k2 + 1.0e-6f);
        }

        const float alpha = expf(g[static_cast<std::int64_t>(token) * V_HEADS + hv]);
        const float beta_h = beta[static_cast<std::int64_t>(token) * V_HEADS + hv];
        float prediction = 0.0f;
        for (int c = 0; c < D; ++c) {
            prediction = fmaf(src[c], bf16_to_float(kh[c]) * k_inv, prediction);
        }
        const float delta = beta_h * (bf16_to_float(vh[dv]) - alpha * prediction);
        float result = 0.0f;
        for (int c = 0; c < D; ++c) {
            const float kv = bf16_to_float(kh[c]) * k_inv;
            const float next = fmaf(alpha, src[c], delta * kv);
            dst[c] = next;
            result = fmaf(next, bf16_to_float(qh[c]) * q_inv, result);
        }
        out[static_cast<std::int64_t>(token) * V_HEADS * D + hv * D + dv] =
            float_to_bf16_rne(result * scale);
    }
    __syncthreads();
    for (int item = dv; item < D * D; item += D) {
        state_out[state_base + item] = s_state[item];
    }
}

#define K38_FENCE() asm volatile("" ::: "memory")
#ifndef K38_PG
#define K38_PG 8
#endif
#ifndef K38_UG
#define K38_UG 4
#endif
#ifndef K38_LA
#define K38_LA 1
#endif
#define K38_NPG (32 / K38_PG)
#define K38_NUG (32 / K38_UG)

__device__ __forceinline__ float k38_fma3(float a, float b, float c) {
    float r;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ float k38_sumsq_row(const float* row) {
    const float4* r4 = reinterpret_cast<const float4*>(row);
    float4 cur[8], nxt[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { cur[j] = r4[j]; }
    float x2 = 0.0f;
#pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        if (gi < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { nxt[j] = r4[8 * (gi + 1) + j]; }
        }
        K38_FENCE();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x2 = fmaf(cur[j].x, cur[j].x, x2);
            x2 = fmaf(cur[j].y, cur[j].y, x2);
            x2 = fmaf(cur[j].z, cur[j].z, x2);
            x2 = fmaf(cur[j].w, cur[j].w, x2);
        }
        if (gi < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { cur[j] = nxt[j]; }
        }
    }
    return x2;
}

template <bool NormalizeQK, int kMutant = 0>
__global__ __launch_bounds__(128, 1) void gdn_recurrent_sequence_kernel_v3(
    const std::uint16_t* __restrict__ q,
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* state_in,
    float* state_out,
    std::uint16_t* __restrict__ out,
    int tokens,
    float scale) {
    constexpr int kBatch = 16;
    constexpr int kRow = D + 4;
    constexpr int ratio = V_HEADS / QK_HEADS;
    const int hv = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(threadIdx.x);
    if (hv >= V_HEADS || dv >= D) { return; }
    const int hq = hv / ratio;
    __shared__ __align__(16) float kn_s[kBatch * kRow];
    __shared__ __align__(16) float qn_s[kBatch * kRow];
    __shared__ float inv_s[2][kBatch];
    __shared__ float alpha_s[kBatch];
    __shared__ float beta_s[kBatch];
    __shared__ std::uint16_t v_s[kBatch][D];

    float s[D];
    {
        const float4* row = reinterpret_cast<const float4*>(state_in + static_cast<std::int64_t>(hv) * D * D + static_cast<std::int64_t>(dv) * D);
#pragma unroll
        for (int j = 0; j < D / 4; ++j) {
            const float4 t = row[j];
            s[4 * j + 0] = t.x; s[4 * j + 1] = t.y; s[4 * j + 2] = t.z; s[4 * j + 3] = t.w;
        }
    }

    for (int t0 = 0; t0 < tokens; t0 += kBatch) {
        const int nb = (tokens - t0) < kBatch ? (tokens - t0) : kBatch;
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            if (i < nb) { v_s[i][dv] = v[static_cast<std::int64_t>(t0 + i) * V_HEADS * D + static_cast<std::int64_t>(hv) * D + dv]; }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = (dv >> 4) + 8 * r;
            if (i < nb) {
                const std::int64_t base = static_cast<std::int64_t>(t0 + i) * QK_HEADS * D + hq * D + (dv & 15) * 8;
                const uint4 kw = *reinterpret_cast<const uint4*>(k + base);
                const uint4 qw = *reinterpret_cast<const uint4*>(q + base);
                const std::uint32_t ke[4] = {kw.x, kw.y, kw.z, kw.w};
                const std::uint32_t qe[4] = {qw.x, qw.y, qw.z, qw.w};
                float kf[8], qf[8];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    kf[2 * m + 0] = bf16_to_float(static_cast<std::uint16_t>(ke[m] & 0xffffu));
                    kf[2 * m + 1] = bf16_to_float(static_cast<std::uint16_t>(ke[m] >> 16));
                    qf[2 * m + 0] = bf16_to_float(static_cast<std::uint16_t>(qe[m] & 0xffffu));
                    qf[2 * m + 1] = bf16_to_float(static_cast<std::uint16_t>(qe[m] >> 16));
                }
                float4* kd = reinterpret_cast<float4*>(&kn_s[i * kRow + (dv & 15) * 8]);
                float4* qd = reinterpret_cast<float4*>(&qn_s[i * kRow + (dv & 15) * 8]);
                kd[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
                kd[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
                qd[0] = make_float4(qf[0], qf[1], qf[2], qf[3]);
                qd[1] = make_float4(qf[4], qf[5], qf[6], qf[7]);
            }
        }
        if (dv >= 2 * kBatch && dv < 3 * kBatch) {
            const int i = dv - 2 * kBatch;
            if (i < nb) {
                const std::int64_t token = static_cast<std::int64_t>(t0 + i);
                if constexpr (kMutant == 5) { alpha_s[i] = __expf(g[token * V_HEADS + hv]); }
                else { alpha_s[i] = expf(g[token * V_HEADS + hv]); }
                beta_s[i] = beta[token * V_HEADS + hv];
            }
        }
        __syncthreads();
        if constexpr (NormalizeQK) {
            if (dv < 2 * kBatch) {
                const int i = dv & (kBatch - 1);
                if (i < nb) {
                    const float x2 = k38_sumsq_row((dv < kBatch ? qn_s : kn_s) + i * kRow);
                    inv_s[dv < kBatch ? 0 : 1][i] = rsqrtf(x2 + 1.0e-6f);
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int i = (dv >> 4) + 8 * r;
                if (i < nb) {
                    const float q_inv = inv_s[0][i];
                    const float k_inv = inv_s[1][i];
                    float4* kd = reinterpret_cast<float4*>(&kn_s[i * kRow + (dv & 15) * 8]);
                    float4* qd = reinterpret_cast<float4*>(&qn_s[i * kRow + (dv & 15) * 8]);
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        float4 a = kd[m];
                        float4 b = qd[m];
                        a.x *= k_inv; a.y *= k_inv; a.z *= k_inv; a.w *= k_inv;
                        b.x *= q_inv; b.y *= q_inv; b.z *= q_inv; b.w *= q_inv;
                        kd[m] = a;
                        qd[m] = b;
                    }
                }
            }
            __syncthreads();
        }
        for (int i = 0; i < nb; ++i) {
            const float alpha = alpha_s[i];
            const float beta_h = beta_s[i];
            const float vv = bf16_to_float(v_s[i][dv]);
            const float4* kr = reinterpret_cast<const float4*>(&kn_s[i * kRow]);
            const float4* qr = reinterpret_cast<const float4*>(&qn_s[i * kRow]);
            float prediction = 0.0f;
            {
                float4 cur[K38_PG], nxt[K38_PG];
                if constexpr (K38_LA) {
#pragma unroll
                    for (int j = 0; j < K38_PG; ++j) { cur[j] = kr[(kMutant == 1) ? (31 - j) : j]; }
                }
#pragma unroll
                for (int gi = 0; gi < K38_NPG; ++gi) {
                    if constexpr (K38_LA) {
                        if (gi < K38_NPG - 1) {
#pragma unroll
                            for (int j = 0; j < K38_PG; ++j) { nxt[j] = kr[(kMutant == 1) ? (31 - (K38_PG * (gi + 1) + j)) : (K38_PG * (gi + 1) + j)]; }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < K38_PG; ++j) { cur[j] = kr[(kMutant == 1) ? (31 - (K38_PG * gi + j)) : (K38_PG * gi + j)]; }
                    }
                    K38_FENCE();
#pragma unroll
                    for (int j = 0; j < K38_PG; ++j) {
                        const int jj = (kMutant == 1) ? (31 - (K38_PG * gi + j)) : (K38_PG * gi + j);
                        if constexpr (kMutant == 1) {
                            prediction = fmaf(s[4 * jj + 3], cur[j].w, prediction);
                            prediction = fmaf(s[4 * jj + 2], cur[j].z, prediction);
                            prediction = fmaf(s[4 * jj + 1], cur[j].y, prediction);
                            prediction = fmaf(s[4 * jj + 0], cur[j].x, prediction);
                        } else {
                            prediction = fmaf(s[4 * jj + 0], cur[j].x, prediction);
                            prediction = fmaf(s[4 * jj + 1], cur[j].y, prediction);
                            prediction = fmaf(s[4 * jj + 2], cur[j].z, prediction);
                            prediction = fmaf(s[4 * jj + 3], cur[j].w, prediction);
                        }
                    }
                    if constexpr (K38_LA) {
                        if (gi < K38_NPG - 1) {
#pragma unroll
                            for (int j = 0; j < K38_PG; ++j) { cur[j] = nxt[j]; }
                        }
                    }
                }
            }
            const float delta = beta_h * (vv - alpha * prediction);
            float result = 0.0f;
            {
                float4 kc[K38_UG], qc[K38_UG], kx[K38_UG], qx[K38_UG];
                if constexpr (K38_LA) {
#pragma unroll
                    for (int j = 0; j < K38_UG; ++j) {
                        const int jj = (kMutant == 2) ? (31 - j) : j;
                        kc[j] = kr[jj];
                        qc[j] = qr[jj];
                    }
                }
#pragma unroll
                for (int gi = 0; gi < K38_NUG; ++gi) {
                    if constexpr (K38_LA) {
                        if (gi < K38_NUG - 1) {
#pragma unroll
                            for (int j = 0; j < K38_UG; ++j) {
                                const int jj = (kMutant == 2) ? (31 - (K38_UG * (gi + 1) + j)) : (K38_UG * (gi + 1) + j);
                                kx[j] = kr[jj];
                                qx[j] = qr[jj];
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < K38_UG; ++j) {
                            const int jj = (kMutant == 2) ? (31 - (K38_UG * gi + j)) : (K38_UG * gi + j);
                            kc[j] = kr[jj];
                            qc[j] = qr[jj];
                        }
                    }
                    K38_FENCE();
#pragma unroll
                    for (int j = 0; j < K38_UG; ++j) {
                        const int jj = (kMutant == 2) ? (31 - (K38_UG * gi + j)) : (K38_UG * gi + j);
                        float4 kk = kc[j];
                        const float4 qq = qc[j];
                        if constexpr (kMutant == 4 && NormalizeQK) {
                            const float kinv_wrong = 1.0f / inv_s[1][i];
                            kk.x *= kinv_wrong; kk.y *= kinv_wrong; kk.z *= kinv_wrong; kk.w *= kinv_wrong;
                        }
                        if constexpr (kMutant == 2) {
                            const float n3 = fmaf(alpha, s[4 * jj + 3], delta * kk.w); s[4 * jj + 3] = n3; result = fmaf(n3, qq.w, result);
                            const float n2 = fmaf(alpha, s[4 * jj + 2], delta * kk.z); s[4 * jj + 2] = n2; result = fmaf(n2, qq.z, result);
                            const float n1 = fmaf(alpha, s[4 * jj + 1], delta * kk.y); s[4 * jj + 1] = n1; result = fmaf(n1, qq.y, result);
                            const float n0 = fmaf(alpha, s[4 * jj + 0], delta * kk.x); s[4 * jj + 0] = n0; result = fmaf(n0, qq.x, result);
                        } else if constexpr (kMutant == 3) {
                            const float n0 = __fadd_rn(__fmul_rn(alpha, s[4 * jj + 0]), __fmul_rn(delta, kk.x)); s[4 * jj + 0] = n0; result = fmaf(n0, qq.x, result);
                            const float n1 = __fadd_rn(__fmul_rn(alpha, s[4 * jj + 1]), __fmul_rn(delta, kk.y)); s[4 * jj + 1] = n1; result = fmaf(n1, qq.y, result);
                            const float n2 = __fadd_rn(__fmul_rn(alpha, s[4 * jj + 2]), __fmul_rn(delta, kk.z)); s[4 * jj + 2] = n2; result = fmaf(n2, qq.z, result);
                            const float n3 = __fadd_rn(__fmul_rn(alpha, s[4 * jj + 3]), __fmul_rn(delta, kk.w)); s[4 * jj + 3] = n3; result = fmaf(n3, qq.w, result);
                        } else {
                            const float n0 = k38_fma3(alpha, s[4 * jj + 0], delta * kk.x); s[4 * jj + 0] = n0; result = fmaf(n0, qq.x, result);
                            const float n1 = k38_fma3(alpha, s[4 * jj + 1], delta * kk.y); s[4 * jj + 1] = n1; result = fmaf(n1, qq.y, result);
                            const float n2 = k38_fma3(alpha, s[4 * jj + 2], delta * kk.z); s[4 * jj + 2] = n2; result = fmaf(n2, qq.z, result);
                            const float n3 = k38_fma3(alpha, s[4 * jj + 3], delta * kk.w); s[4 * jj + 3] = n3; result = fmaf(n3, qq.w, result);
                        }
                    }
                    if constexpr (K38_LA) {
                        if (gi < K38_NUG - 1) {
#pragma unroll
                            for (int j = 0; j < K38_UG; ++j) { kc[j] = kx[j]; qc[j] = qx[j]; }
                        }
                    }
                }
            }
            out[static_cast<std::int64_t>(t0 + i) * V_HEADS * D + static_cast<std::int64_t>(hv) * D + dv] = float_to_bf16_rne(result * scale);
        }
        __syncthreads();
    }
    {
        float4* row = reinterpret_cast<float4*>(state_out + static_cast<std::int64_t>(hv) * D * D + static_cast<std::int64_t>(dv) * D);
#pragma unroll
        for (int j = 0; j < D / 4; ++j) {
            row[j] = make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
        }
    }
}
#undef K38_FENCE
#undef K38_NPG
#undef K38_NUG

__global__ void normalize_qk_rows_kernel(const std::uint16_t* __restrict__ input,
                                         std::uint16_t* __restrict__ output, int rows) {
    const int row = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (row >= rows || d >= D) { return; }
    __shared__ float norm[D];
    const float value = bf16_to_float(input[static_cast<std::int64_t>(row) * D + d]);
    norm[d] = value * value;
    __syncthreads();
    for (int stride = D / 2; stride > 0; stride >>= 1) {
        if (d < stride) { norm[d] += norm[d + stride]; }
        __syncthreads();
    }
    output[static_cast<std::int64_t>(row) * D + d] =
        float_to_bf16_rne(value * rsqrtf(norm[0] + 1.0e-6f));
}

__launch_bounds__(256, 2) __global__ void gdn_chunk_prepare_kernel(
    const std::uint16_t* __restrict__ k, const std::uint16_t* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ g_cumsum, std::uint16_t* __restrict__ W,
    std::uint16_t* __restrict__ U, int chunks) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int token0 = chunk * CHUNK;
    __shared__ float inverse[CHUNK * CHUNK];
    __shared__ float original_row[CHUNK];
    __shared__ float cumulative[CHUNK];
    __shared__ float beta_shared[CHUNK];

    for (int token = tid; token < CHUNK; token += 256) {
        float sum = 0.0f;
        for (int j = 0; j <= token; ++j) {
            sum += g[static_cast<std::int64_t>(token0 + j) * V_HEADS + value_head];
        }
        cumulative[token] = sum;
        beta_shared[token] =
            beta[static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head];
        g_cumsum[static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head] = sum;
    }
    __syncthreads();
    for (int item = tid; item < CHUNK * CHUNK; item += 256) {
        const int row = item / CHUNK;
        const int column = item - row * CHUNK;
        float result = 0.0f;
        if (row > column) {
            const auto* row_k = k +
                (static_cast<std::int64_t>(token0 + row) * QK_HEADS + qk_head) * D;
            const auto* column_k = k +
                (static_cast<std::int64_t>(token0 + column) * QK_HEADS + qk_head) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot = fmaf(bf16_to_float(row_k[d]), bf16_to_float(column_k[d]), dot);
            }
            result = -beta_shared[row] * dot * expf(cumulative[row] - cumulative[column]);
        }
        inverse[item] = result;
    }
    __syncthreads();

    for (int row = 1; row < CHUNK; ++row) {
        if (tid < CHUNK) { original_row[tid] = inverse[row * CHUNK + tid]; }
        __syncthreads();
        if (tid < row) {
            float sum = original_row[tid];
            for (int j = 0; j < row; ++j) {
                sum = fmaf(original_row[j], inverse[j * CHUNK + tid], sum);
            }
            inverse[row * CHUNK + tid] = sum;
        }
        __syncthreads();
    }
    if (tid < CHUNK) { inverse[tid * CHUNK + tid] = 1.0f; }
    __syncthreads();

    for (int item = tid; item < CHUNK * D; item += 256) {
        const int token = item / D;
        const int d = item - token * D;
        float u_acc = 0.0f;
        float w_acc = 0.0f;
        for (int j = 0; j <= token; ++j) {
            const float coefficient = inverse[token * CHUNK + j] * beta_shared[j];
            u_acc = fmaf(
                coefficient,
                bf16_to_float(v[(static_cast<std::int64_t>(token0 + j) * V_HEADS +
                                  value_head) * D + d]),
                u_acc);
            w_acc = fmaf(
                coefficient * expf(cumulative[j]),
                bf16_to_float(k[(static_cast<std::int64_t>(token0 + j) * QK_HEADS +
                                  qk_head) * D + d]),
                w_acc);
        }
        const std::int64_t destination =
            (static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D + d;
        U[destination] = float_to_bf16_rne(u_acc);
        W[destination] = float_to_bf16_rne(w_acc);
    }
}

__launch_bounds__(256, 1) __global__ void gdn_chunk_state_kernel(
    const std::uint16_t* __restrict__ k, const float* __restrict__ g_cumsum,
    const std::uint16_t* __restrict__ W, const std::uint16_t* __restrict__ U,
    float* __restrict__ state, std::uint16_t* __restrict__ v_new,
    std::uint16_t* __restrict__ h_chunk, int chunks) {
    const int value_head = static_cast<int>(blockIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t state_base = static_cast<std::int64_t>(value_head) * D * D;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int token0 = chunk * CHUNK;
        const std::int64_t chunk_state_base =
            (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D;
        for (int item = tid; item < D * D; item += 256) {
            h_chunk[chunk_state_base + item] = float_to_bf16_rne(state[state_base + item]);
        }
        __syncthreads();

        for (int item = tid; item < CHUNK * D; item += 256) {
            const int token = item / D;
            const int output_d = item - token * D;
            const std::int64_t token_head =
                (static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D;
            float projection = 0.0f;
            for (int state_d = 0; state_d < D; ++state_d) {
                projection = fmaf(
                    bf16_to_float(W[token_head + state_d]),
                    state[state_base + static_cast<std::int64_t>(output_d) * D + state_d],
                    projection);
            }
            v_new[token_head + output_d] =
                float_to_bf16_rne(bf16_to_float(U[token_head + output_d]) - projection);
        }
        __syncthreads();

        const float g_end =
            g_cumsum[static_cast<std::int64_t>(token0 + CHUNK - 1) * V_HEADS + value_head];
        const float gamma = expf(g_end);
        for (int item = tid; item < D * D; item += 256) {
            const int output_d = item / D;
            const int state_d = item - output_d * D;
            float next = gamma * state[state_base + item];
            for (int token = 0; token < CHUNK; ++token) {
                const float decay = expf(
                    g_end - g_cumsum[
                        static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head]);
                next = fmaf(
                    bf16_to_float(v_new[
                        (static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D +
                        output_d]) * decay,
                    bf16_to_float(k[
                        (static_cast<std::int64_t>(token0 + token) * QK_HEADS + qk_head) * D +
                        state_d]),
                    next);
            }
            state[state_base + item] = next;
        }
        __syncthreads();
    }
}

__launch_bounds__(256, 1) __global__ void gdn_chunk_state_kernel_v2(
    const std::uint16_t* __restrict__ k, const float* __restrict__ g_cumsum,
    const std::uint16_t* __restrict__ W, const std::uint16_t* __restrict__ U,
    float* __restrict__ state, std::uint16_t* __restrict__ v_new,
    std::uint16_t* __restrict__ h_chunk, int chunks) {
    const int value_head = static_cast<int>(blockIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t state_base = static_cast<std::int64_t>(value_head) * D * D;
    __shared__ float s_decay[CHUNK];
    __shared__ std::uint16_t s_k[CHUNK * D];
    __shared__ std::uint16_t s_vnew[CHUNK * D];
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int token0 = chunk * CHUNK;
        const std::int64_t chunk_state_base =
            (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D;
        for (int item = tid; item < D * D; item += 256) {
            h_chunk[chunk_state_base + item] = float_to_bf16_rne(state[state_base + item]);
        }
        __syncthreads();

        for (int item = tid; item < CHUNK * D; item += 256) {
            const int token = item / D;
            const int output_d = item - token * D;
            const std::int64_t token_head =
                (static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D;
            float projection = 0.0f;
            for (int state_d = 0; state_d < D; ++state_d) {
                projection = fmaf(
                    bf16_to_float(W[token_head + state_d]),
                    state[state_base + static_cast<std::int64_t>(output_d) * D + state_d],
                    projection);
            }
            v_new[token_head + output_d] =
                float_to_bf16_rne(bf16_to_float(U[token_head + output_d]) - projection);
        }
        __syncthreads();

        const float g_end =
            g_cumsum[static_cast<std::int64_t>(token0 + CHUNK - 1) * V_HEADS + value_head];
        const float gamma = expf(g_end);
        for (int token = tid; token < CHUNK; token += 256) {
            s_decay[token] = expf(
                g_end - g_cumsum[
                    static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head]);
        }
        for (int item = tid; item < CHUNK * D; item += 256) {
            const int token = item / D;
            const int d = item - token * D;
            s_k[item] = k[
                (static_cast<std::int64_t>(token0 + token) * QK_HEADS + qk_head) * D + d];
            s_vnew[item] = v_new[
                (static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D + d];
        }
        __syncthreads();

        for (int item = tid; item < D * D; item += 256) {
            const int output_d = item / D;
            const int state_d = item - output_d * D;
            float next = gamma * state[state_base + item];
            for (int token = 0; token < CHUNK; ++token) {
                next = fmaf(
                    bf16_to_float(s_vnew[token * D + output_d]) * s_decay[token],
                    bf16_to_float(s_k[token * D + state_d]),
                    next);
            }
            state[state_base + item] = next;
        }
        __syncthreads();
    }
}

#define K17_UNFUSED_MULADD(dst, a, b) \
    do { _Pragma("clang fp contract(off)") (dst) = (dst) + (a) * (b); } while (0)
constexpr int ST3_ROWS = 32;
constexpr int ST3_GROUPS = D / ST3_ROWS;
constexpr int ST3_WPITCH = 132;
constexpr int ST3_VPITCH = 36;

__device__ __forceinline__ float bf16_lo_of(std::uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi_of(std::uint32_t packed) { return __uint_as_float(packed & 0xffff0000U); }
__device__ __forceinline__ std::uint16_t float_to_bf16_trunc(float x) {
    return static_cast<std::uint16_t>(__float_as_uint(x) >> 16);
}

template <int kMutant>
__launch_bounds__(256, 1) __global__ void gdn_chunk_state_kernel_v3(
    const std::uint16_t* __restrict__ k, const float* __restrict__ g_cumsum,
    const std::uint16_t* __restrict__ W, const std::uint16_t* __restrict__ U,
    float* __restrict__ state, std::uint16_t* __restrict__ v_new,
    std::uint16_t* __restrict__ h_chunk, int chunks) {
    const int value_head = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * ST3_ROWS;
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    __shared__ __attribute__((aligned(16))) float s_S[ST3_ROWS * D];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_W[CHUNK * ST3_WPITCH];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_K[CHUNK * D];
    __shared__ __attribute__((aligned(16))) float s_vd[CHUNK * ST3_VPITCH];
    __shared__ float s_decay[CHUNK];

    const std::int64_t state_base =
        static_cast<std::int64_t>(value_head) * D * D + static_cast<std::int64_t>(row0) * D;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 s = *reinterpret_cast<const float4*>(
            &state[state_base + static_cast<std::int64_t>(4 * wave + i) * D + 4 * lane]);
        acc[i][0] = s.x; acc[i][1] = s.y; acc[i][2] = s.z; acc[i][3] = s.w;
        *reinterpret_cast<float4*>(&s_S[(4 * wave + i) * D + 4 * lane]) = s;
    }
    __syncthreads();

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int token0 = chunk * CHUNK;
        {
            const std::int64_t base =
                (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D +
                static_cast<std::int64_t>(row0) * D;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t lo = static_cast<std::uint32_t>(float_to_bf16_rne(acc[i][0])) |
                                         (static_cast<std::uint32_t>(float_to_bf16_rne(acc[i][1])) << 16);
                const std::uint32_t hi = static_cast<std::uint32_t>(float_to_bf16_rne(acc[i][2])) |
                                         (static_cast<std::uint32_t>(float_to_bf16_rne(acc[i][3])) << 16);
                *reinterpret_cast<uint2*>(
                    &h_chunk[base + static_cast<std::int64_t>(4 * wave + i) * D + 4 * lane]) =
                    make_uint2(lo, hi);
            }
        }
        for (int idx = tid; idx < CHUNK * (D / 8); idx += 256) {
            const int t = idx >> 4;
            const int c = idx & 15;
            const uint4 w = *reinterpret_cast<const uint4*>(
                &W[(static_cast<std::int64_t>(token0 + t) * V_HEADS + value_head) * D + c * 8]);
            *reinterpret_cast<uint2*>(&s_W[t * ST3_WPITCH + c * 8]) = make_uint2(w.x, w.y);
            *reinterpret_cast<uint2*>(&s_W[t * ST3_WPITCH + c * 8 + 4]) = make_uint2(w.z, w.w);
            *reinterpret_cast<uint4*>(&s_K[t * D + c * 8]) = *reinterpret_cast<const uint4*>(
                &k[(static_cast<std::int64_t>(token0 + t) * QK_HEADS + qk_head) * D + c * 8]);
        }
        const float g_end =
            g_cumsum[static_cast<std::int64_t>(token0 + CHUNK - 1) * V_HEADS + value_head];
        const float gamma = expf(g_end);
        if (tid < CHUNK) {
            s_decay[tid] = expf(
                g_end - g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head]);
        }
        __syncthreads();

        {
            const int t = 32 * (wave & 1) + lane;
            const int rbase = 8 * (wave >> 1);
            const std::int64_t token_head =
                (static_cast<std::int64_t>(token0 + t) * V_HEADS + value_head) * D;
            const uint4 ub = *reinterpret_cast<const uint4*>(&U[token_head + row0 + rbase]);
            float p[8];
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { p[i] = 0.0f; q[i] = 0.0f; }
            const std::uint16_t* wrow = &s_W[t * ST3_WPITCH];
            const float* srow = &s_S[rbase * D];
            if constexpr (kMutant == 1) {
                for (int sd = D - 4; sd >= 0; sd -= 4) {
                    const uint2 wv = *reinterpret_cast<const uint2*>(&wrow[sd]);
                    const float w[4] = {bf16_lo_of(wv.x), bf16_hi_of(wv.x), bf16_lo_of(wv.y), bf16_hi_of(wv.y)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 s = *reinterpret_cast<const float4*>(&srow[i * D + sd]);
                        p[i] = fmaf(w[3], s.w, p[i]);
                        p[i] = fmaf(w[2], s.z, p[i]);
                        p[i] = fmaf(w[1], s.y, p[i]);
                        p[i] = fmaf(w[0], s.x, p[i]);
                    }
                }
            } else {
                for (int sd = 0; sd < D; sd += 4) {
                    const uint2 wv = *reinterpret_cast<const uint2*>(&wrow[sd]);
                    const float w[4] = {bf16_lo_of(wv.x), bf16_hi_of(wv.x), bf16_lo_of(wv.y), bf16_hi_of(wv.y)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 s = *reinterpret_cast<const float4*>(&srow[i * D + sd]);
                        if constexpr (kMutant == 2) {
                            p[i] = fmaf(w[0], s.x, p[i]);
                            q[i] = fmaf(w[1], s.y, q[i]);
                            p[i] = fmaf(w[2], s.z, p[i]);
                            q[i] = fmaf(w[3], s.w, q[i]);
                        } else {
                            p[i] = fmaf(w[0], s.x, p[i]);
                            p[i] = fmaf(w[1], s.y, p[i]);
                            p[i] = fmaf(w[2], s.z, p[i]);
                            p[i] = fmaf(w[3], s.w, p[i]);
                        }
                    }
                }
            }
            if constexpr (kMutant == 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { p[i] = p[i] + q[i]; }
            }
            const std::uint32_t uw[4] = {ub.x, ub.y, ub.z, ub.w};
            std::uint32_t vo[4] = {0U, 0U, 0U, 0U};
            float vf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint16_t u_bits = static_cast<std::uint16_t>(
                    (i & 1) ? (uw[i >> 1] >> 16) : (uw[i >> 1] & 0xffffU));
                const float value = bf16_to_float(u_bits) - p[i];
                const std::uint16_t vb = (kMutant == 4) ? float_to_bf16_trunc(value) : float_to_bf16_rne(value);
                vf[i] = bf16_to_float(vb);
                vo[i >> 1] |= static_cast<std::uint32_t>(vb) << ((i & 1) ? 16 : 0);
            }
            *reinterpret_cast<uint4*>(&v_new[token_head + row0 + rbase]) =
                make_uint4(vo[0], vo[1], vo[2], vo[3]);
            const float decay = s_decay[t];
#pragma unroll
            for (int i = 0; i < 8; ++i) { s_vd[t * ST3_VPITCH + rbase + i] = vf[i] * decay; }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc[i][j] = gamma * acc[i][j]; }
        }
        for (int step = 0; step < CHUNK; ++step) {
            const int t = (kMutant == 3) ? (CHUNK - 1 - step) : step;
            const uint2 kv = *reinterpret_cast<const uint2*>(&s_K[t * D + 4 * lane]);
            const float kf[4] = {bf16_lo_of(kv.x), bf16_hi_of(kv.x), bf16_lo_of(kv.y), bf16_hi_of(kv.y)};
            const float4 vd4 = *reinterpret_cast<const float4*>(&s_vd[t * ST3_VPITCH + 4 * wave]);
            const float vd[4] = {vd4.x, vd4.y, vd4.z, vd4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (kMutant == 5) { K17_UNFUSED_MULADD(acc[i][j], vd[i], kf[j]); }
                    else { acc[i][j] = fmaf(vd[i], kf[j], acc[i][j]); }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float4*>(&s_S[(4 * wave + i) * D + 4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(
            &state[state_base + static_cast<std::int64_t>(4 * wave + i) * D + 4 * lane]) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

#ifdef STARLIGHT_GDN_K17_MUTANTS
inline int k17_mutant_env(const char* name) {
    const char* e = std::getenv(name);
    return e == nullptr ? 0 : std::atoi(e);
}
#endif

template <int kMutant = 0>
void launch_state_v3(const std::uint16_t* k, const float* g_cumsum, const std::uint16_t* W,
                     const std::uint16_t* U, float* state, std::uint16_t* v_new,
                     std::uint16_t* h_chunk, int chunks, GpuStream stream) {
    hipLaunchKernelGGL(gdn_chunk_state_kernel_v3<kMutant>, dim3(V_HEADS, ST3_GROUPS), dim3(256), 0,
                       stream, k, g_cumsum, W, U, state, v_new, h_chunk, chunks);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

using GdnBf16x8 = short __attribute__((ext_vector_type(8)));
using GdnF32x8 = float __attribute__((ext_vector_type(8)));
using GdnU32x4 = unsigned __attribute__((ext_vector_type(4)));

constexpr bool kK29DefaultOn = true;

constexpr int ST4_KT_PITCH = CHUNK + 8;
constexpr int ST4_WPITCH = D + 8;

__device__ __forceinline__ std::uint32_t k29_dword(const uint4& v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ std::uint32_t k29_rne16(float x) {
    const std::uint32_t u = __float_as_uint(x);
    const std::uint32_t r = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
    const std::uint32_t q = (u >> 16) | 0x0040U;
    return ((u & 0x7fffffffU) > 0x7f800000U) ? q : r;
}

__device__ __forceinline__ void k29_split8(const GdnF32x8& x, std::uint32_t (&hi)[4], std::uint32_t (&lo)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t h0 = k29_rne16(x[2 * j]);
        const std::uint32_t h1 = k29_rne16(x[2 * j + 1]);
        hi[j] = h0 | (h1 << 16);
        const float r0 = x[2 * j] - bf16_to_float(static_cast<std::uint16_t>(h0));
        const float r1 = x[2 * j + 1] - bf16_to_float(static_cast<std::uint16_t>(h1));
        lo[j] = __builtin_amdgcn_perm(__float_as_uint(r1), __float_as_uint(r0), 0x07060302U);
    }
}

__device__ __forceinline__ GdnBf16x8 k29_frag(const std::uint32_t (&p)[4]) {
    const GdnU32x4 v = {p[0], p[1], p[2], p[3]};
    return __builtin_bit_cast(GdnBf16x8, v);
}

struct K29Stage {
    uint4 w[4];
    uint4 kv[4];
    float g_t;
    float g_end;
};

__device__ __forceinline__ void k29_fetch(K29Stage& st, const std::uint16_t* __restrict__ k, const float* __restrict__ g_cumsum,
                                          const std::uint16_t* __restrict__ W, int token0, int value_head, int qk_head, int tid) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + 256 * j;
        const int t = idx >> 4;
        const int c8 = idx & 15;
        st.w[j] = *reinterpret_cast<const uint4*>(
            &W[(static_cast<std::int64_t>(token0 + t) * V_HEADS + value_head) * D + 8 * c8]);
    }
    {
        const int kd8 = tid & 15;
        const int t0 = 4 * (tid >> 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            st.kv[j] = *reinterpret_cast<const uint4*>(
                &k[(static_cast<std::int64_t>(token0 + t0 + j) * QK_HEADS + qk_head) * D + 8 * kd8]);
        }
    }
    st.g_end = g_cumsum[static_cast<std::int64_t>(token0 + CHUNK - 1) * V_HEADS + value_head];
    st.g_t = (tid < CHUNK) ? g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head] : 0.0f;
}

__device__ __forceinline__ void k29_store_stage(const K29Stage& st, std::uint16_t* s_w, std::uint16_t* s_kT, float* s_decay, int tid) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + 256 * j;
        *reinterpret_cast<uint4*>(&s_w[(idx >> 4) * ST4_WPITCH + 8 * (idx & 15)]) = st.w[j];
    }
    const int kd8 = tid & 15;
    const int t0 = 4 * (tid >> 4);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const std::uint32_t sel = (e & 1) ? 0x07060302U : 0x05040100U;
        const std::uint32_t o0 = __builtin_amdgcn_perm(k29_dword(st.kv[1], e >> 1), k29_dword(st.kv[0], e >> 1), sel);
        const std::uint32_t o1 = __builtin_amdgcn_perm(k29_dword(st.kv[3], e >> 1), k29_dword(st.kv[2], e >> 1), sel);
        *reinterpret_cast<uint2*>(&s_kT[(8 * kd8 + e) * ST4_KT_PITCH + t0]) = make_uint2(o0, o1);
    }
    if (tid < CHUNK) { s_decay[tid] = expf(st.g_end - st.g_t); }
}

template <int kMutant = 0>
__launch_bounds__(256, 1) __global__ void gdn_chunk_state_kernel_wmma(
    const std::uint16_t* __restrict__ k, const float* __restrict__ g_cumsum,
    const std::uint16_t* __restrict__ W, const std::uint16_t* UT,
    float* __restrict__ state, std::uint16_t* vT,
    std::uint16_t* __restrict__ h_chunk, int chunks) {
    const int value_head = static_cast<int>(blockIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int c = lane & 15;
    const int hh = lane >> 4;
    const int od = wave * 16 + c;
    __shared__ __attribute__((aligned(16))) std::uint16_t s_W[CHUNK * ST4_WPITCH];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_kT[D * ST4_KT_PITCH];
    __shared__ __attribute__((aligned(16))) float s_decay[CHUNK];

    GdnF32x8 sacc[8];
    {
        const float* srow = &state[static_cast<std::int64_t>(value_head) * D * D + static_cast<std::int64_t>(od) * D];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 a = *reinterpret_cast<const float4*>(&srow[16 * m + 8 * hh]);
            const float4 b = *reinterpret_cast<const float4*>(&srow[16 * m + 8 * hh + 4]);
            sacc[m] = GdnF32x8{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        }
    }

    K29Stage st;
    k29_fetch(st, k, g_cumsum, W, 0, value_head, qk_head, tid);
    float g_end_cur = st.g_end;
    k29_store_stage(st, s_W, s_kT, s_decay, tid);
    __syncthreads();

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int token0 = chunk * CHUNK;
        const bool has_next = (chunk + 1) < chunks;
        const float gamma = expf(g_end_cur);
        const std::int64_t ut_base = (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * CHUNK +
                                     static_cast<std::int64_t>(od) * CHUNK + 8 * hh;

        uint4 ur[4];
#pragma unroll
        for (int tau = 0; tau < 4; ++tau) { ur[tau] = *reinterpret_cast<const uint4*>(&UT[ut_base + 16 * tau]); }

        GdnF32x8 pacc[4];
#pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { pacc[tau][i] = 0.0f; }
        }
        const std::int64_t hbase = (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D + static_cast<std::int64_t>(od) * D;
        GdnBf16x8 acur[4], anext[4];
#pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
            acur[tau] = *reinterpret_cast<const GdnBf16x8*>(&s_W[(16 * tau + c) * ST4_WPITCH + 8 * hh]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s + 1 < 8) {
#pragma unroll
                for (int tau = 0; tau < 4; ++tau) {
                    anext[tau] = *reinterpret_cast<const GdnBf16x8*>(&s_W[(16 * tau + c) * ST4_WPITCH + 16 * (s + 1) + 8 * hh]);
                }
            }
            std::uint32_t hi[4], lo[4];
            k29_split8(sacc[s], hi, lo);
            if constexpr (kMutant == 5) {
                std::uint32_t tr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { tr[j] = (__float_as_uint(sacc[s][2 * j]) >> 16) | (__float_as_uint(sacc[s][2 * j + 1]) & 0xffff0000U); }
                *reinterpret_cast<uint4*>(&h_chunk[hbase + 16 * s + 8 * hh]) = make_uint4(tr[0], tr[1], tr[2], tr[3]);
            } else {
                *reinterpret_cast<uint4*>(&h_chunk[hbase + 16 * s + 8 * hh]) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            }
            const GdnBf16x8 bh = k29_frag(hi);
            const GdnBf16x8 bl = k29_frag(lo);
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) {
                pacc[tau] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(acur[tau], bh, pacc[tau]);
            }
            if constexpr (kMutant != 1) {
#pragma unroll
                for (int tau = 0; tau < 4; ++tau) {
                    pacc[tau] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(acur[tau], bl, pacc[tau]);
                }
            }
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) { asm volatile("" : "+v"(pacc[tau]) :: "memory"); }
            if (s + 1 < 8) {
#pragma unroll
                for (int tau = 0; tau < 4; ++tau) { acur[tau] = anext[tau]; }
            }
        }

        std::uint16_t* vt = vT + ut_base;
        GdnBf16x8 vhi[4], vlo[4];
#pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
            const float4 d0 = *reinterpret_cast<const float4*>(&s_decay[16 * tau + 8 * hh]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_decay[16 * tau + 8 * hh + 4]);
            const float dec[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
            const std::uint32_t uw[4] = {ur[tau].x, ur[tau].y, ur[tau].z, ur[tau].w};
            std::uint32_t vo[4] = {0U, 0U, 0U, 0U};
            GdnF32x8 vd;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t u_bits = (i & 1) ? (uw[i >> 1] >> 16) : (uw[i >> 1] & 0xffffU);
                const float value = bf16_to_float(static_cast<std::uint16_t>(u_bits)) - pacc[tau][i];
                const std::uint32_t vb = k29_rne16(value);
                vo[i >> 1] |= vb << ((i & 1) ? 16 : 0);
                vd[i] = bf16_to_float(static_cast<std::uint16_t>(vb)) * ((kMutant == 3) ? 1.0f : dec[i]);
            }
            *reinterpret_cast<uint4*>(&vt[16 * tau]) = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            std::uint32_t hi[4], lo[4];
            k29_split8(vd, hi, lo);
            vhi[tau] = k29_frag(hi);
            vlo[tau] = k29_frag(lo);
        }

        if (has_next) { k29_fetch(st, k, g_cumsum, W, token0 + CHUNK, value_head, qk_head, tid); }

#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { sacc[4 * grp + j] = (kMutant == 4) ? sacc[4 * grp + j] : sacc[4 * grp + j] * gamma; }
            GdnBf16x8 kcur[4], knext[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                kcur[j] = *reinterpret_cast<const GdnBf16x8*>(&s_kT[(16 * (4 * grp + j) + c) * ST4_KT_PITCH + 8 * hh]);
            }
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) {
                if (tau + 1 < 4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        knext[j] = *reinterpret_cast<const GdnBf16x8*>(
                            &s_kT[(16 * (4 * grp + j) + c) * ST4_KT_PITCH + 16 * (tau + 1) + 8 * hh]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sacc[4 * grp + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kcur[j], vhi[tau], sacc[4 * grp + j]);
                }
                if constexpr (kMutant != 2) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sacc[4 * grp + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kcur[j], vlo[tau], sacc[4 * grp + j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) { asm volatile("" : "+v"(sacc[4 * grp + j]) :: "memory"); }
                if (tau + 1 < 4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { kcur[j] = knext[j]; }
                }
            }
        }
        if (has_next) {
            g_end_cur = st.g_end;
            __syncthreads();
            k29_store_stage(st, s_W, s_kT, s_decay, tid);
            __syncthreads();
        }
    }

    {
        float* srow = &state[static_cast<std::int64_t>(value_head) * D * D + static_cast<std::int64_t>(od) * D];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            *reinterpret_cast<float4*>(&srow[16 * m + 8 * hh]) =
                make_float4(sacc[m][0], sacc[m][1], sacc[m][2], sacc[m][3]);
            *reinterpret_cast<float4*>(&srow[16 * m + 8 * hh + 4]) =
                make_float4(sacc[m][4], sacc[m][5], sacc[m][6], sacc[m][7]);
        }
    }
}

template <int kMutant = 0>
void launch_state_wmma(const std::uint16_t* k, const float* g_cumsum, const std::uint16_t* W,
                       const std::uint16_t* UT, float* state, std::uint16_t* vT,
                       std::uint16_t* h_chunk, int chunks, GpuStream stream) {
    hipLaunchKernelGGL(gdn_chunk_state_kernel_wmma<kMutant>, dim3(V_HEADS), dim3(256), 0, stream, k, g_cumsum,
                       W, UT, state, vT, h_chunk, chunks);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

__launch_bounds__(256, 2) __global__ void gdn_chunk_output_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const float* __restrict__ g_cumsum, const std::uint16_t* __restrict__ v_new,
    const std::uint16_t* __restrict__ h_chunk, std::uint16_t* __restrict__ out,
    int chunks, float scale) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int token0 = chunk * CHUNK;
    __shared__ float attention[CHUNK * CHUNK];
    __shared__ float cumulative[CHUNK];
    if (tid < CHUNK) {
        cumulative[tid] =
            g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
    }
    __syncthreads();
    for (int item = tid; item < CHUNK * CHUNK; item += 256) {
        const int row = item / CHUNK;
        const int column = item - row * CHUNK;
        float score = 0.0f;
        if (column <= row) {
            const auto* q_row = q +
                (static_cast<std::int64_t>(token0 + row) * QK_HEADS + qk_head) * D;
            const auto* k_row = k +
                (static_cast<std::int64_t>(token0 + column) * QK_HEADS + qk_head) * D;
            for (int d = 0; d < D; ++d) {
                score = fmaf(bf16_to_float(q_row[d]), bf16_to_float(k_row[d]), score);
            }
            score *= expf(cumulative[row] - cumulative[column]);
        }
        attention[item] = score;
    }
    __syncthreads();

    const std::int64_t chunk_state_base =
        (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D;
    for (int item = tid; item < CHUNK * D; item += 256) {
        const int token = item / D;
        const int output_d = item - token * D;
        const auto* q_row = q +
            (static_cast<std::int64_t>(token0 + token) * QK_HEADS + qk_head) * D;
        float result = 0.0f;
        for (int state_d = 0; state_d < D; ++state_d) {
            result = fmaf(
                bf16_to_float(q_row[state_d]),
                bf16_to_float(h_chunk[
                    chunk_state_base + static_cast<std::int64_t>(output_d) * D + state_d]),
                result);
        }
        result *= expf(cumulative[token]);
        for (int source = 0; source <= token; ++source) {
            result = fmaf(
                attention[token * CHUNK + source],
                bf16_to_float(v_new[
                    (static_cast<std::int64_t>(token0 + source) * V_HEADS + value_head) * D +
                    output_d]),
                result);
        }
        out[(static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D + output_d] =
            float_to_bf16_rne(result * scale);
    }
}

__launch_bounds__(256, 1) __global__ void gdn_chunk_output_kernel_v2(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const float* __restrict__ g_cumsum, const std::uint16_t* __restrict__ v_new,
    const std::uint16_t* __restrict__ h_chunk, std::uint16_t* __restrict__ out,
    int chunks, float scale) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int token0 = chunk * CHUNK;
    __shared__ float attention[CHUNK * CHUNK];
    __shared__ float cumulative[CHUNK];
    extern __shared__ std::uint16_t s_h[];
    if (tid < CHUNK) {
        cumulative[tid] =
            g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
    }
    __syncthreads();
    for (int item = tid; item < CHUNK * CHUNK; item += 256) {
        const int row = item / CHUNK;
        const int column = item - row * CHUNK;
        float score = 0.0f;
        if (column <= row) {
            const auto* q_row = q +
                (static_cast<std::int64_t>(token0 + row) * QK_HEADS + qk_head) * D;
            const auto* k_row = k +
                (static_cast<std::int64_t>(token0 + column) * QK_HEADS + qk_head) * D;
            for (int d = 0; d < D; ++d) {
                score = fmaf(bf16_to_float(q_row[d]), bf16_to_float(k_row[d]), score);
            }
            score *= expf(cumulative[row] - cumulative[column]);
        }
        attention[item] = score;
    }
    __syncthreads();

    const std::int64_t chunk_state_base =
        (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D;
    for (int item = tid; item < D * D; item += 256) {
        s_h[item] = h_chunk[chunk_state_base + item];
    }
    __syncthreads();

    for (int item = tid; item < CHUNK * D; item += 256) {
        const int token = item / D;
        const int output_d = item - token * D;
        const auto* q_row = q +
            (static_cast<std::int64_t>(token0 + token) * QK_HEADS + qk_head) * D;
        float result = 0.0f;
        for (int state_d = 0; state_d < D; ++state_d) {
            result = fmaf(
                bf16_to_float(q_row[state_d]),
                bf16_to_float(s_h[static_cast<std::int64_t>(output_d) * D + state_d]),
                result);
        }
        result *= expf(cumulative[token]);
        for (int source = 0; source <= token; ++source) {
            result = fmaf(
                attention[token * CHUNK + source],
                bf16_to_float(v_new[
                    (static_cast<std::int64_t>(token0 + source) * V_HEADS + value_head) * D +
                    output_d]),
                result);
        }
        out[(static_cast<std::int64_t>(token0 + token) * V_HEADS + value_head) * D + output_d] =
            float_to_bf16_rne(result * scale);
    }
}

constexpr int OUT3_TP = 32;

__device__ __forceinline__ void stage_kmajor_64x128(const std::uint16_t* __restrict__ src, std::int64_t stride,
                                                    std::uint32_t* __restrict__ dst, int tid) {
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int item = tid + rep * 256;
        const int p = item & 31;
        const int c = item >> 5;
        const uint4 r0 = *reinterpret_cast<const uint4*>(src + static_cast<std::int64_t>(2 * p) * stride + c * 8);
        const uint4 r1 = *reinterpret_cast<const uint4*>(src + static_cast<std::int64_t>(2 * p + 1) * stride + c * 8);
        const std::uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w};
        const std::uint32_t b[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            dst[(c * 8 + 2 * e) * OUT3_TP + p] = (a[e] & 0xffffU) | (b[e] << 16);
            dst[(c * 8 + 2 * e + 1) * OUT3_TP + p] = (a[e] >> 16) | (b[e] & 0xffff0000U);
        }
    }
}

template <int kMutant>
__launch_bounds__(256, 1) __global__ void gdn_chunk_output_kernel_v3(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const float* __restrict__ g_cumsum, const std::uint16_t* __restrict__ v_new,
    const std::uint16_t* __restrict__ h_chunk, std::uint16_t* __restrict__ out,
    int chunks, float scale) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int token0 = chunk * CHUNK;
    __shared__ __attribute__((aligned(16))) std::uint32_t s_qT[D * OUT3_TP];
    __shared__ __attribute__((aligned(16))) std::uint32_t s_xT[D * OUT3_TP];
    __shared__ __attribute__((aligned(16))) float s_attT[CHUNK * CHUNK];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_v[CHUNK * 64];
    __shared__ float s_cum[CHUNK];

    if (tid < CHUNK) {
        s_cum[tid] = g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
    }
    stage_kmajor_64x128(q + (static_cast<std::int64_t>(token0) * QK_HEADS + qk_head) * D,
                        static_cast<std::int64_t>(QK_HEADS) * D, s_qT, tid);
    stage_kmajor_64x128(k + (static_cast<std::int64_t>(token0) * QK_HEADS + qk_head) * D,
                        static_cast<std::int64_t>(QK_HEADS) * D, s_xT, tid);
    __syncthreads();

    if (tid < 136) {
        int a = 0;
        while ((a + 1) * (a + 2) / 2 <= tid) { ++a; }
        const int b = tid - a * (a + 1) / 2;
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { sc[i][j] = 0.0f; }
        }
        for (int step = 0; step < D; ++step) {
            const int d = (kMutant == 1) ? (D - 1 - step) : step;
            const uint2 qw = *reinterpret_cast<const uint2*>(&s_qT[d * OUT3_TP + 2 * a]);
            const uint2 kw = *reinterpret_cast<const uint2*>(&s_xT[d * OUT3_TP + 2 * b]);
            const float qf[4] = {bf16_lo_of(qw.x), bf16_hi_of(qw.x), bf16_lo_of(qw.y), bf16_hi_of(qw.y)};
            const float kf[4] = {bf16_lo_of(kw.x), bf16_hi_of(kw.x), bf16_lo_of(kw.y), bf16_hi_of(kw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { sc[i][j] = fmaf(qf[i], kf[j], sc[i][j]); }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float col[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row_t = 4 * a + i;
                const int col_t = 4 * b + j;
                col[i] = (col_t <= row_t) ? sc[i][j] * expf(s_cum[row_t] - s_cum[col_t]) : 0.0f;
            }
            *reinterpret_cast<float4*>(&s_attT[(4 * b + j) * CHUNK + 4 * a]) = make_float4(col[0], col[1], col[2], col[3]);
        }
    }

    const std::int64_t chunk_state_base =
        (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D;
    const int ta = tid >> 4;
    const int tb = tid & 15;
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        stage_kmajor_64x128(h_chunk + chunk_state_base + static_cast<std::int64_t>(half * 64) * D, D, s_xT, tid);
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int item = tid + rep * 256;
            const int s = item >> 3;
            const int c = item & 7;
            *reinterpret_cast<uint4*>(&s_v[s * 64 + c * 8]) = *reinterpret_cast<const uint4*>(
                &v_new[(static_cast<std::int64_t>(token0 + s) * V_HEADS + value_head) * D + half * 64 + c * 8]);
        }
        __syncthreads();

        float r[4][4];
        float r2[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { r[i][j] = 0.0f; r2[i][j] = 0.0f; }
        }
        for (int sd = 0; sd < D; ++sd) {
            const uint2 qw = *reinterpret_cast<const uint2*>(&s_qT[sd * OUT3_TP + 2 * ta]);
            const uint2 hw = *reinterpret_cast<const uint2*>(&s_xT[sd * OUT3_TP + 2 * tb]);
            const float qf[4] = {bf16_lo_of(qw.x), bf16_hi_of(qw.x), bf16_lo_of(qw.y), bf16_hi_of(qw.y)};
            const float hf[4] = {bf16_lo_of(hw.x), bf16_hi_of(hw.x), bf16_lo_of(hw.y), bf16_hi_of(hw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (kMutant == 2) {
                        if (sd & 1) { r2[i][j] = fmaf(qf[i], hf[j], r2[i][j]); }
                        else { r[i][j] = fmaf(qf[i], hf[j], r[i][j]); }
                    } else {
                        r[i][j] = fmaf(qf[i], hf[j], r[i][j]);
                    }
                }
            }
        }
        if constexpr (kMutant == 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { r[i][j] = r[i][j] + r2[i][j]; }
            }
        }
        if constexpr (kMutant != 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float e = expf(s_cum[4 * ta + i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) { r[i][j] *= e; }
            }
        }
        const auto step_chain = [&](int s, int first_valid_row) {
            const uint2 vw = *reinterpret_cast<const uint2*>(&s_v[s * 64 + 4 * tb]);
            const float vf[4] = {bf16_lo_of(vw.x), bf16_hi_of(vw.x), bf16_lo_of(vw.y), bf16_hi_of(vw.y)};
            const float4 a4 = *reinterpret_cast<const float4*>(&s_attT[s * CHUNK + 4 * ta]);
            const float av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= first_valid_row) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (kMutant == 5) { K17_UNFUSED_MULADD(r[i][j], av[i], vf[j]); }
                        else { r[i][j] = fmaf(av[i], vf[j], r[i][j]); }
                    }
                }
            }
        };
        if constexpr (kMutant == 3) {
            for (int s = 4 * ta + 3; s > 4 * ta; --s) { step_chain(s, s - 4 * ta); }
            for (int s = 4 * ta; s >= 0; --s) { step_chain(s, 0); }
        } else {
            for (int s = 0; s <= 4 * ta; ++s) { step_chain(s, 0); }
            for (int s = 4 * ta + 1; s <= 4 * ta + 3; ++s) { step_chain(s, s - 4 * ta); }
        }
        if constexpr (kMutant == 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float e = expf(s_cum[4 * ta + i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) { r[i][j] *= e; }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t lo = static_cast<std::uint32_t>(float_to_bf16_rne(r[i][0] * scale)) |
                                     (static_cast<std::uint32_t>(float_to_bf16_rne(r[i][1] * scale)) << 16);
            const std::uint32_t hi = static_cast<std::uint32_t>(float_to_bf16_rne(r[i][2] * scale)) |
                                     (static_cast<std::uint32_t>(float_to_bf16_rne(r[i][3] * scale)) << 16);
            *reinterpret_cast<uint2*>(
                &out[(static_cast<std::int64_t>(token0 + 4 * ta + i) * V_HEADS + value_head) * D + half * 64 + 4 * tb]) =
                make_uint2(lo, hi);
        }
    }
}

template <int kMutant = 0>
void launch_output_v3(const std::uint16_t* q, const std::uint16_t* k, const float* g_cumsum,
                      const std::uint16_t* v_new, const std::uint16_t* h_chunk, std::uint16_t* out,
                      int chunks, float scale, GpuStream stream) {
    hipLaunchKernelGGL(gdn_chunk_output_kernel_v3<kMutant>, dim3(chunks, V_HEADS), dim3(256), 0, stream,
                       q, k, g_cumsum, v_new, h_chunk, out, chunks, scale);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

constexpr int OUT4_APITCH = CHUNK + 8;

template <int kMutant = 0>
__launch_bounds__(256, 1) __global__ void gdn_chunk_output_kernel_wmma(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const float* __restrict__ g_cumsum, const std::uint16_t* __restrict__ vT,
    const std::uint16_t* __restrict__ h_chunk, std::uint16_t* __restrict__ out,
    int chunks, float scale) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int c = lane & 15;
    const int hh = lane >> 4;
    const int token0 = chunk * CHUNK;
    __shared__ __attribute__((aligned(16))) std::uint16_t s_hi[CHUNK * OUT4_APITCH];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_lo[CHUNK * OUT4_APITCH];
    __shared__ __attribute__((aligned(16))) float s_cum[CHUNK];
    __shared__ __attribute__((aligned(16))) float s_exp[CHUNK];
    if (tid < CHUNK) {
        const float cum = g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
        s_cum[tid] = cum;
        s_exp[tid] = expf(cum);
    }
    __syncthreads();

    for (int tile = wave; tile < 10; tile += 8) {
        const int tau = (tile >= 6) ? 3 : ((tile >= 3) ? 2 : ((tile >= 1) ? 1 : 0));
        const int jt = tile - ((tau == 3) ? 6 : ((tau == 2) ? 3 : ((tau == 1) ? 1 : 0)));
        const std::uint16_t* krow = k + (static_cast<std::int64_t>(token0 + 16 * jt + c) * QK_HEADS + qk_head) * D + 8 * hh;
        const std::uint16_t* qrow = q + (static_cast<std::int64_t>(token0 + 16 * tau + c) * QK_HEADS + qk_head) * D + 8 * hh;
        GdnF32x8 acc;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i] = 0.0f; }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const GdnBf16x8 a = *reinterpret_cast<const GdnBf16x8*>(&krow[16 * s]);
            const GdnBf16x8 b = *reinterpret_cast<const GdnBf16x8*>(&qrow[16 * s]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
        }
        const int t = 16 * tau + c;
        const float cum_t = s_cum[t];
        const float4 c0 = *reinterpret_cast<const float4*>(&s_cum[16 * jt + 8 * hh]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_cum[16 * jt + 8 * hh + 4]);
        const float cj[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        GdnF32x8 val;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = 16 * jt + 8 * hh + i;
            const float scaled = acc[i] * expf(cum_t - cj[i]);
            val[i] = ((kMutant == 2) ? (j < t) : (j <= t)) ? scaled : 0.0f;
        }
        std::uint32_t hi[4], lo[4];
        k29_split8(val, hi, lo);
        *reinterpret_cast<uint4*>(&s_hi[t * OUT4_APITCH + 16 * jt + 8 * hh]) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        *reinterpret_cast<uint4*>(&s_lo[t * OUT4_APITCH + 16 * jt + 8 * hh]) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    }
    __syncthreads();

    GdnF32x8 acc[4];
#pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[tau][i] = 0.0f; }
    }
    {
        const std::uint16_t* hrow = h_chunk + (static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D * D +
                                    static_cast<std::int64_t>(16 * wave + c) * D + 8 * hh;
        const std::uint16_t* qbase = q + (static_cast<std::int64_t>(token0 + c) * QK_HEADS + qk_head) * D + 8 * hh;
        GdnBf16x8 bh[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) { bh[s] = *reinterpret_cast<const GdnBf16x8*>(&hrow[16 * s]); }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            GdnBf16x8 aq[4];
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) {
                aq[tau] = *reinterpret_cast<const GdnBf16x8*>(&qbase[static_cast<std::int64_t>(16 * tau) * QK_HEADS * D + 16 * s]);
            }
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) {
                acc[tau] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aq[tau], bh[s], acc[tau]);
            }
#pragma unroll
            for (int tau = 0; tau < 4; ++tau) { asm volatile("" : "+v"(acc[tau]) :: "memory"); }
        }
    }
#pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
        const float4 e0 = *reinterpret_cast<const float4*>(&s_exp[16 * tau + 8 * hh]);
        const float4 e1 = *reinterpret_cast<const float4*>(&s_exp[16 * tau + 8 * hh + 4]);
        if constexpr (kMutant != 3) {
            acc[tau][0] *= e0.x; acc[tau][1] *= e0.y; acc[tau][2] *= e0.z; acc[tau][3] *= e0.w;
            acc[tau][4] *= e1.x; acc[tau][5] *= e1.y; acc[tau][6] *= e1.z; acc[tau][7] *= e1.w;
        }
    }
    {
        const std::uint16_t* vrow = vT + ((static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D + 16 * wave + c) * CHUNK + 8 * hh;
        GdnBf16x8 vb[4];
#pragma unroll
        for (int jt = 0; jt < 4; ++jt) { vb[jt] = *reinterpret_cast<const GdnBf16x8*>(&vrow[16 * jt]); }
#pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
#pragma unroll
            for (int jt = 0; jt <= tau; ++jt) {
                const GdnBf16x8 ah = *reinterpret_cast<const GdnBf16x8*>(&s_hi[(16 * tau + c) * OUT4_APITCH + 16 * jt + 8 * hh]);
                const GdnBf16x8 al = *reinterpret_cast<const GdnBf16x8*>(&s_lo[(16 * tau + c) * OUT4_APITCH + 16 * jt + 8 * hh]);
                acc[tau] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, vb[jt], acc[tau]);
                if constexpr (kMutant != 1) { acc[tau] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, vb[jt], acc[tau]); }
            }
        }
    }
    std::uint16_t* obase = out + static_cast<std::int64_t>(token0) * V_HEADS * D + static_cast<std::int64_t>(value_head) * D + 16 * wave + c;
#pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            obase[static_cast<std::int64_t>(16 * tau + 8 * hh + i) * V_HEADS * D] =
                static_cast<std::uint16_t>(k29_rne16(acc[tau][i] * scale));
        }
    }
}

template <int kMutant = 0>
void launch_output_wmma(const std::uint16_t* q, const std::uint16_t* k, const float* g_cumsum,
                        const std::uint16_t* vT, const std::uint16_t* h_chunk, std::uint16_t* out,
                        int chunks, float scale, GpuStream stream) {
    hipLaunchKernelGGL(gdn_chunk_output_kernel_wmma<kMutant>, dim3(chunks, V_HEADS), dim3(256), 0, stream,
                       q, k, g_cumsum, vT, h_chunk, out, chunks, scale);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <int kMutant, bool kUT = false>
__launch_bounds__(256, 1) __global__ void gdn_chunk_prepare_kernel_v3(
    const std::uint16_t* __restrict__ k, const std::uint16_t* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ g_cumsum, std::uint16_t* __restrict__ W,
    std::uint16_t* __restrict__ U, int chunks) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int token0 = chunk * CHUNK;
    __shared__ __attribute__((aligned(16))) std::uint32_t s_bufA[D * OUT3_TP];
    __shared__ __attribute__((aligned(16))) float s_inv[CHUNK * CHUNK];
    __shared__ __attribute__((aligned(16))) std::uint16_t s_kr[CHUNK * D];
    __shared__ float s_g[CHUNK];
    __shared__ float s_cum[CHUNK];
    __shared__ float s_beta[CHUNK];
    __shared__ float s_ecj[CHUNK];
    __shared__ float s_orig[CHUNK];

    if (tid < CHUNK) {
        s_g[tid] = g[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
        s_beta[tid] = beta[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
    }
    const std::uint16_t* k_tile = k + (static_cast<std::int64_t>(token0) * QK_HEADS + qk_head) * D;
    stage_kmajor_64x128(k_tile, static_cast<std::int64_t>(QK_HEADS) * D, s_bufA, tid);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int item = tid + rep * 256;
        const int row = item >> 4;
        const int c = item & 15;
        *reinterpret_cast<uint4*>(&s_kr[row * D + c * 8]) = *reinterpret_cast<const uint4*>(
            &k_tile[static_cast<std::int64_t>(row) * QK_HEADS * D + c * 8]);
    }
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        *reinterpret_cast<float4*>(&s_inv[(tid + rep * 256) * 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    if (tid < CHUNK) {
        float sum = 0.0f;
        for (int j = 0; j <= tid; ++j) { sum += s_g[j]; }
        s_cum[tid] = sum;
        s_ecj[tid] = expf(sum);
        g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head] = sum;
    }
    __syncthreads();

    if (tid < 136) {
        int a = 0;
        while ((a + 1) * (a + 2) / 2 <= tid) { ++a; }
        const int b = tid - a * (a + 1) / 2;
        float dot[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { dot[i][j] = 0.0f; }
        }
        for (int step = 0; step < D; ++step) {
            const int d = (kMutant == 1) ? (D - 1 - step) : step;
            const uint2 rw = *reinterpret_cast<const uint2*>(&s_bufA[d * OUT3_TP + 2 * a]);
            const uint2 cw = *reinterpret_cast<const uint2*>(&s_bufA[d * OUT3_TP + 2 * b]);
            const float rf[4] = {bf16_lo_of(rw.x), bf16_hi_of(rw.x), bf16_lo_of(rw.y), bf16_hi_of(rw.y)};
            const float cf[4] = {bf16_lo_of(cw.x), bf16_hi_of(cw.x), bf16_lo_of(cw.y), bf16_hi_of(cw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { dot[i][j] = fmaf(rf[i], cf[j], dot[i][j]); }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rowv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = 4 * a + i;
                const int column = 4 * b + j;
                float result = 0.0f;
                if (row > column) {
                    result = -s_beta[row] * dot[i][j] * expf(s_cum[row] - s_cum[column]);
                }
                rowv[j] = result;
            }
            *reinterpret_cast<float4*>(&s_inv[(4 * a + i) * CHUNK + 4 * b]) = make_float4(rowv[0], rowv[1], rowv[2], rowv[3]);
        }
    }
    __syncthreads();

    constexpr int kInvGroup = 8;
    float minv[CHUNK];
    if (tid < CHUNK) {
        minv[0] = s_inv[tid];
        if constexpr (kMutant == 2) {
#pragma unroll
            for (int row = 1; row < CHUNK; ++row) {
                const float own = s_inv[row * CHUNK + tid];
                float sum = own;
#pragma unroll
                for (int j = row - 1; j >= 0; --j) { sum = fmaf(s_inv[row * CHUNK + j], minv[j], sum); }
                minv[row] = (tid < row) ? sum : own;
            }
        } else {
#pragma unroll
            for (int r0 = 1; r0 < CHUNK; r0 += kInvGroup) {
                constexpr int kLast = CHUNK - 1;
                const int rows_here = (kLast - r0 + 1 < kInvGroup) ? (kLast - r0 + 1) : kInvGroup;
                float own[kInvGroup];
                float sum[kInvGroup];
#pragma unroll
                for (int gi = 0; gi < kInvGroup; ++gi) {
                    if (gi < rows_here) { own[gi] = s_inv[(r0 + gi) * CHUNK + tid]; sum[gi] = own[gi]; }
                }
#pragma unroll
                for (int j = 0; j < r0; ++j) {
                    const float mj = minv[j];
#pragma unroll
                    for (int gi = 0; gi < kInvGroup; ++gi) {
                        if (gi < rows_here) { sum[gi] = fmaf(s_inv[(r0 + gi) * CHUNK + j], mj, sum[gi]); }
                    }
                }
#pragma unroll
                for (int gi = 0; gi < kInvGroup; ++gi) {
                    if (gi < rows_here) {
#pragma unroll
                        for (int jj = 0; jj < gi; ++jj) { sum[gi] = fmaf(s_inv[(r0 + gi) * CHUNK + r0 + jj], minv[r0 + jj], sum[gi]); }
                        minv[r0 + gi] = (tid < r0 + gi) ? sum[gi] : own[gi];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < CHUNK) {
#pragma unroll
        for (int row = 1; row < CHUNK; ++row) { s_inv[row * CHUNK + tid] = minv[row]; }
        s_inv[tid * CHUNK + tid] = 1.0f;
    }
    std::uint16_t* s_v = reinterpret_cast<std::uint16_t*>(s_bufA);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int item = tid + rep * 256;
        const int row = item >> 4;
        const int c = item & 15;
        *reinterpret_cast<uint4*>(&s_v[row * D + c * 8]) = *reinterpret_cast<const uint4*>(
            &v[(static_cast<std::int64_t>(token0 + row) * V_HEADS + value_head) * D + c * 8]);
    }
    __syncthreads();

    const int ta = tid >> 4;
    const int tb = tid & 15;
    for (int half = 0; half < 2; ++half) {
        float u[4][4];
        float w[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { u[i][j] = 0.0f; w[i][j] = 0.0f; }
        }
        const auto step_chain = [&](int j, int first_valid_row) {
            const float beta_j = s_beta[j];
            const float ecj = s_ecj[j];
            const uint2 vw = *reinterpret_cast<const uint2*>(&s_v[j * D + half * 64 + 4 * tb]);
            const uint2 kw = *reinterpret_cast<const uint2*>(&s_kr[j * D + half * 64 + 4 * tb]);
            const float vf[4] = {bf16_lo_of(vw.x), bf16_hi_of(vw.x), bf16_lo_of(vw.y), bf16_hi_of(vw.y)};
            const float kf[4] = {bf16_lo_of(kw.x), bf16_hi_of(kw.x), bf16_lo_of(kw.y), bf16_hi_of(kw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= first_valid_row) {
                    const float inv = s_inv[(4 * ta + i) * CHUNK + j];
                    const float coefficient = inv * beta_j;
                    const float coefficient_w = (kMutant == 4) ? inv * (beta_j * ecj) : coefficient * ecj;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        if constexpr (kMutant == 5) {
                            K17_UNFUSED_MULADD(u[i][jj], coefficient, vf[jj]);
                            K17_UNFUSED_MULADD(w[i][jj], coefficient_w, kf[jj]);
                        } else {
                            u[i][jj] = fmaf(coefficient, vf[jj], u[i][jj]);
                            w[i][jj] = fmaf(coefficient_w, kf[jj], w[i][jj]);
                        }
                    }
                }
            }
        };
        if constexpr (kMutant == 3) {
            for (int j = 4 * ta + 3; j > 4 * ta; --j) { step_chain(j, j - 4 * ta); }
            for (int j = 4 * ta; j >= 0; --j) { step_chain(j, 0); }
        } else {
            for (int j = 0; j <= 4 * ta; ++j) { step_chain(j, 0); }
            for (int j = 4 * ta + 1; j <= 4 * ta + 3; ++j) { step_chain(j, j - 4 * ta); }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::int64_t destination =
                (static_cast<std::int64_t>(token0 + 4 * ta + i) * V_HEADS + value_head) * D + half * 64 + 4 * tb;
            if constexpr (!kUT) {
                *reinterpret_cast<uint2*>(&U[destination]) = make_uint2(
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[i][0])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[i][1])) << 16),
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[i][2])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[i][3])) << 16));
            }
            *reinterpret_cast<uint2*>(&W[destination]) = make_uint2(
                static_cast<std::uint32_t>(float_to_bf16_rne(w[i][0])) | (static_cast<std::uint32_t>(float_to_bf16_rne(w[i][1])) << 16),
                static_cast<std::uint32_t>(float_to_bf16_rne(w[i][2])) | (static_cast<std::uint32_t>(float_to_bf16_rne(w[i][3])) << 16));
        }
        if constexpr (kUT) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const std::int64_t destination =
                    ((static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D + half * 64 + 4 * tb + jj) * CHUNK + 4 * ta;
                *reinterpret_cast<uint2*>(&U[destination]) = make_uint2(
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[0][jj])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[1][jj])) << 16),
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[2][jj])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[3][jj])) << 16));
            }
        }
    }
}

template <int kMutant = 0, bool kUT = false>
void launch_prepare_v3(const std::uint16_t* k, const std::uint16_t* v, const float* g, const float* beta,
                       float* g_cumsum, std::uint16_t* W, std::uint16_t* U, int chunks, GpuStream stream) {
    hipLaunchKernelGGL((gdn_chunk_prepare_kernel_v3<kMutant, kUT>), dim3(chunks, V_HEADS), dim3(256), 0, stream,
                       k, v, g, beta, g_cumsum, W, U, chunks);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

constexpr int kPrepTri = CHUNK * (CHUNK + 1) / 2;
__host__ __device__ constexpr int prep_tri(int row) { return row * (row + 1) / 2; }

template <int kMutant, bool kUT = false>
__launch_bounds__(256, 1) __global__ void gdn_chunk_prepare_kernel_v4(
    const std::uint16_t* __restrict__ k, const std::uint16_t* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ g_cumsum, std::uint16_t* __restrict__ W,
    std::uint16_t* __restrict__ U, int chunks) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int value_head = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || value_head >= V_HEADS) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int qk_head = value_head / (V_HEADS / QK_HEADS);
    const int token0 = chunk * CHUNK;
    __shared__ __attribute__((aligned(16))) std::uint32_t s_bufA[D * OUT3_TP];
    __shared__ __attribute__((aligned(16))) float s_inv[kPrepTri + 4];
    __shared__ float s_g[CHUNK];
    __shared__ float s_cum[CHUNK];
    __shared__ float s_beta[CHUNK];
    __shared__ float s_ecj[CHUNK];

    if (tid < CHUNK) {
        s_g[tid] = g[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
        s_beta[tid] = beta[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head];
    }
    const std::uint16_t* k_tile = k + (static_cast<std::int64_t>(token0) * QK_HEADS + qk_head) * D;
    stage_kmajor_64x128(k_tile, static_cast<std::int64_t>(QK_HEADS) * D, s_bufA, tid);
    __syncthreads();
    if (tid < CHUNK) {
        float sum = 0.0f;
        for (int j = 0; j <= tid; ++j) { sum += s_g[j]; }
        s_cum[tid] = sum;
        s_ecj[tid] = expf(sum);
        g_cumsum[static_cast<std::int64_t>(token0 + tid) * V_HEADS + value_head] = sum;
    }
    __syncthreads();

    if (tid < 136) {
        int a = 0;
        while ((a + 1) * (a + 2) / 2 <= tid) { ++a; }
        const int b = tid - a * (a + 1) / 2;
        float dot[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { dot[i][j] = 0.0f; }
        }
        for (int step = 0; step < D; ++step) {
            const int d = (kMutant == 1) ? (D - 1 - step) : step;
            const uint2 rw = *reinterpret_cast<const uint2*>(&s_bufA[d * OUT3_TP + 2 * a]);
            const uint2 cw = *reinterpret_cast<const uint2*>(&s_bufA[d * OUT3_TP + 2 * b]);
            const float rf[4] = {bf16_lo_of(rw.x), bf16_hi_of(rw.x), bf16_lo_of(rw.y), bf16_hi_of(rw.y)};
            const float cf[4] = {bf16_lo_of(cw.x), bf16_hi_of(cw.x), bf16_lo_of(cw.y), bf16_hi_of(cw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { dot[i][j] = fmaf(rf[i], cf[j], dot[i][j]); }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = 4 * a + i;
                const int column = 4 * b + j;
                const float value = -s_beta[row] * dot[i][j] * expf(s_cum[row] - s_cum[column]);
                s_inv[(row > column) ? prep_tri(row) + column : kPrepTri] = value;
            }
        }
    }
    __syncthreads();

    constexpr int kInvGroup = 8;
    float minv[CHUNK];
    if (tid < CHUNK) {
        minv[0] = 0.0f;
        if constexpr (kMutant == 2) {
#pragma unroll
            for (int row = 1; row < CHUNK; ++row) {
                const float own_raw = s_inv[prep_tri(row) + ((tid < row) ? tid : 0)];
                const float own = (tid < row) ? own_raw : 0.0f;
                float sum = own;
#pragma unroll
                for (int j = row - 1; j >= 0; --j) { sum = fmaf(s_inv[prep_tri(row) + j], minv[j], sum); }
                minv[row] = (tid < row) ? sum : own;
            }
        } else {
#pragma unroll
            for (int r0 = 1; r0 < CHUNK; r0 += kInvGroup) {
                constexpr int kLast = CHUNK - 1;
                const int rows_here = (kLast - r0 + 1 < kInvGroup) ? (kLast - r0 + 1) : kInvGroup;
                float own[kInvGroup];
                float sum[kInvGroup];
#pragma unroll
                for (int gi = 0; gi < kInvGroup; ++gi) {
                    if (gi < rows_here) {
                        const float own_raw = s_inv[prep_tri(r0 + gi) + ((tid < r0 + gi) ? tid : 0)];
                        own[gi] = (tid < r0 + gi) ? own_raw : 0.0f;
                        sum[gi] = own[gi];
                    }
                }
#pragma unroll
                for (int j = 0; j < r0; ++j) {
                    const float mj = minv[j];
#pragma unroll
                    for (int gi = 0; gi < kInvGroup; ++gi) {
                        if (gi < rows_here) { sum[gi] = fmaf(s_inv[prep_tri(r0 + gi) + j], mj, sum[gi]); }
                    }
                }
#pragma unroll
                for (int gi = 0; gi < kInvGroup; ++gi) {
                    if (gi < rows_here) {
#pragma unroll
                        for (int jj = 0; jj < gi; ++jj) { sum[gi] = fmaf(s_inv[prep_tri(r0 + gi) + r0 + jj], minv[r0 + jj], sum[gi]); }
                        minv[r0 + gi] = (tid < r0 + gi) ? sum[gi] : own[gi];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < CHUNK) {
#pragma unroll
        for (int row = 1; row < CHUNK; ++row) {
            s_inv[(tid < row) ? prep_tri(row) + tid : kPrepTri] = minv[row];
        }
        s_inv[prep_tri(tid) + tid] = (kMutant == 8) ? 0.0f : 1.0f;
    }

    std::uint16_t* s_vh = reinterpret_cast<std::uint16_t*>(s_bufA);
    std::uint16_t* s_kh = s_vh + CHUNK * 64;
    const auto stage_half = [&](int h) {
        const int hh = (kMutant == 7) ? 1 - h : h;
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int item = tid + rep * 256;
            const int row = item >> 3;
            const int c = item & 7;
            *reinterpret_cast<uint4*>(&s_vh[row * 64 + c * 8]) = *reinterpret_cast<const uint4*>(
                &v[(static_cast<std::int64_t>(token0 + row) * V_HEADS + value_head) * D + hh * 64 + c * 8]);
            *reinterpret_cast<uint4*>(&s_kh[row * 64 + c * 8]) = *reinterpret_cast<const uint4*>(
                &k_tile[static_cast<std::int64_t>(row) * QK_HEADS * D + hh * 64 + c * 8]);
        }
    };
    stage_half(0);
    __syncthreads();

    const int ta = tid >> 4;
    const int tb = tid & 15;
    int tri_row[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { tri_row[i] = prep_tri(4 * ta + i) + ((kMutant == 6) ? 1 : 0); }
    for (int half = 0; half < 2; ++half) {
        float u[4][4];
        float w[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { u[i][j] = 0.0f; w[i][j] = 0.0f; }
        }
        const auto step_chain = [&](int j, int first_valid_row) {
            const float beta_j = s_beta[j];
            const float ecj = s_ecj[j];
            const uint2 vw = *reinterpret_cast<const uint2*>(&s_vh[j * 64 + 4 * tb]);
            const uint2 kw = *reinterpret_cast<const uint2*>(&s_kh[j * 64 + 4 * tb]);
            const float vf[4] = {bf16_lo_of(vw.x), bf16_hi_of(vw.x), bf16_lo_of(vw.y), bf16_hi_of(vw.y)};
            const float kf[4] = {bf16_lo_of(kw.x), bf16_hi_of(kw.x), bf16_lo_of(kw.y), bf16_hi_of(kw.y)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= first_valid_row) {
                    const float inv = s_inv[tri_row[i] + j];
                    const float coefficient = inv * beta_j;
                    const float coefficient_w = (kMutant == 4) ? inv * (beta_j * ecj) : coefficient * ecj;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        if constexpr (kMutant == 5) {
                            K17_UNFUSED_MULADD(u[i][jj], coefficient, vf[jj]);
                            K17_UNFUSED_MULADD(w[i][jj], coefficient_w, kf[jj]);
                        } else {
                            u[i][jj] = fmaf(coefficient, vf[jj], u[i][jj]);
                            w[i][jj] = fmaf(coefficient_w, kf[jj], w[i][jj]);
                        }
                    }
                }
            }
        };
        if constexpr (kMutant == 3) {
            for (int j = 4 * ta + 3; j > 4 * ta; --j) { step_chain(j, j - 4 * ta); }
            for (int j = 4 * ta; j >= 0; --j) { step_chain(j, 0); }
        } else {
            for (int j = 0; j <= 4 * ta; ++j) { step_chain(j, 0); }
            for (int j = 4 * ta + 1; j <= 4 * ta + 3; ++j) { step_chain(j, j - 4 * ta); }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::int64_t destination =
                (static_cast<std::int64_t>(token0 + 4 * ta + i) * V_HEADS + value_head) * D + half * 64 + 4 * tb;
            if constexpr (!kUT) {
                *reinterpret_cast<uint2*>(&U[destination]) = make_uint2(
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[i][0])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[i][1])) << 16),
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[i][2])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[i][3])) << 16));
            }
            *reinterpret_cast<uint2*>(&W[destination]) = make_uint2(
                static_cast<std::uint32_t>(float_to_bf16_rne(w[i][0])) | (static_cast<std::uint32_t>(float_to_bf16_rne(w[i][1])) << 16),
                static_cast<std::uint32_t>(float_to_bf16_rne(w[i][2])) | (static_cast<std::uint32_t>(float_to_bf16_rne(w[i][3])) << 16));
        }
        if constexpr (kUT) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const std::int64_t destination =
                    ((static_cast<std::int64_t>(chunk) * V_HEADS + value_head) * D + half * 64 + 4 * tb + jj) * CHUNK + 4 * ta;
                *reinterpret_cast<uint2*>(&U[destination]) = make_uint2(
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[0][jj])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[1][jj])) << 16),
                    static_cast<std::uint32_t>(float_to_bf16_rne(u[2][jj])) | (static_cast<std::uint32_t>(float_to_bf16_rne(u[3][jj])) << 16));
            }
        }
        if (half == 0) {
            __syncthreads();
            stage_half(1);
            __syncthreads();
        }
    }
}

template <int kMutant = 0, bool kUT = false>
void launch_prepare_v4(const std::uint16_t* k, const std::uint16_t* v, const float* g, const float* beta,
                       float* g_cumsum, std::uint16_t* W, std::uint16_t* U, int chunks, GpuStream stream) {
    hipLaunchKernelGGL((gdn_chunk_prepare_kernel_v4<kMutant, kUT>), dim3(chunks, V_HEADS), dim3(256), 0, stream,
                       k, v, g, beta, g_cumsum, W, U, chunks);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <bool kUT>
void launch_prepare_served(const std::uint16_t* k, const std::uint16_t* v, const float* g, const float* beta,
                           float* g_cumsum, std::uint16_t* W, std::uint16_t* U, int chunks, GpuStream stream) {
    const char* e = std::getenv("STARLIGHT_HIP_GDN_PREPARE_V3");
    const bool use_v3 = (e != nullptr && e[0] != '0');
#ifdef STARLIGHT_GDN_PREPARE_WITNESS
    ++g_prepare_route_launches[use_v3 ? 1 : 2];
#endif
    if (use_v3) {
        launch_prepare_v3<0, kUT>(k, v, g, beta, g_cumsum, W, U, chunks, stream);
    } else {
        launch_prepare_v4<0, kUT>(k, v, g, beta, g_cumsum, W, U, chunks, stream);
    }
}

template <bool NormalizeQK>
void launch_sequence(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, const Tensor& state_in,
                     Tensor& state_out, Tensor& out, GpuStream stream) {
    const char* v1e = std::getenv("STARLIGHT_HIP_GDN_SEQ_V1");
    const char* v2e = std::getenv("STARLIGHT_HIP_GDN_SEQ_V2");
    const bool want_v1 = v1e != nullptr && v1e[0] != '0';
    const bool want_v2 = !want_v1 && v2e != nullptr && v2e[0] != '0';
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(q.data) | reinterpret_cast<std::uintptr_t>(k.data) |
                             reinterpret_cast<std::uintptr_t>(state_in.data) | reinterpret_cast<std::uintptr_t>(state_out.data)) & 15u) == 0;
    if (!want_v1 && !want_v2 && aligned16) {
#ifdef STARLIGHT_GDN_SEQ_WITNESS
        ++g_seq_route_launches[3];
#endif
        hipLaunchKernelGGL((gdn_recurrent_sequence_kernel_v3<NormalizeQK>), dim3(V_HEADS), dim3(D),
                           0, stream, static_cast<const std::uint16_t*>(q.data),
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                           static_cast<const float*>(state_in.data),
                           static_cast<float*>(state_out.data),
                           static_cast<std::uint16_t*>(out.data), q.ne[2], scale);
    } else if (!want_v2) {
#ifdef STARLIGHT_GDN_SEQ_WITNESS
        ++g_seq_route_launches[1];
#endif
        hipLaunchKernelGGL((gdn_recurrent_sequence_kernel<NormalizeQK>), dim3(V_HEADS), dim3(D),
                           0, stream, static_cast<const std::uint16_t*>(q.data),
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                           static_cast<const float*>(state_in.data),
                           static_cast<float*>(state_out.data),
                           static_cast<std::uint16_t*>(out.data), q.ne[2], scale);
    } else {
#ifdef STARLIGHT_GDN_SEQ_WITNESS
        ++g_seq_route_launches[2];
#endif
        hipLaunchKernelGGL((gdn_recurrent_sequence_kernel_v2<NormalizeQK>), dim3(V_HEADS),
                           dim3(D), D * D * sizeof(float), stream,
                           static_cast<const std::uint16_t*>(q.data),
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                           static_cast<const float*>(state_in.data),
                           static_cast<float*>(state_out.data),
                           static_cast<std::uint16_t*>(out.data), q.ne[2], scale);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <bool NormalizeQK>
void launch_t1(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    const Tensor& state_in,
    Tensor& state_out,
    Tensor& out,
    GpuStream stream)
{
    if (q.dtype != DType::BF16 ||
        k.dtype != DType::BF16 ||
        v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 ||
        g.dtype != DType::FP32 ||
        beta.dtype != DType::FP32 ||
        state_in.dtype != DType::FP32 ||
        state_out.dtype != DType::FP32) {
        throw std::invalid_argument(
            "HIP GDN recurrent T=1 dtype mismatch");
    }

    if (q.ne[0] != D ||
        q.ne[1] != QK_HEADS ||
        q.ne[2] != 1 ||
        k.ne[0] != D ||
        k.ne[1] != QK_HEADS ||
        k.ne[2] != 1 ||
        v.ne[0] != D ||
        v.ne[1] != V_HEADS ||
        v.ne[2] != 1 ||
        out.ne[0] != D ||
        out.ne[1] != V_HEADS ||
        out.ne[2] != 1 ||
        g.ne[0] != V_HEADS ||
        g.ne[1] != 1 ||
        beta.ne[0] != V_HEADS ||
        beta.ne[1] != 1 ||
        state_in.ne[0] != D ||
        state_in.ne[1] != D ||
        state_in.ne[2] != V_HEADS ||
        state_out.ne[0] != D ||
        state_out.ne[1] != D ||
        state_out.ne[2] != V_HEADS) {
        throw std::invalid_argument(
            "HIP GDN recurrent T=1 requires Qwen27 geometry");
    }

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(
            gdn_recurrent_t1_kernel<NormalizeQK>),
        dim3(V_HEADS),
        dim3(D),
        0,
        stream,
        static_cast<const std::uint16_t*>(q.data),
        static_cast<const std::uint16_t*>(k.data),
        static_cast<const std::uint16_t*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(state_in.data),
        static_cast<float*>(state_out.data),
        static_cast<std::uint16_t*>(out.data),
        scale);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

std::size_t chunked_workspace_bytes(std::int32_t value_heads, std::int32_t tokens) {
    if (value_heads != V_HEADS || tokens <= 0 || tokens % CHUNK != 0) {
        throw std::invalid_argument("HIP GDN chunked workspace requires H_v=48 and T%64=0");
    }
    return chunked_layout(value_heads, tokens).bytes;
}

void launch_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, float scale, const Tensor& ssm_state_in,
                    Tensor& ssm_state_out, Tensor& out, void* workspace,
                    std::size_t workspace_bytes, GpuStream stream) {
    const int tokens = q.ne[2];
    if (tokens <= 0 || tokens % CHUNK != 0 || q.ne[1] != QK_HEADS ||
        v.ne[1] != V_HEADS || k.ne[2] != tokens || v.ne[2] != tokens ||
        g.ne[1] != tokens || beta.ne[1] != tokens || out.ne[2] != tokens) {
        throw std::invalid_argument("HIP GDN chunked path received unsupported geometry");
    }
    const ChunkedLayout layout = chunked_layout(V_HEADS, tokens);
    if (workspace == nullptr || workspace_bytes < layout.bytes) { throw std::bad_alloc(); }
    const DeviceSpan backing{workspace, workspace_bytes};
    Tensor g_cumsum = layout.g_cumsum.bind(backing);
    Tensor W = layout.W.bind(backing);
    Tensor U = layout.U.bind(backing);
    Tensor v_new = layout.v_new.bind(backing);
    Tensor h_chunk = layout.h_chunk.bind(backing);
    const int chunks = tokens / CHUNK;

    if (ssm_state_in.data != ssm_state_out.data) {
        STARLIGHT_GPU_CHECK(hipMemcpyAsync(
            ssm_state_out.data, ssm_state_in.data,
            static_cast<std::size_t>(V_HEADS) * D * D * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }
    const char* v1e = std::getenv("STARLIGHT_HIP_GDN_STATE_V1");
    const bool state_v1 = (v1e != nullptr && v1e[0] != '0');
    const char* o2e = std::getenv("STARLIGHT_HIP_GDN_OUTPUT_V2");
    const bool output_v2 = (o2e != nullptr && o2e[0] != '0');
    const char* k17e = std::getenv("STARLIGHT_HIP_GDN_CHUNK_LEGACY");
    const bool k17_legacy = (k17e != nullptr && k17e[0] != '0');
    const char* p1e = std::getenv("STARLIGHT_HIP_GDN_PREPARE_V1");
    const bool prepare_v1 = k17_legacy || (p1e != nullptr && p1e[0] != '0');
    const char* s2e = std::getenv("STARLIGHT_HIP_GDN_STATE_V2");
    const bool state_v2 = k17_legacy || (s2e != nullptr && s2e[0] != '0');
    const char* o1e = std::getenv("STARLIGHT_HIP_GDN_OUTPUT_V1");
    const bool output_v1 = k17_legacy || (o1e != nullptr && o1e[0] != '0');
    const char* wme = std::getenv("STARLIGHT_HIP_GDN_WMMA");
    const bool wmma_on = (wme == nullptr) ? kK29DefaultOn : (wme[0] != '0');
    const bool k29 = wmma_on && !k17_legacy && !prepare_v1 && !state_v1 && !state_v2 && !output_v1 && !output_v2;
    if (k29) {
        auto* uvT = static_cast<std::uint16_t*>(v_new.data);
        launch_prepare_served<true>(static_cast<const std::uint16_t*>(k.data), static_cast<const std::uint16_t*>(v.data),
                                   static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                                   static_cast<float*>(g_cumsum.data), static_cast<std::uint16_t*>(W.data), uvT, chunks, stream);
        const auto* kp = static_cast<const std::uint16_t*>(k.data);
        const auto* gp = static_cast<const float*>(g_cumsum.data);
        const auto* wp = static_cast<const std::uint16_t*>(W.data);
        auto* sp = static_cast<float*>(ssm_state_out.data);
        auto* hp = static_cast<std::uint16_t*>(h_chunk.data);
        const auto* qp = static_cast<const std::uint16_t*>(q.data);
        auto* op = static_cast<std::uint16_t*>(out.data);
#ifdef STARLIGHT_GDN_K17_MUTANTS
        switch (k17_mutant_env("STARLIGHT_HIP_GDN_K29_MUTANT_STATE")) {
            case 1: launch_state_wmma<1>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
            case 2: launch_state_wmma<2>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
            case 3: launch_state_wmma<3>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
            case 4: launch_state_wmma<4>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
            case 5: launch_state_wmma<5>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
            default: launch_state_wmma<0>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream); break;
        }
        switch (k17_mutant_env("STARLIGHT_HIP_GDN_K29_MUTANT_OUTPUT")) {
            case 1: launch_output_wmma<1>(qp, kp, gp, uvT, hp, op, chunks, scale, stream); break;
            case 2: launch_output_wmma<2>(qp, kp, gp, uvT, hp, op, chunks, scale, stream); break;
            case 3: launch_output_wmma<3>(qp, kp, gp, uvT, hp, op, chunks, scale, stream); break;
            default: launch_output_wmma<0>(qp, kp, gp, uvT, hp, op, chunks, scale, stream); break;
        }
#else
        launch_state_wmma<0>(kp, gp, wp, uvT, sp, uvT, hp, chunks, stream);
        launch_output_wmma<0>(qp, kp, gp, uvT, hp, op, chunks, scale, stream);
#endif
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    if (prepare_v1) {
        hipLaunchKernelGGL(
            gdn_chunk_prepare_kernel, dim3(chunks, V_HEADS), dim3(256), 0, stream,
            static_cast<const std::uint16_t*>(k.data),
            static_cast<const std::uint16_t*>(v.data), static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data), static_cast<float*>(g_cumsum.data),
            static_cast<std::uint16_t*>(W.data), static_cast<std::uint16_t*>(U.data), chunks);
        STARLIGHT_GPU_CHECK(hipGetLastError());
    } else {
        const auto* kp = static_cast<const std::uint16_t*>(k.data);
        const auto* vp = static_cast<const std::uint16_t*>(v.data);
        const auto* gp = static_cast<const float*>(g.data);
        const auto* bp = static_cast<const float*>(beta.data);
        auto* cp = static_cast<float*>(g_cumsum.data);
        auto* wp = static_cast<std::uint16_t*>(W.data);
        auto* up = static_cast<std::uint16_t*>(U.data);
#ifdef STARLIGHT_GDN_K17_MUTANTS
        switch (k17_mutant_env("STARLIGHT_HIP_GDN_K17_MUTANT_PREPARE")) {
            case 1: launch_prepare_v3<1>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
            case 2: launch_prepare_v3<2>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
            case 3: launch_prepare_v3<3>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
            case 4: launch_prepare_v3<4>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
            case 5: launch_prepare_v3<5>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
            default: launch_prepare_served<false>(kp, vp, gp, bp, cp, wp, up, chunks, stream); break;
        }
#else
        launch_prepare_served<false>(kp, vp, gp, bp, cp, wp, up, chunks, stream);
#endif
    }
    if (state_v1) {
        hipLaunchKernelGGL(
            gdn_chunk_state_kernel, dim3(V_HEADS), dim3(256), 0, stream,
            static_cast<const std::uint16_t*>(k.data), static_cast<const float*>(g_cumsum.data),
            static_cast<const std::uint16_t*>(W.data), static_cast<const std::uint16_t*>(U.data),
            static_cast<float*>(ssm_state_out.data), static_cast<std::uint16_t*>(v_new.data),
            static_cast<std::uint16_t*>(h_chunk.data), chunks);
        STARLIGHT_GPU_CHECK(hipGetLastError());
    } else if (!state_v2) {
        const auto* kp = static_cast<const std::uint16_t*>(k.data);
        const auto* gp = static_cast<const float*>(g_cumsum.data);
        const auto* wp = static_cast<const std::uint16_t*>(W.data);
        const auto* up = static_cast<const std::uint16_t*>(U.data);
        auto* sp = static_cast<float*>(ssm_state_out.data);
        auto* vp = static_cast<std::uint16_t*>(v_new.data);
        auto* hp = static_cast<std::uint16_t*>(h_chunk.data);
#ifdef STARLIGHT_GDN_K17_MUTANTS
        switch (k17_mutant_env("STARLIGHT_HIP_GDN_K17_MUTANT_STATE")) {
            case 1: launch_state_v3<1>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
            case 2: launch_state_v3<2>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
            case 3: launch_state_v3<3>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
            case 4: launch_state_v3<4>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
            case 5: launch_state_v3<5>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
            default: launch_state_v3<0>(kp, gp, wp, up, sp, vp, hp, chunks, stream); break;
        }
#else
        launch_state_v3<0>(kp, gp, wp, up, sp, vp, hp, chunks, stream);
#endif
    } else {
        hipLaunchKernelGGL(
            gdn_chunk_state_kernel_v2, dim3(V_HEADS), dim3(256), 0, stream,
            static_cast<const std::uint16_t*>(k.data), static_cast<const float*>(g_cumsum.data),
            static_cast<const std::uint16_t*>(W.data), static_cast<const std::uint16_t*>(U.data),
            static_cast<float*>(ssm_state_out.data), static_cast<std::uint16_t*>(v_new.data),
            static_cast<std::uint16_t*>(h_chunk.data), chunks);
        STARLIGHT_GPU_CHECK(hipGetLastError());
    }
    if (output_v2) {
        hipLaunchKernelGGL(
            gdn_chunk_output_kernel_v2, dim3(chunks, V_HEADS), dim3(256),
            D * D * sizeof(std::uint16_t), stream,
            static_cast<const std::uint16_t*>(q.data), static_cast<const std::uint16_t*>(k.data),
            static_cast<const float*>(g_cumsum.data),
            static_cast<const std::uint16_t*>(v_new.data),
            static_cast<const std::uint16_t*>(h_chunk.data),
            static_cast<std::uint16_t*>(out.data), chunks, scale);
    } else if (output_v1) {
        hipLaunchKernelGGL(
            gdn_chunk_output_kernel, dim3(chunks, V_HEADS), dim3(256), 0, stream,
            static_cast<const std::uint16_t*>(q.data), static_cast<const std::uint16_t*>(k.data),
            static_cast<const float*>(g_cumsum.data),
            static_cast<const std::uint16_t*>(v_new.data),
            static_cast<const std::uint16_t*>(h_chunk.data),
            static_cast<std::uint16_t*>(out.data), chunks, scale);
    } else {
        const auto* qp = static_cast<const std::uint16_t*>(q.data);
        const auto* kp = static_cast<const std::uint16_t*>(k.data);
        const auto* gp = static_cast<const float*>(g_cumsum.data);
        const auto* vp = static_cast<const std::uint16_t*>(v_new.data);
        const auto* hp = static_cast<const std::uint16_t*>(h_chunk.data);
        auto* op = static_cast<std::uint16_t*>(out.data);
#ifdef STARLIGHT_GDN_K17_MUTANTS
        switch (k17_mutant_env("STARLIGHT_HIP_GDN_K17_MUTANT_OUTPUT")) {
            case 1: launch_output_v3<1>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
            case 2: launch_output_v3<2>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
            case 3: launch_output_v3<3>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
            case 4: launch_output_v3<4>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
            case 5: launch_output_v3<5>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
            default: launch_output_v3<0>(qp, kp, gp, vp, hp, op, chunks, scale, stream); break;
        }
#else
        launch_output_v3<0>(qp, kp, gp, vp, hp, op, chunks, scale, stream);
#endif
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void launch_normalized_qk(const Tensor& input, Tensor& output, GpuStream stream) {
    const int rows = input.ne[1] * input.ne[2];
    hipLaunchKernelGGL(normalize_qk_rows_kernel, dim3(rows), dim3(D), 0, stream,
                       static_cast<const std::uint16_t*>(input.data),
                       static_cast<std::uint16_t*>(output.data), rows);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void launch_recurrent(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    bool normalize_qk,
    Tensor& ssm_state,
    Tensor& out,
    GpuStream stream)
{
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0 || k.ne[2] != tokens || v.ne[2] != tokens || out.ne[2] != tokens ||
        g.ne[1] != tokens || beta.ne[1] != tokens) {
        throw std::invalid_argument(
            "HIP GDN recurrent token geometry mismatch");
    }

    if (tokens == 1) {
        if (normalize_qk) {
            launch_t1<true>(q, k, v, g, beta, scale, ssm_state, ssm_state, out, stream);
        } else {
            launch_t1<false>(q, k, v, g, beta, scale, ssm_state, ssm_state, out, stream);
        }
    } else if (normalize_qk) {
        launch_sequence<true>(q, k, v, g, beta, scale, ssm_state, ssm_state, out, stream);
    } else {
        launch_sequence<false>(q, k, v, g, beta, scale, ssm_state, ssm_state, out, stream);
    }
}

void launch_recurrent_inout(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    bool normalize_qk,
    const Tensor& ssm_state_in,
    Tensor& ssm_state_out,
    Tensor& out,
    GpuStream stream)
{
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0 || k.ne[2] != tokens || v.ne[2] != tokens || out.ne[2] != tokens ||
        g.ne[1] != tokens || beta.ne[1] != tokens) {
        throw std::invalid_argument(
            "HIP GDN recurrent in/out token geometry mismatch");
    }

    if (tokens == 1) {
        if (normalize_qk) {
            launch_t1<true>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out, stream);
        } else {
            launch_t1<false>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out, stream);
        }
    } else if (normalize_qk) {
        launch_sequence<true>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out, stream);
    } else {
        launch_sequence<false>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out, stream);
    }
}

}

namespace starlight::ops {

namespace {

struct HipGdnWorkspace {
    Tensor normalized_q;
    Tensor normalized_k;
    DeviceSpan chunked;
};

template <class Allocator>
HipGdnWorkspace allocate_gdn_workspace(Allocator& allocator, int tokens, bool normalize_qk) {
    HipGdnWorkspace result;
    const int full = (tokens / detail::gated_delta_net::CHUNK) *
                     detail::gated_delta_net::CHUNK;
    if (full == 0) { return result; }
    if (normalize_qk) {
        result.normalized_q = allocator.alloc(DType::BF16, {128, 16, tokens});
        result.normalized_k = allocator.alloc(DType::BF16, {128, 16, tokens});
    }
    result.chunked = allocator.alloc_bytes(
        detail::gated_delta_net::chunked_workspace_bytes(48, full));
    return result;
}

void execute_gdn(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                 const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                 const Tensor& state_in, Tensor& state_out, Tensor& out, GpuStream stream) {
    const int tokens = q.ne[2];
    const int full = (tokens / detail::gated_delta_net::CHUNK) *
                     detail::gated_delta_net::CHUNK;
    static const bool seq_prefill = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_SEQ_PREFILL");
        return e != nullptr && e[0] == '1';
    }();
    if (full == 0 || seq_prefill) {
        detail::gated_delta_net::launch_recurrent_inout(
            q, k, v, g, beta, scale, normalize_qk, state_in, state_out, out, stream);
        return;
    }

    auto scope = ws.scope();
    HipGdnWorkspace scratch = allocate_gdn_workspace(ws, tokens, normalize_qk);
    Tensor q_compute = q;
    Tensor k_compute = k;
    if (normalize_qk) {
        q_compute = scratch.normalized_q;
        k_compute = scratch.normalized_k;
        detail::gated_delta_net::launch_normalized_qk(q, q_compute, stream);
        detail::gated_delta_net::launch_normalized_qk(k, k_compute, stream);
    }

    Tensor q_full = q_compute.slice(2, 0, full);
    Tensor k_full = k_compute.slice(2, 0, full);
    Tensor v_full = v.slice(2, 0, full);
    Tensor g_full = g.slice(1, 0, full);
    Tensor beta_full = beta.slice(1, 0, full);
    Tensor out_full = out.slice(2, 0, full);
    detail::gated_delta_net::launch_chunked(
        q_full, k_full, v_full, g_full, beta_full, scale, state_in, state_out, out_full,
        scratch.chunked.data, scratch.chunked.bytes, stream);

    const int tail = tokens - full;
    if (tail > 0) {
        Tensor q_tail = q_compute.slice(2, full, tail);
        Tensor k_tail = k_compute.slice(2, full, tail);
        Tensor v_tail = v.slice(2, full, tail);
        Tensor g_tail = g.slice(1, full, tail);
        Tensor beta_tail = beta.slice(1, full, tail);
        Tensor out_tail = out.slice(2, full, tail);
        detail::gated_delta_net::launch_recurrent_inout(
            q_tail, k_tail, v_tail, g_tail, beta_tail, scale, false,
            state_out, state_out, out_tail, stream);
    }
}

}

std::size_t gated_delta_net_workspace_capacity_bytes(
    std::int32_t qk_heads,
    std::int32_t value_heads,
    bool normalize_qk,
    std::int32_t min_tokens,
    std::int32_t max_tokens)
{
    if (qk_heads != 16 ||
        value_heads != 48 ||
        min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument(
            "HIP gated_delta_net workspace: unsupported profile");
    }

    WorkspaceLayoutBuilder layout;
    (void)allocate_gdn_workspace(layout, max_tokens, normalize_qk);
    return layout.peak_bytes(1);
}

void gated_delta_net(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    bool normalize_qk,
    WorkspaceArena& ws,
    Tensor& ssm_state,
    Tensor& out,
    GpuStream stream)
{
    execute_gdn(q, k, v, g, beta, scale, normalize_qk, ws,
                ssm_state, ssm_state, out, stream);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     GpuStream stream) {
    execute_gdn(q, k, v, g, beta, scale, normalize_qk, ws,
                ssm_state_in, ssm_state_out, out, stream);
}

}
