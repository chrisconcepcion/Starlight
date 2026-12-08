#include "starlight/ops/gated_delta_net.h"
#include "starlight/ops/gdn_replay.h"

#include "core/device.h"
#include "core/gpu_runtime.h"

#include <span>

#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace starlight::ops {
namespace {

constexpr int kStateDim = 128;
constexpr int kQkHeads  = 16;
constexpr int kVHeads   = 48;
constexpr int kGroup    = kVHeads / kQkHeads;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ std::int64_t gdn_qk_index(int d, int qh, int token, int width, int batch) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kStateDim) *
               (static_cast<std::int64_t>(qh) +
                static_cast<std::int64_t>(kQkHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(width) * batch));
}

__device__ __forceinline__ std::int64_t gdn_v_index(int d, int hv, int token, int width, int batch) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kStateDim) *
               (static_cast<std::int64_t>(hv) +
                static_cast<std::int64_t>(kVHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(width) * batch));
}

__global__ void gdn_replay_record_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float scale, const float* __restrict__ states,
    const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slots, std::uint16_t* __restrict__ key_record,
    std::uint16_t* __restrict__ value_record, float* __restrict__ gate_record,
    std::uint16_t* __restrict__ out, int width, int batch_count) {
    const int hv = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(threadIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (hv >= kVHeads || dv >= kStateDim || batch >= batch_count) { return; }

    const int qh = hv / kGroup;
    constexpr std::int64_t kHeadState = static_cast<std::int64_t>(kStateDim) * kStateDim;
    constexpr std::int64_t kSlotState = kHeadState * kVHeads;
    const int valid = valid_columns == nullptr ? width : valid_columns[batch];
    const std::int64_t src =
        static_cast<std::int64_t>(initial_slots[batch]) * kSlotState +
        static_cast<std::int64_t>(hv) * kHeadState + static_cast<std::int64_t>(dv) * kStateDim;

    float row[kStateDim];
    for (int c = 0; c < kStateDim; ++c) { row[c] = states[src + c]; }

    for (int token = 0; token < width; ++token) {
        const std::int64_t out_idx = gdn_v_index(dv, hv, token, width, batch);
        if (token >= valid) {
            out[out_idx] = float_to_bf16_rne(0.0f);
            continue;
        }

        const std::int64_t k_idx = gdn_qk_index(dv, qh, token, width, batch);
        const std::int64_t v_idx = gdn_v_index(dv, hv, token, width, batch);
        if (hv % kGroup == 0) { key_record[k_idx] = k[k_idx]; }
        value_record[v_idx] = v[v_idx];
        if (dv == 0) {
            const std::int64_t gate_base =
                2LL * (static_cast<std::int64_t>(hv) +
                       static_cast<std::int64_t>(kVHeads) *
                           (static_cast<std::int64_t>(token) +
                            static_cast<std::int64_t>(width) * batch));
            gate_record[gate_base]     = g[hv + kVHeads * (token + width * batch)];
            gate_record[gate_base + 1] = beta[hv + kVHeads * (token + width * batch)];
        }

        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (int c = 0; c < kStateDim; ++c) {
            const float qv = bf16_to_float(q[gdn_qk_index(c, qh, token, width, batch)]);
            const float kv = bf16_to_float(k[gdn_qk_index(c, qh, token, width, batch)]);
            q_ss = fmaf(qv, qv, q_ss);
            k_ss = fmaf(kv, kv, k_ss);
        }
        const float q_inv = rsqrtf(q_ss + 1.0e-6f);
        const float k_inv = rsqrtf(k_ss + 1.0e-6f);
        const float alpha = expf(g[hv + kVHeads * (token + width * batch)]);
        const float b     = beta[hv + kVHeads * (token + width * batch)];

        float partial = 0.0f;
        for (int c = 0; c < kStateDim; ++c) {
            const float kv = bf16_to_float(k[gdn_qk_index(c, qh, token, width, batch)]) * k_inv;
            partial        = fmaf(row[c], kv, partial);
        }
        const float vv    = bf16_to_float(v[v_idx]);
        const float delta = b * (vv - alpha * partial);
        float dot         = 0.0f;
        for (int c = 0; c < kStateDim; ++c) {
            const float kv = bf16_to_float(k[gdn_qk_index(c, qh, token, width, batch)]) * k_inv;
            const float qv = bf16_to_float(q[gdn_qk_index(c, qh, token, width, batch)]) * q_inv;
            const float next = fmaf(alpha, row[c], delta * kv);
            row[c]           = next;
            dot              = fmaf(next, qv, dot);
        }
        out[out_idx] = float_to_bf16_rne(dot * scale);
    }
}



constexpr int kTileRows  = 32;
constexpr int kTilePitch = kStateDim + 4;

__device__ __forceinline__ void load_state_rows_via_lds(const float* __restrict__ head_base,
                                                        float* __restrict__ tile,
                                                        float (&row)[kStateDim], int dv) {
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int ph = 0; ph < kStateDim / kTileRows; ++ph) {
        const float4* src = reinterpret_cast<const float4*>(head_base + ph * kTileRows * kStateDim);
#pragma unroll
        for (int i = tid; i < kTileRows * (kStateDim / 4); i += kStateDim) {
            const int r = i / (kStateDim / 4);
            const int c4 = i % (kStateDim / 4);
            *reinterpret_cast<float4*>(&tile[r * kTilePitch + c4 * 4]) = src[i];
        }
        __syncthreads();
        if ((dv / kTileRows) == ph) {
            const float4* mine =
                reinterpret_cast<const float4*>(&tile[(dv % kTileRows) * kTilePitch]);
#pragma unroll
            for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
                const float4 f = mine[c4];
                row[c4 * 4 + 0] = f.x; row[c4 * 4 + 1] = f.y;
                row[c4 * 4 + 2] = f.z; row[c4 * 4 + 3] = f.w;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void store_state_rows_via_lds(float* __restrict__ head_base,
                                                         float* __restrict__ tile,
                                                         const float (&row)[kStateDim], int dv) {
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int ph = 0; ph < kStateDim / kTileRows; ++ph) {
        if ((dv / kTileRows) == ph) {
            float4* mine = reinterpret_cast<float4*>(&tile[(dv % kTileRows) * kTilePitch]);
#pragma unroll
            for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
                mine[c4] = make_float4(row[c4 * 4 + 0], row[c4 * 4 + 1], row[c4 * 4 + 2],
                                       row[c4 * 4 + 3]);
            }
        }
        __syncthreads();
        float4* dst = reinterpret_cast<float4*>(head_base + ph * kTileRows * kStateDim);
#pragma unroll
        for (int i = tid; i < kTileRows * (kStateDim / 4); i += kStateDim) {
            const int r = i / (kStateDim / 4);
            const int c4 = i % (kStateDim / 4);
            dst[i] = *reinterpret_cast<const float4*>(&tile[r * kTilePitch + c4 * 4]);
        }
        __syncthreads();
    }
}

constexpr int kRecMaxWidth = 16;
#ifndef STARLIGHT_REC_SCHED
#define STARLIGHT_REC_SCHED 0
#endif
#ifndef STARLIGHT_REC_SCHED_P0
#define STARLIGHT_REC_SCHED_P0 1
#endif
#ifndef STARLIGHT_REC_PREFETCH
#define STARLIGHT_REC_PREFETCH 3
#endif
constexpr int kRecPrefetch = STARLIGHT_REC_PREFETCH;

__device__ __forceinline__ int gdn_opaque_zero() {
    int z;
    asm volatile("v_mov_b32 %0, 0" : "=v"(z));
    return z;
}

__device__ __forceinline__ float4 gdn_lds_f4(const float* base, int idx, int z) {
    return *reinterpret_cast<const float4*>(base + idx + z);
}

__global__ __launch_bounds__(128) void gdn_replay_record_fused_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float scale, const float* __restrict__ states,
    const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slots, std::uint16_t* __restrict__ key_record,
    std::uint16_t* __restrict__ value_record, float* __restrict__ gate_record,
    std::uint16_t* __restrict__ out, int width, int batch_count) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int dv    = static_cast<int>(threadIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (hv >= kVHeads || dv >= kStateDim || batch >= batch_count) { return; }

    const int qh   = hv / kGroup;
    const int lane = dv & 31;
    const int wave = dv >> 5;
    const int valid_raw = valid_columns == nullptr ? width : valid_columns[batch];
    const int nvalid    = valid_raw < 0 ? 0 : (valid_raw < width ? valid_raw : width);

    __shared__ float s_q[(kRecMaxWidth + 1) * kStateDim];
    __shared__ float s_k[(kRecMaxWidth + 1) * kStateDim];
    __shared__ float s_v[kRecMaxWidth * kStateDim];
    __shared__ float s_alpha[kRecMaxWidth];
    __shared__ float s_beta[kRecMaxWidth];
    const int z  = gdn_opaque_zero();
    const int z2 = gdn_opaque_zero();

    constexpr int kChunksPerToken = 3 * (kStateDim / 8);
    constexpr int kStageLoads     = (kRecMaxWidth * kChunksPerToken + kStateDim - 1) / kStateDim;
    const int total_chunks        = nvalid * kChunksPerToken;
    uint4 stage[kStageLoads];
#pragma unroll
    for (int j = 0; j < kStageLoads; ++j) {
        const int ci = dv + kStateDim * j;
        stage[j] = make_uint4(0u, 0u, 0u, 0u);
        if (ci < total_chunks) {
            const int t  = ci / kChunksPerToken;
            const int r  = ci - t * kChunksPerToken;
            const int a  = r / (kStateDim / 8);
            const int e0 = (r % (kStateDim / 8)) * 8;
            const std::uint16_t* src =
                a == 0 ? k + gdn_qk_index(e0, qh, t, width, batch)
                       : (a == 1 ? q + gdn_qk_index(e0, qh, t, width, batch)
                                 : v + gdn_v_index(e0, hv, t, width, batch));
            stage[j] = *reinterpret_cast<const uint4*>(src);
        }
    }
    float tok_g = 0.0f;
    float tok_b = 0.0f;
    const std::int64_t gate_idx = static_cast<std::int64_t>(hv) +
                                  static_cast<std::int64_t>(kVHeads) *
                                      (static_cast<std::int64_t>(lane) +
                                       static_cast<std::int64_t>(width) * batch);
    const bool gate_lane = (wave == 0) && (lane < nvalid);
    if (gate_lane) { tok_g = g[gate_idx]; tok_b = beta[gate_idx]; }

    constexpr std::int64_t kHeadState = static_cast<std::int64_t>(kStateDim) * kStateDim;
    constexpr std::int64_t kSlotState = kHeadState * kVHeads;
    const float4* state_row = reinterpret_cast<const float4*>(
        states + static_cast<std::int64_t>(initial_slots[batch]) * kSlotState +
        static_cast<std::int64_t>(hv) * kHeadState + static_cast<std::int64_t>(dv) * kStateDim);
    float row[kStateDim];
#pragma unroll
    for (int i = 0; i < kStateDim / 4; ++i) {
        const float4 f = state_row[i];
        row[i * 4 + 0] = f.x; row[i * 4 + 1] = f.y; row[i * 4 + 2] = f.z; row[i * 4 + 3] = f.w;
    }

#pragma unroll
    for (int j = 0; j < kStageLoads; ++j) {
        const int ci = dv + kStateDim * j;
        if (ci < total_chunks) {
            const int t  = ci / kChunksPerToken;
            const int r  = ci - t * kChunksPerToken;
            const int a  = r / (kStateDim / 8);
            const int e0 = (r % (kStateDim / 8)) * 8;
            const uint4 w = stage[j];
            if (a == 0 && (hv % kGroup) == 0) {
                *reinterpret_cast<uint4*>(key_record + gdn_qk_index(e0, qh, t, width, batch)) = w;
            }
            if (a == 2) {
                *reinterpret_cast<uint4*>(value_record + gdn_v_index(e0, hv, t, width, batch)) = w;
            }
            float* dst = (a == 0 ? s_k : (a == 1 ? s_q : s_v)) + t * kStateDim + e0;
            *reinterpret_cast<float4*>(dst) =
                make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000U),
                            __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000U));
            *reinterpret_cast<float4*>(dst + 4) =
                make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000U),
                            __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000U));
        }
    }
    if (gate_lane) {
        gate_record[2 * gate_idx]     = tok_g;
        gate_record[2 * gate_idx + 1] = tok_b;
        s_alpha[lane] = expf(tok_g);
        s_beta[lane]  = tok_b;
    }
    __syncthreads();

#pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        const int ta = wave + 8 * pair;
        const int tb = ta + 4;
        if (ta < nvalid) {
            float qa = 0.0f, ka = 0.0f, qbb = 0.0f, kbb = 0.0f;
            const float* qpa = s_q + ta * kStateDim;
            const float* kpa = s_k + ta * kStateDim;
            const float* qpb = s_q + tb * kStateDim;
            const float* kpb = s_k + tb * kStateDim;
#pragma unroll 4
            for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
                const float4 qa4 = gdn_lds_f4(qpa, c4 * 4, z);
                const float4 ka4 = gdn_lds_f4(kpa, c4 * 4, z);
                const float4 qb4 = gdn_lds_f4(qpb, c4 * 4, z);
                const float4 kb4 = gdn_lds_f4(kpb, c4 * 4, z);
                qa = fmaf(qa4.x, qa4.x, qa); ka = fmaf(ka4.x, ka4.x, ka);
                qbb = fmaf(qb4.x, qb4.x, qbb); kbb = fmaf(kb4.x, kb4.x, kbb);
                qa = fmaf(qa4.y, qa4.y, qa); ka = fmaf(ka4.y, ka4.y, ka);
                qbb = fmaf(qb4.y, qb4.y, qbb); kbb = fmaf(kb4.y, kb4.y, kbb);
                qa = fmaf(qa4.z, qa4.z, qa); ka = fmaf(ka4.z, ka4.z, ka);
                qbb = fmaf(qb4.z, qb4.z, qbb); kbb = fmaf(kb4.z, kb4.z, kbb);
                qa = fmaf(qa4.w, qa4.w, qa); ka = fmaf(ka4.w, ka4.w, ka);
                qbb = fmaf(qb4.w, qb4.w, qbb); kbb = fmaf(kb4.w, kb4.w, kbb);
            }
            const float q_inv_a = rsqrtf(qa + 1.0e-6f);
            const float k_inv_a = rsqrtf(ka + 1.0e-6f);
            const float q_inv_b = rsqrtf(qbb + 1.0e-6f);
            const float k_inv_b = rsqrtf(kbb + 1.0e-6f);
            {
                float4 kq = gdn_lds_f4(kpa, lane * 4, z);
                float4 qq = gdn_lds_f4(qpa, lane * 4, z);
                kq.x *= k_inv_a; kq.y *= k_inv_a; kq.z *= k_inv_a; kq.w *= k_inv_a;
                qq.x *= q_inv_a; qq.y *= q_inv_a; qq.z *= q_inv_a; qq.w *= q_inv_a;
                *reinterpret_cast<float4*>(s_k + ta * kStateDim + lane * 4) = kq;
                *reinterpret_cast<float4*>(s_q + ta * kStateDim + lane * 4) = qq;
            }
            if (tb < nvalid) {
                float4 kq = gdn_lds_f4(kpb, lane * 4, z);
                float4 qq = gdn_lds_f4(qpb, lane * 4, z);
                kq.x *= k_inv_b; kq.y *= k_inv_b; kq.z *= k_inv_b; kq.w *= k_inv_b;
                qq.x *= q_inv_b; qq.y *= q_inv_b; qq.z *= q_inv_b; qq.w *= q_inv_b;
                *reinterpret_cast<float4*>(s_k + tb * kStateDim + lane * 4) = kq;
                *reinterpret_cast<float4*>(s_q + tb * kStateDim + lane * 4) = qq;
            }
        }
    }
    __syncthreads();

    float partial = 0.0f;
    if (nvalid > 0) {
        float4 kr0[kRecPrefetch];
#pragma unroll
        for (int d = 0; d < kRecPrefetch; ++d) { kr0[d] = gdn_lds_f4(s_k, d * 4, z); }
#pragma unroll
        for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
            const float4 k4 = kr0[c4 % kRecPrefetch];
            if (c4 + kRecPrefetch < kStateDim / 4) {
                kr0[c4 % kRecPrefetch] = gdn_lds_f4(s_k, (c4 + kRecPrefetch) * 4, z);
            }
            partial = fmaf(row[c4 * 4 + 0], k4.x, partial);
            partial = fmaf(row[c4 * 4 + 1], k4.y, partial);
            partial = fmaf(row[c4 * 4 + 2], k4.z, partial);
            partial = fmaf(row[c4 * 4 + 3], k4.w, partial);
#if STARLIGHT_REC_SCHED_P0
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }

#pragma unroll 1
    for (int t = 0; t < nvalid; ++t) {
        const float alpha = s_alpha[t];
        const float b     = s_beta[t];
        const float vv    = s_v[t * kStateDim + dv];
        const float delta = b * (vv - alpha * partial);
        const float* kt = s_k + t * kStateDim;
        const float* qt = s_q + t * kStateDim;
        const float* kn = s_k + (t + 1) * kStateDim;
        float dot = 0.0f;
        float pn  = 0.0f;
        float4 kr[kRecPrefetch];
        float4 qr[kRecPrefetch];
        float4 nr[kRecPrefetch];
#pragma unroll
        for (int d = 0; d < kRecPrefetch; ++d) {
            kr[d] = gdn_lds_f4(kt, d * 4, z);
            qr[d] = gdn_lds_f4(qt, d * 4, z);
            nr[d] = gdn_lds_f4(kn, d * 4, z2);
        }
#pragma unroll
        for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
            const float4 k4 = kr[c4 % kRecPrefetch];
            const float4 q4 = qr[c4 % kRecPrefetch];
            const float4 n4 = nr[c4 % kRecPrefetch];
            if (c4 + kRecPrefetch < kStateDim / 4) {
                kr[c4 % kRecPrefetch] = gdn_lds_f4(kt, (c4 + kRecPrefetch) * 4, z);
                qr[c4 % kRecPrefetch] = gdn_lds_f4(qt, (c4 + kRecPrefetch) * 4, z);
                nr[c4 % kRecPrefetch] = gdn_lds_f4(kn, (c4 + kRecPrefetch) * 4, z2);
            }
            const float t0 = delta * k4.x;
            const float t1 = delta * k4.y;
            const float t2 = delta * k4.z;
            const float t3 = delta * k4.w;
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 0]) : "v"(alpha), "v"(t0));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 1]) : "v"(alpha), "v"(t1));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 2]) : "v"(alpha), "v"(t2));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 3]) : "v"(alpha), "v"(t3));
            dot = fmaf(row[c4 * 4 + 0], q4.x, dot); pn = fmaf(row[c4 * 4 + 0], n4.x, pn);
            dot = fmaf(row[c4 * 4 + 1], q4.y, dot); pn = fmaf(row[c4 * 4 + 1], n4.y, pn);
            dot = fmaf(row[c4 * 4 + 2], q4.z, dot); pn = fmaf(row[c4 * 4 + 2], n4.z, pn);
            dot = fmaf(row[c4 * 4 + 3], q4.w, dot); pn = fmaf(row[c4 * 4 + 3], n4.w, pn);
            asm volatile("" : "+v"(dot), "+v"(pn));
#if STARLIGHT_REC_SCHED
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        out[gdn_v_index(dv, hv, t, width, batch)] = float_to_bf16_rne(dot * scale);
        partial = pn;
    }

    for (int t = nvalid; t < width; ++t) {
        out[gdn_v_index(dv, hv, t, width, batch)] = float_to_bf16_rne(0.0f);
    }
}

struct FoldGeometry {
    int layers;
    int qk_heads;
    int value_heads;
    int conv_channels;
};

struct FoldRowsDevice {
    GdnReplayFoldRow row[8];
};

__global__ void gdn_replay_fold_state_kernel(const std::uint16_t* __restrict__ key_record,
                                             const std::uint16_t* __restrict__ value_record,
                                             const float* __restrict__ gate_record,
                                             float* __restrict__ recurrent, int record_capacity,
                                             int width, FoldRowsDevice rows, int active_rows,
                                             FoldGeometry geometry) {
    const int dq = static_cast<int>(threadIdx.x);
    const int hv = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (dq >= kStateDim || hv >= geometry.value_heads || batch >= active_rows) { return; }

    const int commit = rows.row[batch].commit_columns;
    if (commit <= 0) { return; }

    const int slot = rows.row[batch].linear_state_slot;
    const int qk_group = geometry.value_heads / geometry.qk_heads;
    const int qh = hv / qk_group;
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(geometry.value_heads) * kStateDim * kStateDim;
    float* state_base = recurrent + static_cast<std::int64_t>(slot) * slot_stride +
                        static_cast<std::int64_t>(hv) * kStateDim * kStateDim +
                        static_cast<std::int64_t>(dq) * kStateDim;

    float row[kStateDim];
    for (int c = 0; c < kStateDim; ++c) { row[c] = state_base[c]; }

    for (int token = 0; token < commit; ++token) {
        const std::int64_t column =
            static_cast<std::int64_t>(batch) * width + token;
        const std::uint16_t* key = key_record + (column * geometry.qk_heads + qh) * kStateDim;
        const std::uint16_t* value =
            value_record + (column * geometry.value_heads + hv) * kStateDim;
        const float* gate = gate_record + (column * geometry.value_heads + hv) * 2;
        const float alpha = expf(gate[0]);
        const float b     = gate[1];
        float k_normed[kStateDim];
        float k_ss = 0.0f;
        for (int c = 0; c < kStateDim; ++c) {
            k_normed[c] = bf16_to_float(key[c]);
            k_ss        = fmaf(k_normed[c], k_normed[c], k_ss);
        }
        const float k_inv = rsqrtf(k_ss + 1.0e-6f);
        for (int c = 0; c < kStateDim; ++c) { k_normed[c] *= k_inv; }
        float partial = 0.0f;
        for (int c = 0; c < kStateDim; ++c) { partial = fmaf(row[c], k_normed[c], partial); }
        const float delta = b * (bf16_to_float(value[dq]) - alpha * partial);
        for (int c = 0; c < kStateDim; ++c) {
            row[c] = fmaf(alpha, row[c], delta * k_normed[c]);
        }
    }
    for (int c = 0; c < kStateDim; ++c) { state_base[c] = row[c]; }
}


__device__ __forceinline__ void fold_state_lds_body(const std::uint16_t* __restrict__ key_record,
                                                    const std::uint16_t* __restrict__ value_record,
                                                    const float* __restrict__ gate_record,
                                                    float* __restrict__ recurrent, int width,
                                                    const FoldRowsDevice& rows, int active_rows,
                                                    const FoldGeometry& geometry) {
    const int dq = static_cast<int>(threadIdx.x);
    const int hv = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (dq >= kStateDim || hv >= geometry.value_heads || batch >= active_rows) { return; }

    const int commit = rows.row[batch].commit_columns;
    if (commit <= 0) { return; }

    __shared__ float key_raw[kStateDim];

    const int slot = rows.row[batch].linear_state_slot;
    const int qk_group = geometry.value_heads / geometry.qk_heads;
    const int qh = hv / qk_group;
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(geometry.value_heads) * kStateDim * kStateDim;
    float* state_base = recurrent + static_cast<std::int64_t>(slot) * slot_stride +
                        static_cast<std::int64_t>(hv) * kStateDim * kStateDim +
                        static_cast<std::int64_t>(dq) * kStateDim;

    __shared__ float state_tile[kTileRows * kTilePitch];
    float* head_base = state_base - static_cast<std::int64_t>(dq) * kStateDim;
    float row[kStateDim];
    load_state_rows_via_lds(head_base, state_tile, row, dq);

    for (int token = 0; token < commit; ++token) {
        const std::int64_t column =
            static_cast<std::int64_t>(batch) * width + token;
        const std::uint16_t* key = key_record + (column * geometry.qk_heads + qh) * kStateDim;
        const std::uint16_t* value =
            value_record + (column * geometry.value_heads + hv) * kStateDim;
        const float* gate = gate_record + (column * geometry.value_heads + hv) * 2;
        const float alpha = expf(gate[0]);
        const float b     = gate[1];
        key_raw[dq] = bf16_to_float(key[dq]);
        __syncthreads();
        const int z_ss = gdn_opaque_zero();
        float k_ss = 0.0f;
#pragma unroll
        for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
            const float4 k4 = gdn_lds_f4(key_raw, c4 * 4, z_ss);
            k_ss = fmaf(k4.x, k4.x, k_ss);
            k_ss = fmaf(k4.y, k4.y, k_ss);
            k_ss = fmaf(k4.z, k4.z, k_ss);
            k_ss = fmaf(k4.w, k4.w, k_ss);
            __builtin_amdgcn_sched_barrier(0);
        }
        const float k_inv = rsqrtf(k_ss + 1.0e-6f);
        const int z_part = gdn_opaque_zero();
        float partial = 0.0f;
#pragma unroll
        for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
            const float4 k4 = gdn_lds_f4(key_raw, c4 * 4, z_part);
            partial = fmaf(row[c4 * 4 + 0], k4.x * k_inv, partial);
            partial = fmaf(row[c4 * 4 + 1], k4.y * k_inv, partial);
            partial = fmaf(row[c4 * 4 + 2], k4.z * k_inv, partial);
            partial = fmaf(row[c4 * 4 + 3], k4.w * k_inv, partial);
            __builtin_amdgcn_sched_barrier(0);
        }
        const float delta = b * (bf16_to_float(value[dq]) - alpha * partial);
        const int z_upd = gdn_opaque_zero();
#pragma unroll
        for (int c4 = 0; c4 < kStateDim / 4; ++c4) {
            const float4 k4 = gdn_lds_f4(key_raw, c4 * 4, z_upd);
            const float t0 = delta * (k4.x * k_inv);
            const float t1 = delta * (k4.y * k_inv);
            const float t2 = delta * (k4.z * k_inv);
            const float t3 = delta * (k4.w * k_inv);
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 0]) : "v"(alpha), "v"(t0));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 1]) : "v"(alpha), "v"(t1));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 2]) : "v"(alpha), "v"(t2));
            asm volatile("v_fma_f32 %0, %1, %0, %2" : "+v"(row[c4 * 4 + 3]) : "v"(alpha), "v"(t3));
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }
    store_state_rows_via_lds(head_base, state_tile, row, dq);
}

__global__ __launch_bounds__(128) void gdn_replay_fold_state_lds_kernel(const std::uint16_t* __restrict__ key_record,
                                                 const std::uint16_t* __restrict__ value_record,
                                                 const float* __restrict__ gate_record,
                                                 float* __restrict__ recurrent, int record_capacity,
                                                 int width, FoldRowsDevice rows, int active_rows,
                                                 FoldGeometry geometry) {
    (void)record_capacity;
    fold_state_lds_body(key_record, value_record, gate_record, recurrent, width, rows, active_rows,
                        geometry);
}

constexpr int kFoldBatchMaxLayers = 48;

struct FoldLayerPtrs {
    float*         recurrent[kFoldBatchMaxLayers];
    std::uint16_t* conv[kFoldBatchMaxLayers];
};

struct FoldRecordStrides {
    std::int64_t key;
    std::int64_t value;
    std::int64_t gate;
    std::int64_t conv;
};

__global__ __launch_bounds__(128) void gdn_replay_fold_state_lds_batched_kernel(
    const std::uint16_t* __restrict__ key_record, const std::uint16_t* __restrict__ value_record,
    const float* __restrict__ gate_record, FoldLayerPtrs layers, FoldRecordStrides strides,
    int width, FoldRowsDevice rows, int active_rows, FoldGeometry geometry) {
    const std::int64_t layer = static_cast<std::int64_t>(blockIdx.z);
    fold_state_lds_body(key_record + layer * strides.key, value_record + layer * strides.value,
                        gate_record + layer * strides.gate, layers.recurrent[blockIdx.z], width,
                        rows, active_rows, geometry);
}

inline bool gdn_replay_scalar_only() {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_REPLAY_SCALAR");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

__device__ __forceinline__ void fold_conv_body(const std::uint16_t* __restrict__ conv_record,
                                               std::uint16_t* __restrict__ conv_state, int width,
                                               const FoldRowsDevice& rows, int active_rows,
                                               const FoldGeometry& geometry) {
    const int channel = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                        static_cast<int>(threadIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (channel >= geometry.conv_channels || batch >= active_rows) { return; }

    const int commit = rows.row[batch].commit_columns;
    if (commit <= 0) { return; }

    const int slot = rows.row[batch].linear_state_slot;
    std::uint16_t* history = conv_state +
                             static_cast<std::int64_t>(slot) * 3LL * geometry.conv_channels +
                             channel;
    const std::uint16_t* record =
        conv_record + static_cast<std::int64_t>(batch) * width * geometry.conv_channels + channel;

    std::uint16_t h0;
    std::uint16_t h1;
    std::uint16_t h2;
    if (commit == 1) {
        h0 = history[geometry.conv_channels];
        h1 = history[2LL * geometry.conv_channels];
        h2 = record[0];
    } else if (commit == 2) {
        h0 = history[2LL * geometry.conv_channels];
        h1 = record[0];
        h2 = record[geometry.conv_channels];
    } else {
        h0 = record[static_cast<std::int64_t>(commit - 3) * geometry.conv_channels];
        h1 = record[static_cast<std::int64_t>(commit - 2) * geometry.conv_channels];
        h2 = record[static_cast<std::int64_t>(commit - 1) * geometry.conv_channels];
    }
    history[0] = h0;
    history[geometry.conv_channels] = h1;
    history[2LL * geometry.conv_channels] = h2;
}

__global__ void gdn_replay_fold_conv_kernel(const std::uint16_t* __restrict__ conv_record,
                                            std::uint16_t* __restrict__ conv_state, int width,
                                            FoldRowsDevice rows, int active_rows,
                                            FoldGeometry geometry) {
    fold_conv_body(conv_record, conv_state, width, rows, active_rows, geometry);
}

__global__ void gdn_replay_fold_conv_batched_kernel(const std::uint16_t* __restrict__ conv_record,
                                                    FoldLayerPtrs layers, FoldRecordStrides strides,
                                                    int width, FoldRowsDevice rows, int active_rows,
                                                    FoldGeometry geometry) {
    const std::int64_t layer = static_cast<std::int64_t>(blockIdx.z);
    fold_conv_body(conv_record + layer * strides.conv, layers.conv[blockIdx.z], width, rows,
                   active_rows, geometry);
}

FoldGeometry checked_geometry(const GdnReplayRecords& records,
                              LinearAttentionStateAllLayersView states) {
    const auto& spec = records.spec;
    const bool qwen27 = spec.layers == 48 && spec.qk_heads == 16 && spec.value_heads == 48 &&
                        spec.conv_channels == 10240;
    const bool qwen35 = spec.layers == 30 && spec.qk_heads == 16 && spec.value_heads == 32 &&
                        spec.conv_channels == 8192;
    if ((!qwen27 && !qwen35) || spec.width <= 0 || spec.width > 16 ||
        spec.record_capacity <= 0 || spec.record_capacity > 8 || spec.key_dim != kStateDim ||
        spec.value_dim != kStateDim) {
        throw std::invalid_argument("HIP gdn_replay_fold: unsupported record geometry");
    }
    if (states.spec.layers != static_cast<std::uint32_t>(spec.layers) ||
        states.spec.conv_channels != spec.conv_channels || states.spec.conv_width != 3 ||
        states.spec.value_heads != spec.value_heads || states.spec.value_head_dim != kStateDim ||
        states.spec.key_head_dim != kStateDim || states.spec.slot_count <= 0) {
        throw std::invalid_argument("HIP gdn_replay_fold: state geometry does not match records");
    }
    return {spec.layers, spec.qk_heads, spec.value_heads, spec.conv_channels};
}

inline bool fold_batched_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_FOLD_BATCHED");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

struct FoldBatchPlan {
    FoldLayerPtrs ptrs{};
    FoldRecordStrides strides{};
};

struct FoldBatchCacheEntry {
    bool filled   = false;
    bool eligible = false;
    int device    = -1;
    int layers    = 0;
    const void* key_base   = nullptr;
    const void* value_base = nullptr;
    const void* gate_base  = nullptr;
    const void* conv_base  = nullptr;
    FoldBatchPlan plan{};
};

inline const FoldBatchPlan* fold_batch_plan(const GdnReplayRecords& records,
                                            const LinearAttentionStatePool& pool,
                                            std::int32_t layers, int current_device,
                                            int active_rows) {
    if (layers <= 0 || layers > kFoldBatchMaxLayers || gdn_replay_scalar_only() ||
        layers > records.spec.layers ||
        static_cast<std::size_t>(layers) > pool.recurrent.size() ||
        static_cast<std::size_t>(layers) > pool.conv.size()) {
        return nullptr;
    }
    static thread_local FoldBatchCacheEntry cache;
    FoldLayerPtrs probe{};
    for (std::int32_t l = 0; l < layers; ++l) {
        probe.recurrent[l] = static_cast<float*>(pool.recurrent[static_cast<std::size_t>(l)].data);
        probe.conv[l] = static_cast<std::uint16_t*>(pool.conv[static_cast<std::size_t>(l)].data);
    }
    if (cache.filled && cache.layers == layers && cache.device == current_device &&
        cache.key_base == records.key.data && cache.value_base == records.value.data &&
        cache.gate_base == records.gate.data && cache.conv_base == records.conv.data &&
        std::memcmp(&cache.plan.ptrs, &probe, sizeof(probe)) == 0) {
        return cache.eligible ? &cache.plan : nullptr;
    }

    FoldBatchCacheEntry fresh;
    fresh.filled     = true;
    fresh.device     = current_device;
    fresh.layers     = layers;
    fresh.key_base   = records.key.data;
    fresh.value_base = records.value.data;
    fresh.gate_base  = records.gate.data;
    fresh.conv_base  = records.conv.data;
    fresh.plan.ptrs  = probe;
    bool ok = true;
    for (std::int32_t l = 0; l < layers && ok; ++l) {
        const auto rec_addr = reinterpret_cast<std::uintptr_t>(probe.recurrent[l]);
        if (probe.recurrent[l] == nullptr || probe.conv[l] == nullptr || (rec_addr % 16) != 0) {
            ok = false;
            break;
        }
        const int layer_device = gpu_pointer_device(probe.recurrent[l]);
        if (layer_device >= 0 && current_device >= 0 && layer_device != current_device) { ok = false; }
    }
    if (ok) {
        const auto& spec = records.spec;
        const std::int64_t cap = spec.record_capacity;
        const std::int64_t w   = spec.width;
        fresh.plan.strides.key   = cap * w * spec.qk_heads * spec.key_dim;
        fresh.plan.strides.value = cap * w * spec.value_heads * spec.value_dim;
        fresh.plan.strides.gate  = cap * w * spec.value_heads * 2;
        fresh.plan.strides.conv  = cap * w * spec.conv_channels;
        for (const std::int32_t l : {std::int32_t{1}, layers - 1}) {
            if (l <= 0 || l >= layers) { continue; }
            const GdnReplayRecordLayer lr = records.layer(l, active_rows);
            ok = ok &&
                 static_cast<const std::uint16_t*>(lr.key.data) ==
                     static_cast<const std::uint16_t*>(records.key.data) + l * fresh.plan.strides.key &&
                 static_cast<const std::uint16_t*>(lr.value.data) ==
                     static_cast<const std::uint16_t*>(records.value.data) + l * fresh.plan.strides.value &&
                 static_cast<const float*>(lr.gate.data) ==
                     static_cast<const float*>(records.gate.data) + l * fresh.plan.strides.gate &&
                 static_cast<const std::uint16_t*>(lr.conv.data) ==
                     static_cast<const std::uint16_t*>(records.conv.data) + l * fresh.plan.strides.conv;
        }
    }
    fresh.eligible = ok;
    cache = fresh;
    return cache.eligible ? &cache.plan : nullptr;
}

}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   GpuStream stream) {
    const int width = q.ne[2];
    const int batch = q.ne[3];
    const float expected = 1.0f / std::sqrt(128.0f);
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || g.dtype != DType::FP32 || beta.dtype != DType::FP32 ||
        ssm_states.dtype != DType::FP32 || initial_state_slots.dtype != DType::I32 ||
        key_record.dtype != DType::BF16 || value_record.dtype != DType::BF16 ||
        gate_record.dtype != DType::FP32) {
        throw std::invalid_argument("HIP GDN replay-record dtype mismatch");
    }
    if (q.ne[0] != kStateDim || q.ne[1] != kQkHeads || width < 2 || width > 16 || batch < 1 ||
        batch > 8 || k.ne[0] != kStateDim || k.ne[1] != kQkHeads || k.ne[2] != width ||
        k.ne[3] != batch || v.ne[0] != kStateDim || v.ne[1] != kVHeads || v.ne[2] != width ||
        v.ne[3] != batch || out.ne[0] != kStateDim || out.ne[1] != kVHeads || out.ne[2] != width ||
        out.ne[3] != batch || g.ne[0] != kVHeads || g.ne[1] != width || g.ne[2] != batch ||
        beta.ne[0] != kVHeads || beta.ne[1] != width || beta.ne[2] != batch ||
        key_record.ne[0] != kStateDim || key_record.ne[1] != kQkHeads ||
        key_record.ne[2] != width || key_record.ne[3] != batch || value_record.ne[0] != kStateDim ||
        value_record.ne[1] != kVHeads || value_record.ne[2] != width ||
        value_record.ne[3] != batch || gate_record.ne[0] != 2 || gate_record.ne[1] != kVHeads ||
        gate_record.ne[2] != width || gate_record.ne[3] != batch ||
        ssm_states.ne[0] != kStateDim || ssm_states.ne[1] != kStateDim ||
        ssm_states.ne[2] != kVHeads || ssm_states.ne[3] <= 0 ||
        initial_state_slots.ne[0] != batch) {
        throw std::invalid_argument("HIP GDN replay-record requires Qwen27 T=2..16 B=1..8");
    }
    if (!std::isfinite(scale) || std::abs(scale - expected) > 1.0e-6f) {
        throw std::invalid_argument("HIP GDN replay-record requires scale=1/sqrt(128)");
    }
    if (valid_columns.data != nullptr &&
        (valid_columns.dtype != DType::I32 || valid_columns.ne[0] != batch)) {
        throw std::invalid_argument("HIP GDN replay-record valid_columns must be empty or I32[B]");
    }

    auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) % 16) == 0; };
    const bool fused = !gdn_replay_scalar_only() && aligned16(ssm_states.data) &&
                       aligned16(q.data) && aligned16(k.data) && aligned16(v.data) &&
                       aligned16(key_record.data) && aligned16(value_record.data);
    auto record_launch = [&](auto kernel_fn) {
        hipLaunchKernelGGL(kernel_fn, dim3(static_cast<unsigned>(kVHeads),
                                           static_cast<unsigned>(batch)),
                           dim3(kStateDim), 0, stream, static_cast<const std::uint16_t*>(q.data),
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                           scale, static_cast<const float*>(ssm_states.data),
                           valid_columns.data == nullptr
                               ? nullptr
                               : static_cast<const std::int32_t*>(valid_columns.data),
                           static_cast<const std::int32_t*>(initial_state_slots.data),
                           static_cast<std::uint16_t*>(key_record.data),
                           static_cast<std::uint16_t*>(value_record.data),
                           static_cast<float*>(gate_record.data),
                           static_cast<std::uint16_t*>(out.data), width, batch);
    };
    if (fused) { record_launch(gdn_replay_record_fused_kernel); }
    else { record_launch(gdn_replay_record_kernel); }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, GpuStream stream) {
    LinearAttentionStatePool dummy;
    dummy.spec = states.spec;
    dummy.conv.push_back(states.conv_layer0);
    dummy.recurrent.push_back(states.recurrent_layer0);
    gdn_replay_fold(records, dummy, rows, stream);
}

void gdn_replay_fold(const GdnReplayRecords& records, const LinearAttentionStatePool& pool,
                     std::span<const GdnReplayFoldRow> rows, GpuStream stream) {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records.spec.record_capacity)) {
        throw std::invalid_argument("HIP gdn_replay_fold: active row count is out of range");
    }
    const FoldGeometry geometry{records.spec.layers, records.spec.qk_heads, records.spec.value_heads,
                                records.spec.conv_channels};
    if ((geometry.layers != 48 && geometry.layers != 30) || geometry.qk_heads != 16 ||
        (geometry.value_heads != 48 && geometry.value_heads != 32)) {
        throw std::invalid_argument("HIP gdn_replay_fold: unsupported record geometry");
    }
    FoldRowsDevice device_rows{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].linear_state_slot < 0 ||
            rows[i].linear_state_slot >= pool.spec.slot_count ||
            rows[i].commit_columns < 0 || rows[i].commit_columns > records.spec.width) {
            throw std::invalid_argument("HIP gdn_replay_fold: row is out of range");
        }
        device_rows.row[i] = rows[i];
    }

    const int current = gpu_current_device();
    const int active_rows = static_cast<int>(rows.size());
    const int width = records.spec.width;
    constexpr int kBlock = 256;
    const int conv_blocks = (geometry.conv_channels + kBlock - 1) / kBlock;
    const std::int32_t layers =
        pool.layer_count() > 0 ? static_cast<std::int32_t>(pool.layer_count()) : geometry.layers;

    const bool batched_on = fold_batched_enabled();
    const FoldBatchPlan* plan =
        batched_on ? fold_batch_plan(records, pool, layers, current, active_rows) : nullptr;
    {
        static std::atomic<int> announced{0};
        const int bit = !batched_on ? 4 : (plan != nullptr ? 1 : 2);
        if ((announced.load(std::memory_order_relaxed) & bit) == 0 &&
            (announced.fetch_or(bit) & bit) == 0) {
            if (bit == 1) {
                std::fprintf(stderr,
                             "[gdn-fold] layer-batched fold active: layers=%d value_heads=%d "
                             "(rollback STARLIGHT_HIP_GDN_FOLD_BATCHED=0)\n",
                             static_cast<int>(layers), geometry.value_heads);
            } else if (bit == 2) {
                std::fprintf(stderr,
                             "[gdn-fold] layer-batched fold NOT eligible (state alignment / foreign "
                             "device / record layout / scalar env): per-layer launches\n");
            } else {
                std::fprintf(stderr,
                             "[gdn-fold] layer-batched fold disabled (STARLIGHT_HIP_GDN_FOLD_BATCHED=0): "
                             "per-layer launches\n");
            }
        }
    }
    if (plan != nullptr) {
        hipLaunchKernelGGL(gdn_replay_fold_state_lds_batched_kernel,
                           dim3(static_cast<unsigned>(geometry.value_heads),
                                static_cast<unsigned>(active_rows), static_cast<unsigned>(layers)),
                           dim3(kStateDim), 0, stream,
                           static_cast<const std::uint16_t*>(records.key.data),
                           static_cast<const std::uint16_t*>(records.value.data),
                           static_cast<const float*>(records.gate.data), plan->ptrs, plan->strides,
                           width, device_rows, active_rows, geometry);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL(gdn_replay_fold_conv_batched_kernel,
                           dim3(static_cast<unsigned>(conv_blocks), static_cast<unsigned>(active_rows),
                                static_cast<unsigned>(layers)),
                           dim3(kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(records.conv.data), plan->ptrs,
                           plan->strides, width, device_rows, active_rows, geometry);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    for (std::int32_t layer = 0; layer < layers; ++layer) {
        if (layer >= static_cast<std::int32_t>(pool.recurrent.size())) { break; }
        const int layer_device = gpu_pointer_device(pool.recurrent[static_cast<std::size_t>(layer)].data);
        if (layer_device >= 0 && current >= 0 && layer_device != current) { continue; }
        GdnReplayRecordLayer layer_records = records.layer(layer, active_rows);
        const bool fold_lds =
            !gdn_replay_scalar_only() &&
            (reinterpret_cast<std::uintptr_t>(pool.recurrent[static_cast<std::size_t>(layer)].data) % 16) == 0;
        auto fold_launch = [&](auto kernel_fn) {
        hipLaunchKernelGGL(kernel_fn,
                           dim3(static_cast<unsigned>(geometry.value_heads),
                                static_cast<unsigned>(active_rows)),
                           dim3(kStateDim), 0, stream,
                           static_cast<const std::uint16_t*>(layer_records.key.data),
                           static_cast<const std::uint16_t*>(layer_records.value.data),
                           static_cast<const float*>(layer_records.gate.data),
                           static_cast<float*>(pool.recurrent[static_cast<std::size_t>(layer)].data),
                           records.spec.record_capacity, width, device_rows, active_rows, geometry);
        };
        if (fold_lds) { fold_launch(gdn_replay_fold_state_lds_kernel); }
        else { fold_launch(gdn_replay_fold_state_kernel); }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL(gdn_replay_fold_conv_kernel,
                           dim3(static_cast<unsigned>(conv_blocks),
                                static_cast<unsigned>(active_rows)),
                           dim3(kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(layer_records.conv.data),
                           static_cast<std::uint16_t*>(pool.conv[static_cast<std::size_t>(layer)].data),
                           width, device_rows, active_rows, geometry);
        STARLIGHT_GPU_CHECK(hipGetLastError());
    }
}

}
