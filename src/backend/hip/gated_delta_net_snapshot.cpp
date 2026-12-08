#include "starlight/ops/gated_delta_net.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops {
namespace {

constexpr int D = 128;
constexpr int QH = 16;
constexpr int VH = 48;
constexpr int RATIO = VH / QH;

__device__ __forceinline__
float bf16_to_f32(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t f32_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ std::int64_t gdn_qk_index(int d, int qh, int token, int width) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(D) *
               (static_cast<std::int64_t>(qh) + static_cast<std::int64_t>(QH) * token);
}

__device__ __forceinline__ std::int64_t gdn_v_index(int d, int hv, int token, int width) {
    (void)width;
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(D) *
               (static_cast<std::int64_t>(hv) + static_cast<std::int64_t>(VH) * token);
}

__launch_bounds__(128, 8) __global__ void gdn_snapshot_t1_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float scale, float* __restrict__ states,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ initial_slot,
    const std::int32_t* __restrict__ snapshot_slot, std::uint16_t* __restrict__ out) {
    const int hv = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(threadIdx.x);
    if (hv >= VH || dv >= D) { return; }

    const int qh = hv / RATIO;
    constexpr std::int64_t kHeadState = static_cast<std::int64_t>(D) * D;
    constexpr std::int64_t kSlotState = kHeadState * VH;
    const int valid                   = valid_columns == nullptr ? 1 : valid_columns[0];
    const std::int64_t src =
        static_cast<std::int64_t>(initial_slot[0]) * kSlotState +
        static_cast<std::int64_t>(hv) * kHeadState + static_cast<std::int64_t>(dv) * D;
    const std::int64_t dst =
        static_cast<std::int64_t>(snapshot_slot[0]) * kSlotState +
        static_cast<std::int64_t>(hv) * kHeadState + static_cast<std::int64_t>(dv) * D;

    if (valid <= 0) {
        out[gdn_v_index(dv, hv, 0, 1)] = f32_to_bf16_rne(0.0f);
        return;
    }

    __shared__ float q_n[D];
    __shared__ float k_n[D];
    __shared__ float q_inv_s;
    __shared__ float k_inv_s;

    for (int c = dv; c < D; c += D) {
        q_n[c] = bf16_to_f32(q[gdn_qk_index(c, qh, 0, 1)]);
        k_n[c] = bf16_to_f32(k[gdn_qk_index(c, qh, 0, 1)]);
    }
    __syncthreads();
    if (dv == 0) {
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (int c = 0; c < D; ++c) {
            q_ss = fmaf(q_n[c], q_n[c], q_ss);
            k_ss = fmaf(k_n[c], k_n[c], k_ss);
        }
        q_inv_s = rsqrtf(q_ss + 1.0e-6f);
        k_inv_s = rsqrtf(k_ss + 1.0e-6f);
    }
    __syncthreads();
    const float q_inv = q_inv_s;
    const float k_inv = k_inv_s;
    for (int c = dv; c < D; c += D) {
        q_n[c] *= q_inv;
        k_n[c] *= k_inv;
    }
    __syncthreads();

    const float alpha = expf(g[hv]);
    const float b     = beta[hv];
    const float vv    = bf16_to_f32(v[gdn_v_index(dv, hv, 0, 1)]);

    float partial = 0.0f;
    for (int c = 0; c < D; c += 4) {
        const float4 s = *reinterpret_cast<const float4*>(states + src + c);
        partial        = fmaf(s.x, k_n[c], partial);
        partial        = fmaf(s.y, k_n[c + 1], partial);
        partial        = fmaf(s.z, k_n[c + 2], partial);
        partial        = fmaf(s.w, k_n[c + 3], partial);
    }
    const float delta = b * (vv - alpha * partial);

    float dot = 0.0f;
    for (int c = 0; c < D; c += 4) {
        const float4 s = *reinterpret_cast<const float4*>(states + src + c);
        const float n0 = fmaf(alpha, s.x, delta * k_n[c]);
        const float n1 = fmaf(alpha, s.y, delta * k_n[c + 1]);
        const float n2 = fmaf(alpha, s.z, delta * k_n[c + 2]);
        const float n3 = fmaf(alpha, s.w, delta * k_n[c + 3]);
        *reinterpret_cast<float4*>(states + dst + c) = make_float4(n0, n1, n2, n3);
        dot                                          = fmaf(n0, q_n[c], dot);
        dot                                          = fmaf(n1, q_n[c + 1], dot);
        dot                                          = fmaf(n2, q_n[c + 2], dot);
        dot                                          = fmaf(n3, q_n[c + 3], dot);
    }
    out[gdn_v_index(dv, hv, 0, 1)] = f32_to_bf16_rne(dot * scale);
}

__device__ __forceinline__ float gdn_warp_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) { x += __shfl_xor(x, d, 32); }
    return x;
}

__device__ __forceinline__ void gdn_load_bf16x4(float (&out)[4], const std::uint16_t* base) {
    const uint2 bits = *reinterpret_cast<const uint2*>(base);
    out[0]           = bf16_to_f32(static_cast<std::uint16_t>(bits.x));
    out[1]           = bf16_to_f32(static_cast<std::uint16_t>(bits.x >> 16));
    out[2]           = bf16_to_f32(static_cast<std::uint16_t>(bits.y));
    out[3]           = bf16_to_f32(static_cast<std::uint16_t>(bits.y >> 16));
}

__launch_bounds__(128, 4) __global__ void gdn_snapshot_tiled_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float scale, float* __restrict__ states,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ initial_slot,
    const std::int32_t* __restrict__ snapshot_slot, std::uint16_t* __restrict__ out, int width) {
    constexpr int kWarps     = 4;
    constexpr int kDvPerWarp = 4;
    constexpr int kBlockDv   = kWarps * kDvPerWarp;
    constexpr int kQkPerLane = 4;
    const int hv             = static_cast<int>(blockIdx.x);
    const int tile           = static_cast<int>(blockIdx.y);
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    if (hv >= VH) { return; }

    const int qh      = hv / RATIO;
    const int dv_base = tile * kBlockDv + warp * kDvPerWarp;
    const int dqk     = lane * kQkPerLane;
    constexpr std::int64_t kHeadState = static_cast<std::int64_t>(D) * D;
    constexpr std::int64_t kSlotState = kHeadState * VH;
    const int valid                   = valid_columns == nullptr ? width : valid_columns[0];
    const std::int64_t src =
        static_cast<std::int64_t>(initial_slot[0]) * kSlotState +
        static_cast<std::int64_t>(hv) * kHeadState;

    float state[kDvPerWarp][kQkPerLane];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float4 s = *reinterpret_cast<const float4*>(states + src + (dv_base + r) * D + dqk);
        state[r][0]    = s.x;
        state[r][1]    = s.y;
        state[r][2]    = s.z;
        state[r][3]    = s.w;
    }

    for (int token = 0; token < width; ++token) {
        if (token >= valid) {
            if (lane < kDvPerWarp) {
                out[gdn_v_index(dv_base + lane, hv, token, width)] = f32_to_bf16_rne(0.0f);
            }
            continue;
        }

        float k_reg[kQkPerLane];
        float q_reg[kQkPerLane];
        gdn_load_bf16x4(k_reg, k + gdn_qk_index(dqk, qh, token, width));
        gdn_load_bf16x4(q_reg, q + gdn_qk_index(dqk, qh, token, width));
        float k_ss = 0.0f;
        float q_ss = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            k_ss = fmaf(k_reg[c], k_reg[c], k_ss);
            q_ss = fmaf(q_reg[c], q_reg[c], q_ss);
        }
        k_ss              = gdn_warp_sum(k_ss);
        q_ss              = gdn_warp_sum(q_ss);
        const float k_inv = rsqrtf(k_ss + 1.0e-6f);
        const float q_inv = rsqrtf(q_ss + 1.0e-6f);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            k_reg[c] *= k_inv;
            q_reg[c] *= q_inv;
        }

        const float alpha = expf(g[hv + VH * token]);
        const float b     = beta[hv + VH * token];
        float v_local     = 0.0f;
        if (lane < kDvPerWarp) {
            v_local = bf16_to_f32(v[gdn_v_index(dv_base + lane, hv, token, width)]);
        }

        float attn = 0.0f;
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial = fmaf(state[r][c], k_reg[c], partial); }
            partial           = gdn_warp_sum(partial);
            const float v_r   = __shfl(v_local, r, 32);
            const float delta = b * (v_r - alpha * partial);
            float dot         = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                const float next = fmaf(alpha, state[r][c], delta * k_reg[c]);
                state[r][c]      = next;
                dot              = fmaf(next, q_reg[c], dot);
            }
            dot = gdn_warp_sum(dot);
            if (lane == r) { attn = dot; }
        }

        if (lane < kDvPerWarp) {
            out[gdn_v_index(dv_base + lane, hv, token, width)] = f32_to_bf16_rne(attn * scale);
        }
        const std::int64_t dst =
            static_cast<std::int64_t>(snapshot_slot[0] + token) * kSlotState +
            static_cast<std::int64_t>(hv) * kHeadState;
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            *reinterpret_cast<float4*>(states + dst + (dv_base + r) * D + dqk) =
                make_float4(state[r][0], state[r][1], state[r][2], state[r][3]);
        }
    }
}

static void validate_snapshot_t1(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    bool normalize_qk,
    const Tensor& states,
    const Tensor& valid_columns,
    const Tensor& initial_slots,
    const Tensor& snapshot_slots,
    const Tensor& out)
{
    if (!normalize_qk)
        throw std::invalid_argument(
            "HIP GDN snapshot T=1 currently requires normalize_qk=true");

    const float expected =
        1.0f / std::sqrt(128.0f);

    if (!std::isfinite(scale) ||
        std::abs(scale-expected) > 1.0e-6f)
        throw std::invalid_argument(
            "HIP GDN snapshot requires scale=1/sqrt(128)");

    if (q.dtype != DType::BF16 ||
        k.dtype != DType::BF16 ||
        v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 ||
        g.dtype != DType::FP32 ||
        beta.dtype != DType::FP32 ||
        states.dtype != DType::FP32 ||
        initial_slots.dtype != DType::I32 ||
        snapshot_slots.dtype != DType::I32)
        throw std::invalid_argument(
            "HIP GDN snapshot dtype mismatch");

    const int width = q.ne[2];
    if (q.ne[0] != D || q.ne[1] != QH ||
        width < 1 || width > 16 || q.ne[3] != 1 ||
        k.ne[0] != D || k.ne[1] != QH ||
        k.ne[2] != width || k.ne[3] != 1 ||
        v.ne[0] != D || v.ne[1] != VH ||
        v.ne[2] != width || v.ne[3] != 1 ||
        out.ne[0] != D || out.ne[1] != VH ||
        out.ne[2] != width || out.ne[3] != 1 ||
        g.ne[0] != VH || g.ne[1] != width ||
        beta.ne[0] != VH || beta.ne[1] != width)
        throw std::invalid_argument(
            "HIP GDN snapshot requires Qwen27 B=1 W=1..16 geometry");

    if (states.ne[0] != D ||
        states.ne[1] != D ||
        states.ne[2] != VH ||
        states.ne[3] < width)
        throw std::invalid_argument(
            "HIP GDN snapshot requires at least W state slots");

    if (initial_slots.ne[0] != 1 ||
        snapshot_slots.ne[0] != 1)
        throw std::invalid_argument(
            "HIP GDN snapshot slot tensors must be [1]");

    if (valid_columns.data != nullptr) {
        if (valid_columns.dtype != DType::I32 ||
            valid_columns.ne[0] != 1)
            throw std::invalid_argument(
                "HIP GDN snapshot valid_columns must be empty or I32[1]");
    }
}

}

void gated_delta_net_snapshot(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    float scale,
    bool normalize_qk,
    Tensor& ssm_states,
    const Tensor& valid_columns,
    const Tensor& initial_state_slots,
    const Tensor& snapshot_base_slots,
    Tensor& out,
    GpuStream stream)
{
    validate_snapshot_t1(
        q,k,v,g,beta,
        scale,
        normalize_qk,
        ssm_states,
        valid_columns,
        initial_state_slots,
        snapshot_base_slots,
        out);

    if (q.ne[2] == 1) {
        hipLaunchKernelGGL(
            gdn_snapshot_t1_kernel, dim3(VH), dim3(128), 0, stream,
            static_cast<const std::uint16_t*>(q.data), static_cast<const std::uint16_t*>(k.data),
            static_cast<const std::uint16_t*>(v.data), static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data), scale, static_cast<float*>(ssm_states.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<std::uint16_t*>(out.data));
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    hipLaunchKernelGGL(
        gdn_snapshot_tiled_kernel, dim3(VH, D / 16), dim3(128), 0, stream,
        static_cast<const std::uint16_t*>(q.data), static_cast<const std::uint16_t*>(k.data),
        static_cast<const std::uint16_t*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), scale, static_cast<float*>(ssm_states.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<std::uint16_t*>(out.data), q.ne[2]);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
