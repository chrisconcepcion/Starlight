#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__ float bf16_to_f32(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }

template <int Channels, int QueryRows, int KeyRows, int ValueRows>
__global__ void gdn_projected_conv_snapshot_kernel(
    const std::uint16_t* __restrict__ projected, const std::uint16_t* __restrict__ conv_weight,
    std::uint16_t* __restrict__ state, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slots,
    const std::int32_t* __restrict__ snapshot_base_slots, std::uint16_t* __restrict__ query,
    std::uint16_t* __restrict__ key, std::uint16_t* __restrict__ value, std::int32_t width) {
    static_assert(Channels == QueryRows + KeyRows + ValueRows);
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
        static_cast<std::int32_t>(threadIdx.x);
    if (row >= Channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);

    std::int32_t valid = valid_columns == nullptr ? width : valid_columns[batch];
    valid              = valid < 0 ? 0 : (valid > width ? width : valid);

    constexpr std::int64_t slot_stride = static_cast<std::int64_t>(Channels) * 3;
    const std::int64_t initial_base =
        static_cast<std::int64_t>(initial_slots[batch]) * slot_stride;

    float s0       = bf16_to_f32(state[initial_base + row]);
    float s1       = bf16_to_f32(state[initial_base + Channels + row]);
    float s2       = bf16_to_f32(state[initial_base + 2LL * Channels + row]);
    const float w0 = bf16_to_f32(conv_weight[row]);
    const float w1 = bf16_to_f32(conv_weight[Channels + row]);
    const float w2 = bf16_to_f32(conv_weight[2LL * Channels + row]);
    const float w3 = bf16_to_f32(conv_weight[3LL * Channels + row]);

    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        if (token >= valid) {
            if (row < QueryRows) {
                query[column * QueryRows + row] = f32_to_bf16(0.0F);
            } else if (row < QueryRows + KeyRows) {
                key[column * KeyRows + row - QueryRows] = f32_to_bf16(0.0F);
            } else {
                value[column * ValueRows + row - QueryRows - KeyRows] = f32_to_bf16(0.0F);
            }
            continue;
        }

        const float p = bf16_to_f32(projected[column * Channels + row]);
        float conv    = fmaf(w0, s0, 0.0F);
        conv          = fmaf(w1, s1, conv);
        conv          = fmaf(w2, s2, conv);
        conv          = fmaf(w3, p, conv);
        const std::uint16_t output = f32_to_bf16(silu(conv));
        if (row < QueryRows) {
            query[column * QueryRows + row] = output;
        } else if (row < QueryRows + KeyRows) {
            key[column * KeyRows + row - QueryRows] = output;
        } else {
            value[column * ValueRows + row - QueryRows - KeyRows] = output;
        }

        const std::int64_t snapshot_base =
            static_cast<std::int64_t>(snapshot_base_slots[batch] + token) * slot_stride;
        state[snapshot_base + row]                  = f32_to_bf16(s1);
        state[snapshot_base + Channels + row]       = f32_to_bf16(s2);
        state[snapshot_base + 2LL * Channels + row] = f32_to_bf16(p);

        s0 = s1;
        s1 = s2;
        s2 = p;
    }
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows>
void launch_snapshot(const Tensor& projected, const Tensor& conv_weight, Tensor& conv_states,
                     const Tensor& valid_columns, const Tensor& initial_state_slots,
                     const Tensor& snapshot_base_slots, Tensor& query, Tensor& key, Tensor& value,
                     GpuStream stream) {
    constexpr int kBlock = 256;
    const std::int32_t width = projected.ne[1];
    const std::int32_t batch = projected.ne[2];
    const dim3 grid((Channels + kBlock - 1) / kBlock, static_cast<unsigned>(batch));
    hipLaunchKernelGGL((gdn_projected_conv_snapshot_kernel<Channels, QueryRows, KeyRows, ValueRows>),
                       grid, dim3(kBlock), 0, stream,
                       static_cast<const std::uint16_t*>(projected.data),
                       static_cast<const std::uint16_t*>(conv_weight.data),
                       static_cast<std::uint16_t*>(conv_states.data),
                       valid_columns.data == nullptr
                           ? nullptr
                           : static_cast<const std::int32_t*>(valid_columns.data),
                       static_cast<const std::int32_t*>(initial_state_slots.data),
                       static_cast<const std::int32_t*>(snapshot_base_slots.data),
                       static_cast<std::uint16_t*>(query.data),
                       static_cast<std::uint16_t*>(key.data),
                       static_cast<std::uint16_t*>(value.data), width);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows>
__global__ void gdn_projected_conv_record_kernel(
    const std::uint16_t* __restrict__ conv_record,
    const std::uint16_t* __restrict__ conv_weight, const std::uint16_t* __restrict__ state,
    const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slots, std::uint16_t* __restrict__ query,
    std::uint16_t* __restrict__ key, std::uint16_t* __restrict__ value, std::int32_t width) {
    static_assert(Channels == QueryRows + KeyRows + ValueRows);
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
        static_cast<std::int32_t>(threadIdx.x);
    if (row >= Channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);

    std::int32_t valid = valid_columns == nullptr ? width : valid_columns[batch];
    valid              = valid < 0 ? 0 : (valid > width ? width : valid);

    constexpr std::int64_t slot_stride = static_cast<std::int64_t>(Channels) * 3;
    const std::int64_t initial_base =
        static_cast<std::int64_t>(initial_slots[batch]) * slot_stride;

    float s0       = bf16_to_f32(state[initial_base + row]);
    float s1       = bf16_to_f32(state[initial_base + Channels + row]);
    float s2       = bf16_to_f32(state[initial_base + 2LL * Channels + row]);
    const float w0 = bf16_to_f32(conv_weight[row]);
    const float w1 = bf16_to_f32(conv_weight[Channels + row]);
    const float w2 = bf16_to_f32(conv_weight[2LL * Channels + row]);
    const float w3 = bf16_to_f32(conv_weight[3LL * Channels + row]);

    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        if (token >= valid) {
            if (row < QueryRows) {
                query[column * QueryRows + row] = f32_to_bf16(0.0F);
            } else if (row < QueryRows + KeyRows) {
                key[column * KeyRows + row - QueryRows] = f32_to_bf16(0.0F);
            } else {
                value[column * ValueRows + row - QueryRows - KeyRows] = f32_to_bf16(0.0F);
            }
            continue;
        }

        const float p = bf16_to_f32(conv_record[column * Channels + row]);
        float conv    = fmaf(w0, s0, 0.0F);
        conv          = fmaf(w1, s1, conv);
        conv          = fmaf(w2, s2, conv);
        conv          = fmaf(w3, p, conv);
        const std::uint16_t output = f32_to_bf16(silu(conv));
        if (row < QueryRows) {
            query[column * QueryRows + row] = output;
        } else if (row < QueryRows + KeyRows) {
            key[column * KeyRows + row - QueryRows] = output;
        } else {
            value[column * ValueRows + row - QueryRows - KeyRows] = output;
        }

        s0 = s1;
        s1 = s2;
        s2 = p;
    }
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows>
void launch_record(const Tensor& conv_record, const Tensor& conv_weight, const Tensor& conv_states,
                   const Tensor& valid_columns, const Tensor& initial_state_slots, Tensor& query,
                   Tensor& key, Tensor& value, GpuStream stream) {
    constexpr int kBlock = 256;
    const std::int32_t width = conv_record.ne[1];
    const std::int32_t batch = conv_record.ne[2];
    const dim3 grid((Channels + kBlock - 1) / kBlock, static_cast<unsigned>(batch));
    hipLaunchKernelGGL((gdn_projected_conv_record_kernel<Channels, QueryRows, KeyRows, ValueRows>),
                       grid, dim3(kBlock), 0, stream,
                       static_cast<const std::uint16_t*>(conv_record.data),
                       static_cast<const std::uint16_t*>(conv_weight.data),
                       static_cast<const std::uint16_t*>(conv_states.data),
                       valid_columns.data == nullptr
                           ? nullptr
                           : static_cast<const std::int32_t*>(valid_columns.data),
                       static_cast<const std::int32_t*>(initial_state_slots.data),
                       static_cast<std::uint16_t*>(query.data),
                       static_cast<std::uint16_t*>(key.data),
                       static_cast<std::uint16_t*>(value.data), width);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

void gdn_projected_conv_snapshot_launch(const Tensor& projected, const Tensor& conv_weight,
                                        Tensor& conv_states, const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& query,
                                        Tensor& key, Tensor& value, GpuStream stream) {
    if (projected.ne[0] == 10240 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 6144) {
        launch_snapshot<10240, 2048, 2048, 6144>(projected, conv_weight, conv_states,
                                                 valid_columns, initial_state_slots,
                                                 snapshot_base_slots, query, key, value, stream);
        return;
    }
    if (projected.ne[0] == 8192 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 4096) {
        launch_snapshot<8192, 2048, 2048, 4096>(projected, conv_weight, conv_states,
                                                valid_columns, initial_state_slots,
                                                snapshot_base_slots, query, key, value, stream);
        return;
    }
    throw std::invalid_argument("HIP GDN projected-conv snapshot: unregistered geometry");
}

void gdn_projected_conv_record_launch(const Tensor& conv_record, const Tensor& conv_weight,
                                      const Tensor& conv_states, const Tensor& valid_columns,
                                      const Tensor& initial_state_slots, Tensor& query, Tensor& key,
                                      Tensor& value, GpuStream stream) {
    if (conv_record.ne[0] == 10240 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 6144) {
        launch_record<10240, 2048, 2048, 6144>(conv_record, conv_weight, conv_states,
                                               valid_columns, initial_state_slots, query, key,
                                               value, stream);
        return;
    }
    if (conv_record.ne[0] == 8192 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 4096) {
        launch_record<8192, 2048, 2048, 4096>(conv_record, conv_weight, conv_states,
                                              valid_columns, initial_state_slots, query, key,
                                              value, stream);
        return;
    }
    throw std::invalid_argument("HIP GDN projected-conv record: unregistered geometry");
}

}
