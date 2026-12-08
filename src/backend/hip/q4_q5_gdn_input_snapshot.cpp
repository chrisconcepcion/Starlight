#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "core/device.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kHidden     = 5120;
constexpr int kQueryRows  = 2048;
constexpr int kKeyRows    = 2048;
constexpr int kValueRows  = 6144;
constexpr int kQkRows     = 4096;
constexpr int kChannels   = 10240;
constexpr int kValueZRows = 12288;
constexpr int kZRows      = 6144;
constexpr int GROUP       = 64;

__device__ __forceinline__
float bf16_to_f32(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__
float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__
float load_scale(
    const std::uint8_t* scales,
    std::int64_t g)
{
    const std::uint16_t bits =
        static_cast<std::uint16_t>(scales[g * 2]) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(
                scales[g * 2 + 1]) << 8);

    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__
int decode_q4(
    const std::uint8_t* group,
    int i)
{
    const std::uint8_t b = group[i >> 1];
    const unsigned u =
        (i & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);
    return (u & 8U) ? static_cast<int>(u) - 16 : static_cast<int>(u);
}

__device__ __forceinline__
int decode_q5(
    const std::uint8_t* low,
    const std::uint8_t* high,
    int i)
{
    const std::uint8_t b = low[i >> 1];
    const unsigned lo =
        (i & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);
    const unsigned hi =
        (static_cast<unsigned>(high[i >> 3]) >> (i & 7)) & 1U;
    const unsigned u = lo | (hi << 4);
    return (u & 0x10U) ? static_cast<int>(u) - 32 : static_cast<int>(u);
}

__device__ __forceinline__
float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down(x, d, 32);
    return x;
}

__device__ __forceinline__
void store_conv_snapshot_row(
    int row,
    float projected,
    const std::uint16_t* conv_weight,
    std::uint16_t* states,
    const std::int32_t* initial_slot,
    const std::int32_t* snapshot_slot,
    std::uint16_t* query,
    std::uint16_t* key,
    std::uint16_t* value)
{
    const std::uint16_t projected_bf16 = f32_to_bf16(projected);
    const float p = bf16_to_f32(projected_bf16);

    const std::int64_t stride = std::int64_t(kChannels) * 3;
    const std::int64_t read_base =
        std::int64_t(initial_slot[0]) * stride;
    const std::int64_t write_base =
        std::int64_t(snapshot_slot[0]) * stride;

    const float s0 = bf16_to_f32(states[read_base + row]);
    const float s1 = bf16_to_f32(states[read_base + kChannels + row]);
    const float s2 = bf16_to_f32(states[read_base + 2LL * kChannels + row]);
    const float w0 = bf16_to_f32(conv_weight[row]);
    const float w1 = bf16_to_f32(conv_weight[kChannels + row]);
    const float w2 = bf16_to_f32(conv_weight[2LL * kChannels + row]);
    const float w3 = bf16_to_f32(conv_weight[3LL * kChannels + row]);

    float c = fmaf(w0, s0, 0.0f);
    c = fmaf(w1, s1, c);
    c = fmaf(w2, s2, c);
    c = fmaf(w3, p, c);
    const std::uint16_t y = f32_to_bf16(silu(c));

    if (row < kQueryRows)
        query[row] = y;
    else if (row < kQkRows)
        key[row - kQueryRows] = y;
    else
        value[row - kQkRows] = y;

    states[write_base + row] = f32_to_bf16(s1);
    states[write_base + kChannels + row] = f32_to_bf16(s2);
    states[write_base + 2LL * kChannels + row] = projected_bf16;
}

__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q4_gdn_qk_snapshot_t1_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const std::uint16_t* __restrict__ conv_weight,
    std::uint16_t* __restrict__ states, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slot, const std::int32_t* __restrict__ snapshot_slot,
    std::uint16_t* __restrict__ query, std::uint16_t* __restrict__ key) {
    constexpr int groups = kHidden / GROUP;
    const int row        = static_cast<int>(blockIdx.x);
    if (row >= kQkRows) { return; }

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const bool valid = valid_columns == nullptr || valid_columns[0] > 0;
    if (!valid) {
        if (warp == 0 && lane == 0) {
            if (row < kQueryRows) {
                query[row] = f32_to_bf16(0.0f);
            } else {
                key[row - kQueryRows] = f32_to_bf16(0.0f);
            }
        }
        return;
    }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    __shared__ float warp_partial[q45_gemv::kNwarps];
    float sum = q45_gemv::accumulate<kHidden, false>(x, row_codes, nullptr, row_scales);
    sum       = q45_gemv::reduce(sum, warp_partial);
    if (warp == 0 && lane == 0) {
        store_conv_snapshot_row(row, sum, conv_weight, states, initial_slot, snapshot_slot, query,
                                key, nullptr);
    }
}

__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q5_gdn_vz_snapshot_t1_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ conv_weight, std::uint16_t* __restrict__ states,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ initial_slot,
    const std::int32_t* __restrict__ snapshot_slot, std::uint16_t* __restrict__ value,
    std::uint16_t* __restrict__ z) {
    constexpr int groups = kHidden / GROUP;
    const int row        = static_cast<int>(blockIdx.x);
    if (row >= kValueZRows) { return; }

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const bool valid = valid_columns == nullptr || valid_columns[0] > 0;
    if (row < kValueRows && !valid) {
        if (warp == 0 && lane == 0) { value[row] = f32_to_bf16(0.0f); }
        return;
    }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* row_high   = high + static_cast<std::int64_t>(row) * groups * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    __shared__ float warp_partial[q45_gemv::kNwarps];
    float sum = q45_gemv::accumulate<kHidden, true>(x, row_codes, row_high, row_scales);
    sum       = q45_gemv::reduce(sum, warp_partial);
    if (warp != 0 || lane != 0) { return; }
    if (row < kValueRows) {
        store_conv_snapshot_row(kQkRows + row, sum, conv_weight, states, initial_slot, snapshot_slot,
                                nullptr, nullptr, value);
        return;
    }
    z[row - kValueRows] = f32_to_bf16(sum);
}

__global__
void q4_gdn_record_project_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ conv_record,
    std::int32_t columns)
{
    constexpr int groups = kHidden / GROUP;
    constexpr int waves_per_block = 8;
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * waves_per_block + wave;
    const int column = int(blockIdx.y);
    if (row >= kQkRows || column >= columns)
        return;

    const auto* row_codes =
        codes + std::int64_t(row) * groups * 32;
    const auto* row_scales =
        scales + std::int64_t(row) * groups * 2;
    float sum = 0.0f;
    for (int k = lane; k < kHidden; k += 32) {
        const int g = k / GROUP;
        const int gi = k - g * GROUP;
        const int q = decode_q4(row_codes + g * 32, gi);
        const float s = load_scale(row_scales, g);
        sum += bf16_to_f32(x[std::int64_t(column) * kHidden + k]) * float(q) * s;
    }
    sum = wave_sum(sum);
    if (lane == 0)
        conv_record[std::int64_t(column) * kChannels + row] = f32_to_bf16(sum);
}

__global__
void q5_gdn_record_project_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ conv_record,
    std::uint16_t* __restrict__ z,
    std::int32_t columns)
{
    constexpr int groups = kHidden / GROUP;
    constexpr int waves_per_block = 8;
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * waves_per_block + wave;
    const int column = int(blockIdx.y);
    if (row >= kValueZRows || column >= columns)
        return;

    const auto* row_codes =
        codes + std::int64_t(row) * groups * 32;
    const auto* row_high =
        high + std::int64_t(row) * groups * 8;
    const auto* row_scales =
        scales + std::int64_t(row) * groups * 2;
    float sum = 0.0f;
    for (int k = lane; k < kHidden; k += 32) {
        const int g = k / GROUP;
        const int gi = k - g * GROUP;
        const int q = decode_q5(row_codes + g * 32, row_high + g * 8, gi);
        const float s = load_scale(row_scales, g);
        sum += bf16_to_f32(x[std::int64_t(column) * kHidden + k]) * float(q) * s;
    }
    sum = wave_sum(sum);
    if (lane != 0)
        return;
    const std::uint16_t out = f32_to_bf16(sum);
    if (row < kValueRows) {
        conv_record[std::int64_t(column) * kChannels + kQkRows + row] = out;
    } else {
        z[std::int64_t(column) * kZRows + row - kValueRows] = out;
    }
}

static void require_t1_snapshot_geometry(
    const Tensor& x,
    const Tensor& conv_weight,
    const Tensor& conv_states,
    const Tensor& initial_slot,
    const Tensor& snapshot_slot,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& z)
{
    if (x.dtype != DType::BF16 ||
        x.ne[0] != kHidden ||
        x.ne[1] != 1)
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot requires x [5120,1] BF16");

    if (conv_weight.dtype != DType::BF16 ||
        conv_weight.ne[0] != kChannels ||
        conv_weight.ne[1] != 4)
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot requires conv weight [10240,4] BF16");

    if (conv_states.dtype != DType::BF16)
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot requires BF16 conv state");

    if (initial_slot.dtype != DType::I32 ||
        snapshot_slot.dtype != DType::I32)
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot requires I32 slots");

    if (query.dtype != DType::BF16 ||
        query.ne[0] != kQueryRows ||
        query.ne[1] != 1 ||
        key.dtype != DType::BF16 ||
        key.ne[0] != kKeyRows ||
        key.ne[1] != 1 ||
        value.dtype != DType::BF16 ||
        value.ne[0] != kValueRows ||
        value.ne[1] != 1 ||
        z.dtype != DType::BF16 ||
        z.ne[0] != kZRows ||
        z.ne[1] != 1)
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot output geometry mismatch");
}

}

Q4Q5GdnInputConvPlan
q4_q5_gdn_input_conv_resolve_plan(
    const Q4Q5GdnInputProblem& problem,
    std::int32_t batch_size)
{
    const bool supported =
        problem.input_rows   == 5120 &&
        problem.qk_rows      == 4096 &&
        problem.value_z_rows == 12288 &&
        problem.qkv_rows     == 10240 &&
        problem.z_rows       == 6144 &&
        problem.padded_k     == 5120 &&
        problem.cols >= 1;

    if (!supported ||
        batch_size <= 0 ||
        batch_size > 8) {
        throw std::invalid_argument(
            "Q4/Q5 GDN input conv: exact problem or column count is not admitted");
    }

    if (batch_size > 1)
        return {
            Q4Q5GdnInputConvScheduleId::Materialized
        };

    if (problem.cols == 1) {
        return {Q4Q5GdnInputConvScheduleId::ProjectionEpilogueFused};
    }
    return {Q4Q5GdnInputConvScheduleId::Materialized};
}

void q4_q5_gdn_input_conv_snapshot_launch(
    const Tensor& x,
    const Weight& qk_weight,
    const Weight& value_z_weight,
    const Tensor& conv_weight,
    Tensor& conv_states,
    const Tensor& valid_columns,
    const Tensor& initial_slot,
    const Tensor& snapshot_base_slot,
    Tensor& query,
    Tensor& key,
    Tensor& value,
    Tensor& z,
    GpuStream stream)
{
    require_t1_snapshot_geometry(
        x,
        conv_weight,
        conv_states,
        initial_slot,
        snapshot_base_slot,
        query,
        key,
        value,
        z);

    if (qk_weight.qtype != QType::Q4G64_F16S ||
        qk_weight.layout != QuantLayout::RowSplit ||
        qk_weight.group != GROUP ||
        qk_weight.group_size != GROUP ||
        qk_weight.scale_dtype != DType::FP16 ||
        qk_weight.n != kQkRows ||
        qk_weight.k != kHidden ||
        qk_weight.padded_shape[1] != kHidden ||
        qk_weight.qdata == nullptr ||
        qk_weight.scales == nullptr) {
        throw std::invalid_argument("HIP Q4/Q5 GDN snapshot qk weight mismatch");
    }

    if (value_z_weight.qtype != QType::Q5G64_F16S ||
        value_z_weight.layout != QuantLayout::RowSplit ||
        value_z_weight.group != GROUP ||
        value_z_weight.group_size != GROUP ||
        value_z_weight.scale_dtype != DType::FP16 ||
        value_z_weight.n != kValueZRows ||
        value_z_weight.k != kHidden ||
        value_z_weight.padded_shape[1] != kHidden ||
        value_z_weight.qdata == nullptr ||
        value_z_weight.qhigh == nullptr ||
        value_z_weight.scales == nullptr) {
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN snapshot value/z weight mismatch");
    }

    const auto* valid =
        valid_columns.data == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(valid_columns.data);

    hipLaunchKernelGGL(
        q4_gdn_qk_snapshot_t1_kernel,
        dim3(kQkRows),
        dim3(q45_gemv::kBlock),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(qk_weight.qdata),
        static_cast<const std::uint8_t*>(qk_weight.scales),
        static_cast<const std::uint16_t*>(conv_weight.data),
        static_cast<std::uint16_t*>(conv_states.data),
        valid,
        static_cast<const std::int32_t*>(initial_slot.data),
        static_cast<const std::int32_t*>(snapshot_base_slot.data),
        static_cast<std::uint16_t*>(query.data),
        static_cast<std::uint16_t*>(key.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        q5_gdn_vz_snapshot_t1_kernel,
        dim3(kValueZRows),
        dim3(q45_gemv::kBlock),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(value_z_weight.qdata),
        static_cast<const std::uint8_t*>(value_z_weight.qhigh),
        static_cast<const std::uint8_t*>(value_z_weight.scales),
        static_cast<const std::uint16_t*>(conv_weight.data),
        static_cast<std::uint16_t*>(conv_states.data),
        valid,
        static_cast<const std::int32_t*>(initial_slot.data),
        static_cast<const std::int32_t*>(snapshot_base_slot.data),
        static_cast<std::uint16_t*>(value.data),
        static_cast<std::uint16_t*>(z.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void q4_q5_gdn_input_conv_record_launch(
    const Tensor& x,
    const Weight& qk_weight,
    const Weight& value_z_weight,
    const Tensor& conv_weight,
    const Tensor& conv_states,
    const Tensor& valid_columns,
    const Tensor& initial_slot,
    Tensor& conv_record,
    Tensor& query,
    Tensor& key,
    Tensor& value,
    Tensor& z,
    GpuStream stream)
{
    if (x.dtype != DType::BF16 ||
        x.ne[0] != kHidden ||
        x.ne[1] < 2 ||
        x.ne[1] > 16 ||
        x.ne[2] <= 0 ||
        x.ne[2] > 8 ||
        conv_record.dtype != DType::BF16 ||
        conv_record.ne[0] != kChannels ||
        conv_record.ne[1] != x.ne[1] ||
        conv_record.ne[2] != x.ne[2] ||
        z.dtype != DType::BF16 ||
        z.ne[0] != kZRows ||
        z.ne[1] != x.ne[1] ||
        z.ne[2] != x.ne[2]) {
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN record requires BF16 Qwen27 B/T geometry");
    }

    if (qk_weight.qtype != QType::Q4G64_F16S ||
        qk_weight.layout != QuantLayout::RowSplit ||
        qk_weight.group != GROUP ||
        qk_weight.group_size != GROUP ||
        qk_weight.scale_dtype != DType::FP16 ||
        qk_weight.n != kQkRows ||
        qk_weight.k != kHidden ||
        qk_weight.padded_shape[1] != kHidden ||
        qk_weight.qdata == nullptr ||
        qk_weight.scales == nullptr) {
        throw std::invalid_argument("HIP Q4/Q5 GDN record qk weight mismatch");
    }

    if (value_z_weight.qtype != QType::Q5G64_F16S ||
        value_z_weight.layout != QuantLayout::RowSplit ||
        value_z_weight.group != GROUP ||
        value_z_weight.group_size != GROUP ||
        value_z_weight.scale_dtype != DType::FP16 ||
        value_z_weight.n != kValueZRows ||
        value_z_weight.k != kHidden ||
        value_z_weight.padded_shape[1] != kHidden ||
        value_z_weight.qdata == nullptr ||
        value_z_weight.qhigh == nullptr ||
        value_z_weight.scales == nullptr) {
        throw std::invalid_argument("HIP Q4/Q5 GDN record value/z weight mismatch");
    }

    constexpr int block = 256;
    constexpr int waves_per_block = 8;
    const std::int32_t columns = x.ne[1] * x.ne[2];

    hipLaunchKernelGGL(
        q4_gdn_record_project_kernel,
        dim3((kQkRows + waves_per_block - 1) / waves_per_block, columns),
        dim3(block),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(qk_weight.qdata),
        static_cast<const std::uint8_t*>(qk_weight.scales),
        static_cast<std::uint16_t*>(conv_record.data),
        columns);
    STARLIGHT_GPU_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        q5_gdn_record_project_kernel,
        dim3((kValueZRows + waves_per_block - 1) / waves_per_block, columns),
        dim3(block),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(value_z_weight.qdata),
        static_cast<const std::uint8_t*>(value_z_weight.qhigh),
        static_cast<const std::uint8_t*>(value_z_weight.scales),
        static_cast<std::uint16_t*>(conv_record.data),
        static_cast<std::uint16_t*>(z.data),
        columns);
    STARLIGHT_GPU_CHECK(hipGetLastError());

    gdn_projected_conv_record_launch(
        conv_record,
        conv_weight,
        conv_states,
        valid_columns,
        initial_slot,
        query,
        key,
        value,
        stream);
}

}
