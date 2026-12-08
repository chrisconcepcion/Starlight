#include "backend/hip/ops/rmsnorm.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kWave = 32;

template <int Block>
__device__ __forceinline__
float block_reduce_sum(float value) {
    static_assert(Block % kWave == 0);

    constexpr int kWaves = Block / kWave;

    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave = static_cast<int>(threadIdx.x) / kWave;

#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1)
        value += __shfl_down(value, offset, kWave);

    __shared__ float wave_sums[kWaves];

    if (lane == 0)
        wave_sums[wave] = value;

    __syncthreads();

    float total =
        (wave == 0 && lane < kWaves)
            ? wave_sums[lane]
            : 0.0f;

    if (wave == 0) {
#pragma unroll
        for (int offset = kWave / 2; offset > 0; offset >>= 1)
            total += __shfl_down(total, offset, kWave);
    }

    return total;
}

template <int K, bool UnitOffset>
__global__ __launch_bounds__(512)
void rmsnorm_cached512_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int d,
    int rows,
    float eps) {

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(row) * d;

    float x_reg[K];
    float local_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = static_cast<float>(x[base + tid + k * 512]);
        x_reg[k] = v;
        local_sum += v * v;
    }

    const float total = block_reduce_sum<512>(local_sum);

    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
    }
    __syncthreads();

    const float inv = inv_rms;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 512;
        float gain = static_cast<float>(weight[i]);
        if constexpr (UnitOffset)
            gain += 1.0f;
        out[base + i] = hip_bfloat16(x_reg[k] * inv * gain);
    }
}

template <bool UnitOffset>
bool launch_cached512_dispatch(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream) {

    if (d % 512 != 0)
        return false;

    const int k = d / 512;
    switch (k) {
    case 1:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<1, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 2:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<2, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 4:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<4, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 6:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<6, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 8:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<8, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 10:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<10, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 12:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<12, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 14:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<14, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    case 16:
        hipLaunchKernelGGL((rmsnorm_cached512_bf16_kernel<16, UnitOffset>), dim3(rows), dim3(512), 0, stream, x, weight, out, d, rows, eps);
        return true;
    default:
        return false;
    }
}

struct alignas(16) Bf16x8 {
    hip_bfloat16 v[8];
};

template <int Block, int K, bool UnitOffset>
__global__
void rmsnorm_vec128_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int d,
    int rows,
    float eps) {

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(row) * d;

    Bf16x8 x_reg[K];
    float local_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int offset = (tid + k * Block) * 8;
        x_reg[k] = *reinterpret_cast<const Bf16x8*>(x + base + offset);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = static_cast<float>(x_reg[k].v[j]);
            local_sum += v * v;
        }
    }

    const float total = block_reduce_sum<Block>(local_sum);

    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
    }
    __syncthreads();

    const float inv = inv_rms;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int offset = (tid + k * Block) * 8;
        const Bf16x8 w_val = *reinterpret_cast<const Bf16x8*>(weight + offset);
        Bf16x8 out_val;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xv = static_cast<float>(x_reg[k].v[j]);
            float gain = static_cast<float>(w_val.v[j]);
            if constexpr (UnitOffset)
                gain += 1.0f;
            out_val.v[j] = hip_bfloat16(xv * inv * gain);
        }
        *reinterpret_cast<Bf16x8*>(out + base + offset) = out_val;
    }
}

template <bool UnitOffset>
bool launch_vec128_dispatch(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream) {

    if (d % 1024 != 0)
        return false;

    const int k = d / 1024;
    switch (k) {
    case 1:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 1, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 2:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 2, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 3:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 3, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 4:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 4, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 5:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 5, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 6:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 6, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 7:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 7, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 8:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 8, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 10:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 10, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    case 16:
        hipLaunchKernelGGL((rmsnorm_vec128_bf16_kernel<128, 16, UnitOffset>), dim3(rows), dim3(128), 0, stream, x, weight, out, d, rows, eps);
        break;
    default:
        return false;
    }
    return true;
}

template <int Block, bool UnitOffset>
__global__
void rmsnorm_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int d,
    int rows,
    float eps) {

    const int row = static_cast<int>(blockIdx.x);

    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);

    const std::int64_t base =
        static_cast<std::int64_t>(row) * d;

    float local_sum = 0.0f;

    for (int i = tid; i < d; i += Block) {
        const float v =
            static_cast<float>(x[base + i]);

        local_sum += v * v;
    }

    const float total =
        block_reduce_sum<Block>(local_sum);

    __shared__ float inv_rms;

    if (tid == 0) {
        inv_rms = rsqrtf(
            total / static_cast<float>(d) + eps);
    }

    __syncthreads();

    const float inv = inv_rms;

    for (int i = tid; i < d; i += Block) {
        const float xv =
            static_cast<float>(x[base + i]);

        float gain =
            static_cast<float>(weight[i]);

        if constexpr (UnitOffset)
            gain += 1.0f;

        out[base + i] =
            hip_bfloat16(xv * inv * gain);
    }
}

template <int Block>
void launch(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    bool unit_offset,
    hipStream_t stream) {

    if (unit_offset) {
        hipLaunchKernelGGL(
            (rmsnorm_bf16_kernel<Block, true>),
            dim3(rows),
            dim3(Block),
            0,
            stream,
            x,
            weight,
            out,
            d,
            rows,
            eps);
    } else {
        hipLaunchKernelGGL(
            (rmsnorm_bf16_kernel<Block, false>),
            dim3(rows),
            dim3(Block),
            0,
            stream,
            x,
            weight,
            out,
            d,
            rows,
            eps);
    }

    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void validate_raw(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps) {

    if (x == nullptr || weight == nullptr || out == nullptr)
        throw std::invalid_argument("rmsnorm: null pointer");

    if (d <= 0 || rows <= 0)
        throw std::invalid_argument("rmsnorm: invalid geometry");

    if (!(eps > 0.0f) || !std::isfinite(eps))
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
}

}

namespace starlight::hip_backend::ops {

void rmsnorm_offset_bf16_config(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream,
    int block_size) {

    validate_raw(x, weight, out, d, rows, eps);

    switch (block_size) {
    case 128:
        if (launch_vec128_dispatch<true>(x, weight, out, d, rows, eps, stream)) {
            break;
        }
        launch<128>(
            x, weight, out,
            d, rows, eps,
            true, stream);
        break;

    case 256:
        launch<256>(
            x, weight, out,
            d, rows, eps,
            true, stream);
        break;

    case 512:
        if (launch_cached512_dispatch<true>(x, weight, out, d, rows, eps, stream)) {
            break;
        }
        launch<512>(
            x, weight, out,
            d, rows, eps,
            true, stream);
        break;

    default:
        throw std::invalid_argument(
            "rmsnorm: supported block sizes are 128, 256 and 512");
    }
}

void rmsnorm_offset_bf16(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream) {

    validate_raw(x, weight, out, d, rows, eps);
    if (launch_cached512_dispatch<true>(x, weight, out, d, rows, eps, stream)) {
        return;
    }
    rmsnorm_offset_bf16_config(
        x, weight, out,
        d, rows, eps,
        stream,
        512);
}

void rmsnorm_bf16_scalar_reference(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    bool unit_offset,
    hipStream_t stream) {

    validate_raw(x, weight, out, d, rows, eps);
    launch<512>(
        x, weight, out,
        d, rows, eps,
        unit_offset, stream);
}

}

namespace starlight::ops {

void rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    float eps,
    bool unit_offset,
    Tensor& out,
    hipStream_t stream) {

    if (x.dtype != DType::BF16 ||
        weight.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "rmsnorm: x, weight and out must be BF16");
    }

    if (!x.is_contiguous() ||
        !weight.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument(
            "rmsnorm: tensors must be contiguous");
    }

    const int d = x.ne[0];

    if (d <= 0)
        throw std::invalid_argument(
            "rmsnorm: ne[0] must be positive");

    if (weight.numel() != d)
        throw std::invalid_argument(
            "rmsnorm: weight must contain D elements");

    if (x.numel() != out.numel())
        throw std::invalid_argument(
            "rmsnorm: output shape mismatch");

    for (int i = 0; i < 4; ++i) {
        if (x.ne[i] != out.ne[i])
            throw std::invalid_argument(
                "rmsnorm: output shape mismatch");
    }

    if (!(eps > 0.0f) || !std::isfinite(eps))
        throw std::invalid_argument(
            "rmsnorm: eps must be positive and finite");

    const auto rows64 = x.numel() / d;

    if (rows64 <= 0 ||
        rows64 > static_cast<std::int64_t>(INT32_MAX)) {
        throw std::invalid_argument(
            "rmsnorm: unsupported row count");
    }

    const int rows =
        static_cast<int>(rows64);

    const auto* xp =
        static_cast<const hip_bfloat16*>(x.data);

    const auto* wp =
        static_cast<const hip_bfloat16*>(weight.data);

    auto* op =
        static_cast<hip_bfloat16*>(out.data);

    validate_raw(
        xp, wp, op,
        d, rows, eps);

    if (unit_offset) {
        hip_backend::ops::rmsnorm_offset_bf16(
            xp, wp, op,
            d, rows, eps,
            stream);
    } else {
        if (!launch_cached512_dispatch<false>(xp, wp, op, d, rows, eps, stream)) {
            launch<512>(
                xp, wp, op,
                d, rows, eps,
                false, stream);
        }
    }
}

}
