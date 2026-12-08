#include "backend/hip/ops/rope.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kBlock = 256;

__global__
void rope_text_1d_kernel(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ x,
    int head_dim,
    int heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int pairs = rotary_dim / 2;

    const std::int64_t total =
        static_cast<std::int64_t>(pairs) *
        heads *
        tokens;

    std::int64_t linear =
        static_cast<std::int64_t>(blockIdx.x) *
            blockDim.x +
        threadIdx.x;

    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) *
        blockDim.x;

    for (; linear < total; linear += stride) {
        std::int64_t tmp = linear;

        const int pair =
            static_cast<int>(tmp % pairs);
        tmp /= pairs;

        const int head =
            static_cast<int>(tmp % heads);

        const int token =
            static_cast<int>(tmp / heads);

        const float exponent =
            -2.0f *
            static_cast<float>(pair) /
            static_cast<float>(rotary_dim);

        const float freq =
            powf(theta, exponent);

        const int axis = axes == 3 ? pair % 3 : 0;

        const float angle =
            static_cast<float>(
                positions[static_cast<std::int64_t>(axis) * tokens + token]) *
            freq;

        float s;
        float c;
        sincosf(angle, &s, &c);

        const std::int64_t base =
            static_cast<std::int64_t>(token) *
                heads *
                head_dim +
            static_cast<std::int64_t>(head) *
                head_dim;

        const int i0 = pair;
        const int i1 = pair + pairs;

        const float a =
            static_cast<float>(
                x[base + i0]);

        const float b =
            static_cast<float>(
                x[base + i1]);

        x[base + i0] =
            hip_bfloat16(
                fmaf(a, c, -(b * s)));

        x[base + i1] =
            hip_bfloat16(
                fmaf(b, c, a * s));
    }
}

__global__
void rope_text_qk_kernel_2d(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ q,
    hip_bfloat16* __restrict__ k,
    int head_dim,
    int q_heads,
    int k_heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int head_idx = blockIdx.x;
    const int token = blockIdx.y;
    const int pair = threadIdx.x;
    const int pairs = rotary_dim / 2;

    if (pair >= pairs) return;

    const float exponent = -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    const float freq = powf(theta, exponent);

    const int axis = axes == 3 ? pair % 3 : 0;
    const float angle = static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * freq;

    float s;
    float c;
    sincosf(angle, &s, &c);

    hip_bfloat16* ptr;
    if (head_idx < q_heads) {
        ptr = q + (static_cast<std::int64_t>(token) * q_heads + head_idx) * head_dim;
    } else {
        const int k_head = head_idx - q_heads;
        ptr = k + (static_cast<std::int64_t>(token) * k_heads + k_head) * head_dim;
    }

    const float a = static_cast<float>(ptr[pair]);
    const float b = static_cast<float>(ptr[pair + pairs]);

    ptr[pair] = hip_bfloat16(fmaf(a, c, -(b * s)));
    ptr[pair + pairs] = hip_bfloat16(fmaf(b, c, a * s));
}

__global__
void rope_text_single_kernel_2d(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ x,
    int head_dim,
    int heads,
    int tokens,
    int rotary_dim,
    float theta,
    int axes) {

    const int head = blockIdx.x;
    const int token = blockIdx.y;
    const int pair = threadIdx.x;
    const int pairs = rotary_dim / 2;

    if (pair >= pairs) return;

    const float exponent = -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    const float freq = powf(theta, exponent);

    const int axis = axes == 3 ? pair % 3 : 0;
    const float angle = static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * freq;

    float s;
    float c;
    sincosf(angle, &s, &c);

    hip_bfloat16* ptr = x + (static_cast<std::int64_t>(token) * heads + head) * head_dim;

    const float a = static_cast<float>(ptr[pair]);
    const float b = static_cast<float>(ptr[pair + pairs]);

    ptr[pair] = hip_bfloat16(fmaf(a, c, -(b * s)));
    ptr[pair + pairs] = hip_bfloat16(fmaf(b, c, a * s));
}

constexpr int kVisionHeadDim = 72;
constexpr int kVisionPairs = kVisionHeadDim / 2;
constexpr int kVisionAxisPairs = kVisionPairs / 2;

__global__
void rope_vision_2d_kernel(
    const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ x,
    int heads,
    int tokens,
    std::int64_t token_stride,
    float theta) {

    const std::int64_t total = static_cast<std::int64_t>(kVisionPairs) * heads * tokens;
    std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (; linear < total; linear += stride) {
        std::int64_t tmp = linear;
        const int pair = static_cast<int>(tmp % kVisionPairs);
        tmp /= kVisionPairs;
        const int head = static_cast<int>(tmp % heads);
        const int token = static_cast<int>(tmp / heads);

        const int axis = pair / kVisionAxisPairs;
        const int local = pair - axis * kVisionAxisPairs;
        const float exponent = -2.0f * static_cast<float>(local) / static_cast<float>(kVisionPairs);
        const float freq = powf(theta, exponent);
        const float angle = static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * freq;

        float s;
        float c;
        sincosf(angle, &s, &c);

        const std::int64_t base = static_cast<std::int64_t>(token) * token_stride +
                                  static_cast<std::int64_t>(head) * kVisionHeadDim;
        const float a = static_cast<float>(x[base + pair]);
        const float b = static_cast<float>(x[base + pair + kVisionPairs]);
        x[base + pair] = hip_bfloat16(a * c - b * s);
        x[base + pair + kVisionPairs] = hip_bfloat16(b * c + a * s);
    }
}

bool is_vision_2d(const starlight::Tensor& positions, int rotary_dim, const starlight::Tensor& x) {
    return positions.ne[1] == 2 && x.ne[0] == kVisionHeadDim && rotary_dim == kVisionHeadDim;
}

void launch_vision_2d(
    const starlight::Tensor& positions,
    float theta,
    starlight::Tensor& x,
    hipStream_t stream) {

    if (positions.dtype != starlight::DType::I32)
        throw std::invalid_argument("rope: positions must be I32");
    if (x.dtype != starlight::DType::BF16)
        throw std::invalid_argument("rope: tensor must be BF16");
    if (!positions.is_contiguous())
        throw std::invalid_argument("rope: positions must be contiguous");
    if (positions.data == nullptr || x.data == nullptr)
        throw std::invalid_argument("rope: null data");
    if (!(theta > 0.0f) || !std::isfinite(theta))
        throw std::invalid_argument("rope: theta must be positive and finite");
    if (x.ne[1] <= 0 || x.ne[2] <= 0 || x.ne[3] != 1)
        throw std::invalid_argument("rope: invalid tensor shape");
    if (positions.ne[0] != x.ne[2] || positions.ne[1] != 2 || positions.ne[2] != 1 || positions.ne[3] != 1)
        throw std::invalid_argument("rope HIP: Vision 2-D positions must be [T,2]");
    constexpr std::int64_t elem = 2;
    if (x.nb[0] != elem || x.nb[1] != elem * kVisionHeadDim ||
        x.nb[2] < elem * static_cast<std::int64_t>(kVisionHeadDim) * x.ne[1] || (x.nb[2] % elem) != 0)
        throw std::invalid_argument("rope HIP: invalid Vision q/k strides");

    const int heads = x.ne[1];
    const int tokens = x.ne[2];
    const std::int64_t work = static_cast<std::int64_t>(kVisionPairs) * heads * tokens;
    const int grid = static_cast<int>((work + kBlock - 1) / kBlock);

    hipLaunchKernelGGL(
        rope_vision_2d_kernel, dim3(grid), dim3(kBlock), 0, stream,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<hip_bfloat16*>(x.data),
        heads, tokens, x.nb[2] / elem, theta);
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void validate(
    const starlight::Tensor& positions,
    int rotary_dim,
    float theta,
    const starlight::Tensor& x) {

    if (positions.dtype != starlight::DType::I32)
        throw std::invalid_argument(
            "rope: positions must be I32");

    if (x.dtype != starlight::DType::BF16)
        throw std::invalid_argument(
            "rope: tensor must be BF16");

    if (!positions.is_contiguous())
        throw std::invalid_argument(
            "rope: positions must be contiguous");

    if (!x.is_contiguous())
        throw std::invalid_argument(
            "rope: tensor must be contiguous");

    if (positions.data == nullptr ||
        x.data == nullptr)
        throw std::invalid_argument(
            "rope: null data");

    if (!(theta > 0.0f) ||
        !std::isfinite(theta))
        throw std::invalid_argument(
            "rope: theta must be positive and finite");

    if (rotary_dim <= 0 ||
        (rotary_dim & 1))
        throw std::invalid_argument(
            "rope: rotary_dim must be positive and even");

    if (!((x.ne[0] == 256 && rotary_dim == 64) ||
          (x.ne[0] == 128 && (rotary_dim == 128 || rotary_dim == 64))))
        throw std::invalid_argument(
            "rope HIP bring-up currently supports Qwen27B D256/R64 and D128 only");

    if (x.ne[1] <= 0 ||
        x.ne[2] <= 0 ||
        x.ne[3] != 1)
        throw std::invalid_argument(
            "rope: invalid tensor shape");

    const bool mrope_domain = x.ne[0] == 256 && rotary_dim == 64;
    if (positions.ne[0] != x.ne[2] ||
        !(positions.ne[1] == 1 || (positions.ne[1] == 3 && mrope_domain)) ||
        positions.ne[2] != 1 ||
        positions.ne[3] != 1)
        throw std::invalid_argument(
            "rope HIP: positions must be [T] (Text 1-D) or [T,3] (Text MRoPE, head_dim 256 / rotary_dim 64)");
}

void launch(
    const starlight::Tensor& positions,
    int rotary_dim,
    float theta,
    starlight::Tensor& x,
    hipStream_t stream) {

    if (is_vision_2d(positions, rotary_dim, x)) {
        launch_vision_2d(positions, theta, x, stream);
        return;
    }

    validate(
        positions,
        rotary_dim,
        theta,
        x);

    const int head_dim =
        x.ne[0];

    const int heads =
        x.ne[1];

    const int tokens =
        x.ne[2];

    const int pairs = rotary_dim / 2;

    if (tokens <= 65535 && pairs <= 1024) {
        dim3 grid(heads, tokens);
        dim3 block(pairs);
        hipLaunchKernelGGL(
            rope_text_single_kernel_2d,
            grid,
            block,
            0,
            stream,
            static_cast<const std::int32_t*>(positions.data),
            static_cast<hip_bfloat16*>(x.data),
            head_dim,
            heads,
            tokens,
            rotary_dim,
            theta,
            static_cast<int>(positions.ne[1]));
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }

    const std::int64_t work =
        static_cast<std::int64_t>(
            rotary_dim / 2) *
        heads *
        tokens;

    const int grid =
        static_cast<int>(
            (work + kBlock - 1) /
            kBlock);

    hipLaunchKernelGGL(
        rope_text_1d_kernel,
        dim3(grid),
        dim3(kBlock),
        0,
        stream,
        static_cast<const std::int32_t*>(
            positions.data),
        static_cast<hip_bfloat16*>(
            x.data),
        head_dim,
        heads,
        tokens,
        rotary_dim,
        theta,
        static_cast<int>(positions.ne[1]));

    STARLIGHT_HIP_CHECK(
        hipGetLastError());
}

}

namespace starlight::ops {

void rope(
    const Tensor& positions,
    int rotary_dim,
    float theta,
    Tensor& q,
    Tensor& k,
    hipStream_t stream) {

    if (q.data == k.data)
        throw std::invalid_argument(
            "rope: q and k must not overlap");

    if (is_vision_2d(positions, rotary_dim, q)) {
        launch_vision_2d(positions, theta, q, stream);
        launch_vision_2d(positions, theta, k, stream);
        return;
    }

    validate(positions, rotary_dim, theta, q);
    validate(positions, rotary_dim, theta, k);

    if (q.ne[0] != k.ne[0] || q.ne[2] != k.ne[2])
        throw std::invalid_argument("rope: q and k token/head_dim mismatch");

    const int head_dim = q.ne[0];
    const int q_heads = q.ne[1];
    const int k_heads = k.ne[1];
    const int tokens = q.ne[2];
    const int pairs = rotary_dim / 2;

    if (tokens <= 65535 && pairs <= 1024) {
        dim3 grid(q_heads + k_heads, tokens);
        dim3 block(pairs);
        hipLaunchKernelGGL(
            rope_text_qk_kernel_2d,
            grid,
            block,
            0,
            stream,
            static_cast<const std::int32_t*>(positions.data),
            static_cast<hip_bfloat16*>(q.data),
            static_cast<hip_bfloat16*>(k.data),
            head_dim,
            q_heads,
            k_heads,
            tokens,
            rotary_dim,
            theta,
            static_cast<int>(positions.ne[1]));
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }

    launch(positions, rotary_dim, theta, q, stream);
    launch(positions, rotary_dim, theta, k, stream);
}

void rope(
    const Tensor& positions,
    int rotary_dim,
    float theta,
    Tensor& x,
    hipStream_t stream) {

    launch(
        positions,
        rotary_dim,
        theta,
        x,
        stream);
}

}
