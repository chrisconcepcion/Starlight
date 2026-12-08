#include "ops/launcher/mtp_pack.h"
#include "ops/common/math.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace starlight::ops::detail {
namespace {

inline constexpr int kMtpAttnRows = 14336;
inline constexpr int kMtpQRows    = 6144;
inline constexpr int kMtpKvRows   = 1024;

__global__ void mtp_pack_fc_input_kernel(const std::uint16_t* __restrict__ embedding_norm,
                                         const std::uint16_t* __restrict__ hidden_norm,
                                         std::uint16_t* __restrict__ out, std::int32_t rows) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) { return; }
    const int token             = static_cast<int>(blockIdx.y);
    const std::int64_t in_idx   = static_cast<std::int64_t>(token) * rows + row;
    const std::int64_t out_base = static_cast<std::int64_t>(token) * (2 * rows);
    out[out_base + row]         = embedding_norm[in_idx];
    out[out_base + rows + row]  = hidden_norm[in_idx];
}

__global__ void mtp_split_attn_in_kernel(const std::uint16_t* __restrict__ attn_in,
                                         std::uint16_t* __restrict__ q, std::uint16_t* __restrict__ k,
                                         std::uint16_t* __restrict__ gate,
                                         std::uint16_t* __restrict__ v, std::int32_t tokens) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(kMtpAttnRows) * tokens;
    if (idx >= n) { return; }
    const int row                   = static_cast<int>(idx % kMtpAttnRows);
    const int token                 = static_cast<int>(idx / kMtpAttnRows);
    const std::uint16_t value       = attn_in[idx];
    if (row < kMtpQRows) {
        q[static_cast<std::int64_t>(token) * kMtpQRows + row] = value;
        return;
    }
    if (row < kMtpQRows + kMtpKvRows) {
        k[static_cast<std::int64_t>(token) * kMtpKvRows + (row - kMtpQRows)] = value;
        return;
    }
    if (row < kMtpQRows + kMtpKvRows + kMtpQRows) {
        gate[static_cast<std::int64_t>(token) * kMtpQRows + (row - kMtpQRows - kMtpKvRows)] = value;
        return;
    }
    v[static_cast<std::int64_t>(token) * kMtpKvRows +
      (row - kMtpQRows - kMtpKvRows - kMtpQRows)] = value;
}

}

void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              GpuStream stream) {
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned>(div_up(embedding_norm.ne[0], kBlock)),
                    static_cast<unsigned>(embedding_norm.ne[1]));
    hipLaunchKernelGGL(mtp_pack_fc_input_kernel, grid, dim3(kBlock), 0, stream,
                       static_cast<const std::uint16_t*>(embedding_norm.data),
                       static_cast<const std::uint16_t*>(hidden_norm.data),
                       static_cast<std::uint16_t*>(out.data), embedding_norm.ne[0]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              GpuStream stream) {
    constexpr int kBlock = 256;
    const std::int64_t n = static_cast<std::int64_t>(attn_in.ne[0]) * attn_in.ne[1];
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));
    hipLaunchKernelGGL(mtp_split_attn_in_kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlock), 0,
                       stream, static_cast<const std::uint16_t*>(attn_in.data),
                       static_cast<std::uint16_t*>(q.data), static_cast<std::uint16_t*>(k.data),
                       static_cast<std::uint16_t*>(gate.data), static_cast<std::uint16_t*>(v.data),
                       attn_in.ne[1]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
