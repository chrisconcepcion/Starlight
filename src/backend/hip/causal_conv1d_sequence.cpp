#include "ops/launcher/causal_conv1d.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace starlight::ops::detail {

#ifdef STARLIGHT_CONV1D_WITNESS
inline int g_conv_route_launches[3] = {0, 0, 0};
#endif

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void causal_conv1d_serial_kernel(const std::uint16_t* __restrict__ x,
                                            const std::uint16_t* __restrict__ weight,
                                            const std::uint16_t* __restrict__ state_in,
                                            std::uint16_t* __restrict__ state_out,
                                            std::uint16_t* __restrict__ out, int channels,
                                            int tokens) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= channels) { return; }

    const std::int64_t C = channels;
    std::uint16_t s0     = state_in[c];
    std::uint16_t s1     = state_in[C + c];
    std::uint16_t s2     = state_in[2 * C + c];
    const float w0       = bf16_to_float(weight[c]);
    const float w1       = bf16_to_float(weight[C + c]);
    const float w2       = bf16_to_float(weight[2 * C + c]);
    const float w3       = bf16_to_float(weight[3 * C + c]);

    for (int t = 0; t < tokens; ++t) {
        const std::int64_t idx = static_cast<std::int64_t>(t) * C + c;
        const std::uint16_t x0 = x[idx];
        const float acc = w0 * bf16_to_float(s0) + w1 * bf16_to_float(s1) +
                          w2 * bf16_to_float(s2) + w3 * bf16_to_float(x0);
        out[idx] = float_to_bf16_rne(silu(acc));
        s0       = s1;
        s1       = s2;
        s2       = x0;
    }

    state_out[c]           = s0;
    state_out[C + c]       = s1;
    state_out[2 * C + c]   = s2;
}

__global__ void causal_conv1d_prefill_kernel(const std::uint16_t* __restrict__ x,
                                             const std::uint16_t* __restrict__ weight,
                                             const std::uint16_t* __restrict__ state_in,
                                             std::uint16_t* __restrict__ out, int channels,
                                             int tokens) {
    const std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(channels) * tokens;
    if (item >= total) { return; }
    const int token = static_cast<int>(item / channels);
    const int channel = static_cast<int>(item - static_cast<std::int64_t>(token) * channels);
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source_token = token + tap - 3;
        const std::uint16_t value = source_token >= 0
            ? x[static_cast<std::int64_t>(source_token) * channels + channel]
            : state_in[static_cast<std::int64_t>(source_token + 3) * channels + channel];
        acc = fmaf(bf16_to_float(weight[static_cast<std::int64_t>(tap) * channels + channel]),
                   bf16_to_float(value), acc);
    }
    out[item] = float_to_bf16_rne(silu(acc));
}

template <int kMutant = 0>
__global__ __launch_bounds__(128) void causal_conv1d_prefill_kernel_v2(const std::uint16_t* __restrict__ x,
                                                                      const std::uint16_t* __restrict__ weight,
                                                                      const std::uint16_t* __restrict__ state_in,
                                                                      std::uint16_t* __restrict__ out, int channels,
                                                                      int tokens) {
    constexpr int kSlab = 16;
    const int c0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (c0 >= channels) { return; }
    const int t0 = static_cast<int>(blockIdx.y) * kSlab;
    const int nt = (tokens - t0) < kSlab ? (tokens - t0) : kSlab;
    const std::int64_t C = channels;

    float w[4][8];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const uint4 raw = *reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(tap) * C + c0);
        const std::uint32_t e[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            w[tap][2 * m + 0] = bf16_to_float(static_cast<std::uint16_t>(e[m] & 0xffffu));
            w[tap][2 * m + 1] = bf16_to_float(static_cast<std::uint16_t>(e[m] >> 16));
        }
    }
    float a[3][8];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int source = t0 - 3 + r;
        if constexpr (kMutant == 4) { if (t0 > 0) { source -= 1; } }
        const std::uint16_t* p = source >= 0 ? x + static_cast<std::int64_t>(source) * C + c0
                                             : state_in + static_cast<std::int64_t>(source + 3) * C + c0;
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const std::uint32_t e[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            a[r][2 * m + 0] = bf16_to_float(static_cast<std::uint16_t>(e[m] & 0xffffu));
            a[r][2 * m + 1] = bf16_to_float(static_cast<std::uint16_t>(e[m] >> 16));
        }
    }
#pragma unroll
    for (int i = 0; i < kSlab; ++i) {
        if (i < nt) {
            const std::int64_t row = static_cast<std::int64_t>(t0 + i) * C + c0;
            const uint4 raw = *reinterpret_cast<const uint4*>(x + row);
            const std::uint32_t e[4] = {raw.x, raw.y, raw.z, raw.w};
            float xv[8];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                xv[2 * m + 0] = bf16_to_float(static_cast<std::uint16_t>(e[m] & 0xffffu));
                xv[2 * m + 1] = bf16_to_float(static_cast<std::uint16_t>(e[m] >> 16));
            }
            std::uint32_t packed[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                std::uint16_t r2[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ch = 2 * m + h;
                    float acc = 0.0f;
                    if constexpr (kMutant == 1) {
                        acc = fmaf(w[3][ch], xv[ch], acc);
                        acc = fmaf(w[2][ch], a[2][ch], acc);
                        acc = fmaf(w[1][ch], a[1][ch], acc);
                        acc = fmaf(w[0][ch], a[0][ch], acc);
                    } else if constexpr (kMutant == 2) {
                        const float p01 = fmaf(w[1][ch], a[1][ch], w[0][ch] * a[0][ch]);
                        const float p23 = fmaf(w[3][ch], xv[ch], w[2][ch] * a[2][ch]);
                        acc = p01 + p23;
                    } else {
                        acc = fmaf(w[0][ch], a[0][ch], acc);
                        acc = fmaf(w[1][ch], a[1][ch], acc);
                        acc = fmaf(w[2][ch], a[2][ch], acc);
                        acc = fmaf(w[3][ch], xv[ch], acc);
                    }
                    if constexpr (kMutant == 3) { r2[h] = float_to_bf16_rne(acc * __fdividef(1.0f, 1.0f + __expf(-acc))); }
                    else { r2[h] = float_to_bf16_rne(silu(acc)); }
                }
                packed[m] = static_cast<std::uint32_t>(r2[0]) | (static_cast<std::uint32_t>(r2[1]) << 16);
            }
            *reinterpret_cast<uint4*>(out + row) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                a[0][ch] = a[1][ch];
                a[1][ch] = a[2][ch];
                a[2][ch] = xv[ch];
            }
        }
    }
}

__global__ void causal_conv1d_publish_state_kernel(const std::uint16_t* __restrict__ x,
                                                   const std::uint16_t* __restrict__ state_in,
                                                   std::uint16_t* __restrict__ state_out,
                                                   int channels, int tokens) {
    const int channel = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) { return; }
    for (int slot = 0; slot < 3; ++slot) {
        const int source_token = tokens - 3 + slot;
        state_out[static_cast<std::int64_t>(slot) * channels + channel] = source_token >= 0
            ? x[static_cast<std::int64_t>(source_token) * channels + channel]
            : state_in[static_cast<std::int64_t>(source_token + 3) * channels + channel];
    }
}

__global__ void causal_conv1d_snapshot_serial_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ weight,
    std::uint16_t* __restrict__ states, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_slots,
    const std::int32_t* __restrict__ snapshot_base_slots, std::uint16_t* __restrict__ out,
    int channels, int width, std::int64_t slot_stride) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= channels) { return; }

    const std::int64_t C = channels;
    const int valid = valid_columns == nullptr ? width : valid_columns[b];
    const std::uint16_t zero = float_to_bf16_rne(0.0f);
    const std::uint16_t* init =
        states + static_cast<std::int64_t>(initial_slots[b]) * slot_stride;
    std::uint16_t s0 = init[c];
    std::uint16_t s1 = init[C + c];
    std::uint16_t s2 = init[2 * C + c];
    const float w0   = bf16_to_float(weight[c]);
    const float w1   = bf16_to_float(weight[C + c]);
    const float w2   = bf16_to_float(weight[2 * C + c]);
    const float w3   = bf16_to_float(weight[3 * C + c]);

    for (int t = 0; t < width; ++t) {
        const std::int64_t idx = static_cast<std::int64_t>(c) +
                                 C * (static_cast<std::int64_t>(t) +
                                      static_cast<std::int64_t>(width) * b);
        if (t >= valid) {
            out[idx] = zero;
            continue;
        }
        const std::uint16_t x0 = x[idx];
        const float acc = w0 * bf16_to_float(s0) + w1 * bf16_to_float(s1) +
                          w2 * bf16_to_float(s2) + w3 * bf16_to_float(x0);
        out[idx] = float_to_bf16_rne(silu(acc));
        s0       = s1;
        s1       = s2;
        s2       = x0;

        std::uint16_t* snapshot =
            states + static_cast<std::int64_t>(snapshot_base_slots[b] + t) * slot_stride;
        snapshot[c]       = s0;
        snapshot[C + c]   = s1;
        snapshot[2 * C + c] = s2;
    }
}

int grid_for_channels(int channels) {
    return (channels + 255) / 256;
}

void launch_serial(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                   Tensor& state_out, Tensor& out, GpuStream stream) {
    if (x.ne[1] > 1) {
        constexpr int kBlock = 256;
        const std::int64_t elements = static_cast<std::int64_t>(x.ne[0]) * x.ne[1];
        const char* v1_env = std::getenv("STARLIGHT_HIP_CONV1D_V1");
        const bool want_v1 = v1_env != nullptr && v1_env[0] != '0';
        const bool vectorizable = (x.ne[0] % 8) == 0 &&
            ((reinterpret_cast<std::uintptr_t>(x.data) | reinterpret_cast<std::uintptr_t>(weight.data) |
              reinterpret_cast<std::uintptr_t>(state_in.data) | reinterpret_cast<std::uintptr_t>(out.data)) & 15u) == 0;
        if (!want_v1 && vectorizable) {
#ifdef STARLIGHT_CONV1D_WITNESS
            ++g_conv_route_launches[2];
#endif
            constexpr int kSlabTokens = 16;
            constexpr int kThreads = 128;
            const unsigned groups = static_cast<unsigned>(x.ne[0] / 8);
            hipLaunchKernelGGL((causal_conv1d_prefill_kernel_v2<0>),
                               dim3((groups + kThreads - 1) / kThreads,
                                    static_cast<unsigned>((x.ne[1] + kSlabTokens - 1) / kSlabTokens)),
                               dim3(kThreads), 0, stream,
                               static_cast<const std::uint16_t*>(x.data),
                               static_cast<const std::uint16_t*>(weight.data),
                               static_cast<const std::uint16_t*>(state_in.data),
                               static_cast<std::uint16_t*>(out.data), x.ne[0], x.ne[1]);
        } else {
#ifdef STARLIGHT_CONV1D_WITNESS
            ++g_conv_route_launches[1];
#endif
            hipLaunchKernelGGL(causal_conv1d_prefill_kernel,
                               dim3(static_cast<unsigned>((elements + kBlock - 1) / kBlock)),
                               dim3(kBlock), 0, stream,
                               static_cast<const std::uint16_t*>(x.data),
                               static_cast<const std::uint16_t*>(weight.data),
                               static_cast<const std::uint16_t*>(state_in.data),
                               static_cast<std::uint16_t*>(out.data), x.ne[0], x.ne[1]);
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL(causal_conv1d_publish_state_kernel,
                           dim3(grid_for_channels(x.ne[0])), dim3(kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint16_t*>(state_in.data),
                           static_cast<std::uint16_t*>(state_out.data), x.ne[0], x.ne[1]);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    hipLaunchKernelGGL(causal_conv1d_serial_kernel, dim3(grid_for_channels(x.ne[0])), dim3(256), 0,
                       stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint16_t*>(weight.data),
                       static_cast<const std::uint16_t*>(state_in.data),
                       static_cast<std::uint16_t*>(state_out.data),
                       static_cast<std::uint16_t*>(out.data), x.ne[0], x.ne[1]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  GpuStream stream) {
    launch_serial(x, weight, conv_state_in, conv_state_out, out, stream);
}

void causal_conv1d_sequence_launch(const Tensor& x, const Tensor& weight,
                                   const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                   GpuStream stream) {
    launch_serial(x, weight, conv_state_in, conv_state_out, out, stream);
}

void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, GpuStream stream) {
    launch_serial(x, weight, conv_state_in, conv_state_out, out, stream);
}

void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns,
                                   const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   GpuStream stream) {
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(conv_states.ne[0]) * conv_states.ne[1];
    hipLaunchKernelGGL(causal_conv1d_snapshot_serial_kernel,
                       dim3(grid_for_channels(x.ne[0]), static_cast<unsigned>(x.ne[2])), dim3(256),
                       0, stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint16_t*>(weight.data),
                       static_cast<std::uint16_t*>(conv_states.data),
                       static_cast<const std::int32_t*>(valid_columns.data),
                       static_cast<const std::int32_t*>(initial_state_slots.data),
                       static_cast<const std::int32_t*>(snapshot_base_slots.data),
                       static_cast<std::uint16_t*>(out.data), x.ne[0], x.ne[1], slot_stride);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
