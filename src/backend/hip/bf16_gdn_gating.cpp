#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "core/device.h"
#include "starlight/ops/gdn_gating_proj.h"
#include "starlight/ops/rmsnorm.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int HEADS = 48;
constexpr int K = 5120;
constexpr int WAVE = 32;
constexpr int BLOCK = 256;
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down(x, d, 32);
    return x;
}

__device__ __forceinline__
float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__
float softplus_f(float x) {
    return x > 20.0f
        ? x
        : log1pf(expf(x));
}

__global__
void bf16_gdn_gating_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    int tokens)
{
    constexpr int waves_per_block = BLOCK / WAVE;

    const int wave =
        int(threadIdx.x) >> 5;

    const int lane =
        int(threadIdx.x) & 31;

    const int item =
        int(blockIdx.x) * waves_per_block + wave;

    if (item >= HEADS * tokens)
        return;

    const int token = item / HEADS;
    const int row   = item - token * HEADS;
    const std::uint16_t* token_x = x + std::int64_t(token) * K;

    const std::uint16_t* ar =
        aw + std::int64_t(row) * K;

    const std::uint16_t* br =
        bw + std::int64_t(row) * K;

    float a_acc = 0.0f;
    float b_acc = 0.0f;

    constexpr int pairs = K / 2;

    for (int p = lane; p < pairs; p += WAVE) {
        const int k0 = p * 2;
        const int k1 = k0 + 1;

        const float x0 = bf16_to_float(token_x[k0]);
        const float x1 = bf16_to_float(token_x[k1]);

        a_acc = fmaf(
            bf16_to_float(ar[k0]),
            x0,
            a_acc);

        a_acc = fmaf(
            bf16_to_float(ar[k1]),
            x1,
            a_acc);

        b_acc = fmaf(
            bf16_to_float(br[k0]),
            x0,
            b_acc);

        b_acc = fmaf(
            bf16_to_float(br[k1]),
            x1,
            b_acc);
    }

    a_acc = wave_sum(a_acc);
    b_acc = wave_sum(b_acc);

    if (lane == 0) {
        const float sp =
            softplus_f(
                a_acc + dt_bias[row]);

        const std::int64_t output = std::int64_t(token) * HEADS + row;
        g[output] =
            -expf(A_log[row]) * sp;

        beta[output] =
            sigmoid_f(b_acc);
    }
}

__launch_bounds__(256, 2) __global__ void bf16_gdn_gating_small_t_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    int tokens) {
    constexpr int kLogicalRows = 2 * HEADS;
    constexpr int kWaves = BLOCK / WAVE;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int logical_row = static_cast<int>(blockIdx.x) * kWaves + wave;
    if (logical_row >= kLogicalRows) { return; }
    const bool is_beta = logical_row >= HEADS;
    const int row = is_beta ? logical_row - HEADS : logical_row;
    const auto* weight = (is_beta ? bw : aw) + static_cast<std::int64_t>(row) * K;
    float acc[8] = {};
    for (int pair = lane; pair < K / 2; pair += WAVE) {
        const int k0 = pair * 2;
        const int k1 = k0 + 1;
        const float w0 = bf16_to_float(weight[k0]);
        const float w1 = bf16_to_float(weight[k1]);
        for (int token = 0; token < tokens; ++token) {
            const auto* token_x = x + static_cast<std::int64_t>(token) * K;
            acc[token] = fmaf(w0, bf16_to_float(token_x[k0]), acc[token]);
            acc[token] = fmaf(w1, bf16_to_float(token_x[k1]), acc[token]);
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float sum = wave_sum(acc[token]);
        if (lane != 0) { continue; }
        const std::int64_t index = static_cast<std::int64_t>(token) * HEADS + row;
        if (is_beta) {
            beta[index] = sigmoid_f(sum);
        } else {
            g[index] = -expf(A_log[row]) * softplus_f(sum + dt_bias[row]);
        }
    }
}


__launch_bounds__(256, 2) __global__ void bf16_gdn_gating_small_t_wave_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    int tokens) {
    constexpr int kLogicalRows = 2 * HEADS;
    constexpr int kWaves = BLOCK / WAVE;
    constexpr int kPairs = K / 2;
    constexpr int kTrips = kPairs / WAVE;
    constexpr int kBatch = 10;
    static_assert(kPairs % WAVE == 0 && kTrips % kBatch == 0, "gating pair tiling");
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int item = static_cast<int>(blockIdx.x) * kWaves + wave;
    if (item >= kLogicalRows * tokens) { return; }
    const int token = item / kLogicalRows;
    const int logical_row = item - token * kLogicalRows;
    const bool is_beta = logical_row >= HEADS;
    const int row = is_beta ? logical_row - HEADS : logical_row;
    const std::uint32_t* wrow = reinterpret_cast<const std::uint32_t*>(
        (is_beta ? bw : aw) + static_cast<std::int64_t>(row) * K);
    const std::uint32_t* xrow =
        reinterpret_cast<const std::uint32_t*>(x + static_cast<std::int64_t>(token) * K);
    float acc = 0.0f;
#pragma unroll 1
    for (int base = 0; base < kTrips; base += kBatch) {
        std::uint32_t wv[kBatch], xv[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int pair = lane + WAVE * (base + j);
            wv[j] = wrow[pair];
            xv[j] = xrow[pair];
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            acc = fmaf(__uint_as_float(wv[j] << 16), __uint_as_float(xv[j] << 16), acc);
            acc = fmaf(__uint_as_float(wv[j] & 0xffff0000U), __uint_as_float(xv[j] & 0xffff0000U), acc);
        }
    }
    const float sum = wave_sum(acc);
    if (lane != 0) { return; }
    const std::int64_t index = static_cast<std::int64_t>(token) * HEADS + row;
    if (is_beta) {
        beta[index] = sigmoid_f(sum);
    } else {
        g[index] = -expf(A_log[row]) * softplus_f(sum + dt_bias[row]);
    }
}

struct GdnGatingKsScratch {
    float* part = nullptr;
    int* cnt = nullptr;
};

inline GdnGatingKsScratch& gdn_gating_ks_scratch() {
    static GdnGatingKsScratch s;
    return s;
}

inline void gdn_gating_ks_ensure() {
    auto& s = gdn_gating_ks_scratch();
    if (s.part == nullptr) {
        STARLIGHT_GPU_CHECK(hipMalloc(
            &s.part, static_cast<std::size_t>(2) * HEADS * 8 * 8 * sizeof(float)));
    }
    if (s.cnt == nullptr) {
        STARLIGHT_GPU_CHECK(hipMalloc(&s.cnt, static_cast<std::size_t>(2) * HEADS * sizeof(int)));
        STARLIGHT_GPU_CHECK(hipMemset(s.cnt, 0, static_cast<std::size_t>(2) * HEADS * sizeof(int)));
    }
}


inline bool gdn_gating_legacy_small_t() {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_GATING_LEGACY");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

inline int gdn_gating_small_t_limit_now() {
    static const bool wide_allowed = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_GATING_WIDE");
        return !(e != nullptr && e[0] == '0');
    }();
    return wide_allowed ? static_cast<int>(starlight::ops::gdn_gating_small_t_limit())
                        : static_cast<int>(starlight::ops::kGdnGatingSmallTBase);
}

inline int gdn_gating_ks_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_GDN_GATING_KS");
    if (v == nullptr || v[0] == '\0') { return 0; }
    const int ks = v[0] - '0';
    return (ks == 2 || ks == 4 || ks == 8) ? ks : 0;
}

__global__ __launch_bounds__(256, 2) void bf16_gdn_gating_small_t_ks_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    float* __restrict__ part,
    int* __restrict__ cnt,
    int tokens, int ks_total) {
    constexpr int kLogicalRows = 2 * HEADS;
    constexpr int kWaves = BLOCK / WAVE;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int logical = static_cast<int>(blockIdx.x) * kWaves + wave;
    if (logical >= kLogicalRows * ks_total) { return; }
    const int row = logical % kLogicalRows;
    const int ks = logical / kLogicalRows;
    const bool is_beta = row >= HEADS;
    const int prow = is_beta ? row - HEADS : row;
    const auto* weight = (is_beta ? bw : aw) + static_cast<std::int64_t>(prow) * K;
    const int chunk = K / ks_total;
    const int k_lo = ks * chunk;
    float acc[8] = {};
    for (int pair = k_lo / 2 + lane; pair < (k_lo + chunk) / 2; pair += WAVE) {
        const int k0 = pair * 2;
        const int k1 = k0 + 1;
        const float w0 = bf16_to_float(weight[k0]);
        const float w1 = bf16_to_float(weight[k1]);
        for (int token = 0; token < tokens; ++token) {
            const auto* token_x = x + static_cast<std::int64_t>(token) * K;
            acc[token] = fmaf(w0, bf16_to_float(token_x[k0]), acc[token]);
            acc[token] = fmaf(w1, bf16_to_float(token_x[k1]), acc[token]);
        }
    }
    float* row_part = part + static_cast<std::size_t>(row) * (8 * 8) + ks * 8;
    for (int token = 0; token < tokens; ++token) {
        const float sum = wave_sum(acc[token]);
        if (lane == 0) { row_part[token] = sum; }
    }
    __syncthreads();
    if (lane == 0) {
        __threadfence();
        const int ticket = atomicAdd(&cnt[row], 1);
        if (ticket == ks_total - 1) {
            cnt[row] = 0;
            for (int token = 0; token < tokens; ++token) {
                float total = 0.f;
                for (int k = 0; k < ks_total; ++k) {
                    total += part[static_cast<std::size_t>(row) * (8 * 8) + k * 8 + token];
                }
                const std::int64_t index = static_cast<std::int64_t>(token) * HEADS + prow;
                if (is_beta) {
                    beta[index] = sigmoid_f(total);
                } else {
                    g[index] = -expf(A_log[prow]) * softplus_f(total + dt_bias[prow]);
                }
            }
        }
    }
}

__launch_bounds__(128, 2) __global__ void bf16_gdn_gating_wmma_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    int tokens) {
    constexpr int kBlockRows = 32;
    constexpr int kBlockCols = 32;
    constexpr int kBlockK = 64;
    __shared__ __align__(16) std::uint16_t weights[kBlockRows * kBlockK];
    __shared__ __align__(16) std::uint16_t activations[kBlockCols * kBlockK];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_wave = wave >> 1;
    const int col_wave = wave & 1;
    const int row0 = static_cast<int>(blockIdx.x) * kBlockRows;
    const int col0 = static_cast<int>(blockIdx.y) * kBlockCols;
    F32x8 accum = {};

    for (int k0 = 0; k0 < K; k0 += kBlockK) {
        for (int item = tid; item < kBlockRows * kBlockK; item += 128) {
            const int local_row = item / kBlockK;
            const int kk = item - local_row * kBlockK;
            const int logical_row = row0 + local_row;
            const int row = logical_row >= HEADS ? logical_row - HEADS : logical_row;
            const auto* weight = logical_row >= HEADS ? bw : aw;
            weights[item] = weight[static_cast<std::int64_t>(row) * K + k0 + kk];
        }
        for (int item = tid; item < kBlockCols * kBlockK; item += 128) {
            const int local_col = item / kBlockK;
            const int kk = item - local_col * kBlockK;
            const int token = col0 + local_col;
            activations[item] = token < tokens
                ? x[static_cast<std::int64_t>(token) * K + k0 + kk]
                : 0;
        }
        __syncthreads();
        for (int k_step = 0; k_step < kBlockK; k_step += 16) {
            Bf16x8 a;
            Bf16x8 b;
            const int local_row = row_wave * 16 + (lane & 15);
            const int local_col = col_wave * 16 + (lane & 15);
            const int fragment_k = k_step + (lane >> 4) * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = static_cast<short>(weights[local_row * kBlockK + fragment_k + i]);
                b[i] = static_cast<short>(activations[local_col * kBlockK + fragment_k + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
        }
        __syncthreads();
    }

    const int token = col0 + col_wave * 16 + (lane & 15);
    const int logical_row = row0 + row_wave * 16 + (lane >> 4) * 8;
    if (token < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = logical_row + i;
            const bool is_beta = lr >= HEADS;
            const int row = is_beta ? lr - HEADS : lr;
            const std::int64_t index = static_cast<std::int64_t>(token) * HEADS + row;
            if (is_beta) {
                beta[index] = sigmoid_f(accum[i]);
            } else {
                g[index] = -expf(A_log[row]) * softplus_f(accum[i] + dt_bias[row]);
            }
        }
    }
}

template <int MUT>
__launch_bounds__(192) __global__ void bf16_gdn_gating_wmma_v2_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ aw,
    const std::uint16_t* __restrict__ bw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g,
    float* __restrict__ beta,
    int tokens) {
    constexpr int kSteps = K / 16;
    constexpr int kUn = 8;
    static_assert(kSteps % kUn == 0, "the load batch must divide the k-step count");
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lo = lane & 15;
    const int half = lane >> 4;
    const int tok0 = static_cast<int>(blockIdx.x) * 16;
    const int token = tok0 + lo;
    const int ld_token = token < tokens ? token : tokens - 1;
    const bool is_b = wave >= 3;
    const int row_in_head = (is_b ? wave - 3 : wave) * 16 + lo;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using s16x16 = short __attribute__((ext_vector_type(16)));
    const std::uint16_t* __restrict__ wp =
        (is_b ? bw : aw) + static_cast<std::int64_t>(row_in_head) * K;
    const std::uint16_t* __restrict__ xp =
        x + static_cast<std::int64_t>(ld_token) * K;
    F32x8 accum = {};
    for (int s0 = 0; s0 < kSteps; s0 += kUn) {
        s16x16 av[kUn];
        s16x16 bv[kUn];
#pragma unroll
        for (int u = 0; u < kUn; ++u) {
            av[u] = *reinterpret_cast<const s16x16*>(wp + (s0 + u) * 16);
            bv[u] = *reinterpret_cast<const s16x16*>(xp + (s0 + u) * 16);
        }
#pragma unroll
        for (int u = 0; u < kUn; ++u) {
            const int uu = (MUT == 1) ? (u ^ 1) : u;
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av[uu], bv[uu], accum);
        }
    }
    accum = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(accum, half != 0);
#else
    const std::uint16_t* __restrict__ wp =
        (is_b ? bw : aw) + static_cast<std::int64_t>(row_in_head) * K + half * 8;
    const std::uint16_t* __restrict__ xp =
        x + static_cast<std::int64_t>(ld_token) * K + half * 8;
    F32x8 accum = {};
    for (int s0 = 0; s0 < kSteps; s0 += kUn) {
        Bf16x8 av[kUn];
        Bf16x8 bv[kUn];
#pragma unroll
        for (int u = 0; u < kUn; ++u) {
            av[u] = *reinterpret_cast<const Bf16x8*>(wp + (s0 + u) * 16);
            bv[u] = *reinterpret_cast<const Bf16x8*>(xp + (s0 + u) * 16);
        }
#pragma unroll
        for (int u = 0; u < kUn; ++u) {
            const int uu = (MUT == 1) ? (u ^ 1) : u;
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[uu], bv[uu], accum);
#endif
        }
    }
#endif
    if (token < tokens) {
        const int logical_row = wave * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = logical_row + i;
            const bool is_beta = lr >= HEADS;
            const int row = is_beta ? lr - HEADS : lr;
            const std::int64_t index = static_cast<std::int64_t>(token) * HEADS + row;
            if (is_beta) {
                beta[index] = sigmoid_f(accum[i]);
            } else {
                g[index] = -expf(A_log[row]) * softplus_f(accum[i] + dt_bias[row]);
            }
        }
    }
}

inline bool gdn_gating_v2_wanted() {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GDN_GATING_V2");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

inline bool gdn_gating_v2_route(bool flag_on, const void* x, const void* aw, const void* bw) {
    return flag_on &&
           ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(aw) |
             reinterpret_cast<std::uintptr_t>(bw)) & 15u) == 0;
}

inline std::atomic<unsigned long long>& gdn_gating_v2_launches() {
    static std::atomic<unsigned long long> n{0};
    return n;
}

}

void bf16_gdn_gating_prewarm() {
    gdn_gating_ks_ensure();
}

std::size_t
bf16_gdn_gating_capacity_workspace_bytes(
    std::int32_t heads,
    std::int32_t input_rows,
    std::int32_t min_tokens,
    std::int32_t max_tokens)
{
    if (heads != HEADS ||
        input_rows != K ||
        min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument(
            "HIP BF16 GDN gating: unsupported profile");
    }

    return 0;
}

void bf16_gdn_gating_dispatch(
    const Tensor& x,
    const Weight& a_weight,
    const Weight& b_weight,
    const Tensor& A_log,
    const Tensor& dt_bias,
    WorkspaceArena&,
    Tensor& g,
    Tensor& beta,
    GpuStream stream)
{
    if (x.dtype != DType::BF16 ||
        x.ne[0] != K ||
        x.ne[1] <= 0 ||
        A_log.dtype != DType::FP32 ||
        A_log.ne[0] != HEADS ||
        dt_bias.dtype != DType::FP32 ||
        dt_bias.ne[0] != HEADS ||
        g.dtype != DType::FP32 ||
        g.ne[0] != HEADS ||
        g.ne[1] != x.ne[1] ||
        beta.dtype != DType::FP32 ||
        beta.ne[0] != HEADS ||
        beta.ne[1] != x.ne[1]) {
        throw std::invalid_argument(
            "HIP BF16 GDN gating requires Qwen27 geometry");
    }

    const auto valid_weight = [](const Weight& w) {
        return
            w.qtype == QType::BF16_CTRL &&
            w.layout == QuantLayout::Contiguous &&
            w.n == HEADS &&
            w.k == K &&
            w.padded_shape[0] == HEADS &&
            w.padded_shape[1] == K &&
            w.qdata != nullptr;
    };

    if (!valid_weight(a_weight) ||
        !valid_weight(b_weight)) {
        throw std::invalid_argument(
            "HIP BF16 GDN gating requires BF16_CTRL [48,5120]");
    }

    if (std::getenv("STARLIGHT_GATING_TRACE") != nullptr) {
        hipStreamCaptureStatus cap_s = hipStreamCaptureStatusNone;
        (void)hipStreamIsCapturing(stream, &cap_s);
        std::fprintf(stderr,
                     "[gating-trace] cap=%d x=%p aw=%p bw=%p alog=%p dtb=%p g=%p beta=%p T=%d\n",
                     static_cast<int>(cap_s), x.data, a_weight.qdata, b_weight.qdata, A_log.data,
                     dt_bias.data, g.data, beta.data, x.ne[1]);
        std::fflush(stderr);
    }

    if (x.ne[1] == 1 && gdn_gating_ks_wanted() == 0) {
        constexpr int waves_per_block = BLOCK / WAVE;
        const int grid = (HEADS + waves_per_block - 1) / waves_per_block;
        hipLaunchKernelGGL(bf16_gdn_gating_kernel, dim3(grid), dim3(BLOCK), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint16_t*>(a_weight.qdata),
                           static_cast<const std::uint16_t*>(b_weight.qdata),
                           static_cast<const float*>(A_log.data),
                           static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                           static_cast<float*>(beta.data), 1);
    } else if (x.ne[1] <= gdn_gating_small_t_limit_now()) {
        const bool wide = x.ne[1] > starlight::ops::kGdnGatingSmallTBase;
        const int ks = wide ? 0 : gdn_gating_ks_wanted();
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        (void)hipStreamIsCapturing(stream, &cap);
        if (ks != 0 && cap == hipStreamCaptureStatusNone) {
            gdn_gating_ks_ensure();
            auto& s = gdn_gating_ks_scratch();
            const int items = 2 * HEADS * ks;
            hipLaunchKernelGGL(bf16_gdn_gating_small_t_ks_kernel,
                               dim3((items + BLOCK / WAVE - 1) / (BLOCK / WAVE)), dim3(BLOCK),
                               0, stream, static_cast<const std::uint16_t*>(x.data),
                               static_cast<const std::uint16_t*>(a_weight.qdata),
                               static_cast<const std::uint16_t*>(b_weight.qdata),
                               static_cast<const float*>(A_log.data),
                               static_cast<const float*>(dt_bias.data),
                               static_cast<float*>(g.data), static_cast<float*>(beta.data),
                               s.part, s.cnt, x.ne[1], ks);
        } else if (wide || !gdn_gating_legacy_small_t()) {
            hipLaunchKernelGGL(bf16_gdn_gating_small_t_wave_kernel,
                               dim3((2 * HEADS * x.ne[1] + BLOCK / WAVE - 1) / (BLOCK / WAVE)),
                               dim3(BLOCK), 0, stream, static_cast<const std::uint16_t*>(x.data),
                               static_cast<const std::uint16_t*>(a_weight.qdata),
                               static_cast<const std::uint16_t*>(b_weight.qdata),
                               static_cast<const float*>(A_log.data),
                               static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                               static_cast<float*>(beta.data), x.ne[1]);
        } else {
            hipLaunchKernelGGL(bf16_gdn_gating_small_t_kernel, dim3((2 * HEADS + 7) / 8),
                               dim3(BLOCK), 0, stream,
                               static_cast<const std::uint16_t*>(x.data),
                               static_cast<const std::uint16_t*>(a_weight.qdata),
                               static_cast<const std::uint16_t*>(b_weight.qdata),
                               static_cast<const float*>(A_log.data),
                               static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                               static_cast<float*>(beta.data), x.ne[1]);
        }
    } else if (gdn_gating_v2_route(gdn_gating_v2_wanted(), x.data, a_weight.qdata, b_weight.qdata)) {
        static const bool banner = [] {
            std::fprintf(stderr, "[gdn-gating] prefill route: wmma_v2 (K32; STARLIGHT_HIP_GDN_GATING_V2=0 -> legacy wmma)\n");
            return true;
        }();
        (void)banner;
        gdn_gating_v2_launches().fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL((bf16_gdn_gating_wmma_v2_kernel<0>),
                           dim3(static_cast<unsigned>((x.ne[1] + 15) / 16)), dim3(192), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint16_t*>(a_weight.qdata),
                           static_cast<const std::uint16_t*>(b_weight.qdata),
                           static_cast<const float*>(A_log.data),
                           static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                           static_cast<float*>(beta.data), x.ne[1]);
    } else {
        hipLaunchKernelGGL(bf16_gdn_gating_wmma_kernel,
                           dim3((2 * HEADS) / 32, static_cast<unsigned>((x.ne[1] + 31) / 32)),
                           dim3(128), 0, stream,
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint16_t*>(a_weight.qdata),
                           static_cast<const std::uint16_t*>(b_weight.qdata),
                           static_cast<const float*>(A_log.data),
                           static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                           static_cast<float*>(beta.data), x.ne[1]);
    }

    STARLIGHT_GPU_CHECK(hipGetLastError());
}


std::size_t
bf16_gdn_norm_gating_capacity_workspace_bytes(
    std::int32_t heads,
    std::int32_t input_rows,
    std::int32_t min_tokens,
    std::int32_t max_tokens)
{
    return bf16_gdn_gating_capacity_workspace_bytes(
        heads,
        input_rows,
        min_tokens,
        max_tokens);
}

void bf16_gdn_norm_gating_dispatch(
    const Tensor& x,
    const Tensor& norm_weight,
    float eps,
    Tensor& h,
    const Weight& a_weight,
    const Weight& b_weight,
    const Tensor& A_log,
    const Tensor& dt_bias,
    WorkspaceArena& ws,
    Tensor& g,
    Tensor& beta,
    GpuStream stream)
{
    constexpr int K = 5120;
    constexpr int HEADS = 48;

    if (x.dtype != DType::BF16 ||
        x.ne[0] != K ||
        x.ne[1] <= 0 ||
        norm_weight.dtype != DType::BF16 ||
        norm_weight.ne[0] != K ||
        h.dtype != DType::BF16 ||
        h.ne[0] != K ||
        h.ne[1] != x.ne[1] ||
        g.dtype != DType::FP32 ||
        g.ne[0] != HEADS ||
        g.ne[1] != x.ne[1] ||
        beta.dtype != DType::FP32 ||
        beta.ne[0] != HEADS ||
        beta.ne[1] != x.ne[1]) {
        throw std::invalid_argument(
            "HIP BF16 GDN norm+gating requires Qwen27 geometry");
    }

    starlight::ops::rmsnorm(
        x,
        norm_weight,
        eps,
        true,
        h,
        stream);

    bf16_gdn_gating_dispatch(
        h,
        a_weight,
        b_weight,
        A_log,
        dt_bias,
        ws,
        g,
        beta,
        stream);
}

}
