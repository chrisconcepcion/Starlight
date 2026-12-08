#include "ops/kvarn/kvarn_tile_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::ops::kvarn {
namespace {

constexpr int kD       = kKvarnTileD;
constexpr int kG       = kKvarnTileG;
constexpr int kThreads = 256;
#ifndef KSINKHORN_ITERS
#define KSINKHORN_ITERS 4
#endif
constexpr int kSinkhornIters = KSINKHORN_ITERS;

constexpr float kClampStdMin = 1e-4f;
constexpr float kClampStdMax = 1e4f;
constexpr float kClampLogMin = -10.0f;
constexpr float kClampLogMax = 10.0f;

struct TileShared {
    float X[kD * kG];
    float rA[kD];
    float cB[kG];
    float rA2[kD];
    float cB2[kG];
    float best_rA[kD];
    float best_cB[kG];
    float best_spread;
};

constexpr std::size_t kSharedBytes = sizeof(TileShared);

__device__ __forceinline__ void clamp_std(float& v) {
    v = fminf(fmaxf(v, kClampStdMin), kClampStdMax);
}
__device__ __forceinline__ float clamp_log(float v) {
    return fminf(fmaxf(v, kClampLogMin), kClampLogMax);
}

__device__ void fwht_along_channel(float* X) {
    for (int len = 1; len < kD; len <<= 1) {
        for (int idx = threadIdx.x; idx < kD * kG; idx += kThreads) {
            const int i = idx / kG;
            const int j = idx % kG;
            if ((i % (2 * len)) < len) {
                const float u = X[i * kG + j];
                const float v = X[(i + len) * kG + j];
                X[i * kG + j]         = u + v;
                X[(i + len) * kG + j] = u - v;
            }
        }
        __syncthreads();
    }
    const float norm = 1.0f / sqrtf(static_cast<float>(kD));
    for (int idx = threadIdx.x; idx < kD * kG; idx += kThreads) {
        X[idx] *= norm;
    }
    __syncthreads();
}

template <bool IS_V>
__device__ void sinkhorn_iter(TileShared& s) {
    if (!IS_V) {
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            float sum_sq = 0.0f;
            const float r_exp = expf(s.rA[i]);
            for (int j = 0; j < kG; ++j) {
                const float val = s.X[i * kG + j] * r_exp * expf(s.cB[j]);
                sum_sq += val * val;
            }
            float std_val = sqrtf(sum_sq / static_cast<float>(kG));
            clamp_std(std_val);
            s.rA2[i] = clamp_log(s.rA[i] - logf(std_val));
        }
    } else {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            float sum_sq = 0.0f;
            const float r_exp = expf(s.cB[j]);
            for (int i = 0; i < kD; ++i) {
                const float val = s.X[i * kG + j] * r_exp * expf(s.rA[i]);
                sum_sq += val * val;
            }
            float std_val = sqrtf(sum_sq / static_cast<float>(kD));
            clamp_std(std_val);
            s.cB2[j] = clamp_log(s.cB[j] - logf(std_val));
        }
    }
    __syncthreads();

    if (!IS_V) {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            float sum_sq = 0.0f;
            const float c_exp = expf(s.cB[j]);
            for (int i = 0; i < kD; ++i) {
                const float val = s.X[i * kG + j] * expf(s.rA2[i]) * c_exp;
                sum_sq += val * val;
            }
            float std_val = sqrtf(sum_sq / static_cast<float>(kD));
            clamp_std(std_val);
            s.cB2[j] = clamp_log(s.cB[j] - logf(std_val));
        }
    } else {
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            float sum_sq = 0.0f;
            const float c_exp = expf(s.rA[i]);
            for (int j = 0; j < kG; ++j) {
                const float val = s.X[i * kG + j] * expf(s.cB2[j]) * c_exp;
                sum_sq += val * val;
            }
            float std_val = sqrtf(sum_sq / static_cast<float>(kG));
            clamp_std(std_val);
            s.rA2[i] = clamp_log(s.rA[i] - logf(std_val));
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kD; i += kThreads) {
        s.rA[i] = s.rA2[i];
    }
    for (int j = threadIdx.x; j < kG; j += kThreads) {
        s.cB[j] = s.cB2[j];
    }
    __syncthreads();

    float min_std = FLT_MAX;
    float max_std = 0.0f;
    auto consider = [&](float std_val) {
        min_std = fminf(min_std, std_val);
        max_std = fmaxf(max_std, std_val);
    };
    if (!IS_V) {
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            float sum_sq = 0.0f;
            const float r_exp = expf(s.rA[i]);
            for (int j = 0; j < kG; ++j) {
                const float val = s.X[i * kG + j] * r_exp * expf(s.cB[j]);
                sum_sq += val * val;
            }
            consider(sqrtf(sum_sq / static_cast<float>(kG)));
        }
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            float sum_sq = 0.0f;
            const float c_exp = expf(s.cB[j]);
            for (int i = 0; i < kD; ++i) {
                const float val = s.X[i * kG + j] * expf(s.rA[i]) * c_exp;
                sum_sq += val * val;
            }
            consider(sqrtf(sum_sq / static_cast<float>(kD)));
        }
    } else {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            float sum_sq = 0.0f;
            const float r_exp = expf(s.cB[j]);
            for (int i = 0; i < kD; ++i) {
                const float val = s.X[i * kG + j] * r_exp * expf(s.rA[i]);
                sum_sq += val * val;
            }
            consider(sqrtf(sum_sq / static_cast<float>(kD)));
        }
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            float sum_sq = 0.0f;
            const float c_exp = expf(s.rA[i]);
            for (int j = 0; j < kG; ++j) {
                const float val = s.X[i * kG + j] * expf(s.cB[j]) * c_exp;
                sum_sq += val * val;
            }
            consider(sqrtf(sum_sq / static_cast<float>(kG)));
        }
    }

    __shared__ float red_mn[8], red_mx[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        min_std = fminf(min_std, __shfl_xor_sync(0xffffffffu, min_std, off));
        max_std = fmaxf(max_std, __shfl_xor_sync(0xffffffffu, max_std, off));
    }
    if (lane == 0) {
        red_mn[wid] = min_std;
        red_mx[wid] = max_std;
    }
    __syncthreads();
    __shared__ float take_flag;
    if (threadIdx.x == 0) {
        float mn = FLT_MAX, mx = 0.0f;
        for (int w = 1; w < 8; ++w) {
            mn = fminf(mn, red_mn[w]);
            mx = fmaxf(mx, red_mx[w]);
        }
        const float spread = (mn > 1e-8f) ? (mx / mn) : 1e8f;
        take_flag          = (spread < s.best_spread);
        if (take_flag) {
            s.best_spread = spread;
        }
    }
    __syncthreads();
    if (take_flag) {
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            s.best_rA[i] = s.rA[i];
        }
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            s.best_cB[j] = s.cB[j];
        }
    }
    __syncthreads();
}

template <bool IS_V>
__device__ void load_tile(const __nv_bfloat16* in, TileShared& s) {
    if (!IS_V) {
        for (int idx = threadIdx.x; idx < kD * kG; idx += kThreads) {
            s.X[idx] = __bfloat162float(in[idx]);
        }
    } else {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            for (int i = 0; i < kD; ++i) {
                s.X[i * kG + j] = __bfloat162float(in[j * kD + i]);
            }
        }
    }
    if (threadIdx.x == 0) {
        s.best_spread = FLT_MAX;
    }
    for (int i = threadIdx.x; i < kD; i += kThreads) {
        s.rA[i]     = 0.0f;
        s.rA2[i]    = 0.0f;
        s.best_rA[i] = 0.0f;
    }
    for (int j = threadIdx.x; j < kG; j += kThreads) {
        s.cB[j]     = 0.0f;
        s.cB2[j]    = 0.0f;
        s.best_cB[j] = 0.0f;
    }
    __syncthreads();
}


template <int BITS>
__device__ __forceinline__ void kvarn_pack_row(const std::uint8_t* codes, int n,
                                               std::uint8_t* out) {
    constexpr std::uint32_t kMax = (1u << BITS) - 1u;
    std::uint32_t acc = 0;
    int have = 0;
    int byte = 0;
    for (int j = 0; j < n; ++j) {
        acc |= static_cast<std::uint32_t>(codes[j] & kMax) << have;
        have += BITS;
        while (have >= 8) {
            out[byte++] = static_cast<std::uint8_t>(acc & 0xFFu);
            acc >>= 8;
            have -= 8;
        }
    }
    if (have > 0) { out[byte++] = static_cast<std::uint8_t>(acc & 0xFFu); }
}

template <int BITS>
__device__ __forceinline__ void kvarn_unpack_row(const std::uint8_t* src, int n,
                                                 std::uint8_t* codes) {
    constexpr std::uint32_t kMask = (1u << BITS) - 1u;
    std::uint32_t acc = 0;
    int have     = 0;
    int byte     = 0;
    for (int j = 0; j < n; ++j) {
        while (have < BITS) {
            acc |= static_cast<std::uint32_t>(src[byte++]) << have;
            have += 8;
        }
        codes[j] = static_cast<std::uint8_t>(acc & kMask);
        acc >>= BITS;
        have -= BITS;
    }
}

template <bool IS_V, int BITS>
__global__ void quantize_tile_kernel(const __nv_bfloat16* in, std::uint8_t* q_packed,
                                     float* scale_a , float* zp_a ,
                                     float* scale_b ) {
    const int T   = static_cast<int>(blockIdx.x);
    const int tstride_in = kD * kG;
    const int tstride_q  = (IS_V ? kG : kD) * ((IS_V ? kD : kG) * BITS / 8);
    const int tstride_sA = 1152, tstride_zp = 1152, tstride_sB = 1152;
    const __nv_bfloat16* Ti = in + static_cast<std::size_t>(T) * tstride_in;
    std::uint8_t* Tq = q_packed + static_cast<std::size_t>(T) * tstride_q;
    float* TsA = scale_a + static_cast<std::size_t>(T) * tstride_sA;
    float* Tzp = zp_a + static_cast<std::size_t>(T) * tstride_zp;
    float* TsB = scale_b + static_cast<std::size_t>(T) * tstride_sB;
    constexpr int kMaxCode  = (1 << BITS) - 1;
    constexpr int kRowBytes = (IS_V ? kD : kG) * BITS / 8;
    constexpr int row_bytes = kRowBytes;
    extern __shared__ char shared[];
    TileShared& s = *reinterpret_cast<TileShared*>(shared);

    load_tile<IS_V>(Ti, s);
    fwht_along_channel(s.X);
    for (int iter = 0; iter < kSinkhornIters; ++iter) {
        sinkhorn_iter<IS_V>(s);
    }

    if (!IS_V) {
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            float lo = 0.0f, hi = 0.0f;
            std::uint8_t q[kG];
            const float r_exp = expf(s.best_rA[i]);
            for (int j = 0; j < kG; ++j) {
                const float b = s.X[i * kG + j] * r_exp * expf(s.best_cB[j]);
                if (j == 0) {
                    lo = b;
                    hi = b;
                } else {
                    lo = fminf(lo, b);
                    hi = fmaxf(hi, b);
                }
                q[j] = 0;
            }
            const float scale = (hi > lo) ? ((hi - lo) / static_cast<float>(kMaxCode)) : 1e-6f;
            const float zp    = lo;
            const float exp_neg_r = expf(-s.best_rA[i]);
            TsA[i] = scale * exp_neg_r;
            Tzp[i] = zp * exp_neg_r;
            for (int j = 0; j < kG; ++j) {
                const float b   = s.X[i * kG + j] * r_exp * expf(s.best_cB[j]);
                const float qf  = roundf((b - zp) / scale);
                q[j]            = static_cast<std::uint8_t>(
                    fminf(fmaxf(qf, 0.0f), static_cast<float>(kMaxCode)));
            }
            kvarn_pack_row<BITS>(q, kG, Tq + i * row_bytes);
        }
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            TsB[j] = expf(-s.best_cB[j]);
        }
    } else {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            float lo = 0.0f, hi = 0.0f;
            std::uint8_t q[kD];
            const float r_exp = expf(s.best_cB[j]);
            for (int i = 0; i < kD; ++i) {
                const float b = s.X[i * kG + j] * r_exp * expf(s.best_rA[i]);
                if (i == 0) {
                    lo = b;
                    hi = b;
                } else {
                    lo = fminf(lo, b);
                    hi = fmaxf(hi, b);
                }
                q[i] = 0;
            }
            const float scale     = (hi > lo) ? ((hi - lo) / static_cast<float>(kMaxCode)) : 1e-6f;
            const float zp        = lo;
            const float exp_neg_r = expf(-s.best_cB[j]);
            TsA[j] = scale * exp_neg_r;
            Tzp[j] = zp * exp_neg_r;
            for (int i = 0; i < kD; ++i) {
                const float b  = s.X[i * kG + j] * r_exp * expf(s.best_rA[i]);
                const float qf = roundf((b - zp) / scale);
                q[i]           = static_cast<std::uint8_t>(
                    fminf(fmaxf(qf, 0.0f), static_cast<float>(kMaxCode)));
            }
            kvarn_pack_row<BITS>(q, kD, Tq + j * row_bytes);
        }
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            TsB[i] = expf(-s.best_rA[i]);
        }
    }
}

template <bool IS_V, int BITS>
__global__ void dequantize_tile_kernel(const std::uint8_t* q_packed, const float* scale_a,
                                       const float* zp_a, const float* scale_b,
                                       __nv_bfloat16* out) {
    extern __shared__ char shared[];
    TileShared& s = *reinterpret_cast<TileShared*>(shared);

    if (!IS_V) {
        constexpr int kRowBytes = kG * BITS / 8;
        for (int i = threadIdx.x; i < kD; i += kThreads) {
            const float s_col = scale_a[i];
            const float zp    = zp_a[i];
            std::uint8_t q[kG];
            kvarn_unpack_row<BITS>(q_packed + i * kRowBytes, kG, q);
            for (int j = 0; j < kG; ++j) {
                s.X[i * kG + j] =
                    (static_cast<float>(q[j]) * s_col + zp) * scale_b[j];
            }
        }
    } else {
        constexpr int kVRowBytes = kD * BITS / 8;
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            const float s_row = scale_a[j];
            const float zp    = zp_a[j];
            std::uint8_t q[kD];
            kvarn_unpack_row<BITS>(q_packed + j * kVRowBytes, kD, q);
            for (int i = 0; i < kD; ++i) {
                s.X[i * kG + j] =
                    (static_cast<float>(q[i]) * s_row + zp) * scale_b[i];
            }
        }
    }
    __syncthreads();
    fwht_along_channel(s.X);

    if (!IS_V) {
        for (int idx = threadIdx.x; idx < kD * kG; idx += kThreads) {
            out[idx] = __float2bfloat16(s.X[idx]);
        }
    } else {
        for (int j = threadIdx.x; j < kG; j += kThreads) {
            for (int i = 0; i < kD; ++i) {
                out[j * kD + i] = __float2bfloat16(s.X[i * kG + j]);
            }
        }
    }
}

template <typename Kernel>
inline void configure_kernel(Kernel kernel, const char* what) {
    const cudaError_t attr = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSharedBytes));
    if (attr != cudaSuccess) {
        throw std::runtime_error(std::string("kvarn tile ") + what + ": " +
                                 cudaGetErrorString(attr));
    }
}

inline void check_launch(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("kvarn tile ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

}

template <bool IS_V>
inline void launch_quantize_tile(int bits, const void* in, std::uint8_t* q_packed,
                                 float* scale_a, float* zp_a, float* scale_b,
                                 cudaStream_t stream, const char* what, int ntiles = 1) {
#define KVQ_LAUNCH(B)                                                             \
    case B:                                                                        \
        configure_kernel(quantize_tile_kernel<IS_V, B>, what);                     \
        quantize_tile_kernel<IS_V, B><<<(ntiles), kThreads, kSharedBytes, stream>>>(\
            reinterpret_cast<const __nv_bfloat16*>(in), q_packed, scale_a, zp_a, scale_b); \
        break;
    switch (bits) {
        KVQ_LAUNCH(2) KVQ_LAUNCH(3) KVQ_LAUNCH(4) KVQ_LAUNCH(5)
        KVQ_LAUNCH(6) KVQ_LAUNCH(7) KVQ_LAUNCH(8)
        default: throw std::invalid_argument("kvarn width must be in [2,8]");
    }
#undef KVQ_LAUNCH
    check_launch(what);
}

template <bool IS_V>
inline void launch_dequantize_tile(int bits, const std::uint8_t* q_packed, const float* scale_a,
                                   const float* zp_a, const float* scale_b, void* out,
                                   cudaStream_t stream, const char* what) {
    switch (bits) {
#define KVERN_DEQ_CASE(B)                                                          \
        case B:                                                                    \
            configure_kernel(dequantize_tile_kernel<IS_V, B>, what);               \
            dequantize_tile_kernel<IS_V, B>                                        \
                <<<1, kThreads, kSharedBytes, stream>>>(                           \
                    q_packed, scale_a, zp_a, scale_b,                              \
                    reinterpret_cast<__nv_bfloat16*>(out));                        \
            break;
        KVERN_DEQ_CASE(2)
        KVERN_DEQ_CASE(3)
        KVERN_DEQ_CASE(4)
        KVERN_DEQ_CASE(5)
        KVERN_DEQ_CASE(6)
        KVERN_DEQ_CASE(7)
        KVERN_DEQ_CASE(8)
#undef KVERN_DEQ_CASE
        default: throw std::invalid_argument("kvarn width must be in [2,8]");
    }
    check_launch(what);
}

void quantize_k_tile_gpu(const void* in_k_bf16, std::uint8_t* q_packed, float* s_col,
                         float* zp, float* s_row, cudaStream_t stream, int bits) {
    launch_quantize_tile<false>(bits <= 0 ? 4 : bits, in_k_bf16, q_packed, s_col, zp, s_row,
                                stream, "quantize_k");
}
void quantize_k_tile_gpu_batch(const void* in_k_bf16, std::uint8_t* q_packed, float* s_col,
                               float* zp, float* s_row, int ntiles, cudaStream_t stream, int bits) {
    launch_quantize_tile<false>(bits <= 0 ? 4 : bits, in_k_bf16, q_packed, s_col, zp, s_row,
                                stream, "quantize_k", ntiles);
}

void dequantize_k_tile_gpu(const std::uint8_t* q_packed, const float* s_col, const float* zp,
                           const float* s_row, void* out_k_bf16, cudaStream_t stream, int bits) {
    launch_dequantize_tile<false>(bits <= 0 ? 4 : bits, q_packed, s_col, zp, s_row,
                                  out_k_bf16, stream, "dequantize_k");
}

void quantize_v_tile_gpu(const void* in_v_bf16, std::uint8_t* q_packed, float* s_row,
                         float* zp, float* s_col, cudaStream_t stream, int bits) {
    launch_quantize_tile<true>(bits <= 0 ? 2 : bits, in_v_bf16, q_packed, s_row, zp, s_col,
                               stream, "quantize_v");
}
void quantize_v_tile_gpu_batch(const void* in_v_bf16, std::uint8_t* q_packed, float* s_row,
                               float* zp, float* s_col, int ntiles, cudaStream_t stream, int bits) {
    launch_quantize_tile<true>(bits <= 0 ? 2 : bits, in_v_bf16, q_packed, s_row, zp, s_col,
                               stream, "quantize_v", ntiles);
}

void dequantize_v_tile_gpu(const std::uint8_t* q_packed, const float* s_row, const float* zp,
                           const float* s_col, void* out_v_bf16, cudaStream_t stream, int bits) {
    launch_dequantize_tile<true>(bits <= 0 ? 2 : bits, q_packed, s_row, zp, s_col,
                                 out_v_bf16, stream, "dequantize_v");
}

}
