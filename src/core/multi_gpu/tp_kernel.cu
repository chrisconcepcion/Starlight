#include "core/multi_gpu/multi_gpu_hip_addendum.h"
#include "core/multi_gpu/tp_kernel.h"

#include "starlight/ops/linear.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_verify_f8mma_config.h"

#include <cuda_bf16.h>
#include "ops/linear/q2/q2_launch.h"
#include "ops/linear/q5/q5_launch.h"
#include "ops/linear/q6/q6_launch.h"
#include "ops/linear/w8/w8_launch.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace starlight::multi_gpu {
namespace {

int copy_grid_blocks(std::size_t n_vec4, int threads) {
    static const int kMaxCopyBlocks = [] {
        int sms = 36;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                   0) != cudaSuccess) {
            cudaGetLastError();
        }
        return sms * 8;
    }();
    const std::size_t want = (n_vec4 + threads - 1) / threads;
    return static_cast<int>(std::min<std::size_t>(want, static_cast<std::size_t>(kMaxCopyBlocks)));
}

}

void tp_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream,
             WorkspaceArena* workspace, ops::detail::Xf8sPlanes* round_planes) {
    const int k = x.ne[0];
    const int t = x.ne[1];
    const int n = out.ne[0];
    if (k <= 0 || t <= 0 || n <= 0 || n % weight.group != 0) {
    }
    if (k <= 0 || t <= 0 || n <= 0) {
        throw std::runtime_error("tp_gemv: invalid shape");
    }
    if (weight.n != n || weight.k != k) {
        throw std::runtime_error("tp_gemv: weight n/k mismatch x/out");
    }
    if (k % 32 != 0) {
        throw std::runtime_error("tp_gemv: k must be a multiple of 32 (groupwise)");
    }
    if (x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::runtime_error("tp_gemv: x/out must be 2-D");
    }
    if (weight.qtype == QType::NVFP4) {
        const bool a16_wide =
            t > 8 && t <= ops::nvfp4_small_t_mma_max_t() &&
            ops::detail::nvfp4_small_t_mma_would_admit(x, weight, out);
        if (t > 8 && !a16_wide) {
            if (workspace == nullptr) {
                throw std::runtime_error(
                    "tp_gemv: NVFP4 t>8 requires the serve workspace (local dispatch + W4A4 "
                    "scratch); refusing the 4-arg linear escape");
            }
            ops::linear(x, weight, out, ops::LinearPolicy::AllowA4, *workspace, stream);
        } else {
            ops::detail::nvfp4_dispatch(x, weight, out, ops::LinearPolicy::A16Only, nullptr,
                                        stream);
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            throw std::runtime_error(std::string("tp_gemv launch failed: ") + cudaGetErrorString(e));
        }
        return;
    }
    if (t > 8) {
        ops::linear(x, weight, out, stream);
        return;
    }
    switch (weight.qtype) {
        case QType::Q4G64_F16S:
            if (t >= 2 && t <= 8 && starlight::env_flag("STARLIGHT_Q4_VERIFY_F8MMA",
                                                     ops::detail::q4_verify_f8mma_default_on()) &&
                starlight::ops::detail::q4_verify_f8mma_admits_shape(k) && workspace != nullptr) {
                starlight::route_print_once(
                    "tp_gemv: ACCEPT route=q4_verify_f8mma_r8 format=Q4G64_F16S door=tp_kernel/Q4 t=%d n=%d k=%d",
                    t, weight.n, weight.k);
                ops::detail::launch_q4_verify_f8mma(x, weight, out, stream, workspace, round_planes);
                return;
            }
            if (t == 1 && starlight::env_flag("STARLIGHT_TP_T1_GEMV_Q4", true)) {
                starlight::route_print_once(
                    "tp_gemv: ACCEPT route=q4_gemv_r1_w8_direct format=Q4G64_F16S door=tp_kernel/Q4 t=%d n=%d k=%d",
                    t, weight.n, weight.k);
                ops::detail::launch_q4_gemv_r1_w8_direct(x, weight, out, stream);
            } else if (t <= 4) {
                if (t == 1) {
                    starlight::route_print_once(
                        "tp_gemv: SIMT-FALLBACK route=q4_simt_r8_c4 format=Q4G64_F16S door=tp_kernel/Q4 t=%d n=%d k=%d t1_switch=%d",
                        t, weight.n, weight.k,
                        starlight::env_flag("STARLIGHT_TP_T1_GEMV_Q4", true) ? 1 : 0);
                }
                ops::detail::launch_q4_simt_r8_c4(x, weight, out, stream);
            } else if (t == 5) {
                ops::detail::launch_q4_simt_r8_c5(x, weight, out, stream);
            } else {
                ops::detail::launch_q4_simt_r8_c8(x, weight, out, stream);
            }
            break;
        case QType::Q5G64_F16S:
            if (t >= 2 && t <= 8 && starlight::env_flag("STARLIGHT_Q5_VERIFY_F8MMA",
                                                     ops::detail::q5_verify_f8mma_default_on()) &&
                starlight::ops::detail::q4_verify_f8mma_admits_shape(k) && workspace != nullptr) {
                starlight::route_print_once(
                    "tp_gemv: ACCEPT route=q5_verify_f8mma_r8 format=Q5G64_F16S door=tp_kernel/Q5 t=%d n=%d k=%d",
                    t, weight.n, weight.k);
                ops::detail::launch_q5_verify_f8mma(x, weight, out, stream, workspace, round_planes);
                return;
            }
            if (t <= 4) {
                ops::detail::launch_q5_simt_r8_c4(x, weight, out, stream);
            } else if (t == 5) {
                ops::detail::launch_q5_simt_r8_c5(x, weight, out, stream);
            } else {
                ops::detail::launch_q5_simt_r8_c8(x, weight, out, stream);
            }
            break;
        case QType::Q6G64_F16S:
            if (t <= 4) {
                ops::detail::launch_q6_simt_r8_c4(x, weight, out, stream);
            } else if (t == 5) {
                ops::detail::launch_q6_simt_r8_c5(x, weight, out, stream);
            } else {
                ops::detail::launch_q6_simt_r8_c8(x, weight, out, stream);
            }
            break;
        case QType::W8G32_F16S:
            if (t <= 4) {
                ops::detail::launch_w8_simt_r8_c4(x, weight, out, stream);
            } else if (t == 5) {
                ops::detail::launch_w8_simt_r8_c5(x, weight, out, stream);
            } else {
                ops::detail::launch_w8_simt_r8_c8(x, weight, out, stream);
            }
            break;
        case QType::Q2G64_F16S:
            if (t >= 2 && t <= 8 &&
                starlight::env_flag("STARLIGHT_Q2_VERIFY_F8MMA",
                                 ops::detail::q2_verify_f8mma_default_on()) &&
                starlight::ops::detail::q2_verify_f8mma_admits_shape(k) && workspace != nullptr) {
                starlight::route_print_once(
                    "tp_gemv: ACCEPT route=q2_verify_f8mma_r8 format=Q2G64_F16S door=tp_kernel/Q2 "
                    "t=%d n=%d k=%d arm=%s",
                    t, weight.n, weight.k,
                    starlight::ops::detail::q2_quad_codebook_env_on()  ? "quad"
                    : starlight::ops::detail::q2_pair_codebook_env_on() ? "pair"
                                                                     : "lattice");
                ops::detail::launch_q2_verify_f8mma(x, weight, out, stream, workspace, round_planes);
                return;
            }
            ops::linear(x, weight, out, stream);
            break;
        case QType::Q1G64_F16S:
            if (t >= 2 && t <= 8 && workspace != nullptr &&
                starlight::ops::detail::q2_verify_f8mma_admits_shape(k)) {
                starlight::route_print_once(
                    "tp_gemv: ACCEPT route=q1_verify_f8mma_r8 format=Q1G64_F16S door=tp_kernel/Q1 "
                    "t=%d n=%d k=%d",
                    t, weight.n, weight.k);
                ops::detail::launch_q2_verify_f8mma(x, weight, out, stream, workspace, round_planes);
                return;
            }
            ops::linear(x, weight, out, stream);
            break;
        case QType::Q3G64_F16S:
            ops::linear(x, weight, out, stream);
            break;
        case QType::IQ4_XS:
        case QType::IQ3_S:
        case QType::IQ3_XXS:
            ops::linear(x, weight, out, stream);
            break;
        default:
            throw std::runtime_error("tp_gemv: unsupported qtype");
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("tp_gemv launch failed: ") + cudaGetErrorString(e));
    }
}

namespace {
__global__ void axpy_bf16_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::uint64_t n8) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) { return; }
    const uint4 d = reinterpret_cast<const uint4*>(src)[i];
    uint4 out;
    {
        auto in8 = reinterpret_cast<const __nv_bfloat16*>(&d);
        auto o8 = reinterpret_cast<__nv_bfloat16*>(&out);
        for (int j = 0; j < 8; ++j) {
            o8[j] = __float2bfloat16_rn(__bfloat162float(dst[i * 8 + j]) + __bfloat162float(in8[j]));
        }
    }
    reinterpret_cast<uint4*>(dst)[i] = out;
}
}

void tp_axpy_bf16(Tensor& dst, const Tensor& src, cudaStream_t stream) {
    const std::uint64_t n = static_cast<std::uint64_t>(dst.numel());
    if (n == 0) { return; }
    if (n % 8 != 0) { throw std::runtime_error("tp_axpy_bf16: numel must be a multiple of 8"); }
    const std::uint64_t n8 = n / 8;
    constexpr int threads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>((n8 + threads - 1) / threads);
    axpy_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst.data),
        reinterpret_cast<const __nv_bfloat16*>(src.data), n8);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("tp_axpy_bf16 launch failed: ") + cudaGetErrorString(e));
    }
}

namespace {

__global__ void local_argmax_bf16_kernel(const __nv_bfloat16* logits, int n_rows, int rank_offset,
                                         float* out_vals, int* out_tokens, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* col = logits + static_cast<std::int64_t>(t) * n_rows;

    float max_v = -1e38f;
    int max_idx = -1;

    for (int i = threadIdx.x; i < n_rows; i += blockDim.x) {
        float v = __bfloat162float(col[i]);
        if (v > max_v) {
            max_v   = v;
            max_idx = i;
        }
    }

    for (int mask = 16; mask > 0; mask /= 2) {
        float ov = __shfl_xor_sync(0xffffffff, max_v, mask);
        int oi   = __shfl_xor_sync(0xffffffff, max_idx, mask);
        if (ov > max_v || (ov == max_v && oi < max_idx)) {
            max_v   = ov;
            max_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    const int lane = threadIdx.x % 32;
    const int wid  = threadIdx.x / 32;

    if (lane == 0) {
        s_val[wid] = max_v;
        s_idx[wid] = max_idx;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = blockDim.x / 32;
        max_v   = (lane < num_warps) ? s_val[lane] : -1e38f;
        max_idx = (lane < num_warps) ? s_idx[lane] : -1;
        for (int mask = 16; mask > 0; mask /= 2) {
            float ov = __shfl_xor_sync(0xffffffff, max_v, mask);
            int oi   = __shfl_xor_sync(0xffffffff, max_idx, mask);
            if (ov > max_v || (ov == max_v && oi < max_idx)) {
                max_v   = ov;
                max_idx = oi;
            }
        }
        if (lane == 0) {
            out_vals[t]   = max_v;
            out_tokens[t] = max_idx + rank_offset;
        }
    }
}

__global__ void merge_argmax_kernel(const float* vals0, const int* tokens0,
                                    const float* vals1, const int* tokens1,
                                    int* out_tokens, int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        const float v0 = vals0[t];
        const float v1 = vals1[t];
        out_tokens[t] = (v1 > v0) ? tokens1[t] : tokens0[t];
    }
}

}

void tp_local_argmax(const Tensor& logits, int rank_offset, Tensor& out_vals, Tensor& out_tokens,
                     cudaStream_t stream) {
    const int n_rows = logits.ne[0];
    const int T      = logits.ne[1];
    constexpr int threads = 256;
    local_argmax_bf16_kernel<<<T, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data), n_rows, rank_offset,
        reinterpret_cast<float*>(out_vals.data), reinterpret_cast<int*>(out_tokens.data), T);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("tp_local_argmax launch failed: ") + cudaGetErrorString(e));
    }
}

void tp_merge_argmax(const Tensor& vals0, const Tensor& tokens0,
                     const Tensor& vals1, const Tensor& tokens1,
                     Tensor& out_tokens, cudaStream_t stream) {
    const int T = out_tokens.ne[0];
    merge_argmax_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<const float*>(vals0.data), reinterpret_cast<const int*>(tokens0.data),
        reinterpret_cast<const float*>(vals1.data), reinterpret_cast<const int*>(tokens1.data),
        reinterpret_cast<int*>(out_tokens.data), T);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("tp_merge_argmax launch failed: ") + cudaGetErrorString(e));
    }
}

namespace {

__global__ void unpack_qkv_strided_kernel(const __nv_bfloat16* __restrict__ qkv,
                                          __nv_bfloat16* __restrict__ q,
                                          __nv_bfloat16* __restrict__ k,
                                          __nv_bfloat16* __restrict__ gate,
                                          __nv_bfloat16* __restrict__ v,
                                          int q_loc, int kv_loc, int T) {
    const std::int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int64_t stride = blockDim.x * gridDim.x;
    const std::int64_t qkv_loc = 2 * q_loc + 2 * kv_loc;
    const std::int64_t lanes = static_cast<std::int64_t>(T) * qkv_loc;

    for (std::int64_t idx = tid; idx < lanes; idx += stride) {
        const std::int64_t t = idx / qkv_loc;
        const std::int64_t i = idx % qkv_loc;
        const __nv_bfloat16* qkv_t = qkv + t * qkv_loc;
        __nv_bfloat16* q_t = q + t * q_loc;
        __nv_bfloat16* k_t = k + t * kv_loc;
        __nv_bfloat16* g_t = gate + t * q_loc;
        __nv_bfloat16* v_t = v + t * kv_loc;
        if (i < q_loc) {
            q_t[i] = qkv_t[i];
        } else if (i < q_loc + kv_loc) {
            k_t[i - q_loc] = qkv_t[i];
        } else if (i < 2 * q_loc + kv_loc) {
            g_t[i - q_loc - kv_loc] = qkv_t[i];
        } else {
            v_t[i - 2 * q_loc - kv_loc] = qkv_t[i];
        }
    }
}

__global__ void unpack_gbeta_strided_kernel(const float* __restrict__ g_full,
                                            const float* __restrict__ beta_full,
                                            float* __restrict__ g_dst,
                                            float* __restrict__ beta_dst,
                                            int g_offset, int v_loc, int H_full, int T) {
    const std::int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int64_t stride = blockDim.x * gridDim.x;
    const std::int64_t lanes = static_cast<std::int64_t>(T) * v_loc;

    for (std::int64_t idx = tid; idx < lanes; idx += stride) {
        const std::int64_t t = idx / v_loc;
        const std::int64_t i = idx % v_loc;
        g_dst[t * v_loc + i] = g_full[t * H_full + g_offset + i];
        beta_dst[t * v_loc + i] = beta_full[t * H_full + g_offset + i];
    }
}

}

void tp_unpack_qkv_strided(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                           int q_loc, int kv_loc, int T, cudaStream_t stream) {
    constexpr int threads = 256;
    const int qkv_loc = 2 * q_loc + 2 * kv_loc;
    const int blocks = copy_grid_blocks(static_cast<std::size_t>(qkv_loc) * T / 8, threads);
    unpack_qkv_strided_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data),
        reinterpret_cast<__nv_bfloat16*>(q.data),
        reinterpret_cast<__nv_bfloat16*>(k.data),
        reinterpret_cast<__nv_bfloat16*>(gate.data),
        reinterpret_cast<__nv_bfloat16*>(v.data),
        q_loc, kv_loc, T);
}

void tp_unpack_gbeta_strided(const Tensor& g_full, const Tensor& beta_full, Tensor& g_dst,
                             Tensor& beta_dst, int g_offset, int v_loc, int H_full, int T,
                             cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = copy_grid_blocks(static_cast<std::size_t>(v_loc) * T / 8, threads);
    unpack_gbeta_strided_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(g_full.data),
        reinterpret_cast<const float*>(beta_full.data),
        reinterpret_cast<float*>(g_dst.data),
        reinterpret_cast<float*>(beta_dst.data),
        g_offset, v_loc, H_full, T);
}

namespace {
__global__ void pack_split_2_kernel(const __nv_bfloat16* __restrict__ a,
                                    const __nv_bfloat16* __restrict__ b,
                                    __nv_bfloat16* __restrict__ dst,
                                    int A, int B, int T) {
    const std::int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int64_t stride = blockDim.x * gridDim.x;
    const std::int64_t AB = A + B;
    const std::int64_t lanes = static_cast<std::int64_t>(T) * AB;

    for (std::int64_t idx = tid; idx < lanes; idx += stride) {
        const std::int64_t t = idx / AB;
        const std::int64_t i = idx % AB;
        __nv_bfloat16* dst_t = dst + t * AB;
        if (i < A) {
            dst_t[i] = a[t * A + i];
        } else {
            dst_t[i] = b[t * B + (i - A)];
        }
    }
}
}

void tp_pack_split_2(const Tensor& a, const Tensor& b, Tensor& dst, int A, int B, int T,
                     cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = copy_grid_blocks(static_cast<std::size_t>(A + B) * T / 8, threads);
    pack_split_2_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a.data),
        reinterpret_cast<const __nv_bfloat16*>(b.data),
        reinterpret_cast<__nv_bfloat16*>(dst.data),
        A, B, T);
}

namespace {
__global__ void unpack_gdn_qkvz_kernel(const __nv_bfloat16* __restrict__ qkv,
                                       __nv_bfloat16* __restrict__ qkv_conv,
                                       __nv_bfloat16* __restrict__ z,
                                       int qkv_rows, int z_rows, int T) {
    const std::int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int64_t stride = blockDim.x * gridDim.x;
    const std::int64_t total_rows = qkv_rows + z_rows;
    const std::int64_t lanes = static_cast<std::int64_t>(T) * total_rows;

    for (std::int64_t idx = tid; idx < lanes; idx += stride) {
        const std::int64_t t = idx / total_rows;
        const std::int64_t i = idx % total_rows;
        if (i < qkv_rows) {
            qkv_conv[t * qkv_rows + i] = qkv[t * total_rows + i];
        } else {
            z[t * z_rows + (i - qkv_rows)] = qkv[t * total_rows + i];
        }
    }
}
}

void tp_unpack_gdn_qkvz(const Tensor& qkv, Tensor& qkv_conv, Tensor& z, int qkv_rows, int z_rows,
                        int T, cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = copy_grid_blocks(static_cast<std::size_t>(qkv_rows + z_rows) * T / 8, threads);
    unpack_gdn_qkvz_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data),
        reinterpret_cast<__nv_bfloat16*>(qkv_conv.data),
        reinterpret_cast<__nv_bfloat16*>(z.data),
        qkv_rows, z_rows, T);
}

void tp_unpack_split_2(const Tensor& src, Tensor& a, Tensor& b, int A, int B, int T,
                       cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = copy_grid_blocks(static_cast<std::size_t>(A + B) * T / 8, threads);
    unpack_gdn_qkvz_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src.data),
        reinterpret_cast<__nv_bfloat16*>(a.data),
        reinterpret_cast<__nv_bfloat16*>(b.data),
        A, B, T);
}

}
