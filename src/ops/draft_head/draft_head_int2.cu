#include "draft_head_int2.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cfloat>
#include <cstdio>
#include <mutex>

namespace starlight::ops::detail {

namespace {

constexpr int GROUP = 128;
constexpr int BLOCK_N = 64;
constexpr int KCAND = 8;

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t val) {
    uint32_t u = static_cast<uint32_t>(val) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t rounding = 0x7fffU + ((u >> 16) & 1U);
    u += rounding;
    return static_cast<uint16_t>(u >> 16);
}

__global__ void quantize_head_to_int2_kernel(
    const uint8_t*  __restrict__ codes,
    const uint8_t*  __restrict__ scales,
    const uint16_t* __restrict__ w_bf16,
    bool is_mxfp4, int per32, float inv_weight_divisor,
    uint8_t*  __restrict__ out_wq,
    uint16_t* __restrict__ out_scale,
    uint16_t* __restrict__ out_zs,
    int32_t N, int32_t K) {

    int n = blockIdx.x;
    if (n >= N) return;

    int t = threadIdx.x;
    const int Q = K / 4;
    const int NG = Q / GROUP;

    __shared__ float s_min[128];
    __shared__ float s_max[128];
    __shared__ uint8_t s_q[4][128];

    for (int g = 0; g < NG; ++g) {
        for (int q = 0; q < 4; ++q) {
            int gi = q * NG + g;
            int k = q * Q + g * GROUP + t;

            float val = 0.0f;
            if (is_mxfp4) {
                int group16 = k / 16;
                float wscale = decode_mxfp4_scale_at(scales, n, group16, K, per32, inv_weight_divisor);
                uint8_t packed = codes[static_cast<int64_t>(n) * (K / 2) + (k / 2)];
                val = ((k & 1) == 0 ? kE2M1Table[packed & 0x0F] : kE2M1Table[packed >> 4]) * wscale;
            } else if (w_bf16 != nullptr) {
                val = bf16_to_f32_dev(w_bf16[static_cast<int64_t>(n) * K + k]);
            }

            s_min[t] = val;
            s_max[t] = val;
            __syncthreads();

            for (int s = 64; s > 0; s >>= 1) {
                if (t < s) {
                    s_min[t] = fminf(s_min[t], s_min[t + s]);
                    s_max[t] = fmaxf(s_max[t], s_max[t + s]);
                }
                __syncthreads();
            }

            float lo = s_min[0];
            float hi = s_max[0];
            float sc = fmaxf((hi - lo) / 3.0f, 1e-8f);
            float zp = fminf(fmaxf(roundf(-lo / sc), 0.0f), 3.0f);

            if (t == 0) {
                out_scale[n * (4 * NG) + gi] = f32_to_bf16_dev(4.0f * sc);
                out_zs[n * (4 * NG) + gi]    = f32_to_bf16_dev(4.0f * sc + zp * sc);
            }

            float q_val = fminf(fmaxf(roundf(val / sc + zp), 0.0f), 3.0f);
            s_q[q][t] = static_cast<uint8_t>(q_val);
            __syncthreads();
        }

        uint8_t b0 = s_q[0][t];
        uint8_t b1 = s_q[1][t];
        uint8_t b2 = s_q[2][t];
        uint8_t b3 = s_q[3][t];
        uint8_t packed_byte = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
        out_wq[static_cast<int64_t>(n) * Q + (g * GROUP + t)] = packed_byte;
        __syncthreads();
    }
}

__global__ void draft_head_int2_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t*  __restrict__ Wq,
    const uint16_t* __restrict__ S,
    const uint16_t* __restrict__ ZS,
    uint16_t*       __restrict__ Y,
    float*          __restrict__ BM,
    int32_t*        __restrict__ BI,
    int32_t M, int32_t N, int32_t K,
    int32_t stride_wq, int32_t stride_s, int32_t NBLK) {

    int pid = blockIdx.x;
    int tid = threadIdx.x;
    int row_m = blockIdx.y;

    if (row_m >= M) return;

    int col_n = pid * BLOCK_N + tid;
    bool active_n = (col_n < N);

    const int Q = K / 4;
    const int NG = Q / GROUP;

    const uint16_t* x_row = X + row_m * K;

    float acc = 0.0f;

    if (active_n) {
        const uint8_t* w_row = Wq + col_n * stride_wq;
        const uint16_t* s_row = S + col_n * stride_s;
        const uint16_t* zs_row = ZS + col_n * stride_s;

        for (int g = 0; g < NG; ++g) {
            for (int q = 0; q < 4; ++q) {
                int gi = q * NG + g;
                float scale_val = bf16_to_f32_dev(s_row[gi]);
                float zs_val = bf16_to_f32_dev(zs_row[gi]);

                float dot_val = 0.0f;
                float sum_x = 0.0f;

                const uint16_t* x_ptr = x_row + (q * Q + g * GROUP);
                const uint8_t* w_ptr = w_row + (g * GROUP);

                #pragma unroll 4
                for (int k_idx = 0; k_idx < GROUP; ++k_idx) {
                    uint8_t b = w_ptr[k_idx];
                    uint16_t b16 = b;
                    uint16_t wv_bits;
                    if (q < 3) {
                        wv_bits = ((b16 << (5 - 2 * q)) & 0x60) | 0x3F80;
                    } else {
                        wv_bits = ((b16 >> 1) & 0x60) | 0x3F80;
                    }
                    float w_val = bf16_to_f32_dev(wv_bits);

                    float x_val = bf16_to_f32_dev(x_ptr[k_idx]);
                    dot_val += x_val * w_val;
                    sum_x += x_val;
                }

                acc += dot_val * scale_val - sum_x * zs_val;
            }
        }
    } else {
        acc = -FLT_MAX;
    }

    if (Y != nullptr && active_n) {
        Y[row_m * N + col_n] = f32_to_bf16_dev(acc);
    }

    __shared__ float s_acc[BLOCK_N];
    __shared__ int   s_idx[BLOCK_N];

    s_acc[tid] = active_n ? acc : -FLT_MAX;
    s_idx[tid] = tid;
    __syncthreads();

    if (tid == 0) {
        for (int c = 0; c < KCAND; ++c) {
            float best_val = -FLT_MAX;
            int   best_col = 0;
            for (int i = 0; i < BLOCK_N; ++i) {
                if (s_acc[i] > best_val) {
                    best_val = s_acc[i];
                    best_col = i;
                }
            }

            int out_idx = row_m * (NBLK * KCAND) + (pid * KCAND + c);
            BM[out_idx] = best_val;
            BI[out_idx] = pid * BLOCK_N + best_col;

            s_acc[best_col] = -FLT_MAX;
        }
    }
}

__global__ void draft_head_select_top_r_kernel(
    const float*   __restrict__ BM,
    const int32_t* __restrict__ BI,
    int32_t*       __restrict__ Selected,
    int32_t total_cands, int32_t R) {

    int row_m = blockIdx.x;
    const float* row_bm = BM + row_m * total_cands;
    const int32_t* row_bi = BI + row_m * total_cands;
    int32_t* row_out = Selected + row_m * R;

    if (threadIdx.x == 0) {
        for (int r = 0; r < R; ++r) {
            float best_val = -FLT_MAX;
            int   best_idx = 0;
            for (int i = 0; i < total_cands; ++i) {
                float v = row_bm[i];
                if (v > best_val) {
                    bool already = false;
                    int32_t tok = row_bi[i];
                    for (int prev = 0; prev < r; ++prev) {
                        if (row_out[prev] == tok) {
                            already = true;
                            break;
                        }
                    }
                    if (!already) {
                        best_val = v;
                        best_idx = i;
                    }
                }
            }
            row_out[r] = row_bi[best_idx];
        }
    }
}

__global__ void rerank_exact_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t*  __restrict__ codes,
    const uint8_t*  __restrict__ scales,
    const uint16_t* __restrict__ w_bf16,
    bool is_mxfp4, int per32, float inv_weight_divisor,
    const int32_t*  __restrict__ IDX,
    float*          __restrict__ OUT,
    int32_t M, int32_t N, int32_t K, int32_t R) {

    int m = blockIdx.x;
    int r = blockIdx.y;

    if (m >= M || r >= R) return;

    int32_t target_tok = IDX[m * R + r];
    if (target_tok < 0 || target_tok >= N) {
        if (threadIdx.x == 0) { OUT[m * R + r] = -FLT_MAX; }
        return;
    }

    const uint16_t* x_row = X + m * K;
    float acc = 0.0f;

    if (is_mxfp4) {
        const int64_t code_row = static_cast<int64_t>(target_tok) * (K / 2);
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            int group16 = k / 16;
            float wscale = decode_mxfp4_scale_at(scales, target_tok, group16, K, per32, inv_weight_divisor);
            uint8_t packed = codes[code_row + (k / 2)];
            float wv = ((k & 1) == 0 ? kE2M1Table[packed & 0x0F] : kE2M1Table[packed >> 4]) * wscale;
            float xv = bf16_to_f32_dev(x_row[k]);
            acc += xv * wv;
        }
    } else if (w_bf16 != nullptr) {
        const uint16_t* w_row = w_bf16 + static_cast<int64_t>(target_tok) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float xv = bf16_to_f32_dev(x_row[k]);
            float wv = bf16_to_f32_dev(w_row[k]);
            acc += xv * wv;
        }
    }

    __shared__ float s_red[256];
    s_red[threadIdx.x] = acc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_red[threadIdx.x] += s_red[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        OUT[m * R + r] = s_red[0];
    }
}

__global__ void draft_head_scatter_kernel(
    uint16_t* __restrict__ Logits,
    const int32_t* __restrict__ Selected,
    const float*   __restrict__ Exact,
    int32_t M, int32_t N, int32_t R,
    bool topk_only) {

    int m = blockIdx.x;
    if (m >= M) return;

    uint16_t* logit_row = Logits + static_cast<int64_t>(m) * N;

    if (topk_only) {
        for (int n = threadIdx.x; n < N; n += blockDim.x) {
            logit_row[n] = 0xFF80;
        }
        __syncthreads();
    }

    if (threadIdx.x < R) {
        int tok = Selected[m * R + threadIdx.x];
        float val = Exact[m * R + threadIdx.x];
        if (tok >= 0 && tok < N) {
            logit_row[tok] = f32_to_bf16_dev(val);
        }
    }
}

}

const DraftHeadInt2WeightsDev& get_or_init_draft_head_int2(
    const Weight& output_head,
    hipStream_t stream) {

    static std::mutex s_mu;
    std::lock_guard<std::mutex> lock(s_mu);

    static DraftHeadInt2WeightsDev s_dev{};
    static void* s_d_wq = nullptr;
    static void* s_d_scale = nullptr;
    static void* s_d_zs = nullptr;
    static const void* s_last_key = nullptr;

    if (s_last_key == output_head.qdata && s_d_wq != nullptr) {
        return s_dev;
    }

    const int32_t N = output_head.n;
    const int32_t K = output_head.k;
    const int32_t Q = K / 4;
    const int32_t NG = Q / GROUP;
    const int32_t total_groups = 4 * NG;

    const std::size_t bytes_wq = static_cast<std::size_t>(N) * Q;
    const std::size_t bytes_s = static_cast<std::size_t>(N) * total_groups * sizeof(uint16_t);

    if (s_d_wq == nullptr) {
        hipMalloc(&s_d_wq, bytes_wq);
        hipMalloc(&s_d_scale, bytes_s);
        hipMalloc(&s_d_zs, bytes_s);
    }

    const bool is_mxfp4 = (output_head.qtype == QType::NVFP4);
    const detail::Mxfp4Shadow* sh = is_mxfp4 ? detail::mxfp4_shadow_get(output_head.qdata) : nullptr;
    const int per32 = detail::mxfp4_shadow_per32(sh);
    const float inv_divisor = output_head.weight_scale_divisor != 0.0f
                                  ? (1.0f / output_head.weight_scale_divisor)
                                  : 1.0f;

    const uint8_t* codes = static_cast<const uint8_t*>(output_head.qdata);
    const uint8_t* scales = static_cast<const uint8_t*>(output_head.scales);
    const uint16_t* w_bf16 = (output_head.qtype == QType::BF16_CTRL || output_head.qtype == QType::FP32_CTRL)
                                 ? static_cast<const uint16_t*>(output_head.payload)
                                 : nullptr;

    std::fprintf(stderr,
                 "[D2-INT2-HEAD] Quantizing output_head (%d, %d) to 2-bit group-%d quarter-split (%.2f MB)... ",
                 N, K, GROUP, (bytes_wq + 2 * bytes_s) / (1024.0 * 1024.0));
    std::fflush(stderr);

    dim3 grid(N);
    dim3 block(128);
    hipLaunchKernelGGL(
        quantize_head_to_int2_kernel,
        grid, block, 0, stream,
        codes, scales, w_bf16,
        is_mxfp4, per32, inv_divisor,
        static_cast<uint8_t*>(s_d_wq),
        static_cast<uint16_t*>(s_d_scale),
        static_cast<uint16_t*>(s_d_zs),
        N, K);

    hipStreamSynchronize(stream);
    std::fprintf(stderr, "Done.\n");
    std::fflush(stderr);

    s_dev.wq = static_cast<const uint8_t*>(s_d_wq);
    s_dev.scale = static_cast<const uint16_t*>(s_d_scale);
    s_dev.zs = static_cast<const uint16_t*>(s_d_zs);
    s_dev.n = N;
    s_dev.k = K;
    s_dev.stride_wq = Q;
    s_dev.stride_s = total_groups;

    s_last_key = output_head.qdata;
    return s_dev;
}

void launch_draft_head_int2_coarse(
    const Tensor& x_hidden,
    const DraftHeadInt2WeightsDev& w,
    Tensor& block_maxes,
    Tensor& block_indices,
    Tensor* y_logits,
    hipStream_t stream) {

    const int32_t M = x_hidden.ne[1];
    const int32_t K = w.k;
    const int32_t N = w.n;
    const int32_t NBLK = (N + BLOCK_N - 1) / BLOCK_N;

    dim3 grid(NBLK, M);
    dim3 block(BLOCK_N);

    uint16_t* y_ptr = (y_logits != nullptr) ? static_cast<uint16_t*>(y_logits->data) : nullptr;

    hipLaunchKernelGGL(
        draft_head_int2_kernel,
        grid, block, 0, stream,
        static_cast<const uint16_t*>(x_hidden.data),
        w.wq, w.scale, w.zs,
        y_ptr,
        static_cast<float*>(block_maxes.data),
        static_cast<int32_t*>(block_indices.data),
        M, N, K,
        w.stride_wq, w.stride_s, NBLK);
}

void launch_draft_head_select_top_r(
    const Tensor& block_maxes,
    const Tensor& block_indices,
    Tensor& selected_indices,
    int32_t r_candidates,
    hipStream_t stream) {

    const int32_t M = selected_indices.ne[1] > 0 ? selected_indices.ne[1] : 1;
    const int32_t total_cands = block_maxes.ne[0];

    hipLaunchKernelGGL(
        draft_head_select_top_r_kernel,
        dim3(M), dim3(1), 0, stream,
        static_cast<const float*>(block_maxes.data),
        static_cast<const int32_t*>(block_indices.data),
        static_cast<int32_t*>(selected_indices.data),
        total_cands, r_candidates);
}

void launch_draft_head_rerank_exact(
    const Tensor& x_hidden,
    const Weight& output_head,
    const Tensor& selected_indices,
    Tensor& reranked_logits,
    int32_t r_candidates,
    hipStream_t stream) {

    const int32_t M = x_hidden.ne[1];
    const int32_t N = output_head.n;
    const int32_t K = output_head.k;

    const bool is_mxfp4 = (output_head.qtype == QType::NVFP4);
    const detail::Mxfp4Shadow* sh = is_mxfp4 ? detail::mxfp4_shadow_get(output_head.qdata) : nullptr;
    const int per32 = detail::mxfp4_shadow_per32(sh);
    const float inv_divisor = output_head.weight_scale_divisor != 0.0f
                                  ? (1.0f / output_head.weight_scale_divisor)
                                  : 1.0f;

    const uint8_t* codes = static_cast<const uint8_t*>(output_head.qdata);
    const uint8_t* scales = static_cast<const uint8_t*>(output_head.scales);
    const uint16_t* w_bf16 = (output_head.qtype == QType::BF16_CTRL || output_head.qtype == QType::FP32_CTRL)
                                 ? static_cast<const uint16_t*>(output_head.payload)
                                 : nullptr;

    dim3 grid(M, r_candidates);
    dim3 block(256);

    hipLaunchKernelGGL(
        rerank_exact_kernel,
        grid, block, 0, stream,
        static_cast<const uint16_t*>(x_hidden.data),
        codes, scales, w_bf16,
        is_mxfp4, per32, inv_divisor,
        static_cast<const int32_t*>(selected_indices.data),
        static_cast<float*>(reranked_logits.data),
        M, N, K, r_candidates);
}

void launch_draft_head_scatter_rerank(
    Tensor& logits,
    const Tensor& selected_indices,
    const Tensor& reranked_logits,
    int32_t r_candidates,
    bool topk_only,
    hipStream_t stream) {

    const int32_t M = selected_indices.ne[1] > 0 ? selected_indices.ne[1] : 1;
    const int32_t N = (logits.ne[0] == M) ? logits.ne[1] : logits.ne[0];

    dim3 grid(M);
    dim3 block(256);

    hipLaunchKernelGGL(
        draft_head_scatter_kernel,
        grid, block, 0, stream,
        static_cast<uint16_t*>(logits.data),
        static_cast<const int32_t*>(selected_indices.data),
        static_cast<const float*>(reranked_logits.data),
        M, N, r_candidates,
        topk_only);
}

__global__ void draft_head_direct_lattice_candidates_kernel(
    const int32_t* __restrict__ Selected,
    const float*   __restrict__ Logits,
    int32_t*       __restrict__ CandIds,
    uint16_t*      __restrict__ Unary,
    int32_t M, int32_t R, int32_t K) {

    int m = blockIdx.x;
    if (m >= M) return;

    const int32_t* in_tok = Selected + m * R;
    const float*   in_val = Logits + m * R;
    int32_t*       out_tok = CandIds + m * K;
    uint16_t*      out_val = Unary + m * K;

    __shared__ float   s_val[64];
    __shared__ int32_t s_tok[64];

    int tid = threadIdx.x;
    if (tid < R && tid < 64) {
        s_val[tid] = in_val[tid];
        s_tok[tid] = in_tok[tid];
    } else if (tid < 64) {
        s_val[tid] = -FLT_MAX;
        s_tok[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            float best_v = -FLT_MAX;
            int   best_idx = -1;
            for (int r = 0; r < R && r < 64; ++r) {
                if (s_val[r] > best_v) {
                    best_v = s_val[r];
                    best_idx = r;
                }
            }
            if (best_idx >= 0) {
                out_tok[k] = s_tok[best_idx];
                out_val[k] = f32_to_bf16_dev(best_v);
                s_val[best_idx] = -FLT_MAX;
            } else {
                out_tok[k] = 0;
                out_val[k] = f32_to_bf16_dev(-FLT_MAX);
            }
        }
    }
}

void launch_draft_head_direct_lattice_candidates(
    const Tensor& selected_indices,
    const Tensor& reranked_logits,
    Tensor& cand_ids,
    Tensor& unary,
    int32_t r_candidates,
    int32_t top_k,
    hipStream_t stream) {

    const int32_t M = selected_indices.ne[1] > 0 ? selected_indices.ne[1] : 1;
    dim3 grid(M);
    dim3 block(64);

    hipLaunchKernelGGL(
        draft_head_direct_lattice_candidates_kernel,
        grid, block, 0, stream,
        static_cast<const int32_t*>(selected_indices.data),
        static_cast<const float*>(reranked_logits.data),
        static_cast<int32_t*>(cand_ids.data),
        static_cast<uint16_t*>(unary.data),
        M, r_candidates, top_k);
}

}
