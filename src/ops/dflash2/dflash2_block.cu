#include "ops/dflash2/dflash2_block.cuh"
#include "ops/dflash2/dflash2_attention.cuh"

#include "core/route_print.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace starlight::ops::dflash2 {

namespace {

inline void check_launch(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("dflash2 ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

__global__ void dflash2_conv_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ base,
                                    const __nv_bfloat16* __restrict__ proj_out,
                                    __nv_bfloat16* __restrict__ out,
                                    int C, int T, int n_groups, int kernel,
                                    int group_size, int side, int block_size,
                                    const __nv_bfloat16* __restrict__ residual = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T) { return; }
    const int tok = idx / C;
    const int c   = idx % C;
    const int b = tok / block_size;
    const int p = tok % block_size;
    const int g = c / group_size;

    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        if (p - k < 0) { continue; }
        const int proj_rows = kConvSides * kernel * n_groups;
        const size_t r = static_cast<size_t>(side * (kernel * n_groups) + k * n_groups + g);
        const float delta = __bfloat162float(proj_out[static_cast<size_t>(tok) * proj_rows + r]);
        const float w =
            __bfloat162float(
                base[static_cast<size_t>(c) * kernel * kConvSides + k * kConvSides + side]) +
            delta;
        acc += w * __bfloat162float(
            x[static_cast<size_t>(b * block_size + (p - k)) * C + c]);
    }
    if (residual != nullptr) {
        acc += __bfloat162float(residual[static_cast<size_t>(tok) * C + c]);
    }
    out[static_cast<size_t>(tok) * C + c] = __float2bfloat16_rn(acc);
}

__global__ void dflash2_edge_scores_kernel(const __nv_bfloat16* __restrict__ next_rows,
                                           const __nv_bfloat16* __restrict__ prev_rows,
                                           const __nv_bfloat16* __restrict__ gate,
                                           const __nv_bfloat16* __restrict__ unary,
                                           __nv_bfloat16* __restrict__ scores,
                                           int top_k, int n_pred, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = top_k * n_pred;
    if (idx >= total) { return; }
    const int pred = idx / top_k;
    const int cand = idx % top_k;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc += __bfloat162float(next_rows[static_cast<size_t>(cand) * R + r]) *
               __bfloat162float(prev_rows[static_cast<size_t>(pred) * R + r]) *
               __bfloat162float(gate[r]);
    }
    acc += __bfloat162float(unary[cand]);
    scores[idx] = __float2bfloat16_rn(acc);
}

constexpr int kEdgeStagedThreads = 256;
constexpr std::size_t kEdgeStagedMaxSmem = 48 * 1024;

__global__ void __launch_bounds__(kEdgeStagedThreads) dflash2_edge_scores_staged_kernel(
    const __nv_bfloat16* __restrict__ next_rows, const __nv_bfloat16* __restrict__ prev_rows,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ unary,
    __nv_bfloat16* __restrict__ scores, int top_k, int n_pred, int R) {
    extern __shared__ unsigned edge_smem[];
    const int words  = R >> 1;
    const int stride = words + 1;
    unsigned* gate_s = edge_smem;
    unsigned* next_s = gate_s + words;
    unsigned* prev_s = next_s + top_k * stride;

    const int vec_per_row = R >> 3;
    const int total_vec   = (1 + top_k + n_pred) * vec_per_row;
    for (int v = static_cast<int>(threadIdx.x); v < total_vec; v += kEdgeStagedThreads) {
        const int row = v / vec_per_row;
        const int q   = v - row * vec_per_row;
        const uint4* src;
        unsigned* dst;
        if (row == 0) {
            src = reinterpret_cast<const uint4*>(gate);
            dst = gate_s;
        } else if (row <= top_k) {
            src = reinterpret_cast<const uint4*>(next_rows + static_cast<std::size_t>(row - 1) * R);
            dst = next_s + (row - 1) * stride;
        } else {
            src = reinterpret_cast<const uint4*>(prev_rows + static_cast<std::size_t>(row - 1 - top_k) * R);
            dst = prev_s + (row - 1 - top_k) * stride;
        }
        const uint4 w = src[q];
        dst[4 * q + 0] = w.x;
        dst[4 * q + 1] = w.y;
        dst[4 * q + 2] = w.z;
        dst[4 * q + 3] = w.w;
    }
    __syncthreads();

    const int idx = static_cast<int>(threadIdx.x);
    if (idx >= top_k * n_pred) { return; }
    const int pred = idx / top_k;
    const int cand = idx % top_k;
    const unsigned* nr = next_s + cand * stride;
    const unsigned* pr = prev_s + pred * stride;
    float acc = 0.0f;
#pragma unroll 8
    for (int j = 0; j < words; ++j) {
        const unsigned n2 = nr[j];
        const unsigned p2 = pr[j];
        const unsigned g2 = gate_s[j];
        acc += __uint_as_float(n2 << 16) * __uint_as_float(p2 << 16) * __uint_as_float(g2 << 16);
        acc += __uint_as_float(n2 & 0xffff0000u) * __uint_as_float(p2 & 0xffff0000u) * __uint_as_float(g2 & 0xffff0000u);
    }
    acc += __bfloat162float(unary[cand]);
    scores[idx] = __float2bfloat16_rn(acc);
}

bool edge_scores_direct_pinned() {
    const char* v = std::getenv("STARLIGHT_DFLASH2_EDGE_SCORES");
    return v != nullptr && std::strcmp(v, "direct") == 0;
}

std::size_t edge_scores_staged_smem_bytes(int top_k, int n_pred, int R) {
    const std::size_t words  = static_cast<std::size_t>(R) / 2;
    const std::size_t stride = words + 1;
    return (words + static_cast<std::size_t>(top_k + n_pred) * stride) * sizeof(unsigned);
}

bool edge_scores_staged_ok(const void* next_rows, const void* prev_rows, const void* gate, int top_k, int n_pred, int R) {
    if (edge_scores_direct_pinned()) { return false; }
    if (top_k * n_pred > kEdgeStagedThreads || R % 8 != 0) { return false; }
    for (const void* p : {next_rows, prev_rows, gate}) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 15u) != 0) { return false; }
    }
    return edge_scores_staged_smem_bytes(top_k, n_pred, R) <= kEdgeStagedMaxSmem;
}

__global__ void dflash2_repeat_single_pred_kernel(__nv_bfloat16* __restrict__ scores,
                                                  int top_k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= top_k * (top_k - 1)) { return; }
    const int pi = 1 + idx / top_k;
    const int i = idx % top_k;
    scores[static_cast<size_t>(pi) * top_k + i] = scores[i];
}

}

void launch_conv(const __nv_bfloat16* x, const __nv_bfloat16* base,
                 const __nv_bfloat16* proj_out, __nv_bfloat16* out,
                 int C, int T, int n_groups, int kernel,
                 int group_size, int side, int block_size, cudaStream_t stream,
                 const __nv_bfloat16* residual) {
    if (C == 0 || T == 0) { return; }
    if (n_groups <= 0 || n_groups * group_size != C) {
        throw std::invalid_argument("dflash2 conv: C (" + std::to_string(C) +
                                    ") != n_groups (" + std::to_string(n_groups) +
                                    ") * group_size (" + std::to_string(group_size) + ")");
    }
    if (side < 0 || side >= kConvSides) {
        throw std::invalid_argument("dflash2 conv: side out of range [0," +
                                    std::to_string(kConvSides) + ")");
    }
    if (block_size <= 0 || T % block_size != 0) {
        throw std::invalid_argument("dflash2 conv: tokens (" + std::to_string(T) +
                                    ") must tile whole blocks of " +
                                    std::to_string(block_size));
    }
    const int total = C * T;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    dflash2_conv_kernel<<<grid, block, 0, stream>>>(x, base, proj_out, out, C, T,
                                                    n_groups, kernel, group_size,
                                                    side, block_size, residual);
    check_launch(cudaGetLastError(), "conv kernel");
}

void launch_edge_scores(const __nv_bfloat16* next_rows, const __nv_bfloat16* prev_rows,
                        const __nv_bfloat16* gate, const __nv_bfloat16* unary,
                        __nv_bfloat16* scores,
                        int top_k, int n_pred, int R, cudaStream_t stream) {
    if (top_k <= 0 || n_pred < 0 || R <= 0) {
        throw std::invalid_argument("dflash2 edge_scores: invalid shape (" +
                                    std::to_string(top_k) + ", " +
                                    std::to_string(n_pred) + ", " +
                                    std::to_string(R) + ")");
    }
    if (top_k * n_pred == 0) { return; }
    const int total = top_k * n_pred;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    if (edge_scores_staged_ok(next_rows, prev_rows, gate, top_k, n_pred, R)) {
        const std::size_t smem = edge_scores_staged_smem_bytes(top_k, n_pred, R);
        starlight::route_print_once("dflash2 edge_scores: kernel=staged_smem");
        dflash2_edge_scores_staged_kernel<<<1, kEdgeStagedThreads, smem, stream>>>(
            next_rows, prev_rows, gate, unary, scores, top_k, n_pred, R);
        check_launch(cudaGetLastError(), "edge_scores staged kernel");
        return;
    }
    starlight::route_print_once("dflash2 edge_scores: kernel=direct");
    dflash2_edge_scores_kernel<<<grid, block, 0, stream>>>(next_rows, prev_rows,
                                                           gate, unary, scores,
                                                           top_k, n_pred, R);
    check_launch(cudaGetLastError(), "edge_scores kernel");
}

const char* edge_scores_route(const void* next_rows, const void* prev_rows, const void* gate,
                              int top_k, int n_pred, int R) {
    return edge_scores_staged_ok(next_rows, prev_rows, gate, top_k, n_pred, R) ? "staged_smem" : "direct";
}

void launch_repeat_single_pred(__nv_bfloat16* scores, size_t scores_capacity,
                               int top_k, cudaStream_t stream) {
    if (scores_capacity < static_cast<size_t>(top_k) * static_cast<size_t>(top_k)) {
        throw std::invalid_argument(
            "dflash2 repeat_single_pred: scores capacity " +
            std::to_string(scores_capacity) + " < top_k*top_k (" +
            std::to_string(static_cast<size_t>(top_k) * top_k) +
            "); allocate the full lattice row (see header contract)");
    }
    if (top_k <= 1) { return; }
    const size_t total = static_cast<size_t>(top_k) * (top_k - 1);
    const int block = 256;
    const int grid = static_cast<int>((total + block - 1) / block);
    dflash2_repeat_single_pred_kernel<<<grid, block, 0, stream>>>(scores, top_k);
    check_launch(cudaGetLastError(), "repeat kernel");
}


namespace {
__global__ void dflash2_block_input_kernel(const __nv_bfloat16* __restrict__ anchor_emb,
                                           const __nv_bfloat16* __restrict__ mask_emb,
                                           __nv_bfloat16* __restrict__ out, int C,
                                           int block_size, int lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cols = block_size * lanes;
    if (idx >= C * cols) { return; }
    const int col = idx / C;
    const int d   = idx % C;
    const int lane = col / block_size;
    const int j = col % block_size;
    out[idx] = (j == 0) ? anchor_emb[static_cast<std::size_t>(lane) * C + d]
                        : mask_emb[d];
}
}

void launch_block_input_assemble(const __nv_bfloat16* anchor_emb, const __nv_bfloat16* mask_emb,
                                 __nv_bfloat16* out, int C,
                                 int lanes, int block_size, cudaStream_t stream) {
    if (C <= 0) {
        throw std::invalid_argument("dflash2 block_input: C must be positive");
    }
    if (lanes < 1 || lanes > kDFlash2MaxLanes) {
        throw std::invalid_argument("dflash2 block_input: lanes (" + std::to_string(lanes) +
                                    ") outside [1," + std::to_string(kDFlash2MaxLanes) + "] (kDFlash2MaxLanes)");
    }
    if (block_size < 2) {
        throw std::invalid_argument("dflash2 block_input: block_size must be >= 2, got " +
                                    std::to_string(block_size));
    }
    if (!anchor_emb || !mask_emb || !out) {
        throw std::invalid_argument("dflash2 block_input: null operand");
    }
    const int cols = block_size * lanes;
    const int total = C * cols;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    dflash2_block_input_kernel<<<grid, block, 0, stream>>>(anchor_emb, mask_emb, out, C,
                                                           block_size, lanes);
    check_launch(cudaGetLastError(), "block_input kernel");
}

namespace {
__global__ void dflash2_block_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k_src, const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ pool_k, __nv_bfloat16* __restrict__ pool_v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    int T, int lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kDFlash2HeadDim * kDFlash2HeadsKV * T * lanes;
    if (idx >= total) { return; }
    const int d    = idx % kDFlash2HeadDim;
    int rest       = idx / kDFlash2HeadDim;
    const int kvh  = rest % kDFlash2HeadsKV;
    rest /= kDFlash2HeadsKV;
    const int t    = rest % T;
    const int lane = rest / T;
    if (t >= counts[lane]) { return; }
    const int col  = lane * T + t;
    const int slot = positions[col] & (kDFlash2Window - 1);
    const std::size_t src =
        static_cast<std::size_t>(d) +
        static_cast<std::size_t>(kDFlash2HeadDim) * (kvh + kDFlash2HeadsKV * static_cast<std::size_t>(col));
    const std::size_t dst =
        static_cast<std::size_t>(d) +
        static_cast<std::size_t>(kDFlash2HeadDim) *
            (static_cast<std::size_t>(slot) +
             static_cast<std::size_t>(kDFlash2Window) * (kvh + kDFlash2HeadsKV * static_cast<std::size_t>(lane)));
    pool_k[dst] = k_src[src];
    pool_v[dst] = v_src[src];
}
}

void launch_block_kv_append(const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                            __nv_bfloat16* pool_k, __nv_bfloat16* pool_v,
                            const std::int32_t* positions, const std::int32_t* counts, int T,
                            int lanes, cudaStream_t stream) {
    if (T < 1 || T > kDFlash2Window) {
        throw std::invalid_argument("dflash2 kv_append: T (" + std::to_string(T) +
                                    ") outside [1," + std::to_string(kDFlash2Window) + "]");
    }
    if (lanes < 1 || lanes > kDFlash2MaxLanes) {
        throw std::invalid_argument("dflash2 kv_append: lanes (" + std::to_string(lanes) +
                                    ") outside [1," + std::to_string(kDFlash2MaxLanes) + "]");
    }
    if (!k_src || !v_src || !pool_k || !pool_v || !positions || !counts) {
        throw std::invalid_argument("dflash2 kv_append: null operand");
    }
    const int total = kDFlash2HeadDim * kDFlash2HeadsKV * T * lanes;
    const int block = 256;
    dflash2_block_kv_append_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        k_src, v_src, pool_k, pool_v, positions, counts, T, lanes);
    check_launch(cudaGetLastError(), "kv_append kernel");
}

}
