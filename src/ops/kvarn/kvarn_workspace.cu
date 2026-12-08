#include "starlight/ops/kvarn_workspace.h"
#include "ops/kvarn/kvarn_tile_cuda.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops {
namespace {

constexpr int kD = 256;
constexpr int kG = 64;

__global__ void scatter_kvarn_tile_kernel(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                          const std::int32_t* positions, __nv_bfloat16* k_tile,
                                          __nv_bfloat16* v_tile, int heads, int T, int t0) {
    const int t_local = static_cast<int>(blockIdx.x);
    const int h       = static_cast<int>(blockIdx.y);
    const int d       = static_cast<int>(threadIdx.x);
    if (t_local >= T || h >= heads || d >= kD) { return; }
    const int t    = t0 + t_local;
    const int slot = positions[t] & (kG - 1);
    const __nv_bfloat16 kval = k[d + kD * (h + heads * t)];
    const __nv_bfloat16 vval = v[d + kD * (h + heads * t)];
    k_tile[slot + kG * (d + kD * h)] = kval;
    v_tile[d + kD * (slot + kG * h)] = vval;
}

__global__ void store_kvarn_scales_kernel(__half* dst, const float* src, int layer, int head,
                                          int page, int n_layers, int n_heads, int n_pages) {
    const int f = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
    if (f >= kKvarnScalesPerTile) { return; }
    const int idx = f + kKvarnScalesPerTile * (layer + n_layers * (head + n_heads * page));
    dst[idx]      = __float2half(src[f]);
}

constexpr int kK4v4TileBytes  = 972;
constexpr int kK4v4ExpBase    = 960;
constexpr int kK4v4GroupCount = 6;

__global__ void store_kvarn_scales_k4v4_kernel(std::uint8_t* dst, const float* src, int layer,
                                               int head, int page, int n_layers, int n_heads,
                                               int n_pages) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= kK4v4GroupCount) { return; }
    constexpr int kBase[kK4v4GroupCount] = {0, 256, 512, 576, 832, 1088};
    constexpr int kDst[kK4v4GroupCount] = {0, 256, 512, 576, 832, 896};
    constexpr int kSize[kK4v4GroupCount] = {256, 256, 64, 256, 64, 64};
    const int idx = kK4v4TileBytes * (layer + n_layers * (head + n_heads * page));
    std::uint8_t* out = dst + idx;
    const int n       = kSize[g];

    extern __shared__ float red[];
    const int f = static_cast<int>(threadIdx.x);
    const float v = f < n ? src[kBase[g] + f] : 0.0f;
    red[threadIdx.x] = fabsf(v);
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (f < s) { red[f] = fmaxf(red[f], red[f + s]); }
        __syncthreads();
    }
    __shared__ float s_exp;
    if (f == 0) {
        const float mx = fmaxf(red[0], 1e-30f);
        float e = mx / 448.0f;
        e = exp2f(ceilf(log2f(e)));
        s_exp = e;
        *reinterpret_cast<__half*>(out + kK4v4ExpBase + 2 * g) = __float2half(e);
    }
    __syncthreads();
    if (f < n) {
        out[kDst[g] + f] =
            static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v / s_exp, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void load_kvarn_scales_kernel(const __half* src, float* dst, int layer, int head,
                                         int page, int n_layers, int n_heads, int n_pages) {
    const int f = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
    if (f >= kKvarnScalesPerTile) { return; }
    const int idx = f + kKvarnScalesPerTile * (layer + n_layers * (head + n_heads * page));
    dst[f]        = __half2float(src[idx]);
}

__global__ void load_kvarn_scales_k4v4_kernel(const std::uint8_t* src, float* dst, int layer,
                                              int head, int page, int n_layers, int n_heads,
                                              int n_pages) {
    constexpr int kTile[kK4v4GroupCount] = {0, 256, 512, 576, 832, 896};
    constexpr int kScr[kK4v4GroupCount]  = {0, 256, 512, 576, 832, 1088};
    constexpr int kSize[kK4v4GroupCount] = {256, 256, 64, 256, 64, 64};
    const int g = static_cast<int>(blockIdx.x);
    if (g >= kK4v4GroupCount) { return; }
    const std::uint8_t* tile =
        src + static_cast<std::size_t>(kK4v4TileBytes) * (layer + n_layers * (head + n_heads * page));
    const float exp =
        __half2float(*reinterpret_cast<const __half*>(tile + kK4v4ExpBase + 2 * g));
    const int f = static_cast<int>(threadIdx.x);
    if (f < kSize[g]) {
        dst[kScr[g] + f] =
            __half2float(__nv_cvt_fp8_to_halfraw(tile[kTile[g] + f], __NV_E4M3)) * exp;
    }
}

}

void kvarn_scatter_tile_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                               KvarnLayerWorkspace& workspace, int t0, int count,
                               cudaStream_t stream) {
    if (count <= 0) { return; }
    const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(workspace.kv_heads), 1u);
    scatter_kvarn_tile_kernel<<<grid, kD, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<__nv_bfloat16*>(workspace.k_tile.data),
        static_cast<__nv_bfloat16*>(workspace.v_tile.data), workspace.kv_heads,
        count, t0);
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::int32_t> hp(static_cast<std::size_t>(count));
        CUDA_CHECK(cudaMemcpy(hp.data(), positions.data + t0,
                              static_cast<std::size_t>(count) * 4, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> kt(kG * kD * workspace.kv_heads);
        CUDA_CHECK(cudaMemcpy(kt.data(), workspace.k_tile.data,
                              kt.size() * 2, cudaMemcpyDeviceToHost));
        std::uint64_t hsh = 0xcbf29ce484222325ULL;
        for (auto x : kt) { hsh ^= x; hsh *= 1099511628211ULL; }
        std::fprintf(stderr, "[SCATTER] pos=[%d..%d] count=%d tile_hash=%016llx tail=%d\n",
                     hp.front(), hp.back(), count, (unsigned long long)hsh,
                     workspace.tail_count);
    }
}

void kvarn_store_scales_launch(Tensor scales, const float* src_device, int layer, int head,
                               int page, cudaStream_t stream) {
    if (scales.dtype == DType::U8) {
        store_kvarn_scales_k4v4_kernel<<<kK4v4GroupCount, 256, 256 * sizeof(float), stream>>>(
            static_cast<std::uint8_t*>(scales.data), src_device, layer, head, page, scales.ne[0],
            scales.ne[1], scales.ne[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    store_kvarn_scales_kernel<<<(kKvarnScalesPerTile + 255) / 256, 256, 0, stream>>>(
        static_cast<__half*>(scales.data), src_device, layer, head, page, scales.ne[0],
        scales.ne[1], scales.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void kvarn_load_scales_launch(Tensor scales, float* dst_device, int layer, int head, int page,
                              cudaStream_t stream) {
    if (scales.dtype == DType::U8) {
        load_kvarn_scales_k4v4_kernel<<<kK4v4GroupCount, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(scales.data), dst_device, layer, head, page,
            scales.ne[0], scales.ne[1], scales.ne[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    load_kvarn_scales_kernel<<<(kKvarnScalesPerTile + 255) / 256, 256, 0, stream>>>(
        static_cast<const __half*>(scales.data), dst_device, layer, head, page, scales.ne[0],
        scales.ne[1], scales.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void kvarn_quantize_head_k(const void* k_tile_head, std::uint8_t* q, float* s_col, float* zp,
                           float* s_row, cudaStream_t stream, int bits) {
    kvarn::quantize_k_tile_gpu(k_tile_head, q, s_col, zp, s_row, stream, bits);
}

void kvarn_dequant_head_k(const std::uint8_t* q, const float* s_col, const float* zp,
                          const float* s_row, void* k_tile_head, cudaStream_t stream, int bits) {
    kvarn::dequantize_k_tile_gpu(q, s_col, zp, s_row, k_tile_head, stream, bits);
}

void kvarn_quantize_head_v(const void* v_tile_head, std::uint8_t* q, float* s_row, float* zp,
                           float* s_col, cudaStream_t stream, int bits) {
    kvarn::quantize_v_tile_gpu(v_tile_head, q, s_row, zp, s_col, stream, bits);
}
void kvarn_quantize_heads_launch(const void* k_tile, std::uint8_t* k_dst, float* scales,
                                 int heads, int kb_bytes, int bits, cudaStream_t stream,
                                 bool is_mtp = false) {
    if (heads <= 0) return;
    if (heads == 1) { kvarn_quantize_head_k(k_tile, k_dst, scales, scales + 256, scales + 512, stream, bits); return; }
    kvarn::quantize_k_tile_gpu_batch(k_tile, k_dst, scales, scales + 256, scales + 512, heads, stream, bits);
}
void kvarn_quantize_vheads_launch(const void* v_tile, std::uint8_t* v_dst, float* scales,
                                  int heads, int vb_bytes, int bits, cudaStream_t stream,
                                  bool is_mtp = false) {
    if (heads <= 0) return;
    if (heads == 1) { kvarn_quantize_head_v(v_tile, v_dst, scales + 1088, scales + 832, scales + 576, stream, bits); return; }
    kvarn::quantize_v_tile_gpu_batch(v_tile, v_dst, scales + 1088, scales + 832, scales + 576, heads, stream, bits);
}

void kvarn_dequant_head_v(const std::uint8_t* q, const float* s_row, const float* zp,
                          const float* s_col, void* v_tile_head, cudaStream_t stream, int bits) {
    kvarn::dequantize_v_tile_gpu(q, s_row, zp, s_col, v_tile_head, stream, bits);
}

__global__ void stage_tile_to_page_kernel(const __nv_bfloat16* k_tile, const __nv_bfloat16* v_tile,
                                          __nv_bfloat16* k_pages, __nv_bfloat16* v_pages, int heads,
                                          int page, int tokens) {
    const int slot = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x);
    if (slot >= tokens || h >= heads || d >= kD) { return; }
    const __nv_bfloat16 k = k_tile[slot + kG * (d + kD * h)];
    const __nv_bfloat16 v = v_tile[d + kD * (slot + kG * h)];
    const int dst = d + kD * (slot + kG * (h + heads * page));
    k_pages[dst] = k;
    v_pages[dst] = v;
}

void kvarn_stage_tile_to_page_launch(const KvarnLayerWorkspace& workspace, KvarnStagedLayer& staged,
                                     int logical_page, int token_count, cudaStream_t stream) {
    if (token_count <= 0 || logical_page < 0) { return; }
    if (staged.k_pages.data == nullptr || staged.v_pages.data == nullptr) { return; }
    if (logical_page >= staged.k_pages.ne[3]) {
        throw std::invalid_argument("kvarn_stage_tile: logical page exceeds staged capacity");
    }
    const int heads = workspace.kv_heads;
    const int n     = std::min(token_count, kG);
    dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(heads), 1u);
    stage_tile_to_page_kernel<<<grid, kD, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(workspace.k_tile.data),
        static_cast<const __nv_bfloat16*>(workspace.v_tile.data),
        static_cast<__nv_bfloat16*>(staged.k_pages.data),
        static_cast<__nv_bfloat16*>(staged.v_pages.data), heads, logical_page, n);
    CUDA_CHECK(cudaGetLastError());
}

}
