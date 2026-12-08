#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace starlight::ops {

inline constexpr int kKvarnAttnD       = 256;
inline constexpr int kKvarnAttnG       = 64;
inline constexpr int kKvarnAttnThreads = 256;
__host__ __device__ inline constexpr int kvarn_code_bytes(int bits) {
    return kKvarnAttnD * kKvarnAttnG / 8 * bits;
}
inline constexpr int kKvarnBitsK      = 4;
inline constexpr int kKvarnBitsV      = 2;
inline constexpr int kKvarnKCodeBytes = kvarn_code_bytes(kKvarnBitsK);
inline constexpr int kKvarnVCodeBytes = kvarn_code_bytes(kKvarnBitsV);
static_assert(kKvarnKCodeBytes == 256 * 32, "k4 layout unchanged");
static_assert(kKvarnVCodeBytes == 64 * 64, "v2 layout unchanged");

inline constexpr int kKvarnK5V4BitsK   = 5;
inline constexpr int kKvarnK5V4BitsV   = 4;
inline constexpr int kKvarnK5V4KCodeBytes = kvarn_code_bytes(kKvarnK5V4BitsK);
inline constexpr int kKvarnK5V4VCodeBytes = kvarn_code_bytes(kKvarnK5V4BitsV);
static_assert(kKvarnK5V4KCodeBytes == 320 * 32, "k5 page code bytes");
static_assert(kKvarnK5V4VCodeBytes == 256 * 32, "v4 page code bytes");

inline constexpr int kKvarnK4V4BitsK   = 4;
inline constexpr int kKvarnK4V4BitsV   = 4;
inline constexpr int kKvarnK4V4KCodeBytes = kvarn_code_bytes(kKvarnK4V4BitsK);
inline constexpr int kKvarnK4V4VCodeBytes = kvarn_code_bytes(kKvarnK4V4BitsV);
static_assert(kKvarnK4V4KCodeBytes == 256 * 32, "k4 page code bytes (64 keys x 4 bits = 32 B rows)");
static_assert(kKvarnK4V4VCodeBytes == 256 * 32, "v4 page code bytes, same as k5v4's V side");

inline constexpr int kKvarnK3V3BitsK   = 3;
inline constexpr int kKvarnK3V3BitsV   = 3;
inline constexpr int kKvarnK3V3KCodeBytes = kvarn_code_bytes(kKvarnK3V3BitsK);
inline constexpr int kKvarnK3V3VCodeBytes = kvarn_code_bytes(kKvarnK3V3BitsV);
static_assert(kKvarnK3V3KCodeBytes == 256 * 24, "k3 page code bytes (64 keys x 3 bits = 24 B rows)");
static_assert(kKvarnK3V3VCodeBytes == 256 * 24, "v3 page code bytes (256 ch x 3 bits = 96 B rows)");

__device__ __forceinline__ float kvarn_unpack_code(const std::uint8_t* row, int idx, int bits) {
    const int bit  = idx * bits;
    const int byte = bit >> 3;
    const std::uint32_t acc = static_cast<std::uint32_t>(row[byte]) |
                              (static_cast<std::uint32_t>(row[byte + 1]) << 8);
    return static_cast<float>((acc >> (bit & 7)) & ((1u << bits) - 1u));
}
inline constexpr int kKvarnQBlockBr    = 64;
inline constexpr int kKvarnQBlockGroup = 16;

struct KvarnAttnShared {
    float X[kKvarnAttnD * kKvarnAttnG];
    float scores[kKvarnAttnG];
    float warp_s[8];
    float tile_max;
    float tile_sum;
};

__device__ __forceinline__ void kvarn_fwht_channel(float* X) {
    for (int len = 1; len < kKvarnAttnD; len <<= 1) {
        for (int idx = static_cast<int>(threadIdx.x); idx < kKvarnAttnD * kKvarnAttnG;
             idx += kKvarnAttnThreads) {
            const int i = idx / kKvarnAttnG;
            const int j = idx % kKvarnAttnG;
            if ((i % (2 * len)) < len) {
                const float u             = X[i * kKvarnAttnG + j];
                const float v             = X[(i + len) * kKvarnAttnG + j];
                X[i * kKvarnAttnG + j]         = u + v;
                X[(i + len) * kKvarnAttnG + j] = u - v;
            }
        }
        __syncthreads();
    }
    const float norm = rsqrtf(static_cast<float>(kKvarnAttnD));
    for (int idx = static_cast<int>(threadIdx.x); idx < kKvarnAttnD * kKvarnAttnG;
         idx += kKvarnAttnThreads) {
        X[idx] *= norm;
    }
    __syncthreads();
}

__device__ __forceinline__ float kvarn_scale_at(const float* table, int layer, int head, int page,
                                               int field, int n_layers, int n_heads, int n_pages) {
    (void)n_pages;
    const __half* T = reinterpret_cast<const __half*>(table);
    return __half2float(T[field + 1152 * (layer + n_layers * (head + n_heads * page))]);
}

__device__ __forceinline__ void kvarn_dequant_k(const std::uint8_t* q_packed, const float* scales,
                                                int layer, int head, int page, int n_layers,
                                                int n_heads, int n_pages, float* X) {
    const int d       = static_cast<int>(threadIdx.x);
    const float s_col = kvarn_scale_at(scales, layer, head, page, d, n_layers, n_heads, n_pages);
    const float zp = kvarn_scale_at(scales, layer, head, page, 256 + d, n_layers, n_heads, n_pages);
    for (int k = 0; k < kKvarnAttnG / 2; ++k) {
        const std::uint8_t byte = q_packed[d * (kKvarnAttnG / 2) + k];
        const float s0 =
            kvarn_scale_at(scales, layer, head, page, 512 + 2 * k, n_layers, n_heads, n_pages);
        const float s1 =
            kvarn_scale_at(scales, layer, head, page, 512 + 2 * k + 1, n_layers, n_heads, n_pages);
        X[d * kKvarnAttnG + 2 * k]     = (static_cast<float>(byte & 0x0F) * s_col + zp) * s0;
        X[d * kKvarnAttnG + 2 * k + 1] = (static_cast<float>((byte >> 4) & 0x0F) * s_col + zp) * s1;
    }
    __syncthreads();
    kvarn_fwht_channel(X);
}

__device__ __forceinline__ void kvarn_dequant_v(const std::uint8_t* q_packed, const float* scales,
                                                int layer, int head, int page, int n_layers,
                                                int n_heads, int n_pages, float* X) {
    for (int j = static_cast<int>(threadIdx.x); j < kKvarnAttnG; j += kKvarnAttnThreads) {
        const float s_row =
            kvarn_scale_at(scales, layer, head, page, 1088 + j, n_layers, n_heads, n_pages);
        const float zp =
            kvarn_scale_at(scales, layer, head, page, 832 + j, n_layers, n_heads, n_pages);
        for (int k = 0; k < kKvarnAttnD / 4; ++k) {
            const std::uint8_t byte = q_packed[j * (kKvarnAttnD / 4) + k];
            X[(4 * k + 0) * kKvarnAttnG + j] =
                (static_cast<float>(byte & 0x03) * s_row + zp) *
                kvarn_scale_at(scales, layer, head, page, 576 + 4 * k, n_layers, n_heads, n_pages);
            X[(4 * k + 1) * kKvarnAttnG + j] =
                (static_cast<float>((byte >> 2) & 0x03) * s_row + zp) *
                kvarn_scale_at(scales, layer, head, page, 577 + 4 * k, n_layers, n_heads, n_pages);
            X[(4 * k + 2) * kKvarnAttnG + j] =
                (static_cast<float>((byte >> 4) & 0x03) * s_row + zp) *
                kvarn_scale_at(scales, layer, head, page, 578 + 4 * k, n_layers, n_heads, n_pages);
            X[(4 * k + 3) * kKvarnAttnG + j] =
                (static_cast<float>((byte >> 6) & 0x03) * s_row + zp) *
                kvarn_scale_at(scales, layer, head, page, 579 + 4 * k, n_layers, n_heads, n_pages);
        }
    }
    __syncthreads();
    kvarn_fwht_channel(X);
}

__device__ __forceinline__ float kvarn_dot_reduce(float partial, KvarnAttnShared& sm) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    if ((threadIdx.x & 31) == 0) { sm.warp_s[threadIdx.x / 32] = partial; }
    __syncthreads();
    float tot = (threadIdx.x < 8) ? sm.warp_s[threadIdx.x] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
        tot += __shfl_down_sync(0x000000ff, tot, offset);
    }
    return tot;
}

template <typename KAt>
__device__ __forceinline__ void kvarn_score_col(KvarnAttnShared& sm, float qv, float scale, int j,
                                                int key, int pos, KAt k_at) {
    float s = 0.0f;
    if (key <= pos) { s = qv * k_at(static_cast<int>(threadIdx.x), j) * scale; }
    s = kvarn_dot_reduce(s, sm);
    if (threadIdx.x == 0) { sm.scores[j] = (key <= pos) ? s : -CUDART_INF_F; }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_softmax_tile(KvarnAttnShared& sm, int n_cols, int key_base,
                                                   int pos, float& m_i, float& l_i, float& acc) {
    if (threadIdx.x == 0) {
        float row_max = -CUDART_INF_F;
        for (int j = 0; j < n_cols; ++j) {
            if (key_base + j <= pos) { row_max = fmaxf(row_max, sm.scores[j]); }
        }
        sm.tile_max = row_max;
        float sum   = 0.0f;
        for (int j = 0; j < n_cols; ++j) {
            if (key_base + j > pos || !(row_max > -1.0e30f)) {
                sm.scores[j] = 0.0f;
            } else {
                sm.scores[j] = expf(sm.scores[j] - row_max);
                sum += sm.scores[j];
            }
        }
        sm.tile_sum = sum;
    }
    __syncthreads();
    const float new_m = sm.tile_max;
    const float mx    = fmaxf(m_i, new_m);
    const float alpha = (m_i > -1.0e30f) ? expf(m_i - mx) : 0.0f;
    const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
    acc *= alpha;
    l_i = l_i * alpha + sm.tile_sum * beta;
    m_i = mx;
    sm.tile_max = beta;
    __syncthreads();
}

inline __global__ void gqa_attention_kvarn_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale, const std::uint8_t* k_codes,
    const std::uint8_t* v_codes, const float* scales, const std::int32_t* block_table,
    const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v, __nv_bfloat16* out, int q_heads,
    int kv_heads, int tokens, int packed_pages, int tail_count, int layer, int n_layers,
    int n_heads_scale, int n_pages_scale, int physical_pages) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int tq     = static_cast<int>(blockIdx.y);
    if (q_head >= q_heads || tq >= tokens) { return; }

    extern __shared__ char raw[];
    auto& sm = *reinterpret_cast<KvarnAttnShared*>(raw);

    const int kv_head = (q_head * kv_heads) / q_heads;
    const int pos     = positions[tq];
    const int d       = static_cast<int>(threadIdx.x);
    const float qv =
        __bfloat162float(q[d + kKvarnAttnD * (q_head + q_heads * tq)]);

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int lp = 0; lp < packed_pages; ++lp) {
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) { continue; }
        const std::uint8_t* qk =
            k_codes + (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(phys) * kv_heads) *
                          kKvarnKCodeBytes;
        kvarn_dequant_k(qk, scales, layer, kv_head, phys, n_layers, n_heads_scale, n_pages_scale,
                        sm.X);
        const int key_base = lp * kKvarnAttnG;
        for (int j = 0; j < kKvarnAttnG; ++j) {
            kvarn_score_col(sm, qv, scale, j, key_base + j, pos,
                            [&](int ch, int col) { return sm.X[ch * kKvarnAttnG + col]; });
        }
        kvarn_softmax_tile(sm, kKvarnAttnG, key_base, pos, m_i, l_i, acc);
        const float beta = sm.tile_max;
        const std::uint8_t* qv_codes =
            v_codes + (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(phys) * kv_heads) *
                          kKvarnVCodeBytes;
        kvarn_dequant_v(qv_codes, scales, layer, kv_head, phys, n_layers, n_heads_scale,
                        n_pages_scale, sm.X);
        float pv = 0.0f;
        for (int j = 0; j < kKvarnAttnG; ++j) { pv += sm.scores[j] * sm.X[d * kKvarnAttnG + j]; }
        acc += pv * beta;
        __syncthreads();
    }

    if (tail_count > 0 && tail_k != nullptr && tail_v != nullptr) {
        const int key_base = packed_pages * kKvarnAttnG;
        auto k_at          = [&](int ch, int col) {
            return __bfloat162float(tail_k[col + kKvarnAttnG * (ch + kKvarnAttnD * kv_head)]);
        };
        for (int j = 0; j < tail_count; ++j) {
            kvarn_score_col(sm, qv, scale, j, key_base + j, pos, k_at);
        }
        kvarn_softmax_tile(sm, tail_count, key_base, pos, m_i, l_i, acc);
        const float beta = sm.tile_max;
        float pv         = 0.0f;
        for (int j = 0; j < tail_count; ++j) {
            const float vv =
                __bfloat162float(tail_v[d + kKvarnAttnD * (j + kKvarnAttnG * kv_head)]);
            pv += sm.scores[j] * vv;
        }
        acc += pv * beta;
    }

    const float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    out[d + kKvarnAttnD * (q_head + q_heads * tq)] = __float2bfloat16(acc * inv);
}

struct KvarnQBlockShared {
    std::uint8_t k_codes[kKvarnKCodeBytes];
    std::uint8_t v_codes[kKvarnVCodeBytes];
    float scores[kKvarnAttnG];
    float q_work[kKvarnAttnD];
    float s_col_k[kKvarnAttnD];
    float zp_k[kKvarnAttnD];
    float s_row_k[kKvarnAttnG];
    float s_col_v[kKvarnAttnD];
    float zp_v[kKvarnAttnG];
    float s_row_v[kKvarnAttnG];
    float p_scaled[kKvarnAttnG];
    float warp_s[8];
    float tile_max;
    float tile_sum;
    float c_bias;
};

__device__ __forceinline__ void kvarn_fwht_vec(float* x) {
    const int d = static_cast<int>(threadIdx.x);
    for (int len = 1; len < kKvarnAttnD; len <<= 1) {
        if ((d % (2 * len)) < len) {
            const float u = x[d];
            const float v = x[d + len];
            x[d]       = u + v;
            x[d + len] = u - v;
        }
        __syncthreads();
    }
    x[d] *= rsqrtf(static_cast<float>(kKvarnAttnD));
    __syncthreads();
}

__device__ __forceinline__ float kvarn_dot_reduce_qr(float partial, KvarnQBlockShared& sm) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    if ((threadIdx.x & 31) == 0) { sm.warp_s[threadIdx.x / 32] = partial; }
    __syncthreads();
    float tot = (threadIdx.x < 8) ? sm.warp_s[threadIdx.x] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
        tot += __shfl_down_sync(0x000000ff, tot, offset);
    }
    return tot;
}

__device__ __forceinline__ void kvarn_load_page_scales(KvarnQBlockShared& sm, const float* scales,
                                                       int layer, int head, int page, int n_layers,
                                                       int n_heads, int n_pages) {
    const int d = static_cast<int>(threadIdx.x);
    sm.s_col_k[d] = kvarn_scale_at(scales, layer, head, page, d, n_layers, n_heads, n_pages);
    sm.zp_k[d]    = kvarn_scale_at(scales, layer, head, page, 256 + d, n_layers, n_heads, n_pages);
    sm.s_col_v[d] = kvarn_scale_at(scales, layer, head, page, 576 + d, n_layers, n_heads, n_pages);
    if (d < kKvarnAttnG) {
        sm.s_row_k[d] =
            kvarn_scale_at(scales, layer, head, page, 512 + d, n_layers, n_heads, n_pages);
        sm.zp_v[d] =
            kvarn_scale_at(scales, layer, head, page, 832 + d, n_layers, n_heads, n_pages);
        sm.s_row_v[d] =
            kvarn_scale_at(scales, layer, head, page, 1088 + d, n_layers, n_heads, n_pages);
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_score_raw_k(KvarnQBlockShared& sm, float attn_scale,
                                                  int key_base, int pos) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = sm.q_work[tid];
    float c_part  = v * sm.zp_k[tid];
    c_part        = kvarn_dot_reduce_qr(c_part, sm);
    if (tid == 0) { sm.c_bias = c_part; }
    sm.q_work[tid] = v * sm.s_col_k[tid];
    __syncthreads();
    const float c          = sm.c_bias;
    const std::uint8_t* qk = sm.k_codes;
    const int j            = tid >> 2;
    const int sub          = tid & 3;
    float s                = 0.0f;
    if (j < kKvarnAttnG && key_base + j <= pos) {
#pragma unroll 8
        for (int ch = sub; ch < kKvarnAttnD; ch += 4) {
            const std::uint8_t byte = qk[ch * (kKvarnAttnG / 2) + (j >> 1)];
            const float u =
                static_cast<float>((j & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F));
            s += sm.q_work[ch] * u;
        }
    }
    s += __shfl_down_sync(0xffffffff, s, 2);
    s += __shfl_down_sync(0xffffffff, s, 1);
    if (sub == 0 && j < kKvarnAttnG) {
        sm.scores[j] = (key_base + j <= pos) ? (sm.s_row_k[j] * (s + c) * attn_scale)
                                             : -CUDART_INF_F;
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_softmax_tile_qr(KvarnQBlockShared& sm, int n_cols,
                                                      int key_base, int pos, float& m_i, float& l_i,
                                                      float& acc) {
    if (threadIdx.x == 0) {
        float row_max = -CUDART_INF_F;
        for (int j = 0; j < n_cols; ++j) {
            if (key_base + j <= pos) { row_max = fmaxf(row_max, sm.scores[j]); }
        }
        sm.tile_max = row_max;
        float sum   = 0.0f;
        for (int j = 0; j < n_cols; ++j) {
            if (key_base + j > pos || !(row_max > -1.0e30f)) {
                sm.scores[j] = 0.0f;
            } else {
                sm.scores[j] = expf(sm.scores[j] - row_max);
                sum += sm.scores[j];
            }
        }
        sm.tile_sum = sum;
    }
    __syncthreads();
    const float new_m = sm.tile_max;
    const float mx    = fmaxf(m_i, new_m);
    const float alpha = (m_i > -1.0e30f) ? expf(m_i - mx) : 0.0f;
    const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
    acc *= alpha;
    l_i = l_i * alpha + sm.tile_sum * beta;
    m_i = mx;
    sm.tile_max = beta;
    __syncthreads();
}

__device__ __forceinline__ void kvarn_pv_raw_v(KvarnQBlockShared& sm, float beta, float& acc) {
    const int d = static_cast<int>(threadIdx.x);
    if (d == 0) {
        float c = 0.0f;
        for (int j = 0; j < kKvarnAttnG; ++j) {
            c += sm.scores[j] * sm.zp_v[j];
            sm.p_scaled[j] = sm.scores[j] * sm.s_row_v[j];
        }
        sm.c_bias = c;
    }
    __syncthreads();
    const float c_v        = sm.c_bias;
    const std::uint8_t* qv = sm.v_codes;
    float y                = 0.0f;
#pragma unroll 4
    for (int j = 0; j < kKvarnAttnG; ++j) {
        const std::uint8_t byte = qv[j * (kKvarnAttnD / 4) + (d >> 2)];
        const float u = static_cast<float>((byte >> ((d & 3) * 2)) & 0x3);
        y += sm.p_scaled[j] * u;
    }
    acc += beta * (sm.s_col_v[d] * (y + c_v));
    __syncthreads();
}

inline constexpr int kKvarnDecodeGroupMax = 8;
static_assert(kKvarnDecodeGroupMax <= kKvarnQBlockGroup);

inline constexpr int kKvarnTileRows = 24;

struct KvarnDecodeShared {
    std::uint8_t k_codes[kKvarnKCodeBytes];
    std::uint8_t v_codes[kKvarnVCodeBytes];
    float X[kKvarnAttnD * kKvarnAttnG];
    float s_col_k[kKvarnAttnD];
    float zp_k[kKvarnAttnD];
    float s_col_v[kKvarnAttnD];
    float s_row_k[kKvarnAttnG];
    float zp_v[kKvarnAttnG];
    float s_row_v[kKvarnAttnG];
    __nv_bfloat16 q_rot[kKvarnTileRows][kKvarnAttnD];
    float prob[kKvarnTileRows][kKvarnAttnG];
    float pos_r[kKvarnTileRows];
    float c_bias[kKvarnTileRows];
    float warp_s[8];
    float tile_max;
    float tile_sum;
};

inline __global__ void gqa_attention_kvarn_decode_shared_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale,
    const std::uint8_t* k_codes, const std::uint8_t* v_codes, const float* scales,
    const std::int32_t* block_table, const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v,
    __nv_bfloat16* out, int q_heads, int kv_heads, int tokens, int packed_pages,
    int tail_count, int layer, int n_layers, int n_heads_scale, int n_pages_scale,
    int physical_pages) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int tq      = static_cast<int>(blockIdx.y);
    if (kv_head >= kv_heads || tq >= tokens) { return; }

    extern __shared__ char raw[];
    auto& sm = *reinterpret_cast<KvarnDecodeShared*>(raw);

    const int group   = q_heads / kv_heads;
    if (group > kKvarnDecodeGroupMax) { return; }
    const int q_head0 = kv_head * group;
    const int d       = static_cast<int>(threadIdx.x);
    const int pos     = positions[tq];
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;

#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        sm.X[d] = __bfloat162float(q[d + kKvarnAttnD * (q_head0 + g + q_heads * tq)]);
        __syncthreads();
        kvarn_fwht_vec(&sm.X[0]);
        sm.q_rot[g][d] = __float2bfloat16(sm.X[d]);
        __syncthreads();
    }

    float m_i[kKvarnQBlockGroup];
    float l_i[kKvarnQBlockGroup];
    float acc[kKvarnQBlockGroup];
#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        m_i[g] = -CUDART_INF_F;
        l_i[g] = 0.0f;
        acc[g] = 0.0f;
    }

    for (int lp = 0; lp < packed_pages; ++lp) {
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) { continue; }
        const std::size_t base =
            static_cast<std::size_t>(kv_head) +
            static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads);
        {
            const uint4* ks = reinterpret_cast<const uint4*>(k_codes + base * kKvarnKCodeBytes);
            uint4* kd = reinterpret_cast<uint4*>(sm.k_codes);
#pragma unroll
            for (int i = d; i < kKvarnKCodeBytes / 16; i += kKvarnAttnThreads) { kd[i] = ks[i]; }
            const uint4* vs = reinterpret_cast<const uint4*>(v_codes + base * kKvarnVCodeBytes);
            uint4* vd = reinterpret_cast<uint4*>(sm.v_codes);
#pragma unroll
            for (int i = d; i < kKvarnVCodeBytes / 16; i += kKvarnAttnThreads) { vd[i] = vs[i]; }
        }
        sm.s_col_k[d] = kvarn_scale_at(scales, layer, kv_head, phys, d, n_layers,
                                       n_heads_scale, n_pages_scale);
        sm.zp_k[d]    = kvarn_scale_at(scales, layer, kv_head, phys, 256 + d, n_layers,
                                       n_heads_scale, n_pages_scale);
        sm.s_col_v[d] = kvarn_scale_at(scales, layer, kv_head, phys, 576 + d, n_layers,
                                       n_heads_scale, n_pages_scale);
        if (d < kKvarnAttnG) {
            sm.s_row_k[d] = kvarn_scale_at(scales, layer, kv_head, phys, 512 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
            sm.zp_v[d]    = kvarn_scale_at(scales, layer, kv_head, phys, 832 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
            sm.s_row_v[d] = kvarn_scale_at(scales, layer, kv_head, phys, 1088 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
        }
        __syncthreads();
        const int key_base = lp * kKvarnAttnG;

        if (warp < group) {
            const int g      = warp;
            const int row    = lane >> 2;
            const int sub    = lane & 3;
            float c_part     = 0.0f;
            for (int d2 = lane; d2 < kKvarnAttnD; d2 += 32) {
                c_part += __bfloat162float(sm.q_rot[g][d2]) * sm.zp_k[d2];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                c_part += __shfl_down_sync(0xffffffffu, c_part, offset);
            }
            const float cb = __shfl_sync(0xffffffffu, c_part, 0);
            for (int pass = 0; pass < kKvarnAttnG / 8; ++pass) {
                const int j   = pass * 8 + row;
                const int key = key_base + j;
                float s       = 0.0f;
                if (key <= pos) {
#pragma unroll 8
                    for (int ch = sub; ch < kKvarnAttnD; ch += 4) {
                        const std::uint8_t byte = sm.k_codes[ch * (kKvarnAttnG / 2) + (j >> 1)];
                        const float u =
                            static_cast<float>((j & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F));
                        s += __bfloat162float(sm.q_rot[g][ch]) * sm.s_col_k[ch] * u;
                    }
                    s += __shfl_down_sync(0xffffffffu, s, 2);
                    s += __shfl_down_sync(0xffffffffu, s, 1);
                }
                if (sub == 0) {
                    sm.prob[g][j] = (key <= pos)
                                        ? (sm.s_row_k[j] * (s + cb) * scale)
                                        : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();

        kvarn_dequant_v(sm.v_codes, scales, layer, kv_head, phys, n_layers, n_heads_scale,
                        n_pages_scale, sm.X);

#pragma unroll 1
        for (int g = 0; g < group; ++g) {
            if (d == 0) {
                float row_max = -CUDART_INF_F;
                for (int j = 0; j < kKvarnAttnG; ++j) {
                    if (key_base + j <= pos) { row_max = fmaxf(row_max, sm.prob[g][j]); }
                }
                float sum = 0.0f;
                for (int j = 0; j < kKvarnAttnG; ++j) {
                    if (key_base + j > pos || !(row_max > -1.0e30f)) {
                        sm.prob[g][j] = 0.0f;
                    } else {
                        sm.prob[g][j] = expf(sm.prob[g][j] - row_max);
                        sum += sm.prob[g][j];
                    }
                }
                sm.tile_max = row_max;
                sm.tile_sum = sum;
            }
            __syncthreads();
            const float new_m = sm.tile_max;
            const float mx    = fmaxf(m_i[g], new_m);
            const float alpha = (m_i[g] > -1.0e30f) ? expf(m_i[g] - mx) : 0.0f;
            const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
            acc[g] *= alpha;
            l_i[g]  = l_i[g] * alpha + sm.tile_sum * beta;
            m_i[g]  = mx;
            float pv = 0.0f;
            for (int j = 0; j < kKvarnAttnG; ++j) {
                pv += sm.prob[g][j] * sm.X[d * kKvarnAttnG + j];
            }
            acc[g] += pv * beta;
            __syncthreads();
        }
    }

    if (tail_count > 0 && tail_k != nullptr && tail_v != nullptr) {
        const int key_base = packed_pages * kKvarnAttnG;
#pragma unroll 1
        for (int g = 0; g < group; ++g) {
            const float qv =
                __bfloat162float(q[d + kKvarnAttnD * (q_head0 + g + q_heads * tq)]);
            for (int j = 0; j < tail_count; ++j) {
                float s = 0.0f;
                if (key_base + j <= pos) {
                    const float kv = __bfloat162float(
                        tail_k[j + kKvarnAttnG * (d + kKvarnAttnD * kv_head)]);
                    s = qv * kv * scale;
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, offset);
                }
                if ((d & 31) == 0) { sm.warp_s[d / 32] = s; }
                __syncthreads();
                float tot = (d < 8) ? sm.warp_s[d] : 0.0f;
                for (int offset = 4; offset > 0; offset >>= 1) {
                    tot += __shfl_down_sync(0x000000ffu, tot, offset);
                }
                if (d == 0) {
                    sm.prob[g][j] = (key_base + j <= pos) ? tot : -CUDART_INF_F;
                }
                __syncthreads();
            }
            if (d == 0) {
                float row_max = -CUDART_INF_F;
                for (int j = 0; j < tail_count; ++j) {
                    if (key_base + j <= pos) { row_max = fmaxf(row_max, sm.prob[g][j]); }
                }
                float sum = 0.0f;
                for (int j = 0; j < tail_count; ++j) {
                    if (key_base + j > pos || !(row_max > -1.0e30f)) {
                        sm.prob[g][j] = 0.0f;
                    } else {
                        sm.prob[g][j] = expf(sm.prob[g][j] - row_max);
                        sum += sm.prob[g][j];
                    }
                }
                sm.tile_max = row_max;
                sm.tile_sum = sum;
            }
            __syncthreads();
            const float new_m = sm.tile_max;
            const float mx    = fmaxf(m_i[g], new_m);
            const float alpha = (m_i[g] > -1.0e30f) ? expf(m_i[g] - mx) : 0.0f;
            const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
            acc[g] *= alpha;
            l_i[g]  = l_i[g] * alpha + sm.tile_sum * beta;
            m_i[g]  = mx;
            float pv = 0.0f;
            for (int j = 0; j < tail_count; ++j) {
                const float vv =
                    __bfloat162float(tail_v[d + kKvarnAttnD * (j + kKvarnAttnG * kv_head)]);
                pv += sm.prob[g][j] * vv;
            }
            acc[g] += pv * beta;
            __syncthreads();
        }
    }

#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        const float inv = (l_i[g] > 0.0f) ? (1.0f / l_i[g]) : 0.0f;
        out[d + kKvarnAttnD * (q_head0 + g + q_heads * tq)] = __float2bfloat16(acc[g] * inv);
    }
}

inline __global__ void gqa_attention_kvarn_qblock_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale, const std::uint8_t* k_codes,
    const std::uint8_t* v_codes, const float* scales, const std::int32_t* block_table,
    const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v, __nv_bfloat16* out, int q_heads,
    int kv_heads, int tokens, int packed_pages, int tail_count, int layer, int n_layers,
    int n_heads_scale, int n_pages_scale, int physical_pages) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int q0      = static_cast<int>(blockIdx.y) * kKvarnQBlockBr;
    if (kv_head >= kv_heads || q0 >= tokens) { return; }

    extern __shared__ char raw[];
    auto& sm = *reinterpret_cast<KvarnQBlockShared*>(raw);

    const int group     = q_heads / kv_heads;
    const int q_head0   = kv_head * group;
    const int d         = static_cast<int>(threadIdx.x);
    const int tile_rows = min(kKvarnQBlockBr, tokens - q0);
    if (group > kKvarnQBlockGroup) { return; }

    float m_i[kKvarnQBlockGroup * kKvarnQBlockBr];
    float l_i[kKvarnQBlockGroup * kKvarnQBlockBr];
    float acc[kKvarnQBlockGroup * kKvarnQBlockBr];
    float v_cache[kKvarnQBlockGroup * kKvarnQBlockBr];
#pragma unroll 1
    for (int i = 0; i < group * kKvarnQBlockBr; ++i) {
        m_i[i] = -CUDART_INF_F;
        l_i[i] = 0.0f;
        acc[i] = 0.0f;
    }
#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        const int q_head = q_head0 + g;
#pragma unroll 1
        for (int t = 0; t < tile_rows; ++t) {
            sm.q_work[d] =
                __bfloat162float(q[d + kKvarnAttnD * (q_head + q_heads * (q0 + t))]);
            __syncthreads();
            kvarn_fwht_vec(sm.q_work);
            v_cache[g * kKvarnQBlockBr + t] = sm.q_work[d];
            __syncthreads();
        }
    }

    for (int lp = 0; lp < packed_pages; ++lp) {
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) { continue; }
        const std::uint8_t* qk =
            k_codes + (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(phys) * kv_heads) *
                          kKvarnKCodeBytes;
        const std::uint8_t* qv =
            v_codes + (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(phys) * kv_heads) *
                          kKvarnVCodeBytes;
        for (int i = d; i < kKvarnKCodeBytes; i += kKvarnAttnThreads) { sm.k_codes[i] = qk[i]; }
        for (int i = d; i < kKvarnVCodeBytes; i += kKvarnAttnThreads) { sm.v_codes[i] = qv[i]; }
        kvarn_load_page_scales(sm, scales, layer, kv_head, phys, n_layers, n_heads_scale,
                               n_pages_scale);
        const int key_base = lp * kKvarnAttnG;

#pragma unroll 1
        for (int g = 0; g < group; ++g) {
#pragma unroll 1
            for (int t = 0; t < tile_rows; ++t) {
                const int idx = g * kKvarnQBlockBr + t;
                const int pos = positions[q0 + t];
                sm.q_work[d] = v_cache[idx];
                __syncthreads();
                kvarn_score_raw_k(sm, scale, key_base, pos);
                kvarn_softmax_tile_qr(sm, kKvarnAttnG, key_base, pos, m_i[idx], l_i[idx], acc[idx]);
                kvarn_pv_raw_v(sm, sm.tile_max, acc[idx]);
            }
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int g = 0; g < group; ++g) {
#pragma unroll 1
        for (int t = 0; t < tile_rows; ++t) {
            const int idx = g * kKvarnQBlockBr + t;
            sm.q_work[d]  = acc[idx];
            __syncthreads();
            kvarn_fwht_vec(sm.q_work);
            acc[idx] = sm.q_work[d];
            __syncthreads();
        }
    }

    if (tail_count > 0 && tail_k != nullptr && tail_v != nullptr) {
        const int key_base = packed_pages * kKvarnAttnG;
#pragma unroll 1
        for (int g = 0; g < group; ++g) {
            const int q_head = q_head0 + g;
#pragma unroll 1
            for (int t = 0; t < tile_rows; ++t) {
                const int idx = g * kKvarnQBlockBr + t;
                const int pos = positions[q0 + t];
                const float qv =
                    __bfloat162float(q[d + kKvarnAttnD * (q_head + q_heads * (q0 + t))]);
                for (int j = 0; j < tail_count; ++j) {
                    float s = 0.0f;
                    if (key_base + j <= pos) {
                        const float kv = __bfloat162float(
                            tail_k[j + kKvarnAttnG * (d + kKvarnAttnD * kv_head)]);
                        s = qv * kv * scale;
                    }
                    s = kvarn_dot_reduce_qr(s, sm);
                    if (d == 0) {
                        sm.scores[j] = (key_base + j <= pos) ? s : -CUDART_INF_F;
                    }
                    __syncthreads();
                }
                kvarn_softmax_tile_qr(sm, tail_count, key_base, pos, m_i[idx], l_i[idx], acc[idx]);
                const float beta = sm.tile_max;
                float pv         = 0.0f;
                for (int j = 0; j < tail_count; ++j) {
                    const float vv =
                        __bfloat162float(tail_v[d + kKvarnAttnD * (j + kKvarnAttnG * kv_head)]);
                    pv += sm.scores[j] * vv;
                }
                acc[idx] += pv * beta;
            }
        }
    }

#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        const int q_head = q_head0 + g;
#pragma unroll 1
        for (int t = 0; t < tile_rows; ++t) {
            const int idx   = g * kKvarnQBlockBr + t;
            const float inv = (l_i[idx] > 0.0f) ? (1.0f / l_i[idx]) : 0.0f;
            out[d + kKvarnAttnD * (q_head + q_heads * (q0 + t))] =
                __float2bfloat16(acc[idx] * inv);
        }
    }
}

inline constexpr int kKvarnDecodeSplits = 54;
inline constexpr int kKvarnPackedThreads = 256;

#include "ops/kernel/gqa_attention_kvarn_decode_split.inc"

}
