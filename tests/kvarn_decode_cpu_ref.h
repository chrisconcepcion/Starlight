#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace starlight::ops::kvarn {

constexpr int kD = 256;
constexpr int kG = 64;
constexpr int kFieldsPerPage = 1152;

inline void fwht256_normalized(float* a) {
    for (int len = 1; len < kD; len <<= 1) {
        for (int i = 0; i < kD; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j];
                const float v = a[i + len + j];
                a[i + j] = u + v;
                a[i + len + j] = u - v;
            }
        }
    }
    constexpr float norm = 1.0f / 16.0f;
    for (int i = 0; i < kD; ++i) a[i] *= norm;
}

inline void fwht256_unnormalized(float* a) {
    for (int len = 1; len < kD; len <<= 1) {
        for (int i = 0; i < kD; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j];
                const float v = a[i + len + j];
                a[i + j] = u + v;
                a[i + len + j] = u - v;
            }
        }
    }
}

inline std::uint16_t float_to_bf16_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    std::uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<std::uint16_t>(r >> 16);
}

inline float bf16_bits_to_float(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::size_t scale_index(int layer, int head, int page, int field,
                               int n_layers, int n_heads) {
    return static_cast<std::size_t>(field) +
           static_cast<std::size_t>(kFieldsPerPage) *
               (static_cast<std::size_t>(layer) +
                static_cast<std::size_t>(n_layers) *
                    (static_cast<std::size_t>(head) +
                     static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(page)));
}

inline void dequantize_k_page_cpu(const std::uint8_t* k_codes, const float* scale_table,
                                  int layer, int head, int page, int n_layers, int n_heads,
                                  float* out_k_dg) {
    const float* T = scale_table + scale_index(layer, head, page, 0, n_layers, n_heads);
    const float* s_col = T + 0;
    const float* zp    = T + 256;
    const float* s_row = T + 512;

    for (int d = 0; d < kD; ++d) {
        const float sc = s_col[d];
        const float z  = zp[d];
        for (int k = 0; k < kG / 2; ++k) {
            const std::uint8_t byte = k_codes[d * (kG / 2) + k];
            const float q0 = static_cast<float>(byte & 0x0F);
            const float q1 = static_cast<float>((byte >> 4) & 0x0F);
            out_k_dg[d * kG + 2 * k + 0] = (q0 * sc + z) * s_row[2 * k + 0];
            out_k_dg[d * kG + 2 * k + 1] = (q1 * sc + z) * s_row[2 * k + 1];
        }
    }

    for (int j = 0; j < kG; ++j) {
        float col[kD];
        for (int d = 0; d < kD; ++d) col[d] = out_k_dg[d * kG + j];
        fwht256_normalized(col);
        for (int d = 0; d < kD; ++d) out_k_dg[d * kG + j] = col[d];
    }
}

inline void dequantize_v_page_cpu(const std::uint8_t* v_codes, const float* scale_table,
                                  int layer, int head, int page, int n_layers, int n_heads,
                                  float* out_v_dg) {
    const float* T = scale_table + scale_index(layer, head, page, 0, n_layers, n_heads);
    const float* s_col = T + 576;
    const float* zp    = T + 832;
    const float* s_row = T + 1088;

    for (int j = 0; j < kG; ++j) {
        const float sr = s_row[j];
        const float z  = zp[j];
        for (int k = 0; k < kD / 4; ++k) {
            const std::uint8_t byte = v_codes[j * (kD / 4) + k];
            const float q0 = static_cast<float>(byte & 0x03);
            const float q1 = static_cast<float>((byte >> 2) & 0x03);
            const float q2 = static_cast<float>((byte >> 4) & 0x03);
            const float q3 = static_cast<float>((byte >> 6) & 0x03);
            out_v_dg[(4 * k + 0) * kG + j] = (q0 * sr + z) * s_col[4 * k + 0];
            out_v_dg[(4 * k + 1) * kG + j] = (q1 * sr + z) * s_col[4 * k + 1];
            out_v_dg[(4 * k + 2) * kG + j] = (q2 * sr + z) * s_col[4 * k + 2];
            out_v_dg[(4 * k + 3) * kG + j] = (q3 * sr + z) * s_col[4 * k + 3];
        }
    }

    for (int j = 0; j < kG; ++j) {
        float col[kD];
        for (int d = 0; d < kD; ++d) col[d] = out_v_dg[d * kG + j];
        fwht256_normalized(col);
        for (int d = 0; d < kD; ++d) out_v_dg[d * kG + j] = col[d];
    }
}

struct DecodeArtifacts {
    std::vector<float> scores;
    std::vector<float> probs;
    std::vector<float> acc;
    std::vector<float> out_f;
    std::vector<std::uint16_t> out_bf;
    float m_final = -1e30f;
    float l_final = 0.0f;
};

inline DecodeArtifacts compute_decode_cpu_reference(
    const float* q_f,
    const std::uint8_t* k_codes,
    const std::uint8_t* v_codes,
    const float* scale_table,
    const int* block_table,
    int packed_pages,
    int pos,
    float attn_scale = 1.0f / 16.0f,
    int layer = 0, int kv_head = 0, int n_layers = 1, int n_heads = 1) {

    const int total_keys = packed_pages * kG;
    DecodeArtifacts art;
    art.scores.assign(total_keys, -1e30f);
    art.probs.assign(total_keys, 0.0f);
    art.acc.assign(kD, 0.0f);
    art.out_f.assign(kD, 0.0f);
    art.out_bf.assign(kD, 0);

    float m_i = -1e30f;
    float l_i = 0.0f;
    std::vector<float> running_acc(kD, 0.0f);

    std::vector<float> k_tile(kD * kG);
    std::vector<float> v_tile(kD * kG);

    for (int lp = 0; lp < packed_pages; ++lp) {
        const int phys = block_table[lp];
        const int key_base = lp * kG;

        const std::uint8_t* qk = k_codes + static_cast<std::size_t>(phys) * 8192;
        dequantize_k_page_cpu(qk, scale_table, layer, kv_head, phys, n_layers, n_heads, k_tile.data());

        float tile_scores[kG];
        float tile_max = -1e30f;
        for (int j = 0; j < kG; ++j) {
            const int key = key_base + j;
            if (key <= pos) {
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) {
                    dot += static_cast<double>(q_f[d]) * static_cast<double>(k_tile[d * kG + j]);
                }
                const float s = static_cast<float>(dot * static_cast<double>(attn_scale));
                tile_scores[j] = s;
                art.scores[key] = s;
                if (s > tile_max) tile_max = s;
            } else {
                tile_scores[j] = -1e30f;
                art.scores[key] = -1e30f;
            }
        }

        float tile_sum = 0.0f;
        float tile_prob[kG];
        for (int j = 0; j < kG; ++j) {
            const int key = key_base + j;
            if (key <= pos && tile_max > -1e30f) {
                const float p = std::exp(tile_scores[j] - tile_max);
                tile_prob[j] = p;
                tile_sum += p;
            } else {
                tile_prob[j] = 0.0f;
            }
        }

        const float mx = std::max(m_i, tile_max);
        const float alpha = (m_i > -1e30f) ? std::exp(m_i - mx) : 0.0f;
        const float beta  = (tile_max > -1e30f) ? std::exp(tile_max - mx) : 0.0f;

        const std::uint8_t* qv = v_codes + static_cast<std::size_t>(phys) * 4096;
        dequantize_v_page_cpu(qv, scale_table, layer, kv_head, phys, n_layers, n_heads, v_tile.data());

        for (int d = 0; d < kD; ++d) {
            double pv = 0.0;
            for (int j = 0; j < kG; ++j) {
                pv += static_cast<double>(tile_prob[j]) * static_cast<double>(v_tile[d * kG + j]);
            }
            running_acc[d] = running_acc[d] * alpha + static_cast<float>(pv) * beta;
        }

        l_i = l_i * alpha + tile_sum * beta;
        m_i = mx;
    }

    art.m_final = m_i;
    art.l_final = l_i;
    art.acc = running_acc;

    if (l_i > 0.0f) {
        for (int k = 0; k < total_keys; ++k) {
            if (k <= pos && art.scores[k] > -1e30f) {
                art.probs[k] = std::exp(art.scores[k] - m_i) / l_i;
            }
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = 0; d < kD; ++d) {
        art.out_f[d] = running_acc[d] * inv_l;
        art.out_bf[d] = float_to_bf16_bits(art.out_f[d]);
    }

    return art;
}

inline DecodeArtifacts compute_decode_cpu_splitk(
    const float* q_f,
    const std::uint8_t* k_codes,
    const std::uint8_t* v_codes,
    const float* scale_table,
    const int* block_table,
    int packed_pages,
    int splits,
    int pos,
    float attn_scale = 1.0f / 16.0f,
    int layer = 0, int kv_head = 0, int n_layers = 1, int n_heads = 1) {

    struct SplitPartial {
        float m = -1e30f;
        float l = 0.0f;
        std::vector<float> acc;
    };

    std::vector<SplitPartial> split_partials(splits);
    for (auto& sp : split_partials) sp.acc.assign(kD, 0.0f);

    const int pages_per_split = (packed_pages + splits - 1) / splits;

    for (int s = 0; s < splits; ++s) {
        const int lp0 = s * pages_per_split;
        const int lp1 = std::min(packed_pages, lp0 + pages_per_split);
        if (lp0 >= lp1) continue;

        float m_i = -1e30f;
        float l_i = 0.0f;
        std::vector<float> acc(kD, 0.0f);
        std::vector<float> k_tile(kD * kG);
        std::vector<float> v_tile(kD * kG);

        for (int lp = lp0; lp < lp1; ++lp) {
            const int phys = block_table[lp];
            const int key_base = lp * kG;

            const std::uint8_t* qk = k_codes + static_cast<std::size_t>(phys) * 8192;
            dequantize_k_page_cpu(qk, scale_table, layer, kv_head, phys, n_layers, n_heads, k_tile.data());

            float tile_scores[kG];
            float tile_max = -1e30f;
            for (int j = 0; j < kG; ++j) {
                const int key = key_base + j;
                if (key <= pos) {
                    double dot = 0.0;
                    for (int d = 0; d < kD; ++d) {
                        dot += static_cast<double>(q_f[d]) * static_cast<double>(k_tile[d * kG + j]);
                    }
                    const float val = static_cast<float>(dot * static_cast<double>(attn_scale));
                    tile_scores[j] = val;
                    if (val > tile_max) tile_max = val;
                } else {
                    tile_scores[j] = -1e30f;
                }
            }

            float tile_sum = 0.0f;
            float tile_prob[kG];
            for (int j = 0; j < kG; ++j) {
                const int key = key_base + j;
                if (key <= pos && tile_max > -1e30f) {
                    const float p = std::exp(tile_scores[j] - tile_max);
                    tile_prob[j] = p;
                    tile_sum += p;
                } else {
                    tile_prob[j] = 0.0f;
                }
            }

            const float mx = std::max(m_i, tile_max);
            const float alpha = (m_i > -1e30f) ? std::exp(m_i - mx) : 0.0f;
            const float beta  = (tile_max > -1e30f) ? std::exp(tile_max - mx) : 0.0f;

            const std::uint8_t* qv = v_codes + static_cast<std::size_t>(phys) * 4096;
            dequantize_v_page_cpu(qv, scale_table, layer, kv_head, phys, n_layers, n_heads, v_tile.data());

            for (int d = 0; d < kD; ++d) {
                double pv = 0.0;
                for (int j = 0; j < kG; ++j) {
                    pv += static_cast<double>(tile_prob[j]) * static_cast<double>(v_tile[d * kG + j]);
                }
                acc[d] = acc[d] * alpha + static_cast<float>(pv) * beta;
            }

            l_i = l_i * alpha + tile_sum * beta;
            m_i = mx;
        }

        split_partials[s].m = m_i;
        split_partials[s].l = l_i;
        split_partials[s].acc = acc;
    }

    float gm = -1e30f;
    for (int s = 0; s < splits; ++s) {
        if (split_partials[s].m > gm) gm = split_partials[s].m;
    }

    DecodeArtifacts art;
    art.out_f.assign(kD, 0.0f);
    art.out_bf.assign(kD, 0);

    if (gm > -1e30f) {
        float l_total = 0.0f;
        std::vector<float> o(kD, 0.0f);
        for (int s = 0; s < splits; ++s) {
            const float ms = split_partials[s].m;
            const float ls = split_partials[s].l;
            const float w = (ms > -1e30f) ? std::exp(ms - gm) : 0.0f;
            for (int d = 0; d < kD; ++d) {
                o[d] += w * split_partials[s].acc[d];
            }
            l_total += w * ls;
        }
        const float inv = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        for (int d = 0; d < kD; ++d) {
            art.out_f[d] = o[d] * inv;
            art.out_bf[d] = float_to_bf16_bits(art.out_f[d]);
        }
        art.m_final = gm;
        art.l_final = l_total;
    }

    return art;
}

}
