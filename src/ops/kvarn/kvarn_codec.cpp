#include "ops/kvarn/kvarn_codec.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace starlight::ops::kvarn {
namespace {

void pack_row_le(const std::uint8_t* codes, int n, int bits, std::uint8_t* out) {
    const std::uint32_t kMax = (1u << bits) - 1u;
    std::uint32_t acc = 0;
    int have = 0;
    int byte = 0;
    for (int j = 0; j < n; ++j) {
        acc |= static_cast<std::uint32_t>(codes[j] & kMax) << have;
        have += bits;
        while (have >= 8) {
            out[byte++] = static_cast<std::uint8_t>(acc & 0xFFu);
            acc >>= 8;
            have -= 8;
        }
    }
    if (have > 0) { out[byte++] = static_cast<std::uint8_t>(acc & 0xFFu); }
}

void unpack_row_le(const std::uint8_t* src, int n, int bits, std::uint8_t* codes) {
    const std::uint32_t kMask = (1u << bits) - 1u;
    std::uint32_t acc = 0;
    int have     = 0;
    int byte     = 0;
    for (int j = 0; j < n; ++j) {
        while (have < bits) {
            acc |= static_cast<std::uint32_t>(src[byte++]) << have;
            have += 8;
        }
        codes[j] = static_cast<std::uint8_t>(acc & kMask);
        acc >>= bits;
        have -= bits;
    }
}

}

void fwht(float* data, int D) {
    assert(D > 0 && (D & (D - 1)) == 0);
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = data[i + j];
                const float v = data[i + len + j];
                data[i + j] = u + v;
                data[i + len + j] = u - v;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(static_cast<float>(D));
    for (int i = 0; i < D; ++i) {
        data[i] *= norm;
    }
}

void sinkhorn_balance_log(const float* in_data, int R, int C,
                          float* balanced_out, float* r_log_out, float* c_log_out,
                          int max_iters) {
    std::vector<float> r(R, 0.0f);
    std::vector<float> c(C, 0.0f);

    std::vector<float> best_r(R, 0.0f);
    std::vector<float> best_c(C, 0.0f);
    float best_spread = std::numeric_limits<float>::infinity();

    const float clamp_std_min = 1e-4f;
    const float clamp_std_max = 1e4f;
    const float clamp_log_min = -10.0f;
    const float clamp_log_max = 10.0f;

    for (int iter = 0; iter < max_iters; ++iter) {
        for (int i = 0; i < R; ++i) {
            float sum_sq = 0.0f;
            const float r_exp = std::exp(r[i]);
            for (int j = 0; j < C; ++j) {
                const float val = in_data[i * C + j] * r_exp * std::exp(c[j]);
                sum_sq += val * val;
            }
            float std_val = std::sqrt(sum_sq / static_cast<float>(C));
            std_val = std::clamp(std_val, clamp_std_min, clamp_std_max);
            r[i] = std::clamp(r[i] - std::log(std_val), clamp_log_min, clamp_log_max);
        }

        for (int j = 0; j < C; ++j) {
            float sum_sq = 0.0f;
            const float c_exp = std::exp(c[j]);
            for (int i = 0; i < R; ++i) {
                const float val = in_data[i * C + j] * std::exp(r[i]) * c_exp;
                sum_sq += val * val;
            }
            float std_val = std::sqrt(sum_sq / static_cast<float>(R));
            std_val = std::clamp(std_val, clamp_std_min, clamp_std_max);
            c[j] = std::clamp(c[j] - std::log(std_val), clamp_log_min, clamp_log_max);
        }

        float min_std = std::numeric_limits<float>::infinity();
        float max_std = 0.0f;

        for (int i = 0; i < R; ++i) {
            float sum_sq = 0.0f;
            const float r_exp = std::exp(r[i]);
            for (int j = 0; j < C; ++j) {
                const float val = in_data[i * C + j] * r_exp * std::exp(c[j]);
                sum_sq += val * val;
            }
            const float std_val = std::sqrt(sum_sq / static_cast<float>(C));
            min_std = std::min(min_std, std_val);
            max_std = std::max(max_std, std_val);
        }

        for (int j = 0; j < C; ++j) {
            float sum_sq = 0.0f;
            const float c_exp = std::exp(c[j]);
            for (int i = 0; i < R; ++i) {
                const float val = in_data[i * C + j] * std::exp(r[i]) * c_exp;
                sum_sq += val * val;
            }
            const float std_val = std::sqrt(sum_sq / static_cast<float>(R));
            min_std = std::min(min_std, std_val);
            max_std = std::max(max_std, std_val);
        }

        const float spread = (min_std > 1e-8f) ? (max_std / min_std) : 1e8f;
        if (spread < best_spread) {
            best_spread = spread;
            best_r = r;
            best_c = c;
        }
    }

    if (r_log_out) {
        std::copy(best_r.begin(), best_r.end(), r_log_out);
    }
    if (c_log_out) {
        std::copy(best_c.begin(), best_c.end(), c_log_out);
    }

    if (balanced_out) {
        for (int i = 0; i < R; ++i) {
            const float r_exp = std::exp(best_r[i]);
            for (int j = 0; j < C; ++j) {
                balanced_out[i * C + j] = in_data[i * C + j] * r_exp * std::exp(best_c[j]);
            }
        }
    }
}

KvarnKTile quantize_k_tile(const float* in_k, int D, int G, int bits) {
    assert(D > 0 && G > 0 && bits >= 2 && bits <= 8);
    KvarnKTile tile;
    tile.D = D;
    tile.G = G;
    tile.k_bits = bits;
    const int kMaxCode = (1 << bits) - 1;
    const int row_bytes = (G * bits + 7) / 8;
    tile.q_packed.assign(static_cast<std::size_t>(D) * row_bytes, 0);
    tile.s_col_K.resize(D, 1.0f);
    tile.zp_K.resize(D, 0.0f);
    tile.s_row_K.resize(G, 1.0f);

    std::vector<float> X(D * G);
    for (int j = 0; j < G; ++j) {
        std::vector<float> col(D);
        for (int i = 0; i < D; ++i) {
            col[i] = in_k[i * G + j];
        }
        fwht(col.data(), D);
        for (int i = 0; i < D; ++i) {
            X[i * G + j] = col[i];
        }
    }

    std::vector<float> B(D * G);
    std::vector<float> r_log(D);
    std::vector<float> c_log(G);
    sinkhorn_balance_log(X.data(), D, G, B.data(), r_log.data(), c_log.data(), 16);

    std::vector<std::uint8_t> q_unpacked(D * G, 0);
    for (int i = 0; i < D; ++i) {
        float lo = B[i * G + 0];
        float hi = B[i * G + 0];
        for (int j = 1; j < G; ++j) {
            lo = std::min(lo, B[i * G + j]);
            hi = std::max(hi, B[i * G + j]);
        }
        float scale = (hi > lo) ? ((hi - lo) / static_cast<float>(kMaxCode)) : 1e-6f;
        float zp = lo;

        const float exp_neg_r = std::exp(-r_log[i]);
        tile.s_col_K[i] = scale * exp_neg_r;
        tile.zp_K[i] = zp * exp_neg_r;

        for (int j = 0; j < G; ++j) {
            float qf = std::round((B[i * G + j] - zp) / scale);
            int q_val = std::clamp(static_cast<int>(qf), 0, kMaxCode);
            q_unpacked[i * G + j] = static_cast<std::uint8_t>(q_val);
        }
    }

    for (int j = 0; j < G; ++j) {
        tile.s_row_K[j] = std::exp(-c_log[j]);
    }

    for (int i = 0; i < D; ++i) {
        pack_row_le(&q_unpacked[i * G], G, bits,
                    tile.q_packed.data() + static_cast<std::size_t>(i) * row_bytes);
    }

    return tile;
}

void dequantize_k_tile(const KvarnKTile& tile, float* out_k) {
    const int D = tile.D;
    const int G = tile.G;
    const int bits = (tile.k_bits > 0 && tile.k_bits <= 8) ? tile.k_bits : 4;
    const int row_bytes = (G * bits + 7) / 8;

    std::vector<float> X(D * G);
    std::vector<std::uint8_t> q(G);
    for (int i = 0; i < D; ++i) {
        const float zp = tile.zp_K[i];
        const float s_col = tile.s_col_K[i];
        unpack_row_le(tile.q_packed.data() + static_cast<std::size_t>(i) * row_bytes,
                      G, bits, q.data());
        for (int j = 0; j < G; ++j) {
            X[i * G + j] = (static_cast<float>(q[j]) * s_col + zp) * tile.s_row_K[j];
        }
    }

    for (int j = 0; j < G; ++j) {
        std::vector<float> col(D);
        for (int i = 0; i < D; ++i) {
            col[i] = X[i * G + j];
        }
        fwht(col.data(), D);
        for (int i = 0; i < D; ++i) {
            out_k[i * G + j] = col[i];
        }
    }
}

KvarnVTile quantize_v_tile(const float* in_v, int G, int D, int bits) {
    assert(D > 0 && G > 0 && bits >= 2 && bits <= 8);
    KvarnVTile tile;
    tile.G = G;
    tile.D = D;
    tile.v_bits = bits;
    const int vMaxCode = (1 << bits) - 1;
    const int row_bytes = (D * bits + 7) / 8;
    tile.q_packed.assign(static_cast<std::size_t>(G) * row_bytes, 0);
    tile.s_row_V.resize(G, 1.0f);
    tile.zp_V.resize(G, 0.0f);
    tile.s_col_V.resize(D, 1.0f);

    std::vector<float> X(G * D);
    for (int i = 0; i < G; ++i) {
        std::vector<float> row(D);
        for (int j = 0; j < D; ++j) {
            row[j] = in_v[i * D + j];
        }
        fwht(row.data(), D);
        for (int j = 0; j < D; ++j) {
            X[i * D + j] = row[j];
        }
    }

    std::vector<float> B(G * D);
    std::vector<float> r_log(G);
    std::vector<float> c_log(D);
    sinkhorn_balance_log(X.data(), G, D, B.data(), r_log.data(), c_log.data(), 16);

    std::vector<std::uint8_t> q_unpacked(G * D, 0);
    for (int i = 0; i < G; ++i) {
        float lo = B[i * D + 0];
        float hi = B[i * D + 0];
        for (int j = 1; j < D; ++j) {
            lo = std::min(lo, B[i * D + j]);
            hi = std::max(hi, B[i * D + j]);
        }
        float scale = (hi > lo) ? ((hi - lo) / static_cast<float>(vMaxCode)) : 1e-6f;
        float zp = lo;

        const float exp_neg_r = std::exp(-r_log[i]);
        tile.s_row_V[i] = scale * exp_neg_r;
        tile.zp_V[i] = zp * exp_neg_r;

        for (int j = 0; j < D; ++j) {
            float qf = std::round((B[i * D + j] - zp) / scale);
            int q_val = std::clamp(static_cast<int>(qf), 0, vMaxCode);
            q_unpacked[i * D + j] = static_cast<std::uint8_t>(q_val);
        }
    }

    for (int j = 0; j < D; ++j) {
        tile.s_col_V[j] = std::exp(-c_log[j]);
    }

    for (int i = 0; i < G; ++i) {
        pack_row_le(&q_unpacked[i * D], D, bits,
                    tile.q_packed.data() + static_cast<std::size_t>(i) * row_bytes);
    }

    return tile;
}

void dequantize_v_tile(const KvarnVTile& tile, float* out_v) {
    const int G = tile.G;
    const int D = tile.D;
    const int bits = (tile.v_bits > 0 && tile.v_bits <= 8) ? tile.v_bits : 2;
    const int row_bytes = (D * bits + 7) / 8;

    std::vector<float> X(G * D);
    std::vector<std::uint8_t> q(D);
    for (int i = 0; i < G; ++i) {
        const float zp = tile.zp_V[i];
        const float s_row = tile.s_row_V[i];
        unpack_row_le(tile.q_packed.data() + static_cast<std::size_t>(i) * row_bytes,
                      D, bits, q.data());
        for (int j = 0; j < D; ++j) {
            X[i * D + j] = (static_cast<float>(q[j]) * s_row + zp) * tile.s_col_V[j];
        }
    }

    for (int i = 0; i < G; ++i) {
        std::vector<float> row(D);
        for (int j = 0; j < D; ++j) {
            row[j] = X[i * D + j];
        }
        fwht(row.data(), D);
        for (int j = 0; j < D; ++j) {
            out_v[i * D + j] = row[j];
        }
    }
}

}
