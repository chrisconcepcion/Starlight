#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "phase_gate_pinned_input.h"

namespace slice4ref {

using phasegate::pg_bf16_rne;
using phasegate::pg_bf16_to_f;

inline constexpr int kD = 256;
inline constexpr int kBc = 32;
inline constexpr int kPageKeys = 64;
inline constexpr float kLog2E = 1.4426950408889634074f;
inline constexpr bool kUseFma = true;

struct RefConfig {
    int q_heads = 24, kv_heads = 4;
    int decode_split_scale = 1;
    int decode_splits_cap = 85;
    int token_tile = 4;
    int warps_per_cta = 4;
    int split_count = 1;
    int group_size() const { return q_heads / kv_heads; }
};

inline int pg_div_up(int a, int b) { return (a + b - 1) / b; }

inline int default_splits(const RefConfig& c, int window) {
    const int S = c.decode_split_scale;
    int target_keys = 480 / S;
    if (window <= 4096) target_keys = 64 / S;
    else if (window <= 8198) target_keys = 128 / S;
    else if (window <= 16390) target_keys = 256 / S;
    const int kMin = 4 * S;
    int splits = pg_div_up(window, target_keys);
    if (splits < kMin) splits = kMin;
    const int cap = c.decode_splits_cap;
    return splits < cap ? splits : cap;
}

inline int active_splits(const RefConfig& c, int window) {
    if (window <= 0) return c.split_count;
    const int s = default_splits(c, window);
    return s < c.split_count ? s : c.split_count;
}

struct SplitRange { int start, end; };
inline SplitRange split_range(const RefConfig& c, int window, int split) {
    const int active = active_splits(c, window);
    if (split >= active) return {0, 0};
    const int logical_tiles = pg_div_up(window, kBc);
    const bool tile_split = logical_tiles >= active;
    const int units = tile_split ? pg_div_up(logical_tiles, active)
                                 : pg_div_up(window, active);
    const int start = split * units * (tile_split ? kBc : 1);
    const int limit = start + units * (tile_split ? kBc : 1);
    const int end = limit < window ? limit : window;
    return start < end ? SplitRange{start, end} : SplitRange{0, 0};
}

inline void row_to_qt(const RefConfig& c, int row, int kv_head, int& q_head, int& token) {
    token = row / c.group_size();
    const int local_q = row - token * c.group_size();
    q_head = kv_head * c.group_size() + local_q;
}

inline void hadamard256(float* a) {
    for (int h = 1; h < kD; h <<= 1)
        for (int i = 0; i < kD; i += h << 1)
            for (int j = i; j < i + h; ++j) {
                const float x = a[j], y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
}

inline void rot_q_bf16(const float* q_f32, std::uint16_t* q_s) {
    float x[kD];
    std::memcpy(x, q_f32, kD * sizeof(float));
    hadamard256(x);
    for (int d = 0; d < kD; ++d) q_s[d] = pg_bf16_rne(x[d] * (1.0f / 16.0f));
}

inline void dequant_k_tile(const std::uint8_t* k_codes_page,
                           const float* T, int poff,
                           std::uint16_t* k_s ) {
    for (int key = 0; key < kBc; ++key) {
        const int pkey = poff + key;
        const float sr = T[512 + pkey];
        for (int d = 0; d < kD; ++d) {
            const std::uint8_t byte = k_codes_page[d * (kPageKeys / 2) + (pkey >> 1)];
            const int code = (pkey & 1) ? (byte >> 4) : (byte & 0x0F);
            const float cf = static_cast<float>(code);
            const float t = kUseFma ? std::fmaf(cf, T[d], T[256 + d])
                                    : (cf * T[d] + T[256 + d]);
            k_s[key * kD + d] = pg_bf16_rne(t * sr);
        }
    }
}

inline void dequant_v_tile(const std::uint8_t* v_codes_page,
                           const float* T, int poff,
                           std::uint16_t* v_s ) {
    for (int key = 0; key < kBc; ++key) {
        const int pkey = poff + key;
        const float sr = T[1088 + pkey], zp = T[832 + pkey];
        for (int d = 0; d < kD; ++d) {
            const std::uint8_t byte = v_codes_page[pkey * (kD / 4) + (d >> 2)];
            const int code = (byte >> (2 * (d & 3))) & 0x3;
            const float cf = static_cast<float>(code);
            const float t = kUseFma ? std::fmaf(cf, sr, zp) : (cf * sr + zp);
            v_s[key * kD + d] = pg_bf16_rne(t * T[576 + d] * (1.0f / 16.0f));
        }
    }
}

inline void tail_rows_bf16(const float* tail_k ,
                           const float* tail_v, int tail_count, int tile_k0, int key_base,
                           std::uint16_t* k_s, std::uint16_t* v_s) {
    for (int key = 0; key < kBc; ++key) {
        const int ti = (tile_k0 + key) - key_base;
        if (ti >= 0 && ti < tail_count) {
            float x[kD];
            std::memcpy(x, tail_k + static_cast<std::size_t>(ti) * kD, kD * sizeof(float));
            hadamard256(x);
            for (int d = 0; d < kD; ++d) k_s[key * kD + d] = pg_bf16_rne(x[d] * (1.0f / 16.0f));
            std::memcpy(x, tail_v + static_cast<std::size_t>(ti) * kD, kD * sizeof(float));
            hadamard256(x);
            for (int d = 0; d < kD; ++d) v_s[key * kD + d] = pg_bf16_rne(x[d] * (1.0f / 256.0f));
        } else {
            for (int d = 0; d < kD; ++d) { k_s[key * kD + d] = 0; v_s[key * kD + d] = 0; }
        }
    }
}

struct D4View {
    int rows, keys;
    std::vector<float> score;
};

inline D4View d4_scores(const std::uint16_t* q_s,
                        const std::uint16_t* k_s ,
                        int rows, int keys, const int* row_token_pos,
                        int split_start, int split_end, float scale) {
    D4View v; v.rows = rows; v.keys = keys; v.score.assign(rows * keys, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int pos = row_token_pos[r];
        for (int j = 0; j < keys; ++j) {
            double acc = 0.0;
            for (int d = 0; d < kD; ++d)
                acc += static_cast<double>(pg_bf16_to_f(q_s[static_cast<std::size_t>(r) * kD + d])) *
                       static_cast<double>(pg_bf16_to_f(k_s[static_cast<std::size_t>(j) * kD + d]));
            const bool ok = (j >= split_start) && (j < split_end) && (j <= pos);
            v.score[r * keys + j] = ok ? static_cast<float>(acc) * scale : -INFINITY;
        }
    }
    return v;
}

struct D5View {
    int rows, keys;
    std::vector<float> prob;
    std::vector<float> m;
    std::vector<float> l;
};

inline D5View d5_softmax(const D4View& s) {
    D5View v; v.rows = s.rows; v.keys = s.keys;
    v.prob.assign(s.rows * s.keys, 0.0f);
    v.m.assign(s.rows, -INFINITY);
    v.l.assign(s.rows, 0.0f);
    for (int r = 0; r < s.rows; ++r) {
        double m = -INFINITY;
        for (int j = 0; j < s.keys; ++j)
            if (std::isfinite(s.score[r * s.keys + j]))
                m = std::max(m, static_cast<double>(s.score[r * s.keys + j]));
        if (m == -INFINITY) continue;
        double l = 0.0;
        for (int j = 0; j < s.keys; ++j) {
            const double x = std::isfinite(s.score[r * s.keys + j])
                                 ? std::exp(static_cast<double>(s.score[r * s.keys + j]) - m)
                                 : 0.0;
            v.prob[r * s.keys + j] = static_cast<float>(x);
            l += x;
        }
        for (int j = 0; j < s.keys; ++j) v.prob[r * s.keys + j] /= static_cast<float>(l);
        v.m[r] = static_cast<float>(m);
        v.l[r] = static_cast<float>(l);
    }
    return v;
}

struct D6View {
    int rows;
    std::vector<float> acc;
};

inline D6View d6_pv(const D4View& s, const D5View& sm, const std::uint16_t* v_s ) {
    D6View v; v.rows = s.rows; v.acc.assign(s.rows * kD, 0.0f);
    for (int r = 0; r < s.rows; ++r) {
        if (!std::isfinite(sm.m[r])) continue;
        std::vector<float> acc_rot(kD, 0.0f);
        std::vector<double> acc64(kD, 0.0);
        for (int j = 0; j < s.keys; ++j) {
            if (!std::isfinite(s.score[r * s.keys + j])) continue;
            const double p_un = std::exp(static_cast<double>(s.score[r * s.keys + j]) -
                                         static_cast<double>(sm.m[r]));
            const std::uint16_t pb = pg_bf16_rne(static_cast<float>(p_un));
            const float pf = pg_bf16_to_f(pb);
            for (int d = 0; d < kD; ++d)
                acc64[d] += static_cast<double>(pf) *
                            static_cast<double>(pg_bf16_to_f(v_s[static_cast<std::size_t>(j) * kD + d]));
        }
        for (int d = 0; d < kD; ++d) acc_rot[d] = static_cast<float>(acc64[d]);
        hadamard256(acc_rot.data());
        for (int d = 0; d < kD; ++d) v.acc[r * kD + d] = acc_rot[d];
    }
    return v;
}

struct D7View {
    int rows;
    std::vector<std::uint16_t> out;
};

inline D7View d7_reduce_single_split(const D6View& acc, const D5View& sm) {
    D7View v; v.rows = acc.rows; v.out.assign(acc.rows * kD, 0);
    for (int r = 0; r < acc.rows; ++r) {
        const float l = sm.l[r];
        for (int d = 0; d < kD; ++d) {
            const float partial_bf = pg_bf16_to_f(pg_bf16_rne(acc.acc[r * kD + d]));
            const float value = (l > 0.0f) ? partial_bf / l : 0.0f;
            v.out[r * kD + d] = pg_bf16_rne(value);
        }
    }
    return v;
}

struct SplitPartial {
    float m, l;
    std::vector<std::uint16_t> acc_bf;
};
inline D7View d7_reduce_splits(const std::vector<std::vector<SplitPartial>>& per_row,
                               int rows) {
    D7View v; v.rows = rows; v.out.assign(rows * kD, 0);
    for (int r = 0; r < rows; ++r) {
        const auto& ps = per_row[r];
        float head_m = -INFINITY;
        for (const auto& p : ps) head_m = std::fmax(head_m, p.m);
        if (head_m == -INFINITY) continue;
        float head_l = 0.0f;
        for (const auto& p : ps)
            if (p.l > 0.0f) head_l += p.l * std::exp(p.m - head_m);
        float num[kD];
        for (int d = 0; d < kD; ++d) num[d] = 0.0f;
        for (const auto& p : ps) {
            if (p.l <= 0.0f) continue;
            const float w = std::exp(p.m - head_m);
            for (int d = 0; d < kD; ++d)
                num[d] += pg_bf16_to_f(p.acc_bf[d]) * w;
        }
        for (int d = 0; d < kD; ++d)
            v.out[r * kD + d] = pg_bf16_rne(head_l > 0.0f ? num[d] / head_l : 0.0f);
    }
    return v;
}

inline std::vector<float> d5_online_from_d4(const D4View& s) {
    std::vector<float> p(s.rows * s.keys, 0.0f);
    for (int r = 0; r < s.rows; ++r) {
        double nm = -INFINITY;
        for (int t0 = 0; t0 < s.keys; t0 += kBc) {
            double bm = -INFINITY;
            for (int j = t0; j < std::min(t0 + kBc, s.keys); ++j) {
                const float v = s.score[r * s.keys + j];
                if (std::isfinite(v)) bm = std::max(bm, static_cast<double>(v));
            }
            if (bm > nm) nm = bm;
            if (nm == -INFINITY) continue;
            for (int j = t0; j < std::min(t0 + kBc, s.keys); ++j) {
                const float v = s.score[r * s.keys + j];
                p[r * s.keys + j] = std::isfinite(v)
                    ? static_cast<float>(std::exp(static_cast<double>(v) - nm)) : 0.0f;
            }
        }
    }
    return p;
}

inline std::vector<float> d6_chain_from_p(const std::vector<float>& p_online,
                                          const D4View& s_gpu,
                                          int rows, int keys,
                                          const std::uint16_t* v_s) {
    std::vector<float> out(static_cast<std::size_t>(rows) * kD, 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> nm_at(keys / kBc + 1, -INFINITY);
        double nm = -INFINITY;
        for (int t = 0; t * kBc < keys; ++t) {
            for (int j = t * kBc; j < std::min((t + 1) * kBc, keys); ++j) {
                const float v = s_gpu.score[static_cast<std::size_t>(r) * keys + j];
                if (std::isfinite(v)) nm = std::max(nm, static_cast<double>(v));
            }
            nm_at[t] = nm;
        }
        const double nm_final = nm;
        std::vector<double> acc64(kD, 0.0);
        for (int t = 0; t * kBc < keys; ++t) {
            if (nm_at[t] == -INFINITY) continue;
            const double alpha = std::exp(nm_at[t] - nm_final);
            for (int j = t * kBc; j < std::min((t + 1) * kBc, keys); ++j) {
                const float pf = pg_bf16_to_f(pg_bf16_rne(p_online[static_cast<std::size_t>(r) * keys + j]));
                if (pf == 0.0f) continue;
                for (int d = 0; d < kD; ++d)
                    acc64[d] += alpha * static_cast<double>(pf) *
                                static_cast<double>(pg_bf16_to_f(v_s[static_cast<std::size_t>(j) * kD + d]));
            }
        }
        std::vector<float> acc_rot(kD, 0.0f);
        for (int d = 0; d < kD; ++d) acc_rot[d] = static_cast<float>(acc64[d]);
        hadamard256(acc_rot.data());
        for (int d = 0; d < kD; ++d)
            out[static_cast<std::size_t>(r) * kD + d] = pg_bf16_to_f(pg_bf16_rne(acc_rot[d]));
    }
    return out;
}

}
