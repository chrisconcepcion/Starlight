#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace dflash2_ref {

inline std::vector<double> conv(const std::vector<double>& x,
                                const std::vector<double>& base,
                                const std::vector<double>& proj,
                                int C, int T, int n_groups, int kernel,
                                int group_size, int side, int block_size) {
    std::vector<double> out(static_cast<size_t>(C) * T, 0.0);
    const size_t proj_rows = static_cast<size_t>(2) * kernel * n_groups;
    for (int tok = 0; tok < T; ++tok) {
        const int b = tok / block_size;
        const int p = tok % block_size;
        for (int c = 0; c < C; ++c) {
            const int g = c / group_size;
            double acc = 0.0;
            for (int k = 0; k < kernel; ++k) {
                if (p - k < 0) { continue; }
                const double delta = proj[static_cast<size_t>(tok) * proj_rows +
                                          (side * (kernel * n_groups) + k * n_groups + g)];
                const double w = base[static_cast<size_t>(c) * kernel * 2 + k * 2 + side] + delta;
                acc += w * x[static_cast<size_t>(b * block_size + (p - k)) * C + c];
            }
            out[static_cast<size_t>(tok) * C + c] = acc;
        }
    }
    return out;
}

inline std::vector<double> rms_norm(const std::vector<double>& x,
                                    const std::vector<double>& w, double eps) {
    const size_t n = x.size();
    double ss = 0.0;
    for (double v : x) { ss += v * v; }
    ss /= static_cast<double>(n);
    const double inv = 1.0 / std::sqrt(ss + eps);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) { out[i] = x[i] * inv * w[i]; }
    return out;
}

struct Lattice {
    std::vector<double> rows;
    int top_k = 0;
    int block_size = 0;
    int n_blocks = 0;
    int n_embd = 0;

    std::vector<int> walk(int block = 0, int n_min = 0, double p_min = 0.0) const {
        std::vector<int> result;
        int predecessor = 0;
        for (int i = 1; i < block_size; ++i) {
            const double* row =
                &rows[static_cast<size_t>(block * block_size + i) * n_embd];
            const double* scores = row + top_k + static_cast<size_t>(predecessor) * top_k;
            int best = 0;
            for (int k = 1; k < top_k; ++k) {
                if (scores[k] > scores[best]) { best = k; }
            }
            if (p_min > 0.0) {
                const double smax = scores[best];
                double ssum = 0.0;
                for (int k = 0; k < top_k; ++k) { ssum += std::exp(scores[k] - smax); }
                if (1.0 / ssum < p_min) { break; }
            }
            predecessor = best;
            result.push_back(static_cast<int>(row[best]));
        }
        if (static_cast<int>(result.size()) < n_min) { result.clear(); }
        return result;
    }
};

inline std::vector<int> top_candidates(const std::vector<double>& logits,
                                       int V, int T, int tok, int top_k) {
    std::vector<int> idx(V);
    for (int v = 0; v < V; ++v) { idx[v] = v; }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        const double va = logits[static_cast<size_t>(a) * T + tok];
        const double vb = logits[static_cast<size_t>(b) * T + tok];
        if (va != vb) { return va > vb; }
        return a < b;
    });
    idx.resize(static_cast<size_t>(top_k));
    return idx;
}

inline Lattice build_selector_lattice(
    const std::vector<double>& logits, const std::vector<double>& t_embd,
    const std::vector<double>& sel_hidden, const std::vector<double>& sel_prev,
    const std::vector<double>& sel_next, int V, int C, int R, int T,
    int top_k, int block_size, const std::vector<int>& anchor_ids, int n_embd) {
    const int n_blocks = static_cast<int>(anchor_ids.size());
    if (T != n_blocks * block_size) {
        throw std::invalid_argument("tokens must tile whole blocks");
    }
    Lattice lat;
    lat.top_k = top_k; lat.block_size = block_size; lat.n_blocks = n_blocks;
    lat.n_embd = n_embd;
    lat.rows.assign(static_cast<size_t>(T) * n_embd, 0.0);

    std::vector<double> gate(static_cast<size_t>(R) * T, 0.0);
    for (int r = 0; r < R; ++r) {
        for (int tok = 0; tok < T; ++tok) {
            double s = 0.0;
            for (int c = 0; c < C; ++c) {
                s += sel_hidden[static_cast<size_t>(c) * R + r] * t_embd[static_cast<size_t>(c) * T + tok];
            }
            gate[static_cast<size_t>(r) * T + tok] = s;
        }
    }

    std::vector<std::vector<int>> cands(T);
    std::vector<std::vector<double>> unaries(T);
    for (int tok = 0; tok < T; ++tok) {
        cands[tok] = top_candidates(logits, V, T, tok, top_k);
        unaries[tok].reserve(top_k);
        for (int i = 0; i < top_k; ++i) {
            unaries[tok].push_back(logits[static_cast<size_t>(cands[tok][i]) * T + tok]);
        }
    }

    auto edge_score = [&](int pred_id, int cand_id, int tok) {
        double s = 0.0;
        for (int r = 0; r < R; ++r) {
            s += sel_next[static_cast<size_t>(cand_id) * R + r] *
                 sel_prev[static_cast<size_t>(pred_id) * R + r] *
                 gate[static_cast<size_t>(r) * T + tok];
        }
        return s + logits[static_cast<size_t>(cand_id) * T + tok];
    };

    auto score_run = [&](int beg_pos, int n_pos, const std::vector<int>& pred_ids_in) {
        for (int j = 0; j < n_pos; ++j) {
            const int pos = beg_pos + j;
            for (int b = 0; b < n_blocks; ++b) {
                const int tok = b * block_size + pos;
                const std::vector<int>& cand_ids = cands[tok];
                std::vector<int> preds;
                if (n_pos == 1 && static_cast<int>(pred_ids_in.size()) == n_blocks) {
                    preds = {pred_ids_in[b]};
                } else {
                    preds = cands[b * block_size + pos - 1];
                }
                double* row = &lat.rows[static_cast<size_t>(b * block_size + pos) * n_embd];
                for (int i = 0; i < top_k; ++i) { row[i] = static_cast<double>(cand_ids[i]); }
                for (size_t pi = 0; pi < preds.size(); ++pi) {
                    for (int i = 0; i < top_k; ++i) {
                        row[top_k + pi * top_k + i] = edge_score(preds[pi], cand_ids[i], tok);
                    }
                }
                if (preds.size() == 1) {
                    for (int pi = 1; pi < top_k; ++pi) {
                        for (int i = 0; i < top_k; ++i) {
                            row[top_k + static_cast<size_t>(pi) * top_k + i] =
                                row[top_k + i];
                        }
                    }
                }
            }
        }
    };

    for (int b = 0; b < n_blocks; ++b) {
        double* row0 = &lat.rows[static_cast<size_t>(b * block_size) * n_embd];
        for (int e = 0; e < n_embd; ++e) { row0[e] = 0.0; }
    }
    if (block_size > 1) { score_run(1, 1, anchor_ids); }
    if (block_size > 2) { score_run(2, block_size - 2, {}); }
    return lat;
}

struct AttnHistory {
    std::vector<double> k;
    std::vector<double> v;
    std::vector<long long> lo;
    std::vector<long long> hi;
};

inline std::vector<double> block_attention(
    const std::vector<double>& q,
    const std::vector<double>& k_blk,
    const std::vector<double>& v_blk,
    const AttnHistory& hist,
    const std::vector<int>& positions,
    int head_dim, int heads_q, int heads_kv, int T, int lanes, int window, double scale) {
    if (heads_q % heads_kv) { throw std::runtime_error("oracle: heads_q not a multiple of heads_kv"); }
    if (hist.lo.size() < static_cast<size_t>(lanes) ||
        hist.hi.size() < static_cast<size_t>(lanes)) {
        throw std::runtime_error("oracle: hist lo/hi must be per-lane, sized [lanes] "
                                 "(- a shared interval cannot express "
                                 "reaching into one lane's block)");
    }
    const int group = heads_q / heads_kv;
    const int cols = T * lanes;
    std::vector<double> out(static_cast<size_t>(head_dim) * heads_q * cols, 0.0);
    const auto qv = [&](int d, int h, int col) {
        return q[static_cast<size_t>(d) + static_cast<size_t>(head_dim) *
                                              (static_cast<size_t>(h) +
                                               static_cast<size_t>(heads_q) *
                                                   static_cast<size_t>(col))];
    };
    const auto kv = [&](const std::vector<double>& a, int d, int h, int col) {
        return a[static_cast<size_t>(d) + static_cast<size_t>(head_dim) *
                                              (static_cast<size_t>(h) +
                                               static_cast<size_t>(heads_kv) *
                                                   static_cast<size_t>(col))];
    };
    const auto hist_at = [&](const std::vector<double>& a, int d, int h, int lane, long long pa) {
        const size_t slot = static_cast<size_t>(pa % window);
        return a[static_cast<size_t>(d) +
                 static_cast<size_t>(head_dim) *
                     (slot + static_cast<size_t>(window) *
                                 (static_cast<size_t>(h) +
                                  static_cast<size_t>(heads_kv) *
                                      static_cast<size_t>(lane)))];
    };

    for (int lane = 0; lane < lanes; ++lane) {
        const long long block_first = positions[lane * T];
        for (int t = 0; t < T; ++t) {
            const int col = lane * T + t;
            const long long p = positions[col];
                const long long hlo = hist.lo[static_cast<size_t>(lane)];
                const long long hhi = hist.hi[static_cast<size_t>(lane)];
            for (int h = 0; h < heads_q; ++h) {
                const int kvh = h / group;
                std::vector<std::pair<double, long long>> scores;
                scores.reserve(static_cast<size_t>(T) + static_cast<size_t>(hhi - hlo));
                for (int j = 0; j < T; ++j) {
                    const int bcol = lane * T + j;
                    double s = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        s += qv(d, h, col) * kv(k_blk, d, kvh, bcol);
                    }
                    scores.emplace_back(s * scale, -1LL);
                }
                for (long long pa = hlo; pa < hhi; ++pa) {
                    if (!(pa > p - window && pa < block_first)) { continue; }
                    double s = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        s += qv(d, h, col) * hist_at(hist.k, d, kvh, lane, pa);
                    }
                    scores.emplace_back(s * scale, pa);
                }
                if (scores.empty()) { continue; }
                double mx = scores[0].first;
                for (const auto& sp : scores) { mx = std::max(mx, sp.first); }
                double l = 0.0;
                std::vector<double> w(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) {
                    w[i] = std::exp(scores[i].first - mx);
                    l += w[i];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < w.size(); ++i) {
                        acc += (scores[i].second < 0)
                                   ? w[i] * kv(v_blk, d, kvh,
                                                lane * T + static_cast<int>(i))
                                   : w[i] * hist_at(hist.v, d, kvh, lane, scores[i].second);
                    }
                    out[static_cast<size_t>(d) + static_cast<size_t>(head_dim) *
                                                     (h + static_cast<size_t>(heads_q) * col)] =
                        acc / l;
                }
            }
        }
    }
    return out;
}

}
