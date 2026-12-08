#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIP__)
#define STARLIGHT_D2_HD __host__ __device__
#else
#define STARLIGHT_D2_HD
#endif

namespace starlight::runtime::tp2::walk {

STARLIGHT_D2_HD inline float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

STARLIGHT_D2_HD inline int walk_lane(const std::uint16_t* scores_bits,
                                  const std::int32_t* ids, int col_begin, int steps,
                                  int top_k, int max_drafts, std::int32_t* drafts_out,
                                  float gamma = 0.0f, float tau = 1.0f) {
    int predecessor = 0;
    int produced    = 0;
    float cum_conf  = 1.0f;
    const std::size_t plane = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(top_k);
    for (int i = 1; i <= steps; ++i) {
        const std::size_t col = static_cast<std::size_t>(col_begin + i);
        const std::uint16_t* row = scores_bits + col * plane +
                                   static_cast<std::size_t>(predecessor) *
                                       static_cast<std::size_t>(top_k);
        int best       = 0;
        float best_v   = bf16_bits_to_f32(row[0]);
        for (int c = 1; c < top_k; ++c) {
            const float v = bf16_bits_to_f32(row[c]);
            if (v > best_v) { best_v = v; best = c; }
        }

        if (gamma > 0.0f) {
            const float inv_tau = tau > 0.0f ? (1.0f / tau) : 1.0f;
            float sum_exp = 0.0f;
            for (int c = 0; c < top_k; ++c) {
                const float v = bf16_bits_to_f32(row[c]);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                sum_exp += expf((v - best_v) * inv_tau);
#else
                sum_exp += std::exp((v - best_v) * inv_tau);
#endif
            }
            const float p_max = sum_exp > 0.0f ? (1.0f / sum_exp) : 1.0f;
            cum_conf *= p_max;
            if (cum_conf < gamma && produced >= 1) {
                break;
            }
        }

        predecessor = best;
        if (produced < max_drafts) {
            drafts_out[produced] = ids[col * static_cast<std::size_t>(top_k) +
                                       static_cast<std::size_t>(best)];
            ++produced;
        }
    }
    return produced;
}

STARLIGHT_D2_HD inline std::uint64_t host_splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline constexpr int kHostDraftPurpose = 0x5D;
inline float host_uniform(std::uint64_t seed, int position, int purpose, unsigned int sub = 0u) {
    std::uint64_t key = seed;
    key = host_splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(position)) *
                                 0xD1B54A32D192ED03ull));
    key = host_splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(purpose)) << 21) ^
                          (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

inline constexpr int kWalkMaxTopK = 32;

inline int walk_lane_sampled(const std::uint16_t* scores_bits, const std::int32_t* ids,
                             int col_begin, int steps, int top_k, int max_drafts,
                             std::int32_t* drafts_out, std::int32_t* q_ids_out,
                             float* q_probs_out, const float* uniforms, float tau_eff,
                             float top_p, float gamma = 0.0f, float gamma_tau = 1.0f) {
    if (top_k < 1 || top_k > kWalkMaxTopK) { return 0; }
    int predecessor = 0;
    int produced    = 0;
    float cum_conf  = 1.0f;
    const std::size_t plane = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(top_k);
    for (int i = 1; i <= steps && produced < max_drafts; ++i) {
        const std::size_t col = static_cast<std::size_t>(col_begin + i);
        const std::uint16_t* row = scores_bits + col * plane +
                                   static_cast<std::size_t>(predecessor) *
                                       static_cast<std::size_t>(top_k);
        float v[kWalkMaxTopK];
        int best     = 0;
        bool finite  = true;
        for (int c = 0; c < top_k; ++c) {
            v[c] = bf16_bits_to_f32(row[c]);
            if (!std::isfinite(v[c])) { finite = false; }
        }
        float best_v = v[0];
        for (int c = 1; c < top_k; ++c) {
            if (v[c] > best_v) { best_v = v[c]; best = c; }
        }

        if (gamma > 0.0f) {
            const float inv_tau = gamma_tau > 0.0f ? (1.0f / gamma_tau) : 1.0f;
            float sum_exp = 0.0f;
            for (int c = 0; c < top_k; ++c) { sum_exp += std::exp((v[c] - best_v) * inv_tau); }
            const float p_max = sum_exp > 0.0f ? (1.0f / sum_exp) : 1.0f;
            cum_conf *= p_max;
            if (cum_conf < gamma && produced >= 1) { break; }
        }

        std::int32_t* q_ids_row = q_ids_out + static_cast<std::size_t>(produced) * top_k;
        float* q_probs_row      = q_probs_out + static_cast<std::size_t>(produced) * top_k;
        for (int c = 0; c < top_k; ++c) {
            q_ids_row[c]   = ids[col * static_cast<std::size_t>(top_k) + static_cast<std::size_t>(c)];
            q_probs_row[c] = 0.0f;
        }

        int pick = best;
        if (finite && tau_eff > 0.0f) {
            int order[kWalkMaxTopK];
            for (int c = 0; c < top_k; ++c) { order[c] = c; }
            std::stable_sort(order, order + top_k, [&v](int a, int b) { return v[a] > v[b]; });
            float e[kWalkMaxTopK];
            float sum = 0.0f;
            const float m = v[order[0]];
            for (int r = 0; r < top_k; ++r) {
                e[r] = std::exp((v[order[r]] - m) / tau_eff);
                sum += e[r];
            }
            int keep = top_k;
            if (top_p < 1.0f) {
                float cum = 0.0f;
                keep      = 0;
                for (int r = 0; r < top_k; ++r) {
                    cum += e[r];
                    keep = r + 1;
                    if (cum >= top_p * sum) { break; }
                }
            }
            if (keep < 1) { keep = 1; }
            float ksum = 0.0f;
            for (int r = 0; r < keep; ++r) { ksum += e[r]; }
            const float goal = uniforms[i - 1] * ksum;
            float acc        = 0.0f;
            int picked_rank  = -1;
            for (int r = 0; r < keep; ++r) {
                if (e[r] > 0.0f) { picked_rank = r; }
            }
            for (int r = 0; r < keep; ++r) {
                acc += e[r];
                if (goal < acc && e[r] > 0.0f) { picked_rank = r; break; }
            }
            if (picked_rank < 0) { picked_rank = 0; }
            pick = order[picked_rank];
            for (int r = 0; r < keep; ++r) { q_probs_row[order[r]] = e[r] / ksum; }
        } else {
            q_probs_row[best] = 1.0f;
        }
        for (int c = 1; c < top_k; ++c) {
            for (int c0 = 0; c0 < c; ++c0) {
                if (q_ids_row[c0] == q_ids_row[c]) {
                    q_probs_row[c0] += q_probs_row[c];
                    q_probs_row[c] = 0.0f;
                    break;
                }
            }
        }

        predecessor = pick;
        drafts_out[produced] = ids[col * static_cast<std::size_t>(top_k) +
                                   static_cast<std::size_t>(pick)];
        ++produced;
    }
    return produced;
}

struct LookupParams {
    std::uint32_t min_dist;
    std::uint32_t enter_match;
    std::uint32_t stay_match;
    std::uint32_t hot_min;
    std::uint32_t max_match;
    std::uint32_t k;
};

struct LookupTracker {
    std::uint32_t prev_used;
    std::uint32_t prev_len;
};

STARLIGHT_D2_HD inline int lookup_match_len(const std::int32_t* history,
                                         std::uint32_t length, std::uint32_t p,
                                         std::uint32_t max_match) {
    int m = 1;
    while (m < static_cast<int>(max_match) && (p - 1 >= static_cast<std::uint32_t>(m)) &&
           history[p - 1 - static_cast<std::uint32_t>(m)] ==
               history[length - 1 - static_cast<std::uint32_t>(m)]) {
        ++m;
    }
    return m;
}

STARLIGHT_D2_HD inline bool lookup_beats(int m, std::uint32_t p, int best_m,
                                      std::uint32_t best_p) {
    return m > best_m || (m == best_m && p > best_p);
}

STARLIGHT_D2_HD inline int lookup_walk(const std::int32_t* history, std::uint32_t length,
                                    const LookupParams& par, LookupTracker& tracker,
                                    std::uint32_t last_accepted, std::int32_t* drafts) {
    if (length <= par.min_dist + par.enter_match) {
        tracker.prev_used = 0;
        return 0;
    }
    const bool cont     = (tracker.prev_len + last_accepted) == length;
    const bool resolved = cont && tracker.prev_used != 0;
    const bool hot      = resolved && (last_accepted >= par.hot_min);
    const std::uint32_t need = hot ? par.stay_match : par.enter_match;

    int best_m       = 0;
    std::uint32_t best_p = 0;
    const std::uint32_t max_p = length - par.min_dist;
    for (std::uint32_t p = 1; p <= max_p; ++p) {
        if (history[p - 1] != history[length - 1]) {
            continue;
        }
        const int m = lookup_match_len(history, length, p, par.max_match);
        if (m >= static_cast<int>(need) && lookup_beats(m, p, best_m, best_p)) {
            best_m = m;
            best_p = p;
        }
    }

    if (best_m >= static_cast<int>(need) && best_p > 0) {
        const std::uint32_t room  = length - best_p;
        const std::uint32_t clen  = room < par.k ? room : par.k;
        for (std::uint32_t i = 0; i < clen; ++i) {
            drafts[i] = history[best_p + i];
        }
        tracker.prev_used = 1;
        tracker.prev_len  = length;
        return static_cast<int>(clen);
    }
    tracker.prev_used = 0;
    tracker.prev_len  = length;
    return 0;
}

STARLIGHT_D2_HD inline int lookup_resolve(const std::int32_t* history, std::uint32_t length,
                                       const LookupParams& par, LookupTracker& tracker,
                                       std::uint32_t need, int best_m,
                                       std::uint32_t best_p, std::int32_t* drafts) {
    if (best_m >= static_cast<int>(need) && best_p > 0) {
        const std::uint32_t room = length - best_p;
        const std::uint32_t clen = room < par.k ? room : par.k;
        for (std::uint32_t i = 0; i < clen; ++i) {
            drafts[i] = history[best_p + i];
        }
        tracker.prev_used = 1;
        tracker.prev_len  = length;
        return static_cast<int>(clen);
    }
    tracker.prev_used = 0;
    tracker.prev_len  = length;
    return 0;
}

STARLIGHT_D2_HD inline std::uint32_t lookup_need(const LookupParams& par,
                                              const LookupTracker& tracker,
                                              std::uint32_t length,
                                              std::uint32_t last_accepted) {
    const bool cont     = (tracker.prev_len + last_accepted) == length;
    const bool resolved = cont && tracker.prev_used != 0;
    const bool hot      = resolved && (last_accepted >= par.hot_min);
    return hot ? par.stay_match : par.enter_match;
}

}
