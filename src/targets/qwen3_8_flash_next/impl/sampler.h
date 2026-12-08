#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace starlight::flash_next {

struct SamplerOptions {
    float temperature = 0.f;
    int top_k = 40;
    float top_p = 0.95f;
    std::uint64_t seed = 1;
    float presence_penalty = 0.f;
    const std::vector<int>* counts = nullptr;
};

inline int sample_from_ranked(const int* ids, const float* adj, int k, const SamplerOptions& o, std::mt19937_64& rng) {
    std::vector<double> p(k);
    const double mx = adj[0];
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        p[j] = std::exp((static_cast<double>(adj[j]) - mx) / o.temperature);
        sum += p[j];
    }
    double cum = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        cum += p[j] / sum;
        if (cum >= o.top_p) {
            keep = j + 1;
            break;
        }
    }
    double s2 = 0;
    for (int j = 0; j < keep; ++j) s2 += p[j];
    double r = std::uniform_real_distribution<double>(0.0, s2)(rng);
    for (int j = 0; j < keep; ++j) {
        r -= p[j];
        if (r <= 0) return ids[j];
    }
    return ids[keep - 1];
}

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline double unit_uniform(std::uint64_t seed, std::uint64_t index) {
    const std::uint64_t h = splitmix64(splitmix64(seed) ^ (index * 0xD6E8FEB86659FD93ull + 0x2545F4914F6CDD1Dull));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

inline int sample_from_ranked_u(const int* ids, const float* adj, int k, const SamplerOptions& o, double u) {
    std::vector<double> p(k);
    const double mx = adj[0];
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        p[j] = std::exp((static_cast<double>(adj[j]) - mx) / o.temperature);
        sum += p[j];
    }
    double cum = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        cum += p[j] / sum;
        if (cum >= o.top_p) {
            keep = j + 1;
            break;
        }
    }
    double s2 = 0;
    for (int j = 0; j < keep; ++j) s2 += p[j];
    double r = u * s2;
    for (int j = 0; j < keep; ++j) {
        r -= p[j];
        if (r < 0) return ids[j];
    }
    return ids[keep - 1];
}

inline std::uint64_t gumbel_hash(std::uint64_t seed, std::uint64_t index, std::uint64_t id) {
    return splitmix64(splitmix64(seed) ^ (index * 0xD6E8FEB86659FD93ull + 0x2545F4914F6CDD1Dull) ^ splitmix64(id + 0xA24BAED4963EE407ull));
}
inline double gumbel_unit(std::uint64_t seed, std::uint64_t index, std::uint64_t id) {
    return (static_cast<double>(gumbel_hash(seed, index, id) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
inline int sample_from_ranked_g(const int* ids, const float* adj, int k, const SamplerOptions& o, std::uint64_t seed, std::uint64_t index) {
    std::vector<double> p(k);
    const double mx = adj[0];
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        p[j] = std::exp((static_cast<double>(adj[j]) - mx) / o.temperature);
        sum += p[j];
    }
    double cum = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        cum += p[j] / sum;
        if (cum >= o.top_p) {
            keep = j + 1;
            break;
        }
    }
    int best = ids[0];
    double best_key = std::numeric_limits<double>::infinity();
    for (int j = 0; j < keep; ++j) {
#if defined(FLASH_SAMPLER_FALSIFIER_GUMBEL_TILT)
        const double key = -std::log(gumbel_unit(seed, index, static_cast<std::uint64_t>(ids[j]))) * p[j];
#else
        const double key = -std::log(gumbel_unit(seed, index, static_cast<std::uint64_t>(ids[j]))) / p[j];
#endif
        if (key < best_key) {
            best_key = key;
            best = ids[j];
        }
    }
    return best;
}
inline bool coupling_gumbel() {
    static const bool g = [] {
        const char* e = std::getenv("STARLIGHT_FN_COUPLING");
        return !(e && e[0] == 'c');
    }();
    return g;
}
inline int sample_from_ranked_c(const int* ids, const float* adj, int k, const SamplerOptions& o, std::uint64_t seed, std::uint64_t index) {
    return coupling_gumbel() ? sample_from_ranked_g(ids, adj, k, o, seed, index) : sample_from_ranked_u(ids, adj, k, o, unit_uniform(seed, index));
}

inline double ranked_prob(const int* ids, const float* adj, int k, const SamplerOptions& o, int id) {
    if (k <= 0 || !(o.temperature > 0.f)) return 0.0;
    std::vector<double> p(k);
    const double mx = adj[0];
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        p[j] = std::exp((static_cast<double>(adj[j]) - mx) / o.temperature);
        sum += p[j];
    }
    double cum = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        cum += p[j] / sum;
        if (cum >= o.top_p) {
            keep = j + 1;
            break;
        }
    }
    double s2 = 0;
    for (int j = 0; j < keep; ++j) s2 += p[j];
    for (int j = 0; j < keep; ++j)
        if (ids[j] == id) return p[j] / s2;
    return 0.0;
}

struct RowVerdict {
    int emit = -1;
    bool kept = false;
    bool relaxed = false;
};
inline RowVerdict verify_row(const int* ids, const float* adj, int k, const SamplerOptions& o, std::uint64_t seed, std::uint64_t index, int draft, double keep_p) {
    RowVerdict v;
    if (k <= 0) return v;
    v.emit = sample_from_ranked_c(ids, adj, k, o, seed, index);
    if (v.emit == draft) {
        v.kept = true;
        return v;
    }
    if (keep_p > 0.0 && ranked_prob(ids, adj, k, o, draft) >= keep_p) {
        v.emit = draft;
        v.kept = true;
        v.relaxed = true;
    }
    return v;
}
constexpr double kSpecKeepDefault = 0.0;
inline bool parse_keep_p(const char* s, double* out, std::string* why, double def = 0.0) {
    *out = 0.0;
    if (!s || !s[0]) {
        *out = def;
        return true;
    }
    if (std::string(s) == "0" || std::string(s) == "off") return true;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !(v > 0.0) || !(v <= 1.0)) {
        if (why) *why = std::string("--spec-keep-p wants a number above 0 and at most 1 (the least probability the full model must give a guess it did not draw; 0 or off = exact), got \"") + s + "\"";
        return false;
    }
    *out = v;
    return true;
}

template <class ValidFn>
int sample_next(const std::vector<float>& logits, int valid_below, ValidFn valid, const SamplerOptions& o, std::mt19937_64& rng, bool& rng_seeded) {
    const int n = std::min<int>(valid_below, static_cast<int>(logits.size()));
    if (o.temperature <= 0.f) {
        int best = -1;
        for (int i = 0; i < n; ++i)
            if (valid(i) && (best < 0 || logits[i] > logits[best])) best = i;
        return best;
    }
    if (!rng_seeded) {
        rng.seed(o.seed);
        rng_seeded = true;
    }
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; ++i)
        if (valid(i)) idx.push_back(i);
    if (idx.empty()) return -1;
    const std::vector<int>* cnt = (o.presence_penalty != 0.f) ? o.counts : nullptr;
    auto adjusted = [&](int i) -> float {
        float v = logits[i];
        if (cnt && i < static_cast<int>(cnt->size()) && (*cnt)[i] > 0) {
#if defined(FLASH_SAMPLER_FALSIFIER_NOPEN)
#elif defined(FLASH_SAMPLER_FALSIFIER_FREQ)
            v -= o.presence_penalty * static_cast<float>((*cnt)[i]);
#else
            v -= o.presence_penalty;
#endif
        }
        return v;
    };
    const int k = o.top_k > 0 ? std::min<int>(o.top_k, static_cast<int>(idx.size())) : static_cast<int>(idx.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float la = adjusted(a), lb = adjusted(b);
#if defined(FLASH_SAMPLER_FALSIFIER_TIES)
        return la > lb;
#else
        return la > lb || (la == lb && a < b);
#endif
    });
    idx.resize(k);
    std::vector<float> adj(k);
    for (int j = 0; j < k; ++j) adj[j] = adjusted(idx[j]);
    return sample_from_ranked(idx.data(), adj.data(), k, o, rng);
}

template <class ValidFn>
int sample_next_at(const std::vector<float>& logits, int valid_below, ValidFn valid, const SamplerOptions& o, std::uint64_t index) {
    const int n = std::min<int>(valid_below, static_cast<int>(logits.size()));
    if (o.temperature <= 0.f) {
        int best = -1;
        for (int i = 0; i < n; ++i)
            if (valid(i) && (best < 0 || logits[i] > logits[best])) best = i;
        return best;
    }
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; ++i)
        if (valid(i)) idx.push_back(i);
    if (idx.empty()) return -1;
    const std::vector<int>* cnt = (o.presence_penalty != 0.f) ? o.counts : nullptr;
    auto adjusted = [&](int i) -> float {
        float v = logits[i];
        if (cnt && i < static_cast<int>(cnt->size()) && (*cnt)[i] > 0) v -= o.presence_penalty;
        return v;
    };
    const int k = o.top_k > 0 ? std::min<int>(o.top_k, static_cast<int>(idx.size())) : static_cast<int>(idx.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float la = adjusted(a), lb = adjusted(b);
        return la > lb || (la == lb && a < b);
    });
    idx.resize(k);
    std::vector<float> adj(k);
    for (int j = 0; j < k; ++j) adj[j] = adjusted(idx[j]);
    return sample_from_ranked_c(idx.data(), adj.data(), k, o, o.seed, index);
}

}
