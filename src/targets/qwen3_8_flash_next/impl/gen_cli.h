#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "sampler.h"

namespace starlight::flash_next {

#if defined(FLASH_CLI_FALSIFIER_NOMASK)
constexpr bool kFalsifyNoMask = true;
#else
constexpr bool kFalsifyNoMask = false;
#endif
#if defined(FLASH_CLI_FALSIFIER_ECHOREQ)
constexpr bool kFalsifyEchoRequest = true;
#else
constexpr bool kFalsifyEchoRequest = false;
#endif
#if defined(FLASH_CLI_FALSIFIER_TRUNCFILE)
constexpr bool kFalsifyTruncFile = true;
#else
constexpr bool kFalsifyTruncFile = false;
#endif

#if defined(FLASH_CLI_FALSIFIER_SCOREALL)
constexpr bool kFalsifyScoreAll = true;
#else
constexpr bool kFalsifyScoreAll = false;
#endif

inline int score_first_position(int score_from, int n) {
    if (kFalsifyScoreAll) return 0;
    return std::max(0, std::min(score_from - 1, n - 1));
}

inline bool read_whole_file(const std::string& path, std::string& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open prompt file '" + path + "'";
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (f.bad()) {
        if (err) *err = "read error on prompt file '" + path + "'";
        return false;
    }
    if (kFalsifyTruncFile && out.size() > 131072) out.resize(131072);
    return true;
}

struct StopPolicy {
    int min_new = 0;
    bool stop_allowed(int generated) const { return kFalsifyNoMask || generated >= min_new; }
    std::string label() const { return min_new > 0 ? "suppress-until-" + std::to_string(min_new) : "none"; }
};

template <class TokValid>
auto make_valid(TokValid tok_valid, const std::vector<int>& stops, const StopPolicy& policy, const int& generated) {
    return [tok_valid, &stops, &policy, &generated](int id) {
        if (!tok_valid(id)) return false;
        if (policy.stop_allowed(generated)) return true;
        return std::find(stops.begin(), stops.end(), id) == stops.end();
    };
}

struct TokenCounts {
    std::vector<int> v;
    explicit TokenCounts(int vocab = 0) : v(static_cast<std::size_t>(vocab > 0 ? vocab : 0), 0) {}
    void add(int id) {
        if (id >= 0 && static_cast<std::size_t>(id) < v.size()) ++v[static_cast<std::size_t>(id)];
    }
};

struct GenCliExtras {
    std::string prompt_file;
    bool greedy = false;
    bool print_token_ids = false;
    bool cold_only = false;
    int prefix_ext = 0;
    int prefix_div = 0;
    int prefix_side = 0;
    int prefix_side_cycles = 0;
    int min_new = 0;
    float presence_penalty = 0.f;

    template <class Next>
    bool parse(const std::string& a, Next&& next) {
        if (a == "--prompt-file") prompt_file = next();
        else if (a == "--greedy") greedy = true;
        else if (a == "--print-token-ids") print_token_ids = true;
        else if (a == "--cold-only") cold_only = true;
        else if (a == "--prefix-ext") prefix_ext = std::atoi(next());
        else if (a == "--prefix-div") prefix_div = std::atoi(next());
        else if (a == "--prefix-side") prefix_side = std::atoi(next());
        else if (a == "--prefix-side-cycles") prefix_side_cycles = std::atoi(next());
        else if (a == "--min-new") min_new = std::atoi(next());
        else if (a == "--presence-penalty") presence_penalty = static_cast<float>(std::atof(next()));
        else return false;
        return true;
    }

    std::string validate(const SamplerOptions& so, int n_new, int other_prompt_sources) const {
        if (greedy && so.temperature > 0.f) return "--greedy conflicts with --temp " + fmt_g(so.temperature) + " (> 0): say one of them";
        if (greedy && presence_penalty != 0.f) return "--greedy conflicts with --presence-penalty " + fmt_g(presence_penalty) + ": penalties are skipped under greedy, the run would not be what was asked";
        if (min_new < 0) return "--min-new must be >= 0";
        if (min_new > n_new) return "--min-new " + std::to_string(min_new) + " exceeds --n " + std::to_string(n_new) + ": the window could never be satisfied";
        if (!prompt_file.empty() && other_prompt_sources > 0) return "--prompt-file conflicts with --prompt/--chat/--ids: one prompt source only";
        return "";
    }

    SamplerOptions apply(SamplerOptions so) const {
        if (greedy) so.temperature = 0.f;
        so.presence_penalty = presence_penalty;
        return so;
    }

    static std::string fmt_g(double x) {
        char b[48];
        std::snprintf(b, sizeof(b), "%g", x);
        return b;
    }
};

inline std::string fmt_g(double x) { return GenCliExtras::fmt_g(x); }

inline std::string summary_sampling(const SamplerOptions& applied) {
    if (applied.temperature <= 0.f && !kFalsifyEchoRequest) return "summary sampling mode=greedy temperature=0";
    return std::string("summary sampling mode=") + (applied.temperature <= 0.f ? "greedy" : "sampled") + " temperature=" + fmt_g(applied.temperature) + " top_k=" + std::to_string(applied.top_k) +
           " top_p=" + fmt_g(applied.top_p) + " presence_penalty=" + fmt_g(applied.presence_penalty) + " seed=" + std::to_string(applied.seed);
}

inline std::string summary_stop(const StopPolicy& p, int n_requested, int generated, const char* stopped_by) {
    return "summary stop eos_policy=" + p.label() + " min_new=" + std::to_string(p.min_new) + " n_requested=" + std::to_string(n_requested) + " generated=" + std::to_string(generated) +
           " stopped_by=" + stopped_by;
}

inline std::string summary_ids(const std::vector<int>& ids) {
    std::string s = "summary token_ids ";
    for (std::size_t i = 0; i < ids.size(); ++i) s += (i ? "," : "") + std::to_string(ids[i]);
    return s;
}

}
