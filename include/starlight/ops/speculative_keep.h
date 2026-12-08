#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STARLIGHT_SPEC_KEEP_HD __host__ __device__
#else
#define STARLIGHT_SPEC_KEEP_HD
#endif

namespace starlight::ops {

inline constexpr const char* kSpeculativeKeepEnv = "STARLIGHT_SPEC_KEEP_P";

inline bool parse_speculative_keep(const char* text, float* out) {
    *out = 0.0f;
    if (text == nullptr || text[0] == '\0') { return true; }
    char* end     = nullptr;
    const float v = std::strtof(text, &end);
    if (end == text || *end != '\0' || !(v >= 0.0f) || !(v < 1.0f)) { return false; }
    *out = v;
    return true;
}

inline float speculative_keep_p() {
    static const float value = [] {
        const char* text = std::getenv(kSpeculativeKeepEnv);
        float v          = 0.0f;
        if (!parse_speculative_keep(text, &v)) {
            std::fprintf(stderr,
                         "starlight: %s=%s is not a number from 0 up to (not including) 1; "
                         "relaxed acceptance stays OFF\n",
                         kSpeculativeKeepEnv, text);
            return 0.0f;
        }
        return v;
    }();
    return value;
}

STARLIGHT_SPEC_KEEP_HD inline bool speculative_keep_draft(bool stochastic, float u, float qd,
                                                          float pd, float keep_p) {
    const bool exact = stochastic ? (u * qd < pd) : (u < pd);
    return exact || (!stochastic && keep_p > 0.0f && pd >= keep_p);
}

}
