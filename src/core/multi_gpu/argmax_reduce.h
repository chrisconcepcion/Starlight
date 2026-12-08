#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIP__)
#define STARLIGHT_ARGMAX_REDUCE_DEV __host__ __device__ inline
#else
#define STARLIGHT_ARGMAX_REDUCE_DEV inline
#endif

namespace starlight::multi_gpu {

struct ArgmaxChampion {
    float val    = 0.0f;
    int   tok      = 0;
    float sumexp = 0.0f;
};

STARLIGHT_ARGMAX_REDUCE_DEV bool champion_beats(const ArgmaxChampion& a, const ArgmaxChampion& b) {
    return a.val > b.val || (a.val == b.val && a.tok < b.tok);
}

STARLIGHT_ARGMAX_REDUCE_DEV ArgmaxChampion reduce_champions(const ArgmaxChampion* c, std::size_t n) {
    ArgmaxChampion best = c[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (champion_beats(c[i], best)) best = c[i];
    }
    return best;
}

STARLIGHT_ARGMAX_REDUCE_DEV float champion_softmax_conf(const ArgmaxChampion* c, std::size_t n) {
    if (n == 0) return 0.0f;
    float M = c[0].val;
    for (std::size_t i = 1; i < n; ++i) {
        if (c[i].val > M) M = c[i].val;
    }
    float S = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        S += expf(c[i].val - M) * c[i].sumexp;
    }
    return S > 0.0f ? 1.0f / S : 0.0f;
}

}
