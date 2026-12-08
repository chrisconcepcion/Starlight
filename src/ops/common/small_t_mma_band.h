#pragma once
#include "core/multi_gpu/tp_env.h"

namespace starlight::ops {

inline constexpr int kSmallTMmaNarrowMaxT = 8;
inline constexpr int kSmallTMmaWideMaxT   = 16;

inline int small_t_mma_max_t() noexcept {
    static const int v =
        starlight::env_flag("STARLIGHT_SMALL_T_MMA_WIDE", true) ? kSmallTMmaWideMaxT : kSmallTMmaNarrowMaxT;
    return v;
}

inline int nvfp4_small_t_mma_max_t_unscoped() noexcept {
    static const int v = (small_t_mma_max_t() > kSmallTMmaNarrowMaxT &&
                          starlight::env_flag("STARLIGHT_NVFP4_WIDE_A16", true))
                             ? kSmallTMmaWideMaxT
                             : kSmallTMmaNarrowMaxT;
    return v;
}

inline constexpr int kSmallTMmaWide24MaxT = 24;

inline int& small_t_band_scope_depth() noexcept {
    static thread_local int depth = 0;
    return depth;
}

class SmallTBandScope {
public:
    SmallTBandScope() noexcept { ++small_t_band_scope_depth(); }
    ~SmallTBandScope() { --small_t_band_scope_depth(); }
    SmallTBandScope(const SmallTBandScope&)            = delete;
    SmallTBandScope& operator=(const SmallTBandScope&) = delete;
};

inline bool small_t_band_scope_open() noexcept { return small_t_band_scope_depth() > 0; }

inline bool nvfp4_wide24_switch_on() noexcept {
    static const bool on = nvfp4_small_t_mma_max_t_unscoped() == kSmallTMmaWideMaxT &&
                           starlight::env_flag("STARLIGHT_NVFP4_WIDE24", true);
    return on;
}

inline int nvfp4_small_t_mma_max_t() noexcept {
    return (small_t_band_scope_open() && nvfp4_wide24_switch_on()) ? kSmallTMmaWide24MaxT
                                                                   : nvfp4_small_t_mma_max_t_unscoped();
}

inline bool q3_swiglu_wide24_switch_on() noexcept {
    static const bool on = small_t_mma_max_t() == kSmallTMmaWideMaxT && starlight::env_flag("STARLIGHT_Q3_SWIGLU_WIDE24", true);
    return on;
}

inline int q3_swiglu_small_t_mma_max_t() noexcept {
    return (small_t_band_scope_open() && q3_swiglu_wide24_switch_on()) ? kSmallTMmaWide24MaxT : small_t_mma_max_t();
}

inline int dflash2_batch_verify_band_max_t() noexcept {
    return (nvfp4_wide24_switch_on() && q3_swiglu_wide24_switch_on()) ? kSmallTMmaWide24MaxT
                                                                      : nvfp4_small_t_mma_max_t_unscoped();
}

}
