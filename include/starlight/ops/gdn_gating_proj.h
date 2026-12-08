#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/gpu_runtime.h"


#include <cstddef>
#include <cstdint>

namespace starlight::ops {

inline constexpr std::int32_t kGdnGatingSmallTBase = 8;
inline constexpr std::int32_t kGdnGatingSmallTMax  = 32;

namespace detail {
[[nodiscard]] inline std::int32_t& gdn_gating_small_t_limit_ref() {
    thread_local std::int32_t limit = kGdnGatingSmallTBase;
    return limit;
}
}

[[nodiscard]] inline std::int32_t gdn_gating_small_t_limit() {
    return detail::gdn_gating_small_t_limit_ref();
}

class GdnGatingSmallTScope {
  public:
    explicit GdnGatingSmallTScope(std::int32_t max_tokens)
        : previous_(detail::gdn_gating_small_t_limit_ref()) {
        const std::int32_t clamped = max_tokens < kGdnGatingSmallTBase  ? kGdnGatingSmallTBase
                                     : max_tokens > kGdnGatingSmallTMax ? kGdnGatingSmallTMax
                                                                        : max_tokens;
        detail::gdn_gating_small_t_limit_ref() = clamped;
    }
    ~GdnGatingSmallTScope() { detail::gdn_gating_small_t_limit_ref() = previous_; }
    GdnGatingSmallTScope(const GdnGatingSmallTScope&)            = delete;
    GdnGatingSmallTScope& operator=(const GdnGatingSmallTScope&) = delete;

  private:
    std::int32_t previous_;
};

[[nodiscard]] std::size_t gdn_gating_proj_workspace_capacity_bytes(std::int32_t heads,
                                                                   std::int32_t input_rows,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

[[nodiscard]] std::size_t gdn_norm_gating_proj_workspace_capacity_bytes(std::int32_t heads,
                                                                        std::int32_t input_rows,
                                                                        std::int32_t min_tokens,
                                                                        std::int32_t max_tokens);

void gdn_gating_proj(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                     const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g,
                     Tensor& beta, GpuStream stream);

void gdn_gating_proj(const Tensor& x, const Weight& ab_weight, const Tensor& A_log,
                     const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g, Tensor& beta,
                     GpuStream stream);

void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& a_weight, const Weight& b_weight, const Tensor& A_log,
                          const Tensor& dt_bias, WorkspaceArena& ws, Tensor& h, Tensor& g,
                          Tensor& beta, GpuStream stream);

void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& ab_weight, const Tensor& A_log, const Tensor& dt_bias,
                          WorkspaceArena& ws, Tensor& h, Tensor& g, Tensor& beta,
                          GpuStream stream);

}
