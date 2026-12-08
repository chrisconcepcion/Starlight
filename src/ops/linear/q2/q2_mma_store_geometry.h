#pragma once

#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"

#include <cstdint>

namespace starlight::ops::detail {

constexpr bool q2_mma_plan_door_admits(std::int32_t n, std::int32_t k,
                                       std::int32_t padded_k) noexcept {
    return n == 5120 && (k == 6144 || k == 17408) && padded_k == k;
}

constexpr bool q2_mma_pair_door_admits(std::int32_t n, std::int32_t k,
                                       std::int32_t padded_k) noexcept {
    return k == 5120 && padded_k == k && q2_gdn_pair_family_nk(n, k);
}

constexpr bool q2_mma_store_admits(std::int32_t n, std::int32_t k,
                                   std::int32_t padded_k) noexcept {
    return q2_mma_plan_door_admits(n, k, padded_k) || q2_mma_pair_door_admits(n, k, padded_k);
}

inline constexpr const char* kQ2MmaPairDoorSwitch = "STARLIGHT_Q2_MMA_PREFILL_K5120";

}
