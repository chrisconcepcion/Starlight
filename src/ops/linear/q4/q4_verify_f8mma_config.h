#pragma once
#include <cstdint>

namespace starlight::ops::detail {

constexpr bool q4_verify_f8mma_default_on() noexcept { return false; }

constexpr bool q4_verify_f8mma_admits_t(std::int32_t t) noexcept {
    return t >= 2 && t <= 8;
}

constexpr bool q4_verify_f8mma_admits_shape(std::int32_t k) noexcept {
    return k >= 64 && (k % 32 == 0) && (k % 64 == 0);
}

constexpr bool q3_verify_f8mma_default_on() noexcept { return false; }
constexpr bool q3_verify_f8mma_admits_t(std::int32_t t) noexcept {
    return t >= 2 && t <= 8;
}

constexpr bool q5_verify_f8mma_default_on() noexcept { return false; }
constexpr bool q5_verify_f8mma_admits_t(std::int32_t t) noexcept {
    return t >= 2 && t <= 8;
}

constexpr bool q2_verify_f8mma_default_on() noexcept {
    return true;
}
constexpr bool q2_verify_f8mma_admits_t(std::int32_t t) noexcept {
    return t >= 2 && t <= 8;
}
constexpr bool q2_verify_f8mma_admits_shape(std::int32_t k) noexcept {
    return k >= 64 && (k % 32 == 0) && (k % 64 == 0);
}

}
