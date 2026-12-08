#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

inline constexpr std::uint32_t kStackExtendScanWindow = 32768;

struct StackExtendConfig {
    std::uint32_t min_match = 0;
    std::uint32_t max_extra = 0;
    std::uint32_t max_match = 24;
    std::uint32_t max_scan  = kStackExtendScanWindow;
};

struct StackExtendResult {
    std::uint32_t appended = 0;
    std::uint32_t match    = 0;
    std::uint32_t source   = 0;
};

inline StackExtendResult stack_extend(std::span<const std::int32_t> history,
                                      std::span<const std::int32_t> chain,
                                      const StackExtendConfig& config,
                                      std::span<std::int32_t> out) {
    StackExtendResult result;
    const std::size_t h      = history.size();
    const std::size_t length = h + chain.size();
    if (config.min_match == 0 || config.max_extra == 0 || out.empty() || length < 2 ||
        config.max_match == 0) {
        return result;
    }
    const auto at = [&](std::size_t i) -> std::int32_t {
        return i < h ? history[i] : chain[i - h];
    };
    const std::int32_t last = at(length - 1);
    const std::size_t first_p =
        (config.max_scan == 0 || length - 1 <= config.max_scan) ? 1 : length - config.max_scan;
    std::uint32_t best_m = 0;
    std::size_t best_p   = 0;
    for (std::size_t p = first_p; p < length; ++p) {
        if (at(p - 1) != last) { continue; }
        std::uint32_t m = 1;
        while (m < config.max_match && (p - 1) >= m && at(p - 1 - m) == at(length - 1 - m)) {
            ++m;
        }
        if (m > best_m || (m == best_m && p > best_p)) {
            best_m = m;
            best_p = p;
        }
    }
    result.match = best_m;
    if (best_m < config.min_match || best_p == 0) { return result; }
    const std::size_t room = length - best_p;
    const std::size_t n    = std::min<std::size_t>({room, config.max_extra, out.size()});
    for (std::size_t i = 0; i < n; ++i) { out[i] = at(best_p + i); }
    result.appended = static_cast<std::uint32_t>(n);
    result.source   = static_cast<std::uint32_t>(best_p);
    return result;
}

inline StackExtendConfig parse_stack_extension(const char* value, long max_extra_limit) {
    StackExtendConfig out;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "off") == 0) {
        return out;
    }
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    char* end    = nullptr;
    long m       = 0;
    long k       = 0;
    bool ok      = digit(value[0]);
    if (ok) {
        m  = std::strtol(value, &end, 10);
        ok = *end == ':' && digit(end[1]);
    }
    if (ok) {
        char* end2 = nullptr;
        k          = std::strtol(end + 1, &end2, 10);
        ok         = *end2 == '\0';
    }
    if (!ok || m < 1 || m > 24 || k < 1 || k > max_extra_limit) {
        throw std::invalid_argument("STARLIGHT_D2_STACK_EXT must be 0|off|<M>:<K> with 1<=M<=24 and 1<=K<=" +
                                    std::to_string(max_extra_limit) + " (got '" + std::string(value) + "')");
    }
    out.min_match = static_cast<std::uint32_t>(m);
    out.max_extra = static_cast<std::uint32_t>(k);
    return out;
}

inline constexpr const char* kStackExtendDefaultPolicy = "4:8";
inline StackExtendConfig resolve_stack_extension(const char* env_value, long max_extra_limit) {
    return parse_stack_extension(env_value == nullptr ? kStackExtendDefaultPolicy : env_value, max_extra_limit);
}

inline constexpr std::uint32_t kStackExtendDefaultContextCap = 49152;
inline std::uint32_t parse_stack_extension_ctx_cap(const char* value) {
    if (value == nullptr) { return kStackExtendDefaultContextCap; }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0) { return 0; }
    const auto bad = [&]() { return std::invalid_argument("STARLIGHT_D2_STACK_EXT_CTX must be 0|off|<N> with 1<=N<=1073741824 (got '" +
                                                          std::string(value) + "')"); };
    if (value[0] < '1' || value[0] > '9') { throw bad(); }
    char* end = nullptr;
    const long n = std::strtol(value, &end, 10);
    if (*end != '\0' || n < 1 || n > (1L << 30)) { throw bad(); }
    return static_cast<std::uint32_t>(n);
}
inline bool stack_extension_round_allowed(std::uint32_t frontier, std::uint32_t cap) { return cap == 0 || frontier <= cap; }

inline std::int32_t drafter_append_columns(std::uint32_t append_count, std::uint32_t chain_k, std::int32_t capacity_width) {
    const std::int32_t base = static_cast<std::int32_t>(chain_k) + 1;
    return append_count <= static_cast<std::uint32_t>(base) ? base : capacity_width;
}

template <class TensorT>
inline TensorT pending_feature_prefix(const TensorT& pending, std::int32_t feature_rows, std::int32_t cols) {
    return pending.slice(1, 0, cols).view({feature_rows, cols});
}

}
