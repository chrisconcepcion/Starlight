#include "ops/launcher/gqa_attention.h"
#include "ops/common/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

bool gqa_attention_uses_small_t(std::int32_t tokens) {
    return tokens >= 1 && tokens <= 8;
}

namespace {

template <int DecodeSplits, int DecodeSplitScale>
std::int32_t split_upper_bound(std::int32_t window) {
    if (window <= 0)
        return DecodeSplits;

    constexpr std::int32_t kMinSplits = 4 * DecodeSplitScale;
    constexpr std::int32_t kMaxSplits = 64 * DecodeSplitScale;

    const std::int32_t splits = std::min(
        kMaxSplits,
        std::max(kMinSplits, div_up(window, 64)));

    return splits;
}

template <int DecodeSplits, int DecodeSplitScale>
std::int32_t split_count(
    std::int32_t window,
    std::int32_t tokens,
    DType dtype)
{
    (void)tokens;
    (void)dtype;
    return split_upper_bound<
        DecodeSplits,
        DecodeSplitScale>(window);
}

template <int DecodeSplits, int DecodeSplitScale>
std::int32_t capacity(
    GqaExecutionEnvelope envelope,
    std::int32_t tokens,
    DType dtype)
{
    std::int32_t result = 0;

    const auto include =
        [&](std::uint32_t window) {
            if (window < envelope.min_visible_keys ||
                window > envelope.max_visible_keys)
                return;

            result = std::max(
                result,
                split_count<
                    DecodeSplits,
                    DecodeSplitScale>(
                        static_cast<std::int32_t>(window),
                        tokens,
                        dtype));
        };

    include(envelope.min_visible_keys);
    include(envelope.max_visible_keys);

    return result;
}

}

std::int32_t gqa_attention_split_capacity(
    std::int32_t q_heads,
    std::int32_t tokens,
    DType cache_dtype,
    GqaExecutionEnvelope envelope)
{
    if (tokens < 1 ||
        tokens > 8 ||
        (cache_dtype != DType::BF16 &&
         cache_dtype != DType::I8 &&
         cache_dtype != DType::I4) ||
        envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys >
            envelope.max_visible_keys) {
        throw std::invalid_argument(
            "gqa_attention split capacity: invalid profile");
    }

    if (q_heads == 24)
        return capacity<128,1>(
            envelope,
            tokens,
            cache_dtype);

    if (q_heads == 16)
        return capacity<128,1>(
            envelope,
            tokens,
            cache_dtype);

    throw std::invalid_argument(
        "gqa_attention split capacity: unsupported head geometry");
}

}
