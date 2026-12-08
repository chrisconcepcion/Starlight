#include "targets/qwen3_6_27b/impl/variant.h"

#define STARLIGHT_QWEN36_VARIANT \
    starlight::targets::qwen3_6_27b::detail::Variant

#define STARLIGHT_QWEN36_RUNTIME_NS \
    hip_qwen27_probe

#include "targets/qwen3_6/impl/runtime/text_context.h"

#include "core/gpu_runtime.h"

#include <type_traits>

int main() {
    using Variant =
        starlight::targets::qwen3_6_27b::detail::Variant;

    using namespace
        starlight::targets::qwen3_6::detail::
            hip_qwen27_probe::schedule;

    static_assert(
        Variant::TextConfig::hidden == 5120);

    static_assert(
        Variant::TextConfig::head_dim == 256);

    static_assert(
        Variant::TextConfig::rotary_dim == 64);

    static_assert(
        kCfg.hidden == 5120);

    static_assert(
        kCfg.n_layers == 64);

    static_assert(
        std::is_same_v<
            starlight::GpuStream,
            hipStream_t>);

    static_assert(
        std::is_class_v<TextContext>);

    return 0;
}
