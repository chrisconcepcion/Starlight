#include "targets/qwen3_6_27b/impl/variant.h"

#define STARLIGHT_QWEN36_VARIANT \
    starlight::targets::qwen3_6_27b::detail::Variant

#define STARLIGHT_QWEN36_RUNTIME_NS \
    hip_qwen27_full_probe

#include "targets/qwen3_6/impl/runtime/instantiate.h"
