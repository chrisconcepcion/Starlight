#pragma once
#include <starlight/types.h>

namespace starlight::targets::qwen3_6::detail {

[[nodiscard]] inline constexpr bool single_device_graphs_allowed(KvCacheStorage storage,
                                                                 SpeculativeBackend backend) noexcept {
    return !is_kvarn_storage(storage) || backend == SpeculativeBackend::DFlash2;
}

}
