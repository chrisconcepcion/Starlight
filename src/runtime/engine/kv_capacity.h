#pragma once

#include "runtime/contract/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace starlight::runtime {

[[nodiscard]] KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                                       const SequenceCapacityCurve& curve,
                                                       std::size_t available_runtime_bytes);

struct KvHostTierPolicy {
    std::uint32_t main_page_groups            = 0;
    std::uint32_t quantum                     = 64;
    std::uint32_t forced_host_page_groups     = 0;
    std::size_t headroom_bytes                = 0;
    std::uint32_t minimum_device_page_groups  = 64;
};

struct KvHostTierResolution {
    std::uint32_t host_page_groups     = 0;
    std::size_t device_reservation_bytes = 0;
    std::size_t headroom_applied_bytes = 0;
    bool headroom_clipped              = false;
};

using KvHostTierDeviceBytes = std::function<std::size_t(std::uint32_t, std::uint32_t)>;

[[nodiscard]] KvHostTierResolution resolve_kv_host_tier(const KvHostTierPolicy& policy,
                                                        std::size_t available_runtime_bytes,
                                                        const KvHostTierDeviceBytes& device_bytes);

}
