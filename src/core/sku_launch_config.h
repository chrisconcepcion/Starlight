#pragma once

#include <cstdint>

namespace starlight {

struct SkuLaunchConfig {
    std::int32_t sm_count = 0;

    std::int32_t kvarn_decode_splits = 0;

    std::int32_t rope_large_block_wave_capacity = 0;

    std::int32_t gdn_output_target_ctas = 0;

    std::int32_t moe_prefill_persistent_blocks = 0;
};

SkuLaunchConfig build_sku_launch_config(std::int32_t sm_count);

const SkuLaunchConfig& sku_launch_config();

}
