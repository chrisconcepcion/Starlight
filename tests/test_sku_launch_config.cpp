#include "core/device.h"
#include "core/sku_launch_config.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

struct Expect {
    int kvarn;
    int rope;
    int gdn;
    int moe;
};

int check_row(const char* label, int sm, const Expect& e) {
    int failures = 0;
    try {
        const starlight::SkuLaunchConfig cfg = starlight::build_sku_launch_config(sm);
        const auto check = [&](const char* field, int got, int want) {
            if (got != want) {
                std::cerr << label << " (" << sm << " SMs) " << field << " expected " << want
                          << ", got " << got << '\n';
                ++failures;
            }
        };
        check("sm_count", cfg.sm_count, sm);
        check("kvarn_decode_splits", cfg.kvarn_decode_splits, e.kvarn);
        check("rope_large_block_wave_capacity", cfg.rope_large_block_wave_capacity, e.rope);
        check("gdn_output_target_ctas", cfg.gdn_output_target_ctas, e.gdn);
        check("moe_prefill_persistent_blocks", cfg.moe_prefill_persistent_blocks, e.moe);
    } catch (const std::exception& ex) {
        std::cerr << label << " (" << sm << " SMs): build_sku_launch_config threw: " << ex.what()
                  << '\n';
        ++failures;
    }
    return failures;
}

}

int main() {
    int failures = 0;

    failures += check_row("legacy 5060 Ti", 36, {54, 1020, 680, 510});
    failures += check_row("legacy 5090", 170, {54, 1020, 680, 510});

    failures += check_row("5070 Ti (old row 420/280/210)", 70, {54, 420, 280, 210});
    const int law_sms[] = {1, 12, 30, 48, 60, 64, 84, 100, 128, 144, 188, 192, 12345};
    for (const int sm : law_sms) {
        failures += check_row("law", sm, {54, sm * 6, sm * 4, sm * 3});
    }

    for (int sm = 1; sm <= 400; ++sm) {
        try {
            const starlight::SkuLaunchConfig cfg = starlight::build_sku_launch_config(sm);
            if (cfg.sm_count != sm || cfg.kvarn_decode_splits <= 0 ||
                cfg.rope_large_block_wave_capacity <= 0 || cfg.gdn_output_target_ctas <= 0 ||
                cfg.moe_prefill_persistent_blocks <= 0) {
                std::cerr << "sweep: row for " << sm << " SMs has a non-positive field\n";
                ++failures;
            }
            if (sm != 36 && sm != 170 &&
                (cfg.rope_large_block_wave_capacity != sm * 6 ||
                 cfg.gdn_output_target_ctas != sm * 4 ||
                 cfg.moe_prefill_persistent_blocks != sm * 3)) {
                std::cerr << "sweep: row for " << sm << " SMs deviates from the law\n";
                ++failures;
            }
        } catch (const std::exception& ex) {
            std::cerr << "sweep: build_sku_launch_config(" << sm << ") threw: " << ex.what()
                      << '\n';
            ++failures;
        }
    }

    for (const int bad : {0, -1, -36}) {
        bool threw = false;
        try {
            (void)starlight::build_sku_launch_config(bad);
        } catch (const std::runtime_error&) { threw = true; }
        if (!threw) {
            std::cerr << "build_sku_launch_config(" << bad << ") did not throw\n";
            ++failures;
        }
    }

    int device_count          = 0;
    const cudaError_t count_e = cudaGetDeviceCount(&device_count);
    if (!cuda_unavailable(count_e) && count_e == cudaSuccess && device_count > 0) {
        const starlight::SkuLaunchConfig& cached = starlight::sku_launch_config();
        const int effective                   = starlight::effective_sm_count(0);
        if (cached.sm_count != static_cast<std::int32_t>(effective)) {
            std::cerr << "cached sm_count " << cached.sm_count << " != effective_sm_count "
                      << effective << '\n';
            ++failures;
        } else {
            const starlight::SkuLaunchConfig rebuilt =
                starlight::build_sku_launch_config(cached.sm_count);
            if (rebuilt.kvarn_decode_splits != cached.kvarn_decode_splits ||
                rebuilt.rope_large_block_wave_capacity !=
                    cached.rope_large_block_wave_capacity ||
                rebuilt.gdn_output_target_ctas != cached.gdn_output_target_ctas ||
                rebuilt.moe_prefill_persistent_blocks != cached.moe_prefill_persistent_blocks) {
                std::cerr << "sku_launch_config() does not match build_sku_launch_config(sm)\n";
                ++failures;
            }
            std::cout << "live device: effective_sm_count=" << effective << " rope="
                      << cached.rope_large_block_wave_capacity << " gdn="
                      << cached.gdn_output_target_ctas << " moe="
                      << cached.moe_prefill_persistent_blocks << " kvarn="
                      << cached.kvarn_decode_splits << '\n';
        }
    } else {
        std::cout << "SKIP: no usable CUDA device for the live-config check\n";
    }

    if (failures == 0) {
        std::cout << "OK sku launch config: legacy rows pinned, law rows derived, sweep 1..400 "
                     "never throws\n";
    }
    return failures == 0 ? 0 : fail("sku_launch_config test failed");
}
