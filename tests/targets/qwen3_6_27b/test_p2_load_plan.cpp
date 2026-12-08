#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <starlight/targets/qwen3_6_27b/package.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif

namespace {

using starlight::artifact::NumericFormat;
using starlight::targets::qwen3_6_27b::Package;
using namespace starlight::targets::qwen3_6_27b::detail;

starlight::targets::qwen3_6::StartupFeatures text_features() {
    return {
        .vision        = false,
        .speculative   = starlight::SpeculativeBackend::Mtp,
        .proposal_head = starlight::ProposalHead::Optimized,
    };
}

bool valid_divisors(const WeightPlan& weight) {
    if (weight.format != NumericFormat::NVFP4) { return false; }
    const float weight_divisor = std::bit_cast<float>(weight.weight_scale_divisor_bits);
    const float input_divisor  = std::bit_cast<float>(weight.input_scale_divisor_bits);
    return std::isfinite(weight_divisor) && weight_divisor > 0.0F &&
           std::isfinite(input_divisor) && input_divisor > 0.0F;
}

int verify_p2(const std::filesystem::path& path) {
    starlight::artifact::Reader reader(path);
    if (Package::resolve_weights(reader.identity()) != WeightsProfile::Qwen38Nvfp4) {
        std::cerr << "P2 identity resolved to the wrong profile\n";
        return 1;
    }
    starlight::artifact::Binder binder(reader);
    const ArtifactLoadPlan plan =
        bind_artifact(binder, WeightsProfile::Qwen38Nvfp4, text_features());
    if (plan.bindings.vocab_rows != 141312) {
        std::cerr << "P2 vocab_rows=" << plan.bindings.vocab_rows << ", want 141312\n";
        return 1;
    }
    if (plan.bindings.token_embedding.format != NumericFormat::Q3G64_F16S) {
        std::cerr << "P2 embedding is not Q3\n";
        return 1;
    }
    if (!valid_divisors(plan.bindings.output_head)) {
        std::cerr << "P2 head is not NVFP4 with valid divisors\n";
        return 1;
    }
    if (plan.bindings.has_vision_tower) {
        std::cerr << "P2 artifact unexpectedly carries a vision tower\n";
        return 1;
    }
    std::size_t nvfp4_weights = 0;
    std::size_t bf16_leftovers = 0;
    const auto count_weight = [&](const WeightPlan& weight) {
        if (weight.format == NumericFormat::NVFP4) {
            ++nvfp4_weights;
            return valid_divisors(weight);
        }
        if (weight.format == NumericFormat::BF16) { ++bf16_leftovers; }
        return true;
    };
    for (const TextLayerPlan& layer : plan.bindings.text_layers) {
        if (!count_weight(layer.mlp.gate_up) || !count_weight(layer.mlp.down)) {
            std::cerr << "P2 MLP divisor is invalid\n";
            return 1;
        }
        if (layer.is_full_attention) {
            const auto* fused =
                std::get_if<FusedAttentionProjectionPlan>(&layer.attention.projection);
            if (fused == nullptr || !count_weight(fused->query_key_gate_value) ||
                !count_weight(layer.attention.output)) {
                std::cerr << "P2 attention binding is invalid\n";
                return 1;
            }
        } else {
            const auto* fused =
                std::get_if<FusedGdnInputProjectionPlan>(&layer.gdn.input_projection);
            if (fused == nullptr || !count_weight(fused->query_key_value_z) ||
                !count_weight(layer.gdn.output)) {
                std::cerr << "P2 GDN binding is invalid\n";
                return 1;
            }
        }
    }
    if (nvfp4_weights != 256 || bf16_leftovers != 0) {
        std::cerr << "P2 text inventory wrong: nvfp4=" << nvfp4_weights
                  << " bf16=" << bf16_leftovers << '\n';
        return 1;
    }
    const MtpPlan& mtp = plan.bindings.mtp;
    if (!valid_divisors(mtp.input_projection) || !valid_divisors(mtp.query_key_gate_value) ||
        !valid_divisors(mtp.output) || !valid_divisors(mtp.mlp.gate_up) ||
        !valid_divisors(mtp.mlp.down)) {
        std::cerr << "P2 MTP block is not intact NVFP4\n";
        return 1;
    }
    std::cout << "P2 bind: vocab_rows=141312 emb=Q3 head=NVFP4 text_nvfp4=256 "
                 "vision=absent objects=" << plan.materialization.object_count
              << " device=" << plan.materialization.device_objects.size()
              << " host=" << plan.materialization.host_objects.size() << '\n';
    return 0;
}

int verify_vision_refusal(const std::filesystem::path& path) {
    starlight::artifact::Reader reader(path);
    starlight::artifact::Binder binder(reader);
    auto features       = text_features();
    features.vision     = true;
    try {
        (void)bind_artifact(binder, WeightsProfile::Qwen38Nvfp4, features);
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find("vision") != std::string::npos) { return 0; }
    }
    std::cerr << "P2 tower-less artifact did not refuse vision features loudly\n";
    return 1;
}

}

int main() {
    const char* env = std::getenv("STARLIGHT_QWEN3_8_27B_P2_WEIGHTS");
    if (env == nullptr || *env == '\0') {
        std::cerr << "skip: STARLIGHT_QWEN3_8_27B_P2_WEIGHTS is not set\n";
        return 77;
    }
    const std::filesystem::path p2(env);
    if (!std::filesystem::is_regular_file(p2)) {
        std::cerr << "skip: P2 artifact is not a file: " << p2 << '\n';
        return 77;
    }
    if (const int result = verify_p2(p2); result != 0) { return result; }
    if (const int result = verify_vision_refusal(p2); result != 0) { return result; }
    std::cout << "p2_load_plan: PASS\n";
    return 0;
}
