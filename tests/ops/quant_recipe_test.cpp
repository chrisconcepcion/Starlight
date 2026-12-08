#include "ops/quant_recipe.h"
#include "ops/quantized_weight.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::test::quantized_weight;
using namespace starlight::test::quant_recipe;

const char* qtype_name(QType qt) {
    switch (qt) {
        case QType::Q2G64_F16S: return "Q2G64_F16S";
        case QType::Q3G64_F16S: return "Q3G64_F16S";
        case QType::Q4G64_F16S: return "Q4G64_F16S";
        case QType::Q5G64_F16S: return "Q5G64_F16S";
        case QType::Q6G64_F16S: return "Q6G64_F16S";
        case QType::W8G32_F16S:  return "W8G32_F16S";
        case QType::BF16_CTRL:    return "BF16_CTRL";
        default: return "?";
    }
}

const char* kRecipe = R"(ffn_gate.weight=iq3_xxs
ffn_up.weight=iq3_xxs
ffn_down.weight=q5_K
attn_q.weight=iq3_xxs
attn_k.weight=iq3_xxs
attn_v.weight=q5_K
attn_output.weight=iq3_xxs
attn_qkv.weight=iq2_s
attn_gate.weight=iq2_s
token_embd.weight=q3_K
output.weight=q5_K
blk.64.attn_q.weight=q4_K
blk.64.attn_k.weight=q4_K
blk.64.attn_v.weight=q4_K
blk.64.attn_output.weight=q4_K
blk.64.ffn_gate.weight=q4_K
blk.64.ffn_down.weight=q4_K
blk.64.ffn_up.weight=q4_K
blk.64.nextn.eh_proj.weight=q4_K
)";

int run() {
    int failures = 0;
    int supported_formats = 0;
    int served_tiers = 0;
    int q2_served_violations = 0;

    auto recipe = parse_recipe(kRecipe);
    std::printf("Parsed %zu recipe entries\n", recipe.size());

    const std::vector<std::string> tensors = {
        "blk.0.ffn_gate.weight",  "blk.0.ffn_up.weight",   "blk.0.ffn_down.weight",
        "blk.0.attn_q.weight",    "blk.0.attn_k.weight",   "blk.0.attn_v.weight",
        "blk.0.attn_output.weight","blk.0.attn_qkv.weight","blk.0.attn_gate.weight",
        "token_embd.weight",      "output.weight",
        "blk.64.attn_q.weight",   "blk.64.ffn_up.weight",  "blk.64.nextn.eh_proj.weight",
    };

    for (const auto& name : tensors) {
        Mapping m = qtype_for_tensor(recipe, name);
        if (m.format_supported) { ++supported_formats; }
        if (m.tier_served) { ++served_tiers; }

        if (m.qtype == QType::Q2G64_F16S) {
            if (m.tier_served) {
                std::printf("  FAIL: %s is Q2G64_F16S but marked tier_served=true! (v1a admits ZERO Q2)\n", name.c_str());
                ++failures;
                ++q2_served_violations;
            }
            if (!m.format_supported) {
                std::printf("  FAIL: %s is Q2G64_F16S but marked format_supported=false!\n", name.c_str());
                ++failures;
            }
        }

        if (name == "token_embd.weight") {
            if (m.qtype != QType::Q3G64_F16S || !m.tier_served) {
                std::printf("  FAIL: token_embd.weight must be served Q3G64_F16S (Q3-GATHER)\n");
                ++failures;
            }
        }

        std::printf("  %-28s -> %-12s [fmt_supp=%d tier_serv=%d] %s\n",
                    name.c_str(), qtype_name(m.qtype),
                    m.format_supported ? 1 : 0, m.tier_served ? 1 : 0,
                    m.note.c_str());
    }

    std::printf("\nRecipe Summary:\n");
    std::printf("  Supported Formats: %d/%zu\n", supported_formats, tensors.size());
    std::printf("  Served Tiers:      %d/%zu\n", served_tiers, tensors.size());
    std::printf("  Q2 In Served Tier: %d (must be 0)\n", q2_served_violations);

    return failures;
}

}

int main() {
    std::printf("=== QWEN38_IQ3 RECIPE Two-Column Consistency (CPU-Only) ===\n");
    const int failures = run();
    if (failures == 0) {
        std::printf("OK QWEN38_RECIPE_CONSISTENCY (0 failures)\n");
        return 0;
    }
    std::printf("FAIL QWEN38_RECIPE_CONSISTENCY (%d failures)\n", failures);
    return 1;
}
