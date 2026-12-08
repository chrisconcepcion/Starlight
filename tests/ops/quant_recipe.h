#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ops/quantized_weight.h"

namespace starlight::test::quant_recipe {

enum class LlamaType {
    IQ3_XXS,
    IQ2_S,
    Q3_K,
    Q4_K,
    Q5_K,
    F16,
    UNKNOWN,
};

struct RecipeEntry {
    std::string pattern;
    LlamaType type;
};

inline LlamaType parse_type(std::string_view s) {
    if (s == "iq3_xxs") return LlamaType::IQ3_XXS;
    if (s == "iq2_s") return LlamaType::IQ2_S;
    if (s == "q3_K") return LlamaType::Q3_K;
    if (s == "q4_K") return LlamaType::Q4_K;
    if (s == "q5_K") return LlamaType::Q5_K;
    if (s == "f16" || s == "F16") return LlamaType::F16;
    return LlamaType::UNKNOWN;
}

inline std::vector<RecipeEntry> parse_recipe(std::string_view text) {
    std::vector<RecipeEntry> out;
    std::string line;
    auto flush = [&]() {
        if (line.empty()) return;
        std::size_t a = line.find_first_not_of(" \t\r\n");
        std::size_t b = line.find_last_not_of(" \t\r\n");
        if (a == std::string::npos) return;
        std::string t = line.substr(a, b - a + 1);
        if (t.empty() || t[0] == '#') return;
        std::size_t eq = t.find('=');
        if (eq == std::string::npos) return;
        std::string pat = t.substr(0, eq);
        std::string typ = t.substr(eq + 1);
        auto trim = [](std::string& x) {
            std::size_t pa = x.find_first_not_of(" \t");
            std::size_t pb = x.find_last_not_of(" \t");
            if (pa == std::string::npos) x.clear();
            else x = x.substr(pa, pb - pa + 1);
        };
        trim(pat);
        trim(typ);
        out.push_back({pat, parse_type(typ)});
    };
    for (char c : text) {
        if (c == '\n') { flush(); line.clear(); }
        else line.push_back(c);
    }
    flush();
    return out;
}

struct Mapping {
    starlight::QType qtype = starlight::QType::Q3G64_F16S;
    bool format_supported = false;
    bool tier_served = false;
    std::string note;
};

inline Mapping map_to_starlight(LlamaType t) {
    switch (t) {
        case LlamaType::IQ3_XXS:
            return {starlight::QType::Q3G64_F16S, true, true,
                    "approx: starlight has 3-bit (Q3G64_F16S); served v1a active"};
        case LlamaType::Q3_K:
            return {starlight::QType::Q3G64_F16S, true, true,
                    "approx: row-split Q3G64_F16S stand-in for Q3_K; served v1a Q3-GATHER for embd"};
        case LlamaType::Q4_K:
            return {starlight::QType::Q4G64_F16S, true, true,
                    "approx: row-split Q4G64_F16S stand-in for Q4_K; served v1a active"};
        case LlamaType::Q5_K:
            return {starlight::QType::Q5G64_F16S, true, true,
                    "approx: row-split Q5G64_F16S stand-in for Q5_K; served v1a active"};
        case LlamaType::IQ2_S:
            return {starlight::QType::Q2G64_F16S, true, false,
                    "format_supported: Q2G64_F16S kernels ship; tier_served: FALSE (served v1a has ZERO Q2)"};
        case LlamaType::F16:
            return {starlight::QType::BF16_CTRL, true, true, "f16 -> BF16_CTRL stand-in; served"};
        default:
            return {starlight::QType::Q3G64_F16S, false, false, "UNSUPPORTED: unmapped type"};
    }
}

inline Mapping qtype_for_tensor(const std::vector<RecipeEntry>& recipe, const std::string& name) {
    const RecipeEntry* best = nullptr;
    for (const auto& e : recipe) {
        bool match = (name == e.pattern) ||
                     (name.size() > e.pattern.size() + 1 &&
                      name.compare(name.size() - e.pattern.size() - 1, e.pattern.size() + 1,
                                   "." + e.pattern) == 0);
        if (match && (best == nullptr || e.pattern.size() > best->pattern.size())) {
            best = &e;
        }
    }
    if (best == nullptr) {
        return {starlight::QType::Q3G64_F16S, false, false, "UNSUPPORTED: no recipe entry matched"};
    }
    return map_to_starlight(best->type);
}

}
