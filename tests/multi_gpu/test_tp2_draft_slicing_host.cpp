#include "runtime/tp2/draft_vocab_slicing.h"
#include "artifact/reader.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/speculative_round.h"
#include <starlight/targets/qwen3_6/model_view.h>
#include <starlight/targets/qwen3_6/frontend.h>

#include <cassert>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif

namespace {

int g_failures = 0;

void check(bool condition, const char* name) {
    if (condition) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        std::cerr << "[FAIL] " << name << "\n";
        ++g_failures;
    }
}

void test_draft_slicing_predicate() {
    std::cout << "--- 1. Testing draft_slicing_applicable predicate ---\n";

    using starlight::artifact::NumericFormat;
    using starlight::runtime::tp2::draft_slicing_applicable;

    check(draft_slicing_applicable(NumericFormat::W8G32_F16S),
          "draft_slicing_applicable(W8G32_F16S) == true");

    check(!draft_slicing_applicable(NumericFormat::NVFP4),
          "draft_slicing_applicable(NVFP4) == false");
    check(!draft_slicing_applicable(NumericFormat::FP8_E4M3FN_ROW_BF16S),
          "draft_slicing_applicable(FP8_E4M3FN_ROW_BF16S) == false");
    check(!draft_slicing_applicable(NumericFormat::BF16),
          "draft_slicing_applicable(BF16) == false");
    check(!draft_slicing_applicable(NumericFormat::FP32),
          "draft_slicing_applicable(FP32) == false");
    check(!draft_slicing_applicable(NumericFormat::I32),
          "draft_slicing_applicable(I32) == false");
    check(!draft_slicing_applicable(NumericFormat::Q4G64_F16S),
          "draft_slicing_applicable(Q4G64_F16S) == false");
    check(!draft_slicing_applicable(NumericFormat::Q5G64_F16S),
          "draft_slicing_applicable(Q5G64_F16S) == false");
    check(!draft_slicing_applicable(NumericFormat::Q6G64_F16S),
          "draft_slicing_applicable(Q6G64_F16S) == false");
    check(!draft_slicing_applicable(NumericFormat::Q3G64_F16S),
          "draft_slicing_applicable(Q3G64_F16S) == false");
    check(!draft_slicing_applicable(NumericFormat::Q2G64_F16S),
          "draft_slicing_applicable(Q2G64_F16S) == false");
    check(!draft_slicing_applicable(NumericFormat::Q1G64_F16S),
          "draft_slicing_applicable(Q1G64_F16S) == false");
}

void test_draft_slicing_fallback_contract() {
    std::cout << "--- 2. Testing fallback semantics contract ---\n";

    using starlight::artifact::NumericFormat;
    using starlight::runtime::tp2::enforce_draft_slicing_fallback;

    {
        std::vector<int> ids(40960, 1);
        const bool active = enforce_draft_slicing_fallback(NumericFormat::NVFP4, ids);
        check(!active, "NVFP4: enforce_draft_slicing_fallback returns false");
        check(ids.empty(), "NVFP4: loaded draft_vocab_ids are completely cleared");
    }

    {
        std::vector<int> ids = {10, 20, 30};
        const bool active = enforce_draft_slicing_fallback(NumericFormat::FP8_E4M3FN_ROW_BF16S, ids);
        check(!active, "FP8: enforce_draft_slicing_fallback returns false");
        check(ids.empty(), "FP8: loaded draft_vocab_ids are cleared");
    }

    {
        std::vector<int> ids = {10, 20, 30};
        const bool active = enforce_draft_slicing_fallback(NumericFormat::W8G32_F16S, ids);
        check(active, "W8G32: enforce_draft_slicing_fallback returns true");
        check(ids.size() == 3, "W8G32: draft_vocab_ids retained intact");
    }

    {
        std::vector<int> ids;
        const bool active = enforce_draft_slicing_fallback(NumericFormat::W8G32_F16S, ids);
        check(!active, "W8G32 with empty ids returns false");
        check(ids.empty(), "W8G32 with empty ids remains empty");
    }
}

void test_vocab_domain_and_frontend_plumbing() {
    std::cout << "--- 3. Testing vocab domain and frontend options plumbing ---\n";

    using starlight::targets::qwen3_6::VocabDomain;
    using starlight::targets::qwen3_6::FrontendOptions;
    using starlight::targets::qwen3_6::kTokenDomain;

    VocabDomain full_domain{
        .rows = 248320,
        .valid = static_cast<std::int32_t>(kTokenDomain)
    };
    check(full_domain.rows == 248320, "Fullvocab rows == 248320");
    check(full_domain.valid == 248077, "Fullvocab valid == 248077");

    VocabDomain pruned_domain{
        .rows = 141312,
        .valid = 141312
    };
    check(pruned_domain.rows == 141312, "Pruned rows == 141312");
    check(pruned_domain.valid == 141312, "Pruned valid == 141312");

    FrontendOptions pruned_frontend_options;
    pruned_frontend_options.vocab_rows = static_cast<std::size_t>(pruned_domain.rows);
    check(pruned_frontend_options.vocab_rows == 141312,
          "FrontendOptions.vocab_rows matches pruned domain (141312)");

    FrontendOptions full_frontend_options;
    full_frontend_options.vocab_rows = static_cast<std::size_t>(full_domain.rows);
    check(full_frontend_options.vocab_rows == 248320,
          "FrontendOptions.vocab_rows matches full domain (248320)");
}

void test_workspace_capacity_head_rows() {
    std::cout << "--- 4. Testing workspace capacity at head_rows (VRAM law) ---\n";

    const std::int32_t max_lanes = 4;
    const std::int32_t k_buf = 3;

    const std::size_t sampling_pruned =
        starlight::ops::sampling_workspace_capacity_bytes(141312, 1, max_lanes);
    const std::size_t sampling_full =
        starlight::ops::sampling_workspace_capacity_bytes(248320, 1, max_lanes);

    check(sampling_pruned <= sampling_full,
          "sampling_workspace_capacity_bytes(141312) <= (248320)");

    const std::size_t accept_pruned =
        starlight::ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            141312, k_buf, k_buf, 1, max_lanes);
    const std::size_t accept_full =
        starlight::ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            248320, k_buf, k_buf, 1, max_lanes);

    check(accept_pruned <= accept_full,
          "speculative_accept workspace capacity(141312) <= (248320)");

    const std::size_t total_pruned = sampling_pruned + accept_pruned;
    const std::size_t total_full = sampling_full + accept_full;
    check(total_pruned <= total_full,
          "Total workspace requirement for pruned (141312) <= full (248320)");
}

void test_no_vocab_literal_census() {
    std::cout << "--- 5. Testing no-vocab-literal law census on tp2_backend.cpp ---\n";

    std::filesystem::path file_path = std::filesystem::path(STARLIGHT_SOURCE_DIR) /
                                     "src/runtime/tp2/tp2_backend.cpp";
    std::ifstream file(file_path);
    if (!file.is_open()) {
        std::cerr << "Warning: Could not open " << file_path << "; trying relative path\n";
        file.open("src/runtime/tp2/tp2_backend.cpp");
    }
    check(file.is_open(), "src/runtime/tp2/tp2_backend.cpp opened successfully");
    if (!file.is_open()) return;

    std::string line;
    int line_num = 0;
    int violation_count = 0;

    const auto is_whitelisted = [](const std::string& l) {
        if (l.find("token_counts_buf") != std::string::npos &&
            l.find("248320") != std::string::npos) return true;
        if (l.find("staging.alloc") != std::string::npos &&
            l.find("248320") != std::string::npos) return true;
        if (l.find("248320 * 4") != std::string::npos) return true;
        if (l.find("tc_base") != std::string::npos &&
            l.find("248320") != std::string::npos) return true;
        if (l.find("draft_tok < 248320") != std::string::npos) return true;
        if (l.find("dense.assign(248320, 0)") != std::string::npos) return true;
        if (l.find("cudaMemsetAsync(slice, 0, static_cast<std::size_t>(248320) * sizeof(std::int32_t), s)") != std::string::npos) return true;
        return false;
    };

    while (std::getline(file, line)) {
        ++line_num;

        std::string code = line;
        const auto comment_pos = code.find("//");
        if (comment_pos != std::string::npos) {
            code = code.substr(0, comment_pos);
        }
        const bool has_248320 = code.find("248320") != std::string::npos;
        const bool has_248077 = code.find("248077") != std::string::npos;
        const bool has_124160 = code.find("124160") != std::string::npos;

        if (has_248320 || has_248077 || has_124160) {
            if (!is_whitelisted(code)) {
                std::cerr << "Violation at line " << line_num << ": " << line << "\n";
                ++violation_count;
            }
        }
    }

    check(violation_count == 0,
          "No unwhitelisted 248320/248077/124160 literals in tp2_backend.cpp executable code");
}

}

int main() {
    std::cout << "=======================================================\n";
    std::cout << "TP2 Draft-Vocab Slicing & Pruned-Vocab Regression Tests\n";
    std::cout << "=======================================================\n";

    test_draft_slicing_predicate();
    test_draft_slicing_fallback_contract();
    test_vocab_domain_and_frontend_plumbing();
    test_workspace_capacity_head_rows();
    test_no_vocab_literal_census();

    if (g_failures == 0) {
        std::cout << "\nALL CHECKS PASSED (exit 0)\n";
        return 0;
    } else {
        std::cerr << "\n" << g_failures << " CHECK(S) FAILED (exit 1)\n";
        return 1;
    }
}
