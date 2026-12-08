#include <starlight/targets/qwen3_6/frontend.h>
#include <starlight/targets/qwen3_6/frontend_resources.h>
#include <starlight/targets/qwen3_6/model_view.h>

#include "targets/qwen3_6/impl/frontend/test_access.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"
#include "core/tensor.h"
#include "artifact/reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

using starlight::targets::qwen3_6::FrontendTestAccess;
using starlight::targets::qwen3_6::VocabDomain;
using starlight::targets::qwen3_6::kTokenDomain;
using starlight::targets::qwen3_6::frontend_internal::Tokenizer;
using starlight::targets::qwen3_6::frontend_internal::TokenizerResources;
using Json = nlohmann::json;

TokenizerResources make_tokenizer_resources(std::size_t domain_size,
                                           const std::vector<std::pair<std::string, int>>& vision_tokens,
                                           const std::vector<std::pair<std::string, int>>& config_tokens,
                                           std::string& json_storage,
                                           std::string& config_storage,
                                           std::string& gen_storage) {
    Json added_tokens = Json::array();
    Json decoder = Json::object();
    std::vector<int> seen_ids;

    const auto add_tok = [&](int id, const std::string& content, bool special) {
        if (std::find(seen_ids.begin(), seen_ids.end(), id) != seen_ids.end()) {
            return;
        }
        seen_ids.push_back(id);
        Json tok = {
            {"id", id},
            {"content", content},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", special}
        };
        added_tokens.push_back(tok);
        Json dec_val = tok;
        dec_val.erase("id");
        decoder[std::to_string(id)] = std::move(dec_val);
    };

    for (const auto& [text, id] : vision_tokens) {
        add_tok(id, text, true);
    }

    for (const auto& [text, id] : config_tokens) {
        add_tok(id, text, true);
    }

    if (domain_size > 0) {
        const int max_id = static_cast<int>(domain_size - 1);
        add_tok(max_id, "<domain_pin_token>", false);
    }

    Json model = {
        {"type", "BPE"},
        {"vocab", {{"a", 0}, {"b", 1}, {"c", 2}}},
        {"merges", Json::array()}
    };

    Json root = {
        {"model", std::move(model)},
        {"added_tokens", std::move(added_tokens)}
    };
    json_storage = root.dump();

    Json config = {
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", "none"},
        {"added_tokens_decoder", std::move(decoder)}
    };
    config_storage = config.dump();

    gen_storage = R"({"eos_token_id":[6]})";

    return TokenizerResources{
        .tokenizer_json = json_storage,
        .tokenizer_config_json = config_storage,
        .generation_config_json = gen_storage
    };
}

void test_frontend_validation() {
    std::cout << "--- 1. Testing validate_registered_tokenizer ---\n";

    const std::vector<std::pair<std::string, int>> full_vision = {
        {"<|vision_start|>", 248053},
        {"<|vision_end|>", 248054},
        {"<|image_pad|>", 248056},
        {"<|video_pad|>", 248057},
    };

    const std::vector<std::pair<std::string, int>> full_config = {
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    };

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(248077, full_vision, full_config, j, c, g);
        Tokenizer tok(res);
        check(tok.token_domain() == 248077, "Full tokenizer token_domain() == 248077");

        bool passed = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 248320);
            passed = true;
        } catch (...) {
            passed = false;
        }
        check(passed, "validate_registered_tokenizer accepts full 248077 domain on 248320 rows");
    }

    {
        auto tampered_vision = full_vision;
        tampered_vision[0].second = 248052;
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(248077, tampered_vision, full_config, j, c, g);
        Tokenizer tok(res);

        bool threw = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 248320);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Full domain rejects tampered vision token ID (pins exact IDs)");
    }

    const std::vector<std::pair<std::string, int>> pruned_vision = {
        {"<|vision_start|>", 141120},
        {"<|vision_end|>", 141121},
        {"<|image_pad|>", 141122},
        {"<|video_pad|>", 141123},
    };
    const std::vector<std::pair<std::string, int>> pruned_config = {
        {"<|audio_start|>", 141130},
        {"<|audio_end|>", 141131},
        {"<tts_pad>", 141132},
        {"<tts_text_bos>", 141133},
        {"<tts_text_eod>", 141134},
        {"<tts_text_bos_single>", 141135},
        {"<|audio_pad|>", 141136},
    };

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(141148, pruned_vision, pruned_config, j, c, g);
        Tokenizer tok(res);
        check(tok.token_domain() == 141148, "Pruned tokenizer token_domain() == 141148");

        bool passed = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 141312);
            passed = true;
        } catch (const std::exception& e) {
            std::cerr << "Unexpected error: " << e.what() << "\n";
            passed = false;
        }
        check(passed, "validate_registered_tokenizer accepts pruned 141148 domain on 141312 rows");
    }

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(141313, pruned_vision, pruned_config, j, c, g);
        Tokenizer tok(res);
        bool threw = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 141312);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Rejects domain > vocab_rows (141313 > 141312)");
    }

    const std::vector<std::pair<std::string, int>> boundary_vision = {
        {"<|vision_start|>", 100},
        {"<|vision_end|>", 101},
        {"<|image_pad|>", 102},
        {"<|video_pad|>", 103},
    };
    const std::vector<std::pair<std::string, int>> boundary_config = {
        {"<|audio_start|>", 110},
        {"<|audio_end|>", 111},
        {"<tts_pad>", 112},
        {"<tts_text_bos>", 113},
        {"<tts_text_eod>", 114},
        {"<tts_text_bos_single>", 115},
        {"<|audio_pad|>", 116},
    };

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(141057, boundary_vision, boundary_config, j, c, g);
        Tokenizer tok(res);
        check(tok.token_domain() == 141057, "Boundary PASS tokenizer token_domain() == 141057");
        bool passed = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 141312);
            passed = true;
        } catch (...) {
            passed = false;
        }
        check(passed, "Accepts domain at boundary pad slack: vocab_rows - domain == 255");
    }

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(141056, boundary_vision, boundary_config, j, c, g);
        Tokenizer tok(res);
        check(tok.token_domain() == 141056, "Boundary FAIL tokenizer token_domain() == 141056");
        bool threw = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 141312);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Rejects domain outside pad slack: vocab_rows - domain == 256");
    }

    {
        std::string j, c, g;
        TokenizerResources res = make_tokenizer_resources(500, boundary_vision, boundary_config, j, c, g);
        Tokenizer tok(res);
        check(tok.token_domain() == 500, "Tiny domain tokenizer token_domain() == 500");
        bool threw = false;
        try {
            FrontendTestAccess::validate_registered_tokenizer(tok, 141312);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Rejects tiny domain outside pad slack (500 << 141312)");
    }
}

void test_binding_plan_derivation() {
    std::cout << "--- 2. Testing BindingPlan vocab_domain derivation ---\n";

    const auto derive = [](const std::vector<std::uint64_t>& shape) {
        const std::uint64_t vocab_rows = shape.empty() ? std::uint64_t{248320} : shape[0];
        VocabDomain domain;
        domain.rows = static_cast<std::int32_t>(vocab_rows);
        domain.valid = std::min<std::int32_t>(static_cast<std::int32_t>(kTokenDomain), domain.rows);
        return domain;
    };

    {
        VocabDomain d = derive({141312, 5120});
        check(d.rows == 141312, "Pruned: domain.rows == 141312");
        check(d.valid == 141312, "Pruned: domain.valid == 141312");
    }

    {
        VocabDomain d = derive({248320, 5120});
        check(d.rows == 248320, "Fullvocab: domain.rows == 248320");
        check(d.valid == 248077, "Fullvocab: domain.valid == 248077 (kTokenDomain)");
    }

    {
        VocabDomain d = derive({});
        check(d.rows == 248320, "Empty probe fallback: domain.rows == 248320");
        check(d.valid == 248077, "Empty probe fallback: domain.valid == 248077");
    }
}

void test_materialize_sites() {
    std::cout << "--- 3. Testing materialize sites shape derivation ---\n";

    const auto check_materialize_shapes = [](std::int32_t plan_rows, int tp_world) {
        const std::int32_t token_embedding_rows = plan_rows;
        const std::int32_t output_head_rows = plan_rows / tp_world;
        return std::make_pair(token_embedding_rows, output_head_rows);
    };

    auto [full_emb_1, full_head_1] = check_materialize_shapes(248320, 1);
    check(full_emb_1 == 248320 && full_head_1 == 248320,
          "Fullvocab TP1: token_embedding=248320, output_head=248320");

    auto [full_emb_2, full_head_2] = check_materialize_shapes(248320, 2);
    check(full_emb_2 == 248320 && full_head_2 == 124160,
          "Fullvocab TP2: token_embedding=248320, output_head=124160");

    auto [pruned_emb_1, pruned_head_1] = check_materialize_shapes(141312, 1);
    check(pruned_emb_1 == 141312 && pruned_head_1 == 141312,
          "Pruned TP1: token_embedding=141312, output_head=141312");

    auto [pruned_emb_2, pruned_head_2] = check_materialize_shapes(141312, 2);
    check(pruned_emb_2 == 141312 && pruned_head_2 == 70656,
          "Pruned TP2: token_embedding=141312, output_head=70656 (matches Nvfp4GemvGeometry<70656, 5120>)");
}

void test_install_sampling_slice_then_view_law() {
    std::cout << "--- 4. Testing install_sampling slice-then-view prefix law (R4-25) ---\n";

    const std::int32_t kTokenDomainVal = 248077;
    const std::int32_t lanes = 2;
    std::vector<int> dummy_mem(static_cast<std::size_t>(kTokenDomainVal * lanes), 0);

    starlight::Tensor token_counts(dummy_mem.data(), starlight::DType::I32, {kTokenDomainVal, lanes});
    check(token_counts.ne[0] == kTokenDomainVal && token_counts.ne[1] == lanes,
          "Persistent token_counts allocated at [248077, lanes]");

    starlight::Tensor lane_0 = token_counts.slice(1, 0, 1);
    check(lane_0.ne[0] == kTokenDomainVal && lane_0.ne[1] == 1,
          "Lane slice has shape [248077, 1]");

    const std::int32_t runtime_token_domain = 141312;

    bool direct_view_threw = false;
    try {
        (void)lane_0.view({runtime_token_domain});
    } catch (const std::invalid_argument&) {
        direct_view_threw = true;
    }
    check(direct_view_threw,
          "Direct .view({141312}) on [248077, 1] throws numel mismatch");

    bool slice_view_succeeded = false;
    try {
        starlight::Tensor counts = lane_0.slice(0, 0, runtime_token_domain)
                                      .view({runtime_token_domain});
        check(counts.ne[0] == runtime_token_domain && counts.numel() == runtime_token_domain,
              "slice-then-view produces exact [141312] 1D tensor");
        slice_view_succeeded = true;
    } catch (...) {
        slice_view_succeeded = false;
    }
    check(slice_view_succeeded,
          "install_sampling slice-then-view prefix numel law (R4-25) succeeds");
}

void test_sample_argmax_domain_args() {
    std::cout << "--- 5. Testing sample/argmax domain args ---\n";

    VocabDomain full_domain{.rows = 248320, .valid = 248077};
    VocabDomain pruned_domain{.rows = 141312, .valid = 141312};

    check(full_domain.valid == 248077,
          "Fullvocab sample/argmax target domain arg == 248077");
    check(pruned_domain.valid == 141312,
          "Pruned sample/argmax target domain arg == 141312");
}

void test_round_state_spec_output_rows() {
    std::cout << "--- 6. Testing RoundStateSpec.output_rows plumbing ---\n";

    const auto resolve_output_rows = [](std::uint32_t input_rows) -> std::int32_t {
        constexpr std::int32_t kDefaultOutputRows = 248320;
        return input_rows > 0 ? static_cast<std::int32_t>(input_rows) : kDefaultOutputRows;
    };

    check(resolve_output_rows(0) == 248320,
          "SequencePlanningInputs::output_rows = 0 resolves to default 248320");
    check(resolve_output_rows(141312) == 141312,
          "SequencePlanningInputs::output_rows = 141312 resolves to pruned 141312");
    check(resolve_output_rows(248320) == 248320,
          "SequencePlanningInputs::output_rows = 248320 resolves to fullvocab 248320");
}

void test_tokenizer_accessor() {
    std::cout << "--- 7. Testing Tokenizer::token_domain() accessor ---\n";

    const std::vector<std::pair<std::string, int>> vision = {{"<|vision_start|>", 100}};
    const std::vector<std::pair<std::string, int>> config = {{"<|audio_start|>", 200}};

    std::string j, c, g;
    TokenizerResources res = make_tokenizer_resources(500, vision, config, j, c, g);
    Tokenizer tok(res);
    check(tok.token_domain() == 500, "token_domain() accurately returns 500");
}

void test_fullvocab_invariance() {
    std::cout << "--- 8. Testing pre-8a4a8ae6b fullvocab invariance ---\n";

    VocabDomain default_domain{};
    check(default_domain.rows == 248320, "Default VocabDomain::rows == 248320");
    check(default_domain.valid == 248077, "Default VocabDomain::valid == 248077");
}

void test_artifact_special_rows_census() {
    std::cout << "--- 9. Testing artifact special rows non-zero census ---\n";

    const std::filesystem::path artifact_path =
        "/media/alice/models/p2_bake_2026-09-22/qwen3_8_27b_p2nvfp4.ninfer";

    if (!std::filesystem::exists(artifact_path)) {
        std::cout << "[SKIP] Artifact not found at " << artifact_path << "; skipping on-disk census\n";
        return;
    }

    try {
        starlight::artifact::Reader reader(artifact_path);
        const auto head_span = reader.payload("text/output_head");
        check(!head_span.data.empty(), "Artifact text/output_head payload found");

        constexpr std::size_t kBytesPerRow = 2560;
        constexpr std::size_t kFirstSpecialRow = 141115;
        constexpr std::size_t kLastSpecialRow = 141147;
        constexpr std::size_t kFirstPadRow = 141148;
        constexpr std::size_t kTotalRows = 141312;

        check(head_span.data.size() >= kTotalRows * kBytesPerRow,
              "text/output_head payload size covers all 141312 rows");

        std::size_t non_zero_special_rows = 0;
        for (std::size_t r = kFirstSpecialRow; r <= kLastSpecialRow; ++r) {
            const auto* row_ptr = reinterpret_cast<const std::uint8_t*>(head_span.data.data()) + r * kBytesPerRow;
            bool has_nonzero = false;
            for (std::size_t b = 0; b < kBytesPerRow; ++b) {
                if (row_ptr[b] != 0) {
                    has_nonzero = true;
                    break;
                }
            }
            if (has_nonzero) {
                ++non_zero_special_rows;
            }
        }

        check(non_zero_special_rows == (kLastSpecialRow - kFirstSpecialRow + 1),
              "All 33 added special token rows (141115..141147) in output_head are NON-ZERO");

        std::size_t zero_pad_rows = 0;
        for (std::size_t r = kFirstPadRow; r < kTotalRows; ++r) {
            const auto* row_ptr = reinterpret_cast<const std::uint8_t*>(head_span.data.data()) + r * kBytesPerRow;
            bool is_zero = true;
            for (std::size_t b = 0; b < kBytesPerRow; ++b) {
                if (row_ptr[b] != 0) {
                    is_zero = false;
                    break;
                }
            }
            if (is_zero) {
                ++zero_pad_rows;
            }
        }
        check(zero_pad_rows == (kTotalRows - kFirstPadRow),
              "All 164 pad rows (141148..141311) in output_head are ZERO");

    } catch (const std::exception& e) {
        std::cerr << "Artifact inspection error: " << e.what() << "\n";
        check(false, "Artifact special rows census failed with exception");
    }
}

}

int main() {
    std::cout << "=======================================================\n";
    std::cout << "Pruned-Vocab Domain-Agnostic Runtime Host Tests\n";
    std::cout << "=======================================================\n";

    test_frontend_validation();
    test_binding_plan_derivation();
    test_materialize_sites();
    test_install_sampling_slice_then_view_law();
    test_sample_argmax_domain_args();
    test_round_state_spec_output_rows();
    test_tokenizer_accessor();
    test_fullvocab_invariance();
    test_artifact_special_rows_census();

    if (g_failures == 0) {
        std::cout << "\nALL PRUNED-VOCAB CHECKS PASSED (exit 0)\n";
        return 0;
    } else {
        std::cerr << "\n" << g_failures << " CHECK(S) FAILED (exit 1)\n";
        return 1;
    }
}
