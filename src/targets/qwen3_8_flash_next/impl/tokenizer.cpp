#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

#include "targets/qwen3_6/impl/frontend/tokenizer.h"

namespace starlight::flash_next {

namespace fe = starlight::targets::qwen3_6::frontend_internal;

struct FlashTokenizer::Impl {
    std::unique_ptr<fe::Tokenizer> tok;
};

FlashTokenizer::FlashTokenizer(const artifact::GgufModel& g) : impl_(std::make_unique<Impl>()) {
    const auto* tokens = g.meta("tokenizer.ggml.tokens");
    const auto* types = g.meta("tokenizer.ggml.token_type");
    const auto* merges = g.meta("tokenizer.ggml.merges");
    if (!tokens || !types || !merges || tokens->as.empty() || tokens->as.size() != types->au.size())
        throw std::runtime_error("flash_next tokenizer: GGUF lacks tokenizer.ggml.tokens / token_type / merges");
    if (g.meta_str("tokenizer.ggml.model") != "gpt2") throw std::runtime_error("flash_next tokenizer: expected tokenizer.ggml.model = gpt2");
    if (g.meta_str("tokenizer.ggml.pre") != "qwen35") throw std::runtime_error("flash_next tokenizer: expected tokenizer.ggml.pre = qwen35 (the pre-tokeniser the repo's Qwen tokenizer implements)");

    using Json = nlohmann::json;
    Json vocab = Json::object();
    Json added = Json::array();
    Json added_decoder = Json::object();
    for (std::size_t i = 0; i < tokens->as.size(); ++i) {
        const auto type = types->au[i];
        if (type == 1) vocab[tokens->as[i]] = static_cast<int>(i);
        else if (type == 3 || type == 4) {
            added.push_back({{"id", static_cast<int>(i)}, {"content", tokens->as[i]}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", type == 3}});
            added_decoder[std::to_string(i)] = {{"content", tokens->as[i]}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", type == 3}};
        }
    }
    Json root = {{"model", {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", merges->as}}}, {"added_tokens", std::move(added)}};
    eos_ = static_cast<int>(g.meta_u64("tokenizer.ggml.eos_token_id", 248046));
    stop_ = {eos_};
    const int eot = static_cast<int>(g.meta_u64("tokenizer.ggml.bos_token_id", 248044));
    if (eot != eos_) stop_.push_back(eot);
    Json gen = {{"eos_token_id", stop_}};
    Json cfg = {{"added_tokens_decoder", std::move(added_decoder)}};
    const std::string tok_json = root.dump(), cfg_json = cfg.dump(), gen_json = gen.dump();
    impl_->tok = std::make_unique<fe::Tokenizer>(fe::TokenizerResources{tok_json, cfg_json, gen_json});
}

FlashTokenizer::~FlashTokenizer() = default;

std::vector<int> FlashTokenizer::encode(std::string_view text) const { return impl_->tok->encode(text); }
std::string FlashTokenizer::decode_token(int id) const { return impl_->tok->decode_token_bytes(id, false); }
std::string FlashTokenizer::decode(std::span<const int> ids) const { return impl_->tok->decode(ids); }
bool FlashTokenizer::valid(int id) const { return impl_->tok->is_valid_token(id); }
int FlashTokenizer::domain() const { return static_cast<int>(impl_->tok->token_domain()); }

}
