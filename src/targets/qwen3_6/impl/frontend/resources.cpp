#include <starlight/targets/qwen3_6/frontend_resources.h>

#include "targets/qwen3_6/impl/frontend/chat_template.h"
#include "targets/qwen3_6/impl/frontend/digest.h"

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace starlight::targets::qwen3_6 {
namespace {

std::string take_string(artifact::MaterializedArtifact& materialized,
                        artifact::ObjectHandle handle) {
    const auto bytes = materialized.take_resource_bytes(handle);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

}

FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder) {
    return FrontendResourcePlan{
        .tokenizer_json = artifact::bind_raw_resource(binder, "frontend/tokenizer.json"),
        .tokenizer_config_json =
            artifact::bind_raw_resource(binder, "frontend/tokenizer_config.json"),
        .chat_template_jinja = artifact::bind_raw_resource(binder, "frontend/chat_template.jinja"),
        .generation_config_json =
            artifact::bind_raw_resource(binder, "frontend/generation_config.json"),
        .preprocessor_config_json =
            artifact::bind_raw_resource(binder, "frontend/preprocessor_config.json"),
        .video_preprocessor_config_json =
            artifact::bind_raw_resource(binder, "frontend/video_preprocessor_config.json"),
    };
}

FrontendResources take_frontend_resources(artifact::MaterializedArtifact& materialized,
                                          const FrontendResourcePlan& plan) {
    auto a = take_string(materialized, plan.tokenizer_json);
    auto b = take_string(materialized, plan.tokenizer_config_json);
    auto c = take_string(materialized, plan.chat_template_jinja);
    auto d = take_string(materialized, plan.generation_config_json);
    auto e = take_string(materialized, plan.preprocessor_config_json);
    auto f = take_string(materialized, plan.video_preprocessor_config_json);
    return FrontendResources{.tokenizer_json           = std::move(a),
                             .tokenizer_config_json    = std::move(b),
                             .chat_template_jinja      = std::move(c),
                             .generation_config_json   = std::move(d),
                             .preprocessor_config_json = std::move(e),
                             .video_preprocessor_config_json = std::move(f)};
}

void apply_chat_template_override_from_manifest(FrontendResources& resources,
                                                const std::string& manifest_path) {
    namespace fi = starlight::targets::qwen3_6::frontend_internal;
    fi::load_chat_template_registry_manifest(manifest_path);
    const fi::RegisteredChatTemplate* bindable = nullptr;
    for (const fi::RegisteredChatTemplate& entry : fi::chat_template_registry_entries()) {
        if (!entry.source_path.empty()) {
            if (bindable != nullptr) {
                throw std::invalid_argument(
                    "chat-template override: manifest " + manifest_path +
                    " admits more than one sourced template ('" + bindable->name + "' and '" +
                    entry.name + "'); exactly one sourced entry is required");
            }
            bindable = &entry;
        }
    }
    if (bindable == nullptr) { return; }
    std::ifstream file(bindable->source_path);
    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string external = buffer.str();
    const std::string actual   = fi::sha256_hex(fi::sha256(external));
    if (actual != bindable->sha256_hex) {
        throw std::invalid_argument("chat-template override: file '" + bindable->source_path +
                                    "' hashes to sha256 " + actual +
                                    " but the manifest admits " + bindable->sha256_hex +
                                    " for entry '" + bindable->name + "'; refusing to bind");
    }
    nlohmann::ordered_json config = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    if (!config.contains("chat_template") || !config["chat_template"].is_string()) {
        throw std::invalid_argument(
            "chat-template override: artifact tokenizer_config.json has no string chat_template "
            "field to override");
    }
    config["chat_template"] = external;
    resources.tokenizer_config_json = config.dump();
    resources.chat_template_jinja   = external;
    std::fprintf(stderr,
                 "chat-template override: bound '%s' (sha256 %s, semantics %s, name %s) "
                 "from manifest %s\n",
                 bindable->source_path.c_str(), bindable->sha256_hex.c_str(),
                 bindable->semantics.c_str(), bindable->name.c_str(), manifest_path.c_str());
}
}
