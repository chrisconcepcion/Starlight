#pragma once

#include "artifact/binder.h"

#include <starlight/targets/qwen3_6/frontend.h>

#include <string>

namespace starlight::artifact {
class MaterializedArtifact;
}

namespace starlight::targets::qwen3_6 {

struct FrontendResourcePlan {
    artifact::ObjectHandle tokenizer_json;
    artifact::ObjectHandle tokenizer_config_json;
    artifact::ObjectHandle chat_template_jinja;
    artifact::ObjectHandle generation_config_json;
    artifact::ObjectHandle preprocessor_config_json;
    artifact::ObjectHandle video_preprocessor_config_json;
};

struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string preprocessor_config_json;
    std::string video_preprocessor_config_json;
};

[[nodiscard]] FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder);
[[nodiscard]] FrontendResources take_frontend_resources(artifact::MaterializedArtifact& artifact,
                                                        const FrontendResourcePlan& plan);

void apply_chat_template_override_from_manifest(FrontendResources& resources,
                                                const std::string& manifest_path);

}
