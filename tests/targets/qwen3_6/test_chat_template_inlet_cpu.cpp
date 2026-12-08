#include "targets/qwen3_6/impl/frontend/chat_template.h"
#include "targets/qwen3_6/impl/frontend/digest.h"
#include <starlight/targets/qwen3_6/frontend_resources.h>

#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <functional>
#include <stdexcept>
#include <string>

namespace fi  = starlight::targets::qwen3_6::frontend_internal;
namespace q36 = starlight::targets::qwen3_6;

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::fprintf(stderr, "check FAILED: %s\n", message);
    return 1;
}

std::string write_file(const std::string& path, const std::string& body) {
    std::ofstream out(path);
    out << body;
    return path;
}

q36::FrontendResources base_resources() {
    q36::FrontendResources r;
    r.tokenizer_json         = "{\"synthetic\":true}";
    r.tokenizer_config_json  = R"({"chat_template":"<|im_start|>builtin<|im_end|>"})";
    r.chat_template_jinja    = "<|im_start|>builtin<|im_end|>";
    r.generation_config_json = "{}";
    return r;
}

std::string throws_what(const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}

int main() {
    int failures = 0;
    const std::string tag = std::to_string(static_cast<long>(::getpid()));

    const std::string external_nosrc = "<|im_start|>user\nnosrc<|im_end|>";
    const std::string external       = "<|im_start|>user\nexternal-template-ready<|im_end|>";
    const std::string external_sha   = fi::sha256_hex(fi::sha256(external));
    const std::string external_path  = "/tmp/act251_external_" + tag + ".jinja";
    write_file(external_path, external);

    {
        q36::FrontendResources r = base_resources();
        const std::string before = r.chat_template_jinja + "|" + r.tokenizer_config_json;
        const std::string p = write_file(
            "/tmp/act251_manifest_nosource_" + tag + ".json",
            "[{\"sha256\":\"" + fi::sha256_hex(fi::sha256(external_nosrc)) +
            "\",\"semantics\":\"froggeric\",\"name\":\"nopath\"}]");
        fi::clear_chat_template_registry();
        q36::apply_chat_template_override_from_manifest(r, p);
        const std::string after = r.chat_template_jinja + "|" + r.tokenizer_config_json;
        failures += check(before == after, "no-sourced-entry manifest changed resources");
    }

    {
        q36::FrontendResources r = base_resources();
        const std::string tampered_path = "/tmp/act251_tampered_" + tag + ".jinja";
        const std::string admitted_v3     = external + "v3";
        write_file(tampered_path, admitted_v3 + "tampered");
        const std::string admitted_v3_sha = fi::sha256_hex(fi::sha256(admitted_v3));
        const std::string p = write_file(
            "/tmp/act251_manifest_tampered_" + tag + ".json",
            "[{\"sha256\":\"" + admitted_v3_sha + "\",\"semantics\":\"froggeric\",\"name\":\""
            "tampered-entry\",\"path\":\"" + tampered_path + "\"}]");
        const std::string what =
            throws_what([&] { q36::apply_chat_template_override_from_manifest(r, p); });
        failures += check(!what.empty() && what.find("tampered-entry") != std::string::npos &&
                              what.find("refusing to bind") != std::string::npos,
                          "sha-mismatch override was not a loud named refusal");
        if (!what.empty() && what.find("refusing to bind") == std::string::npos) {
            std::fprintf(stderr, "DEBUG (3) what=[%s]\n", what.c_str());
        }
        failures += check(r.chat_template_jinja == "<|im_start|>builtin<|im_end|>",
                          "refused override still mutated resources");
    }

    {
        q36::FrontendResources r = base_resources();
        const std::string p = write_file(
            "/tmp/act251_manifest_two_" + tag + ".json",
            "[{\"sha256\":\"" + external_sha + "\",\"semantics\":\"froggeric\",\"name\":\"one\","
            "\"path\":\"" + external_path + "\"},{\"sha256\":\"" +
            fi::sha256_hex(fi::sha256("<|im_start|>user\nother-digest<|im_end|>")) +
            "\",\"semantics\":\"thinking-toggle\",\"name\":\"two\",\"path\":\"" + external_path +
            "\"}]");
        const std::string what =
            throws_what([&] { q36::apply_chat_template_override_from_manifest(r, p); });
        failures += check(!what.empty() && what.find("exactly one sourced entry") != std::string::npos,
                          "ambiguous two-sourced-entry manifest was accepted");
        if (what.empty() || what.find("exactly one sourced entry") == std::string::npos) {
            std::fprintf(stderr, "DEBUG (4) what=[%s]\n", what.c_str());
        }
    }

    {
        q36::FrontendResources r = base_resources();
        const std::string swap_source      = "<|im_start|>user\nswap-me<|im_end|>";
        const std::string swap_sha         = fi::sha256_hex(fi::sha256(swap_source));
        const std::string swap_path        = "/tmp/act251_swap_" + tag + ".jinja";
        write_file(swap_path, swap_source);
        const std::string p = write_file(
            "/tmp/act251_manifest_source_" + tag + ".json",
            "[{\"sha256\":\"" + swap_sha + "\",\"semantics\":\"froggeric\",\"name\":\"act251-"
            "e2e\",\"path\":\"" + swap_path + "\"}]");
        fi::clear_chat_template_registry();
        q36::apply_chat_template_override_from_manifest(r, p);
        failures += check(r.chat_template_jinja == swap_source,
                          "sourced entry did not bind the external template bytes");
        nlohmann::json cfg_after = nlohmann::json::parse(r.tokenizer_config_json);
        failures += check(cfg_after["chat_template"] == swap_source,
                          "tokenizer_config chat_template field was not swapped with the pair");
        bool resolved = false;
        try {
            (void)fi::CompiledChatTemplate::resolve(r.chat_template_jinja);
            resolved = true;
        } catch (const std::exception&) {}
        failures += check(resolved, "swapped jinja does not resolve — registry admission missing");
    }

    if (failures == 0)    { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
