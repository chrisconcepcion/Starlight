#include "targets/qwen3_6/impl/frontend/chat_template.h"

#include "targets/qwen3_6/impl/frontend/digest.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fi = starlight::targets::qwen3_6::frontend_internal;

namespace {

fi::ChatMessage text_message(const std::string& content) {
    fi::ChatMessage message;
    message.role = starlight::ChatRole::User;
    message.parts.push_back(fi::ChatPart::text_part(content));
    return message;
}
int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::fprintf(stderr, "check FAILED: %s\n", message);
    return 1;
}

std::string write_manifest(const std::string& body) {
    static int counter = 0;
    const std::string path =
        "/tmp/act250_manifest_" + std::to_string(::getpid()) + "_" + std::to_string(counter++) +
        ".json";
    std::ofstream out(path);
    out << body;
    return path;
}

std::string sha256_hex_of(const std::string& source) {
    return fi::sha256_hex(fi::sha256(source));
}

std::string synthetic_source(const std::string& tag) {
    return "<|im_start|>system\nsynthetic registry template " + tag + "<|im_end|>\n";
}

bool throws_containing(const std::string& needle, const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

}

int main() {
    int failures = 0;

    const std::string admitted_source = synthetic_source("admitted");
    const std::string admitted_sha    = sha256_hex_of(admitted_source);
    const std::string admit_path = write_manifest(
        "[{\"sha256\":\"" + admitted_sha + "\",\"semantics\":\"thinking-toggle\",\"name\":\""
        "act250-admitted\"}]");
    fi::load_chat_template_registry_manifest(admit_path);
    {
        bool resolved = false;
        std::string rendered;
        try {
            fi::CompiledChatTemplate tpl = fi::CompiledChatTemplate::resolve(admitted_source);
            resolved     = true;
            fi::RenderedChat r = tpl.render({text_message("hello")}, fi::ChatRenderOptions{});
            rendered      = r.text;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "config-admits threw unexpectedly: %s\n", e.what());
        }
        failures += check(resolved, "admitted template was not resolved by the registry");
        failures += check(!rendered.empty(), "admitted template rendered empty");
    }

    const std::string stranger_source = synthetic_source("stranger-never-admitted");
    bool rejected = false;
    std::string reject_detail;
    try {
        (void)fi::CompiledChatTemplate::resolve(stranger_source);
    } catch (const std::exception& e) {
        rejected      = true;
        reject_detail = e.what();
    }
    failures += check(rejected, "unadmitted template was accepted — pinning broken");
    failures += check(reject_detail.find("unsupported") != std::string::npos &&
                          reject_detail.find(sha256_hex_of(stranger_source)) !=
                              std::string::npos,
                      "rejection does not name the pinning verdict + digest");

    const std::string stranger_sha = sha256_hex_of(stranger_source);

    {
        const std::string p = write_manifest(
            "[{\"sha256\":\"deadbeef\",\"semantics\":\"thinking-toggle\",\"name\":\"short-sha\"}]");
        failures += check(throws_containing(p, [&] { fi::load_chat_template_registry_manifest(p); }),
                          "short-sha manifest was accepted");
    }
    {
        const std::string p = write_manifest(
            "[{\"sha256\":\"" + stranger_sha +
            "\",\"semantics\":\"generic\",\"name\":\"generic-not-admissible\"}]");
        failures += check(
            throws_containing("not a pinned semantics",
                              [&] { fi::load_chat_template_registry_manifest(p); }),
            "generic semantics was admitted — unpinned admission removes the lock");
    }
    {
        const std::string p =
            write_manifest("[{\"sha256\":\"" + stranger_sha + "\",\"semantics\":\"froggeric\"}]");
        failures += check(throws_containing(p, [&] { fi::load_chat_template_registry_manifest(p); }),
                          "missing-name manifest was accepted");
    }
    {
        const std::string p = write_manifest("{\"sha256\": not json at all");
        failures += check(throws_containing(p, [&] { fi::load_chat_template_registry_manifest(p); }),
                          "malformed JSON manifest was accepted");
    }
    {
        const std::string p = write_manifest(
            "[{\"sha256\":\"" + admitted_sha + "\",\"semantics\":\"froggeric\",\"name\":\"dup\"}]");
        failures += check(throws_containing(p, [&] { fi::load_chat_template_registry_manifest(p); }),
                          "duplicate sha256 admission was accepted");
    }
    {
        failures += check(
            throws_containing("not readable",
                              [&] {
                                  fi::load_chat_template_registry_manifest(
                                      "/tmp/act250_no_such_manifest_should_never_exist.json");
                              }),
            "unreadable manifest path was silently ignored");
    }

    {
        const std::string env_source      = synthetic_source("env-admitted");
        const std::string env_sha         = sha256_hex_of(env_source);
        const std::string env_manifest = write_manifest(
            "[{\"sha256\":\"" + env_sha + "\",\"semantics\":\"reasoning-effort\",\"name\":\"env\"}]");
        ::setenv("STARLIGHT_TEMPLATE_REGISTRY_MANIFEST", env_manifest.c_str(), 1);
        fi::load_chat_template_registry_from_env();
        bool env_resolved = false;
        try {
            (void)fi::CompiledChatTemplate::resolve(env_source);
            env_resolved = true;
        } catch (const std::exception&) {}
        failures += check(env_resolved, "env-pointed manifest did not admit its entry");
        ::unsetenv("STARLIGHT_TEMPLATE_REGISTRY_MANIFEST");
    }

    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
