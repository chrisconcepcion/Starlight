#include "product/engine_family/engine_family.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <system_error>
#include <utility>

namespace starlight::product {
namespace {

bool starts_with(std::string_view text, std::string_view prefix) { return text.substr(0, prefix.size()) == prefix; }

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

std::string base_name(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

EngineFamily family_from_value(std::string_view value) {
    if (value == "27b") { return EngineFamily::k27b; }
    if (value == "flash") { return EngineFamily::kFlash; }
    return EngineFamily::kNone;
}

bool is_artifact_tag(const std::string& bytes) {
    if (bytes.size() < 8) { return false; }
    constexpr unsigned char kTag[6]       = {'S', 'T', 'A', 'R', 'L', 'T'};
    constexpr unsigned char kLegacyTag[6] = {0x4E, 0x49, 0x4E, 0x46, 0x45, 0x52};
    bool is_tag = true;
    bool is_legacy = true;
    for (std::size_t i = 0; i < 6; ++i) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        is_tag = is_tag && b == kTag[i];
        is_legacy = is_legacy && b == kLegacyTag[i];
    }
    if (!is_tag && !is_legacy) { return false; }
    const auto version = static_cast<unsigned char>(bytes[7]);
    return bytes[6] == '\0' && (version == 2 || (is_legacy && version == 1));
}

bool is_gguf_tag(const std::string& bytes) { return bytes.size() >= 4 && bytes.compare(0, 4, "GGUF") == 0; }

struct Signal {
    EngineFamily family;
    std::string how;
};

std::string json_escape(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out += c;
        }
    }
    return out;
}

FamilyChoice decide(FamilyChoice base, const std::vector<Signal>& signals) {
    const Signal* first_27b = nullptr;
    const Signal* first_flash = nullptr;
    for (const Signal& s : signals) {
        if (s.family == EngineFamily::k27b && first_27b == nullptr) { first_27b = &s; }
        if (s.family == EngineFamily::kFlash && first_flash == nullptr) { first_flash = &s; }
    }
    if (first_27b != nullptr && first_flash != nullptr) {
        base.family = EngineFamily::kNone;
        base.refusal = "the arguments point to two different models: " + first_flash->how + " is a Flash-Next file's, and " + first_27b->how +
                       " is a 27B / 35B-A3B file's.  Say which one you mean with --family 27b or --family flash";
        return base;
    }
    const Signal* one = first_27b != nullptr ? first_27b : first_flash;
    if (one != nullptr) {
        base.family = one->family;
        base.how = one->how;
    }
    return base;
}

}

std::string read_first_bytes(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) { return {}; }
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    char buffer[8] = {};
    in.read(buffer, sizeof buffer);
    return std::string(buffer, static_cast<std::size_t>(in.gcount()));
}

const char* family_name(EngineFamily family) {
    switch (family) {
        case EngineFamily::k27b: return "27b";
        case EngineFamily::kFlash: return "flash";
        case EngineFamily::kNone: break;
    }
    return "none";
}

FamilyChoice choose_family(const std::string& program, const std::vector<std::string>& args, const FirstBytesFn& first_bytes) {
    FamilyChoice out;

    EngineFamily forced = EngineFamily::kNone;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        bool has_value = false;
        std::string value;
        if (a == "--family") {
            if (i + 1 >= args.size()) {
                out.args.clear();
                out.refusal = "--family needs a value: 27b or flash";
                return out;
            }
            value = args[++i];
            has_value = true;
        } else if (starts_with(a, "--family=")) {
            value = a.substr(std::string_view("--family=").size());
            has_value = true;
        }
        if (!has_value) {
            out.args.push_back(a);
            continue;
        }
        const EngineFamily f = family_from_value(value);
        if (f == EngineFamily::kNone) {
            out.args.clear();
            out.refusal = "--family wants 27b or flash (you wrote '" + value + "')";
            return out;
        }
        if (forced != EngineFamily::kNone && forced != f) {
            out.args.clear();
            out.refusal = std::string("--family is given twice with different values (") + family_name(forced) + " and " + family_name(f) + ")";
            return out;
        }
        forced = f;
    }
    if (forced != EngineFamily::kNone) {
        out.family = forced;
        out.how = "--family";
        return out;
    }

    const std::string name = base_name(program);
    if (starts_with(name, "flash_next_gen")) {
        out.family = EngineFamily::kFlash;
        out.how = "program name";
        return out;
    }
    if (starts_with(name, "starlight-serve") || starts_with(name, "starlight_serve")) {
        out.family = EngineFamily::k27b;
        out.how = "program name";
        return out;
    }

    std::vector<Signal> signals;
    if (!out.args.empty()) {
        const std::string& first = out.args.front();
        if (first == "--print-serves" || first == "--check-serves") { signals.push_back({EngineFamily::k27b, first}); }
        if (first == "--banner") { signals.push_back({EngineFamily::kFlash, first}); }
    }
    for (const std::string& a : out.args) {
        if (a == "--gguf") {
            signals.push_back({EngineFamily::kFlash, "--gguf"});
        } else if (!a.empty() && a.front() != '-' && ends_with(a, ".starlight")) {
            signals.push_back({EngineFamily::k27b, "the file " + a});
        }
    }
    if (!signals.empty()) { return decide(std::move(out), signals); }

    if (first_bytes) {
        for (const std::string& a : out.args) {
            if (a.empty() || a.front() == '-') { continue; }
            const std::string bytes = first_bytes(a);
            if (is_artifact_tag(bytes)) {
                signals.push_back({EngineFamily::k27b, "the first bytes of " + a});
            } else if (is_gguf_tag(bytes)) {
                signals.push_back({EngineFamily::kFlash, "the first bytes of " + a});
            }
        }
    }
    if (!signals.empty()) { return decide(std::move(out), signals); }

    out.refusal = "I cannot tell which model family this start is for: --family was not given, the program's file name does not say, and the arguments name no model file I know.  "
                  "Add --family 27b (the 27B and 35B-A3B models) or --family flash (the Flash-Next models)";
    return out;
}

std::string describe_choice(const FamilyChoice& choice) {
    if (choice.family == EngineFamily::kNone) { return "{\"family\":null,\"why\":\"" + json_escape(choice.refusal) + "\"}"; }
    return std::string("{\"family\":\"") + family_name(choice.family) + "\",\"how\":\"" + json_escape(choice.how) + "\"}";
}

std::string one_program_usage(const std::string& program) {
    return "usage: " + program + " [--family 27b|flash] ARGUMENTS...\n"
           "       " + program + " --which-family ARGUMENTS...   says which family a start would use (one line of JSON; starts nothing)\n"
           "       " + program + " --version                     says what this program was built from and which families it holds\n"
           "\n"
           "This one program holds two engines and starts the one the command line is for:\n"
           "  27b    the 27B and 35B-A3B server:  " + program + " MODEL.starlight [--port N ...]      (its own help: " + program + " --family 27b --help)\n"
           "  flash  the Flash-Next program:      " + program + " --gguf SHARD1 [--serve PORT ...]  (its own usage: " + program + " --family flash)\n"
           "The family is taken from --family; else from this file's own name (starlight-serve... is 27b, flash_next_gen... is flash); else from the arguments\n"
           "(--gguf is flash, a .starlight file is 27b); else from the first bytes of a model file.  Two different answers are refused, never guessed.\n";
}

}
