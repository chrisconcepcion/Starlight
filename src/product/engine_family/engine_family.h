#pragma once

#include <functional>
#include <string>
#include <vector>

namespace starlight::product {

enum class EngineFamily { kNone, k27b, kFlash };

struct FamilyChoice {
    EngineFamily family = EngineFamily::kNone;
    std::string how;
    std::vector<std::string> args;
    std::string refusal;
};

using FirstBytesFn = std::function<std::string(const std::string& path)>;

[[nodiscard]] std::string read_first_bytes(const std::string& path);

[[nodiscard]] FamilyChoice choose_family(const std::string& program, const std::vector<std::string>& args, const FirstBytesFn& first_bytes);

[[nodiscard]] const char* family_name(EngineFamily family);

[[nodiscard]] std::string describe_choice(const FamilyChoice& choice);

[[nodiscard]] std::string one_program_usage(const std::string& program);

}
