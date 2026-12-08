#include "build_stamp.h"
#include "product/engine_family/engine_family.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifndef STARLIGHT_ONE_ARCH
#define STARLIGHT_ONE_ARCH "unknown"
#endif

extern "C" int starlight_serve_main(int argc, char** argv);
extern "C" int flash_next_hip_entry(int argc, char** argv);

int main(int argc, char** argv) {
    using starlight::product::EngineFamily;
    const std::string program = argc > 0 ? argv[0] : "starlight-engine";
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) { args.emplace_back(argv[i]); }

    if (!args.empty() && args.front() == "--which-family") {
        const std::vector<std::string> rest(args.begin() + 1, args.end());
        const starlight::product::FamilyChoice choice = starlight::product::choose_family(program, rest, starlight::product::read_first_bytes);
        std::cout << starlight::product::describe_choice(choice) << "\n";
        return choice.family == EngineFamily::kNone ? 2 : 0;
    }

    starlight::product::FamilyChoice choice = starlight::product::choose_family(program, args, starlight::product::read_first_bytes);
    if (choice.family == EngineFamily::kNone) {
        if (args.size() == 1 && args.front() == "--version") {
            std::printf("starlight-engine commit=%s branch=%s dirty=%d families=27b,flash backend=hip arch=%s\n", FLASH_HIP_COMMIT, FLASH_HIP_BRANCH, FLASH_HIP_DIRTY, STARLIGHT_ONE_ARCH);
            return 0;
        }
        bool wants_help = false;
        for (const std::string& a : args) { wants_help = wants_help || a == "--help" || a == "-h"; }
        if (args.empty() || wants_help) {
            std::cout << starlight::product::one_program_usage(program);
            return args.empty() ? 2 : 0;
        }
        std::cerr << program << ": " << choice.refusal << "\n";
        return 2;
    }

    if (choice.family == EngineFamily::k27b) { ::setenv("STARLIGHT_FN_KFD_PIN", "0", 1); }

    std::vector<char*> handed;
    handed.push_back(argv[0]);
    for (std::string& a : choice.args) { handed.push_back(a.data()); }
    handed.push_back(nullptr);
    const int handed_argc = static_cast<int>(handed.size()) - 1;
    return choice.family == EngineFamily::k27b ? starlight_serve_main(handed_argc, handed.data()) : flash_next_hip_entry(handed_argc, handed.data());
}
