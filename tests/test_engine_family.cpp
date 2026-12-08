#include "product/engine_family/engine_family.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using starlight::product::EngineFamily;
using starlight::product::FamilyChoice;
using starlight::product::choose_family;
using starlight::product::describe_choice;
using starlight::product::family_name;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

std::string tag(const char* six, int version) { return std::string(six, 6) + std::string(1, '\0') + std::string(1, static_cast<char>(version)); }

const std::string kNew = tag("STARLT", 2);
const std::string kOld2 = std::string("\x4E\x49\x4E\x46\x45\x52", 6) + std::string(1, '\0') + std::string(1, '\x02');
const std::string kOld1 = std::string("\x4E\x49\x4E\x46\x45\x52", 6) + std::string(1, '\0') + std::string(1, '\x01');

FamilyChoice pick(const std::string& program, const std::vector<std::string>& args, const std::map<std::string, std::string>& files = {}) {
    return choose_family(program, args, [&files](const std::string& path) {
        const auto it = files.find(path);
        return it == files.end() ? std::string() : it->second;
    });
}

void expect(const FamilyChoice& c, EngineFamily family, const std::string& how, const std::string& what) {
    check(c.family == family, what + ": family is " + family_name(c.family) + ", wanted " + family_name(family) + (c.refusal.empty() ? "" : " (" + c.refusal + ")"));
    if (family != EngineFamily::kNone) { check(c.how == how, what + ": answered by '" + c.how + "', wanted '" + how + "'"); }
}

}

int main() {
    const std::string one = "/home/u/artifacts_bin/starlight_engine_nv_cuda120a_abcdef0123456789.bin";

    const std::vector<std::string> flash_start = {"--gguf", "/m/flash-turbo.gguf", "--drafter", "mtp", "--spec", "3", "--serve", "8080", "--host", "127.0.0.1",
                                                  "--model-id", "flash", "--max-ctx", "98304", "--device", "0"};
    const std::vector<std::string> dense_start = {"/m/IQ-A.starlight", "--host", "127.0.0.1", "--port", "8080", "--tp", "2"};
    expect(pick(one, flash_start), EngineFamily::kFlash, "--gguf", "the Flash start on the neutral program name");
    expect(pick(one, dense_start), EngineFamily::k27b, "the file /m/IQ-A.starlight", "the 27B start on the neutral program name");
    check(pick(one, flash_start).args == flash_start, "the Flash start's arguments are handed over unchanged");
    check(pick(one, dense_start).args == dense_start, "the 27B start's arguments are handed over unchanged");

    {
        std::vector<std::string> with = {"--family", "flash", "--serve", "8080", "--device", "0"};
        const FamilyChoice c = pick(one, with);
        expect(c, EngineFamily::kFlash, "--family", "--family flash");
        check((c.args == std::vector<std::string>{"--serve", "8080", "--device", "0"}), "--family flash is taken out of the arguments");
    }
    {
        const FamilyChoice c = pick(one, {"model.bin", "--family=27b", "--port", "9"});
        expect(c, EngineFamily::k27b, "--family", "--family=27b");
        check((c.args == std::vector<std::string>{"model.bin", "--port", "9"}), "--family=27b is taken out of the middle of the arguments and the order of the rest is kept");
    }
    expect(pick("/x/starlight-serve", {"--family", "flash"}), EngineFamily::kFlash, "--family", "--family overrides the program name");
    expect(pick(one, {"--family", "flash", "/m/a.starlight"}), EngineFamily::kFlash, "--family", "--family overrides a .starlight file");
    expect(pick(one, {"--family", "27b", "--gguf", "/m/f.gguf"}), EngineFamily::k27b, "--family", "--family overrides --gguf");
    expect(pick(one, {"--family", "flash", "--family=flash", "--help"}), EngineFamily::kFlash, "--family", "the same family twice is fine");
    expect(pick(one, {"--family", "flash", "--family", "27b"}), EngineFamily::kNone, "", "two different --family values");
    expect(pick(one, {"--family", "dense"}), EngineFamily::kNone, "", "an unknown --family value");
    expect(pick(one, {"--family"}), EngineFamily::kNone, "", "--family without a value");
    check(pick(one, {"--family", "dense"}).refusal.find("27b or flash") != std::string::npos, "the unknown-value refusal names the two values");

    expect(pick("/home/u/artifacts_bin/starlight_serve_nv_cuda120a_abc_0123456789abcdef.bin", {"--help"}), EngineFamily::k27b, "program name", "starlight_serve_... is 27b");
    expect(pick("starlight-serve", {}), EngineFamily::k27b, "program name", "starlight-serve with no arguments is 27b (its own usage)");
    expect(pick("/x/flash_next_gen_nv_cuda120a_star3_0123456789abcdef.bin", {"--gguf", "f"}), EngineFamily::kFlash, "program name", "flash_next_gen_... is flash");
    expect(pick("./flash_next_gen_nv", {}), EngineFamily::kFlash, "program name", "flash_next_gen_nv with no arguments is flash (its own usage)");
    expect(pick("/x/starlight-serve", {"--gguf", "/m/f.gguf"}), EngineFamily::k27b, "program name", "the old 27B name never reaches Flash by its arguments");
    expect(pick("/x/flash_next_gen_nv", {"/m/a.starlight"}), EngineFamily::kFlash, "program name", "the old Flash name never reaches the 27B engine by its arguments");

    expect(pick(one, {"--print-serves"}), EngineFamily::k27b, "--print-serves", "--print-serves");
    expect(pick(one, {"--check-serves", "/m/IQ-A.starlight", "--tp", "2"}), EngineFamily::k27b, "--check-serves", "--check-serves MODEL options");
    expect(pick(one, {"--banner"}), EngineFamily::kFlash, "--banner", "--banner");
    expect(pick(one, {"/m/a.starlight", "--gguf", "/m/f.gguf"}), EngineFamily::kNone, "", "a .starlight file and --gguf together are refused");
    check(pick(one, {"/m/a.starlight", "--gguf", "/m/f.gguf"}).refusal.find("--family 27b or --family flash") != std::string::npos, "the two-models refusal says how to choose");
    expect(pick(one, {"--gguf"}), EngineFamily::kFlash, "--gguf", "--gguf (its own main reports the missing value)");

    const std::map<std::string, std::string> files = {
        {"/m/new.bin", kNew}, {"/m/old2.bin", kOld2}, {"/m/old1.bin", kOld1}, {"/m/flash.bin", "GGUF\x03\x00\x00\x00"}, {"/m/junk.bin", "not a model"}, {"/m/short.bin", "STAR"}};
    expect(pick(one, {"/m/new.bin", "--port", "8080"}, files), EngineFamily::k27b, "the first bytes of /m/new.bin", "an artifact with the tag since the rename");
    expect(pick(one, {"/m/old2.bin"}, files), EngineFamily::k27b, "the first bytes of /m/old2.bin", "an artifact baked before the rename (version 2)");
    expect(pick(one, {"/m/old1.bin"}, files), EngineFamily::k27b, "the first bytes of /m/old1.bin", "a version 1 artifact is still the 27B engine's file (it says migrate)");
    expect(pick(one, {"/m/flash.bin", "--serve", "8080"}, files), EngineFamily::kFlash, "the first bytes of /m/flash.bin", "a GGUF file");
    expect(pick(one, {"/m/junk.bin"}, files), EngineFamily::kNone, "", "a file that is neither");
    expect(pick(one, {"/m/short.bin"}, files), EngineFamily::kNone, "", "a file shorter than the tag");
    expect(pick(one, {"/m/new.bin", "/m/flash.bin"}, files), EngineFamily::kNone, "", "two files of two families are refused");
    expect(pick(one, {"8080", "--host", "127.0.0.1"}, files), EngineFamily::kNone, "", "arguments that name no model");

    {
        const FamilyChoice c = pick(one, {});
        expect(c, EngineFamily::kNone, "", "no arguments on the neutral name");
        check(c.refusal.find("--family 27b") != std::string::npos && c.refusal.find("--family flash") != std::string::npos, "the refusal says how to choose");
    }

    check(describe_choice(pick(one, flash_start)) == "{\"family\":\"flash\",\"how\":\"--gguf\"}", "describe_choice for a Flash start: " + describe_choice(pick(one, flash_start)));
    check(describe_choice(pick(one, {"--family", "dense"})).rfind("{\"family\":null,\"why\":\"--family wants 27b or flash (you wrote 'dense')\"}", 0) == 0,
          "describe_choice for a refusal: " + describe_choice(pick(one, {"--family", "dense"})));
    {
        FamilyChoice q;
        q.refusal = "a \"quoted\" word and a back\\slash";
        check(describe_choice(q) == "{\"family\":null,\"why\":\"a \\\"quoted\\\" word and a back\\\\slash\"}", "describe_choice escapes quotes and back slashes: " + describe_choice(q));
    }
    {
        const std::string u = starlight::product::one_program_usage("starlight-engine");
        check(u.find("27b") != std::string::npos && u.find("flash") != std::string::npos && u.find("--which-family") != std::string::npos, "the usage names both families and --which-family");
    }

    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("engine_family_test_" + std::to_string(::getpid()));
        std::filesystem::create_directories(dir);
        const std::filesystem::path f = dir / "m.gguf";
        {
            std::ofstream out(f, std::ios::binary);
            out << "GGUF" << std::string(100, 'x');
        }
        check(starlight::product::read_first_bytes(f.string()) == "GGUFxxxx", "read_first_bytes returns the first 8 bytes of a file");
        check(starlight::product::read_first_bytes((dir / "missing").string()).empty(), "read_first_bytes of a missing path is empty");
        check(starlight::product::read_first_bytes(dir.string()).empty(), "read_first_bytes of a folder is empty");
        const FamilyChoice c = choose_family(one, {f.string(), "--serve", "8080"}, starlight::product::read_first_bytes);
        expect(c, EngineFamily::kFlash, "the first bytes of " + f.string(), "a real GGUF file through the real reader");
        std::filesystem::remove_all(dir);
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("engine family: all checks passed\n");
    return 0;
}
