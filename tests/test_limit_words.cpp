#include "runtime/tp2/limit_words.h"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;

static long long checks = 0;
static int failures     = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        ++checks;                                \
        if (!(cond)) {                           \
            ++failures;                          \
            std::printf("FAIL " __VA_ARGS__);    \
            std::printf("\n");                   \
        }                                        \
    } while (0)

namespace {

bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

bool plain(const std::string& s) {
    if (s.rfind("[JOIN] ", 0) != 0) { return false; }
    for (const char c : s) {
        if (c == '\n' || c == '\r' || c == '\t') { return false; }
        if (static_cast<unsigned char>(c) > 126 || static_cast<unsigned char>(c) < 32) { return false; }
        if (std::isdigit(static_cast<unsigned char>(c))) { return false; }
    }
    for (const char* jargon : {"STARLIGHT", "step ", "S2", "matrix", "lane=", "mtp_", "kvarn_", "%"}) {
        if (has(s, jargon)) { return false; }
    }
    return !s.empty() && s.back() != '.' && s.back() != ' ';
}

void test_words() {
    std::vector<std::string> lines;
    const std::string rep = limit_repair_whole_line();
    lines.push_back(rep);
    CHECK(has(rep, "keep its chat's saved point before the note the Launcher adds after a repair") && has(rep, "on the KVarN cache this speed cannot") && has(rep, "can be read again from its first word"), "B14 a request that asks for a cut the KVarN cache cannot keep says what it costs: the next ask can be read again from its first word");
    for (const std::string& l : lines) {
        if (has(l, "STARLIGHT")) { continue; }
        CHECK(plain(l), "A1 plain words: %s", l.c_str());
    }
    CHECK(!lines.empty(), "A2 the line is checked");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string squash(const std::string& s) {
    std::string out;
    bool sp = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { sp = true; continue; }
        if (sp && !out.empty()) { out.push_back(' '); }
        sp = false;
        out.push_back(c);
    }
    return out;
}

void test_engine_prints(const std::string& model_path, const std::string& backend_path) {
    const std::string m = squash(read_file(model_path)), b = squash(read_file(backend_path));
    CHECK(!m.empty() && !b.empty(), "C0 the sources can be read");
    if (m.empty() || b.empty()) { return; }
    const std::size_t npos = std::string::npos;
    CHECK(m.find("if (hooks_.say && repair_cut_is_dropped(planner_.kvarn_keeps_whole, facts.stable_prefix_tokens, facts.ids.size())) { hooks_.say(limit_repair_whole_line()); }") != npos, "C7 a request that names a cut on a start that keeps the whole prompt says so, once (the model's plan_base runs once per request)");
    CHECK(m.find("return kvarn_keeps_whole && stable_prefix_tokens.has_value() && *stable_prefix_tokens > 0 && *stable_prefix_tokens < prompt_tokens;") != npos, "C8 ... and only a start that keeps the whole prompt, only a request whose cut lies inside its prompt");
    CHECK(b.find("if (rank == 0) { // order 28 \"the loud words\": once per chat (the other rank says the same) std::fprintf(stderr, \"[host-kv] park skipped: %s\\n\", starlight::runtime::tp2::host_kv_capture_refused_text()); }") != npos, "C9 the chat that is not kept in the RAM copy says so once, not once per rank, with no rank number");
}

}

int main(int argc, char** argv) {
    std::string model, backend;
    if (argc >= 3) {
        model   = argv[1];
        backend = argv[2];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        model   = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_qwen_model.h";
        backend = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp2_backend.cpp";
#else
        std::printf("FAIL no source path: give tp_qwen_model.h and tp2_backend.cpp as arguments\n");
        return 1;
#endif
    }
    test_words();
    test_engine_prints(model, backend);
    std::printf("limit_words: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
