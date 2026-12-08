#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "chat_template.h"
#include "nlohmann/json.hpp"
#include "tool_calls.h"

using json = nlohmann::ordered_json;
namespace chat = starlight::flash_next::chat;
namespace tools = starlight::flash_next::tools;

static std::string show(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '\n') o += "\\n";
        else if (c < 0x20 || c >= 0x80) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            o += b;
        } else o += static_cast<char>(c);
    }
    return o;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: chat_template_test GOLDEN.json\n");
        return 2;
    }
    std::ifstream f(argv[1]);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    const json cases = json::parse(f);
    int bad = 0;
    int skipped = 0;
    for (const auto& c : cases) {
        if (c.value("http_only", false)) {
            ++skipped;
            continue;
        }
        std::vector<chat::Msg> msgs;
        for (const auto& m : c["msgs"]) {
            chat::Msg cm{m["role"].get<std::string>(), m["content"].get<std::string>(), m["reasoning"].get<std::string>(), {}};
            if (m.contains("tool_calls"))
                for (const auto& tc : m["tool_calls"]) cm.tool_calls.push_back({tc["name"].get<std::string>(), tools::tool_args(tc["arguments"], tc["name"].get<std::string>())});
            msgs.push_back(std::move(cm));
        }
        std::vector<std::string> tool_lines;
        if (c.contains("tools"))
            for (const auto& t : c["tools"]) tool_lines.push_back(tools::py_dumps(t));
        const std::string name = c["name"].get<std::string>();
        std::string got, err;
        try {
            got = chat::render(msgs, tool_lines, c["thinking"].get<bool>(), c["effort"].get<std::string>(), c["preserve"].get<bool>());
        } catch (const std::invalid_argument& e) {
            err = e.what();
            got = "<raised>";
        }
        if (c.contains("error")) {
            if (err != c["error"].get<std::string>()) {
                ++bad;
                std::printf("FAIL  %s\n   template raises: %s\n   renderer:        %s\n", name.c_str(), show(c["error"].get<std::string>()).c_str(), err.empty() ? ("rendered " + show(got)).c_str() : show(err).c_str());
            } else std::printf("ok    %s (raises)\n", name.c_str());
        } else {
            const std::string want = c["expect"].get<std::string>();
            if (!err.empty() || got != want) {
                ++bad;
                std::printf("FAIL  %s\n   template: %s\n   renderer: %s\n", name.c_str(), show(want).c_str(), err.empty() ? show(got).c_str() : ("raised " + show(err)).c_str());
            } else std::printf("ok    %s\n", name.c_str());
        }
    }
    if (bad) std::printf("FAILED (%d of %zu)\n", bad, cases.size() - static_cast<std::size_t>(skipped));
    else std::printf("OK (%zu cases)\n", cases.size() - static_cast<std::size_t>(skipped));
    return bad ? 1 : 0;
}
