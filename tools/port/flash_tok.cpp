#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "tokenizer.h"

int main(int argc, char** argv) {
    std::string gguf;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
    }
    if (gguf.empty()) {
        std::fprintf(stderr, "usage: flash_tok --gguf FILE < lines-of-json-strings\n");
        return 2;
    }
    auto model = starlight::artifact::GgufModel::open_split(std::filesystem::path(gguf));
    starlight::flash_next::FlashTokenizer tok(model);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string text;
        try {
            text = nlohmann::json::parse(line).get<std::string>();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "flash_tok: bad input line: %s\n", e.what());
            return 3;
        }
        const auto ids = tok.encode(text);
        for (std::size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
    }
    return 0;
}
