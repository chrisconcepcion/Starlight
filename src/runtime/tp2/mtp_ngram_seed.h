#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/tp2/mtp_ngram_mod.h"

namespace starlight::runtime::tp2 {

inline std::size_t load_ngram_seed(MtpNgramMod& pool, const std::string& path,
                                   std::size_t vocab_domain) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("ngram seed: cannot open file '" + path + "'");
    }

    f.seekg(0, std::ios::end);
    const std::uint64_t size = static_cast<std::uint64_t>(f.tellg());
    if (size % 4 != 0) {
        throw std::runtime_error("ngram seed: file size " + std::to_string(size) +
                                 " is not a multiple of 4 bytes (" + path + ")");
    }
    const std::uint64_t num_tokens = size / 4;
    if (num_tokens == 0) {
        throw std::runtime_error("ngram seed: empty stream (" + path + ")");
    }

    const std::size_t n = pool.get_n();
    if (num_tokens < static_cast<std::uint64_t>(n) + 1) {
        throw std::runtime_error("ngram seed: stream has " + std::to_string(num_tokens) +
                                 " tokens but needs >= " + std::to_string(n + 1) +
                                 " (" + path + ")");
    }

    const std::uint64_t cap = static_cast<std::uint64_t>(pool.size()) + n;
    std::uint64_t start = 0;
    if (num_tokens > cap) { start = num_tokens - cap; }
    const std::uint64_t window_len = num_tokens - start;

    std::vector<std::uint32_t> raw(window_len);
    f.seekg(static_cast<std::streamoff>(start * 4), std::ios::beg);
    f.read(reinterpret_cast<char*>(raw.data()),
           static_cast<std::streamsize>(window_len * 4));
    if (static_cast<std::uint64_t>(f.gcount()) != window_len * 4) {
        throw std::runtime_error("ngram seed: short read (" + path + ")");
    }

    for (std::uint64_t i = 0; i < window_len; ++i) {
        if (raw[i] >= vocab_domain) {
            throw std::runtime_error("ngram seed: token id " + std::to_string(raw[i]) +
                                     " at offset " + std::to_string(start + i) +
                                     " >= vocab_domain " + std::to_string(vocab_domain) +
                                     " (" + path + ")");
        }
    }

    std::vector<MtpNgramMod::entry_t> w(window_len);
    for (std::uint64_t i = 0; i < window_len; ++i) {
        w[i] = static_cast<MtpNgramMod::entry_t>(raw[i]);
    }
    for (std::uint64_t i = n; i < window_len; ++i) {
        pool.add(&w[i - n]);
    }

    return static_cast<std::size_t>(window_len);
}

}
