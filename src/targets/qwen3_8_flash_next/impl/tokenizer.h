#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/gguf_reader.h"

namespace starlight::flash_next {

class FlashTokenizer {
public:
    explicit FlashTokenizer(const artifact::GgufModel& gguf);
    ~FlashTokenizer();
    FlashTokenizer(const FlashTokenizer&) = delete;
    FlashTokenizer& operator=(const FlashTokenizer&) = delete;

    std::vector<int> encode(std::string_view text) const;
    std::string decode_token(int id) const;
    std::string decode(std::span<const int> ids) const;

    int eos_id() const { return eos_; }
    const std::vector<int>& stop_ids() const { return stop_; }
    bool valid(int id) const;
    int domain() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int eos_ = -1;
    std::vector<int> stop_;
};

}
