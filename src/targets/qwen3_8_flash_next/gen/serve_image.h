#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace starlight::flash_next::serve {

struct ImageEmb {
    int n = 0, nx = 0, ny = 0, n_embd = 0;
    std::vector<float> rows;
    double encode_ms = 0;
    std::uint64_t key = 0;
};

using ImageEncoder = std::function<bool(const std::string& bytes, std::shared_ptr<const ImageEmb>& out, std::string& err)>;

inline constexpr const char* kVisionStart = "<|vision_start|>";
inline constexpr const char* kVisionEnd = "<|vision_end|>";
inline constexpr const char* kImagePad = "<|image_pad|>";

}
