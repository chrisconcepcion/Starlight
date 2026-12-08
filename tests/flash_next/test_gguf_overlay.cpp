#include "artifact/gguf_reader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using starlight::artifact::GgufError;
using starlight::artifact::GgufModel;
using starlight::artifact::GgufTensorInfo;

namespace {

int g_fail = 0;
#define CHECK(cond, what)                                                                    \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL  %s\n      (%s, line %d)\n", what, #cond, __LINE__);  \
            ++g_fail;                                                                        \
        } else {                                                                             \
            std::printf("ok    %s\n", what);                                                 \
        }                                                                                    \
    } while (0)

struct Buf {
    std::vector<std::uint8_t> b;
    template <class T>
    void put(T v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string& s) {
        put<std::uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

constexpr std::uint32_t kF32 = 0, kF16 = 1, kBF16 = 30;

struct T {
    std::string name;
    std::uint32_t type;
    std::uint64_t n;
    std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> f32s(std::initializer_list<float> v) {
    std::vector<std::uint8_t> o(v.size() * 4);
    std::memcpy(o.data(), v.begin(), o.size());
    return o;
}

std::filesystem::path write_gguf(const std::string& tag, const std::vector<T>& ts) {
    Buf h;
    h.put<std::uint32_t>(0x46554747u);
    h.put<std::uint32_t>(3);
    h.put<std::uint64_t>(ts.size());
    h.put<std::uint64_t>(1);
    h.str("general.alignment"); h.put<std::uint32_t>(4); h.put<std::uint32_t>(32);
    std::uint64_t off = 0;
    for (const T& t : ts) {
        h.str(t.name); h.put<std::uint32_t>(1); h.put<std::uint64_t>(t.n); h.put<std::uint32_t>(t.type); h.put<std::uint64_t>(off);
        off += (t.bytes.size() + 31) / 32 * 32;
    }
    while (h.b.size() % 32) h.b.push_back(0);
    for (const T& t : ts) {
        h.b.insert(h.b.end(), t.bytes.begin(), t.bytes.end());
        while (h.b.size() % 32) h.b.push_back(0);
    }
    const auto path = std::filesystem::temp_directory_path() / ("starlight_gguf_overlay_test_" + tag + ".gguf");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(h.b.data()), static_cast<std::streamsize>(h.b.size()));
    return path;
}

float at(const GgufTensorInfo* t, int i) {
    float v;
    std::memcpy(&v, t->data + 4 * i, 4);
    return v;
}

std::string open_with(const std::filesystem::path& model, const char* overlay, GgufModel* out) {
    if (overlay != nullptr) ::setenv("STARLIGHT_FN_GGUF_OVERLAY", overlay, 1);
    else ::unsetenv("STARLIGHT_FN_GGUF_OVERLAY");
    try {
        *out = GgufModel::open({model});
        return "";
    } catch (const GgufError& e) {
        return e.what();
    }
}

}

int main() {
    const std::vector<T> model_tensors = {
        {"a", kF32, 4, f32s({1, 2, 3, 4})},
        {"b", kF32, 4, f32s({5, 6, 7, 8})},
        {"c.weight", kF32, 8, f32s({9, 10, 11, 12, 13, 14, 15, 16})},
        {"d", kF16, 4, std::vector<std::uint8_t>(8, 0x3c)},
    };
    const auto model = write_gguf("model", model_tensors);

    GgufModel m0;
    CHECK(open_with(model, nullptr, &m0).empty(), "control: no overlay variable, the model opens");
    CHECK(m0.find("b") != nullptr && at(m0.find("b"), 0) == 5 && at(m0.find("c.weight"), 7) == 16, "control: the model's own values");

    const auto ov1 = write_gguf("ov1", {{"b", kF32, 4, f32s({-1, -2, -3, -4})}, {"c.weight", kF32, 8, f32s({90, 91, 92, 93, 94, 95, 96, 97})}});
    GgufModel m1;
    CHECK(open_with(model, ov1.c_str(), &m1).empty(), "an overlay of two tensors of the same type / shape opens");
    CHECK(at(m1.find("b"), 0) == -1 && at(m1.find("b"), 3) == -4, "  ... tensor b carries the overlay's values");
    CHECK(at(m1.find("c.weight"), 0) == 90 && at(m1.find("c.weight"), 7) == 97, "  ... tensor c.weight carries the overlay's values");
    CHECK(at(m1.find("a"), 0) == 1 && at(m1.find("a"), 3) == 4, "  ... tensor a, not in the overlay, is the model's own");
    CHECK(m1.find("b")->nbytes == 16 && m1.find("b")->dims == m0.find("b")->dims && m1.find("b")->type_id == m0.find("b")->type_id, "  ... type, shape and byte count are the model's");
    CHECK(m1.shard_count() == 1 && m1.tensors().size() == 4, "  ... the overlay is no shard and adds no tensor (the engine's shard_count() == 1 checks keep holding)");

    GgufModel mx;
    const auto ov_shape = write_gguf("ov_shape", {{"b", kF32, 8, f32s({1, 2, 3, 4, 5, 6, 7, 8})}});
    std::string e = open_with(model, ov_shape.c_str(), &mx);
    CHECK(!e.empty() && e.find("differs") != std::string::npos && e.find("'b'") != std::string::npos, "a tensor of another shape / byte count is refused, the message names it");
    const auto ov_type = write_gguf("ov_type", {{"d", kBF16, 4, std::vector<std::uint8_t>(8, 0x3f)}});
    e = open_with(model, ov_type.c_str(), &mx);
    CHECK(!e.empty() && e.find("differs") != std::string::npos && e.find("'d'") != std::string::npos, "a tensor of another type with the same shape and byte count (F16 against BF16) is refused");
    const auto ov_name = write_gguf("ov_name", {{"b", kF32, 4, f32s({0, 0, 0, 0})}, {"not_in_model", kF32, 4, f32s({0, 0, 0, 0})}});
    e = open_with(model, ov_name.c_str(), &mx);
    CHECK(!e.empty() && e.find("not in the model file") != std::string::npos && e.find("not_in_model") != std::string::npos, "a tensor the model does not have is refused (a valid first tensor does not save the file)");
    e = open_with(model, "/nonexistent/overlay.gguf", &mx);
    CHECK(!e.empty(), "an overlay file that cannot be opened fails the open");

    GgufModel m2;
    CHECK(open_with(model, nullptr, &m2).empty() && at(m2.find("b"), 0) == 5, "after the refusals the model opens clean without the variable");
    GgufModel m3;
    CHECK(open_with(model, ov1.c_str(), &m3).empty() && at(m3.find("b"), 0) == -1, "after the refusals the same overlay still applies");

    ::unsetenv("STARLIGHT_FN_GGUF_OVERLAY");
    std::printf("%s\n", g_fail == 0 ? "ALL OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
