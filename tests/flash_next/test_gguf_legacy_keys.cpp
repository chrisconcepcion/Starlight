#include "artifact/gguf_reader.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using starlight::artifact::GgufModel;
using starlight::artifact::GgufTensorInfo;
using starlight::artifact::GgufValue;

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

constexpr std::uint32_t kU32 = 4, kU64 = 10, kI64 = 11, kArray = 9;

void kv_u32(Buf& h, const std::string& k, std::uint32_t v) { h.str(k); h.put<std::uint32_t>(kU32); h.put<std::uint32_t>(v); }
void kv_arr_u32(Buf& h, const std::string& k, const std::vector<std::uint32_t>& v) {
    h.str(k); h.put<std::uint32_t>(kArray); h.put<std::uint32_t>(kU32); h.put<std::uint64_t>(v.size());
    for (auto x : v) h.put<std::uint32_t>(x);
}
void kv_arr_i64(Buf& h, const std::string& k, const std::vector<std::int64_t>& v) {
    h.str(k); h.put<std::uint32_t>(kArray); h.put<std::uint32_t>(kI64); h.put<std::uint64_t>(v.size());
    for (auto x : v) h.put<std::int64_t>(x);
}
void tensor_f32(Buf& h, const std::string& name, std::uint64_t n, std::uint64_t offset) {
    h.str(name); h.put<std::uint32_t>(1); h.put<std::uint64_t>(n); h.put<std::uint32_t>(0 ); h.put<std::uint64_t>(offset);
}

std::filesystem::path write_legacy_gguf() {
    Buf h;
    h.put<std::uint32_t>(0x46554747u);
    h.put<std::uint32_t>(3);
    h.put<std::uint64_t>(2);
    h.put<std::uint64_t>(7);
    kv_u32(h, "general.alignment", 32);
    kv_arr_u32(h, "ninfer.vocab.old_ids", {7, 8, 9});
    kv_arr_i64(h, "ninfer.ple.seg_rows", {0, 1000});
    kv_u32(h, "starlight.only.new", 5);
    kv_u32(h, "starlight.both", 1);
    kv_u32(h, "ninfer.both", 2);
    kv_u32(h, "ninfer.only.old", 3);
    tensor_f32(h, "ninfer.ablate_r", 4, 0);
    tensor_f32(h, "starlight.newonly", 4, 16);
    while (h.b.size() % 32) h.b.push_back(0);
    const float data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const auto* d = reinterpret_cast<const std::uint8_t*>(data);
    h.b.insert(h.b.end(), d, d + sizeof data);
    const auto path = std::filesystem::temp_directory_path() / "starlight_gguf_legacy_keys_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(h.b.data()), static_cast<std::streamsize>(h.b.size()));
    return path;
}

}

int main() {
    const auto path = write_legacy_gguf();
    const GgufModel m = GgufModel::open({path});

    CHECK(m.meta("ninfer.vocab.old_ids") != nullptr, "control: the old-prefix key is found by its own name");
    CHECK(m.find("ninfer.ablate_r") != nullptr, "control: the old-prefix tensor is found by its own name");

    const GgufValue* ids = m.meta("starlight.vocab.old_ids");
    CHECK(ids != nullptr, "starlight.vocab.old_ids is answered from ninfer.vocab.old_ids");
    CHECK(ids != nullptr && ids->is_array() && ids->au.size() == 3 && ids->au[0] == 7 && ids->au[2] == 9, "  ... with the file's own values");
    const GgufValue* seg = m.meta("starlight.ple.seg_rows");
    CHECK(seg != nullptr && seg->is_array() && seg->au.size() == 2 && seg->au[1] == 1000, "starlight.ple.seg_rows is answered from ninfer.ple.seg_rows");
    CHECK(m.meta_u64("starlight.only.old", 99) == 3, "meta_u64 goes through the same lookup");
    const GgufTensorInfo* t = m.find("starlight.ablate_r");
    CHECK(t != nullptr && t == m.find("ninfer.ablate_r"), "tensor starlight.ablate_r is the file's ninfer.ablate_r");
    if (t != nullptr && t->data != nullptr) {
        float v[4];
        std::memcpy(v, t->data, sizeof v);
        CHECK(v[0] == 1.0f && v[3] == 4.0f, "  ... and it carries the file's floats");
    } else {
        CHECK(false, "  ... and it carries the file's floats");
    }

    CHECK(m.meta("starlight.only.new") != nullptr && m.meta("starlight.only.new")->u == 5, "a key that exists only under the new prefix is found");
    CHECK(m.meta("ninfer.only.new") == nullptr, "nothing answers the other way round (ninfer.* never falls to starlight.*)");
    CHECK(m.meta("starlight.both") != nullptr && m.meta("starlight.both")->u == 1, "both prefixes present: the new one wins");
    CHECK(m.meta("ninfer.both") != nullptr && m.meta("ninfer.both")->u == 2, "  ... and the old name still reads the old value");
    CHECK(m.meta("starlight.absent") == nullptr, "a key under neither prefix stays absent");
    CHECK(m.find("starlight.newonly") != nullptr && m.find("ninfer.newonly") == nullptr, "a tensor that exists only under the new prefix is found, not the reverse");
    CHECK(m.find("blk.0.attn_q.weight") == nullptr && m.meta("general.name") == nullptr, "names without the prefix are not touched");

    std::filesystem::remove(path);
    std::printf(g_fail == 0 ? "ALL GREEN\n" : "RED: %d check(s) failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
