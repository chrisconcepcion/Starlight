#include "artifact/gguf_reader.h"
#include "ops/kernel/ggml_quant_ref.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifndef STARLIGHT_SOURCE_DIR
#error "this test needs STARLIGHT_SOURCE_DIR (starlight_add_test(... NEEDS_SOURCE_DIR))"
#endif

namespace {

namespace fs = std::filesystem;
namespace gr = starlight::ggml_ref;
using starlight::artifact::GgufError;
using starlight::artifact::GgufModel;
using starlight::artifact::GgufOpenOptions;
using starlight::artifact::GgufValueType;
using Json = nlohmann::json;

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

std::vector<std::uint8_t> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void spit(const fs::path& p, const std::vector<std::uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

Json read_json(const fs::path& p) {
    const auto b = slurp(p);
    return Json::parse(std::string(b.begin(), b.end()));
}

fs::path data_dir() { return fs::path(STARLIGHT_SOURCE_DIR) / "tests" / "data"; }

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("starlight_gguf_test_" + std::to_string(::getpid()));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

void expect_error(const std::string& label, const std::function<void()>& fn, const std::string& needle) {
    try {
        fn();
        check(false, label + ": expected GgufError containing '" + needle + "' but nothing was thrown");
    } catch (const GgufError& e) {
        const bool hit = std::string(e.what()).find(needle) != std::string::npos;
        check(hit, label + ": GgufError message '" + e.what() + "' does not contain '" + needle + "'");
    } catch (const std::exception& e) {
        check(false, label + ": wrong exception type: " + e.what());
    }
}

void test_half_exhaustive() {
#if defined(__FLT16_MAX__)
    int bad = 0;
    for (std::uint32_t h = 0; h < 65536; ++h) {
        const std::uint16_t hh = static_cast<std::uint16_t>(h);
        _Float16 x;
        std::memcpy(&x, &hh, sizeof x);
        const float expect = static_cast<float>(x);
        const float got = gr::fp16_to_fp32(hh);
        if (expect != expect && got != got) continue;
        std::uint32_t a, b;
        std::memcpy(&a, &expect, 4);
        std::memcpy(&b, &got, 4);
        bad += a != b;
    }
    check(bad == 0, "fp16_to_fp32 differs from _Float16 on " + std::to_string(bad) + " of 65536 patterns");
#else
    std::cout << "note: no _Float16 on this compiler; exhaustive half check skipped (goldens still cover F16/Q-scales)\n";
#endif
}

void test_type_table() {
    const char* names[] = {"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "Q2_0"};
    for (const char* n : names) {
        const gr::TypeInfo* t = gr::find_type(std::string(n));
        check(t != nullptr, std::string("type table lacks ") + n);
        if (t != nullptr) {
            check(gr::find_type(t->id) == t, std::string("id lookup disagrees for ") + n);
            check(gr::block_decoder(t->id) != nullptr, std::string("no decoder for ") + n);
        }
    }
    check(gr::find_type(99) == nullptr && gr::block_decoder(99) == nullptr, "type 99 must be unknown");
    check(gr::find_type(42) != nullptr && std::string(gr::find_type(42)->name) == "Q2_0", "type 42 must be Q2_0 (GSQ)");
}

std::vector<float> to_floats(const std::vector<std::uint8_t>& b) {
    std::vector<float> f(b.size() / 4);
    std::memcpy(f.data(), b.data(), f.size() * 4);
    return f;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b, std::string* first_diff) {
    if (a.size() != b.size()) {
        *first_diff = "size " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) {
            std::ostringstream o;
            o << "element " << i << ": got " << a[i] << " expected " << b[i];
            *first_diff = o.str();
            return false;
        }
    }
    return true;
}

void test_goldens() {
    const fs::path dir = data_dir() / "flash_next";
    const Json man = read_json(dir / "MANIFEST.json");
    check(man["samples"].size() == 14, "expected 14 golden samples, found " + std::to_string(man["samples"].size()));
    for (const Json& s : man["samples"]) {
        const std::string label = s["label"];
        const gr::TypeInfo* ti = gr::find_type(s["type"].get<std::string>());
        check(ti != nullptr, label + ": unknown type " + s["type"].get<std::string>());
        if (ti == nullptr) continue;
        const auto blocks = slurp(dir / (label + ".blocks"));
        const std::vector<float> gold = to_floats(slurp(dir / (label + ".f32")));
        check(blocks.size() == gr::bytes_for_elements(ti->id, gold.size()), label + ": block bytes != bytes_for_elements");
        std::vector<float> got(gold.size());
        gr::dequantize(ti->id, blocks.data(), gold.size(), got.data());
        std::string diff;
        check(bit_equal(got, gold, &diff), label + ": " + diff);
    }
}

void test_reader() {
    const fs::path fix = data_dir() / "flash_next_gguf";
    const Json exp = read_json(fix / "tiny.json");
    GgufModel m = GgufModel::open_split(fix / exp["shards"][0].get<std::string>());

    check(m.shard_count() == 2, "shard_count");
    check(m.version() == 3, "version");
    check(m.alignment(0) == 32 && m.alignment(1) == 32, "alignment");
    check(m.data_start(0) % 32 == 0 && m.data_start(1) % 32 == 0, "data_start alignment");
    check(m.file_bytes(0) > m.data_start(0), "file_bytes(0)");
    check(m.tensors().size() == 14, "tensor count");

    const auto* arch = m.meta("general.architecture");
    check(arch != nullptr && arch->type == GgufValueType::String && arch->s == "qwen4exp", "general.architecture");
    check(m.meta_str("general.architecture") == "qwen4exp" && m.meta_str("nope", "dflt") == "dflt", "meta_str");
    check(m.meta_u64("split.count", 0) == 2 && m.meta_u64("nope", 7) == 7 && m.meta_u64("general.architecture", 9) == 9, "meta_u64");
    const auto* u64a = m.meta("test.u64_array");
    check(u64a != nullptr && u64a->is_array() && u64a->elem_type == GgufValueType::U64 && u64a->au.size() == 3 &&
              u64a->au[0] == 0xFFFFFFFFFFFFFFFFull && u64a->au[1] == 0x9E3779B97F4A7C15ull && u64a->au[2] == 7ull,
          "64-bit unsigned array must be exact above 2^53");
    const auto* i8a = m.meta("test.i8_array");
    check(i8a != nullptr && i8a->au.size() == 3 && static_cast<std::int64_t>(i8a->au[0]) == -1 &&
              static_cast<std::int64_t>(i8a->au[1]) == -128 && static_cast<std::int64_t>(i8a->au[2]) == 127,
          "signed int8 array must be sign-extended");
    check(m.meta("test.i32") != nullptr && m.meta("test.i32")->i() == -5, "test.i32");
    check(m.meta("test.i64") != nullptr && m.meta("test.i64")->i() == -(std::int64_t{1} << 62), "test.i64");
    check(m.meta("test.f32") != nullptr && m.meta("test.f32")->f == 0.5, "test.f32");
    check(m.meta("test.f64") != nullptr && m.meta("test.f64")->f == -2.25, "test.f64");
    check(m.meta("test.bool") != nullptr && m.meta("test.bool")->u == 1, "test.bool");
    const auto* strs = m.meta("test.strings");
    check(strs != nullptr && strs->as.size() == 3 && strs->as[0] == "a" && strs->as[1] == "bb" && strs->as[2] == "h\xc3\xa9llo", "UTF-8 string array");
    const auto* fa = m.meta("test.f32_array");
    check(fa != nullptr && fa->af.size() == 2 && fa->af[0] == 1.5 && fa->af[1] == -2.5, "float array");
    const auto* nested = m.meta("test.nested");
    check(nested != nullptr && nested->is_array() && nested->array_size == 2 && nested->au.empty() && nested->as.empty(), "array of arrays is skipped but counted");
    check(m.meta("does.not.exist") == nullptr, "absent key");
    check(!m.meta_keys().empty() && m.meta_keys().front() == "general.alignment", "meta key order");

    const fs::path samples = data_dir() / "flash_next";
    const Json man = read_json(samples / "MANIFEST.json");
    for (const Json& e : exp["tensors"]) {
        const std::string name = e["name"];
        const auto* t = m.find(name);
        check(t != nullptr, name + ": not found");
        if (t == nullptr) continue;
        check(t->type_id == e["type_id"].get<std::uint32_t>() && t->type_name == e["type"].get<std::string>(), name + ": type");
        check(t->dims.size() == 2 && t->dims[0] == e["dims"][0].get<std::uint64_t>() && t->dims[1] == e["dims"][1].get<std::uint64_t>(), name + ": dims");
        check(t->shard == e["shard"].get<std::size_t>(), name + ": shard");
        check(t->offset == e["offset"].get<std::uint64_t>() && t->nbytes == e["nbytes"].get<std::uint64_t>(), name + ": offset/nbytes");
        check(t->available && t->data != nullptr, name + ": available");
        check(t->offset % 32 == 0, name + ": tensor offset alignment");
        check(t->rows() == t->dims[1] && t->n_elements == t->dims[0] * t->dims[1], name + ": rows/n_elements");
        for (const Json& s : man["samples"]) {
            if (s["label"] == name) check(t->row_bytes() == s["row_bytes"].get<std::uint64_t>(), name + ": row_bytes");
        }
        const auto blocks = slurp(samples / (name + ".blocks"));
        check(blocks.size() == t->nbytes && std::memcmp(blocks.data(), t->data, blocks.size()) == 0, name + ": bytes in the file != sample blocks");
        const std::vector<float> gold = to_floats(slurp(samples / e["golden_f32"].get<std::string>()));
        std::vector<float> got(t->n_elements);
        gr::dequantize(static_cast<int>(t->type_id), t->data, t->n_elements, got.data());
        std::string diff;
        check(bit_equal(got, gold, &diff), name + ": decode through the reader: " + diff);
    }
    check(m.find("no.such.tensor") == nullptr, "absent tensor");
    m.advise(*m.find(exp["tensors"][0]["name"].get<std::string>()), GgufModel::Advice::WillNeed);
}

struct Blob {
    std::vector<std::uint8_t> b;
    void u32(std::uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i))); }
    void u64(std::uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i))); }
    void str(const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const char* s, std::size_t n) { b.insert(b.end(), s, s + n); }
    void pad_to(std::size_t a) { while (b.size() % a) b.push_back(0); }
};

std::vector<std::uint8_t> make_gguf(std::uint32_t version, const std::function<void(Blob&)>& kvs, std::uint64_t n_kv,
                                    const std::function<void(Blob&)>& tensors, std::uint64_t n_tensors, std::size_t data_bytes) {
    Blob h;
    h.raw("GGUF", 4);
    h.u32(version);
    h.u64(n_tensors);
    h.u64(n_kv);
    kvs(h);
    tensors(h);
    h.pad_to(32);
    h.b.resize(h.b.size() + data_bytes, 0xAB);
    return h.b;
}

void test_reader_rejects() {
    const fs::path fix = data_dir() / "flash_next_gguf";
    const Json exp = read_json(fix / "tiny.json");
    const fs::path s1 = fix / exp["shards"][0].get<std::string>();
    const fs::path s2 = fix / exp["shards"][1].get<std::string>();
    TempDir tmp;

    fs::copy_file(s1, tmp.path / s1.filename());
    expect_error("missing sibling", [&] { (void)GgufModel::open_split(tmp.path / s1.filename()); }, "missing shard");

    expect_error("not first shard", [&] { (void)GgufModel::open_split(s2); }, "FIRST shard");

    expect_error("duplicated shard", [&] { (void)GgufModel::open({s1, s1}); }, "split.no");

    {
        GgufModel good = GgufModel::open({s1, s2});
        auto bytes = slurp(s2);
        const std::uint64_t cut = good.data_start(1) + 40;
        bytes.resize(static_cast<std::size_t>(cut));
        const fs::path t2 = tmp.path / "trunc-00002-of-00002.gguf";
        spit(t2, bytes);
        expect_error("truncated", [&] { (void)GgufModel::open({s1, t2}); }, "truncated download");
        GgufOpenOptions opt;
        opt.allow_truncated = true;
        GgufModel part = GgufModel::open({s1, t2}, opt);
        int available = 0, unavailable = 0;
        for (const auto& t : part.tensors()) {
            if (t.shard == 1) (t.available ? available : unavailable)++;
            if (t.shard == 0) check(t.available, t.name + ": shard-0 tensors must stay available");
            if (!t.available) check(t.data == nullptr, t.name + ": unavailable tensor must not expose a pointer");
        }
        check(unavailable > 0, "allow_truncated: some shard-1 tensors must be unavailable");
        check(available + unavailable == 7, "allow_truncated: all 7 shard-1 tensors must still be listed");
    }

    {
        auto bytes = slurp(s1);
        bytes[0] = 'X';
        const fs::path p = tmp.path / "badmagic.gguf";
        spit(p, bytes);
        expect_error("bad magic", [&] { (void)GgufModel::open({p}); }, "bad magic");
        spit(tmp.path / "tiny.gguf", std::vector<std::uint8_t>(10, 0));
        expect_error("tiny file", [&] { (void)GgufModel::open({tmp.path / "tiny.gguf"}); }, "too small");
    }
    for (std::uint32_t version : {1u, 4u}) {
        auto bytes = make_gguf(version, [](Blob&) {}, 0, [](Blob&) {}, 0, 0);
        const fs::path p = tmp.path / ("v" + std::to_string(version) + ".gguf");
        spit(p, bytes);
        expect_error("version " + std::to_string(version), [&] { (void)GgufModel::open({p}); }, "unsupported GGUF version");
    }

    {
        auto bytes = make_gguf(3, [](Blob& h) { h.u64(std::uint64_t{1} << 62); h.u32(4); h.u32(1); }, 1, [](Blob&) {}, 0, 0);
        const fs::path p = tmp.path / "hugestring.gguf";
        spit(p, bytes);
        expect_error("huge string", [&] { (void)GgufModel::open({p}); }, "truncated or corrupt");
    }
    {
        auto bytes = make_gguf(3, [](Blob&) {}, std::uint64_t{1} << 40, [](Blob&) {}, 0, 0);
        const fs::path p = tmp.path / "hugecount.gguf";
        spit(p, bytes);
        expect_error("huge kv count", [&] { (void)GgufModel::open({p}); }, "implausible metadata count");
    }
    {
        auto bytes = make_gguf(3, [](Blob& h) { h.str("general.alignment"); h.u32(4); h.u32(0); }, 1, [](Blob&) {}, 0, 0);
        const fs::path p = tmp.path / "align0.gguf";
        spit(p, bytes);
        expect_error("zero alignment", [&] { (void)GgufModel::open({p}); }, "general.alignment is 0");
    }
    {
        auto bytes = make_gguf(3, [](Blob& h) { h.str("k"); h.u32(4); h.u32(1); h.str("k"); h.u32(4); h.u32(2); }, 2, [](Blob&) {}, 0, 0);
        const fs::path p = tmp.path / "dupkey.gguf";
        spit(p, bytes);
        expect_error("duplicate key", [&] { (void)GgufModel::open({p}); }, "duplicate metadata key");
    }
    {
        auto bytes = make_gguf(3, [](Blob&) {}, 0, [](Blob& h) { h.str("w"); h.u32(2); h.u64(100); h.u64(2); h.u32(21); h.u64(0); }, 1, 0);
        const fs::path p = tmp.path / "ragged.gguf";
        spit(p, bytes);
        expect_error("ragged row", [&] { (void)GgufModel::open({p}); }, "whole number of 256-element blocks");
    }
    {
        auto bytes = make_gguf(3, [](Blob&) {}, 0, [](Blob& h) { h.str("mystery"); h.u32(1); h.u64(64); h.u32(99); h.u64(0); }, 1, 64);
        const fs::path p = tmp.path / "unknown.gguf";
        spit(p, bytes);
        GgufModel m = GgufModel::open({p});
        const auto* t = m.find("mystery");
        check(t != nullptr && !t->available && t->data == nullptr && t->nbytes == 0 && t->type_name == "type99", "unknown type is listed but unavailable");
        expect_error("row_bytes of an unknown type", [&] { (void)t->row_bytes(); }, "unsupported ggml type");
    }
    {
        auto bytes = make_gguf(3, [](Blob&) {}, 0, [](Blob& h) {
            h.str("w"); h.u32(1); h.u64(32); h.u32(8); h.u64(0);
            h.str("w"); h.u32(1); h.u64(32); h.u32(8); h.u64(34);
        }, 2, 68);
        const fs::path p = tmp.path / "duptensor.gguf";
        spit(p, bytes);
        expect_error("duplicate tensor", [&] { (void)GgufModel::open({p}); }, "more than one shard");
    }
    {
        auto bytes = make_gguf(3, [](Blob& h) { h.str("split.tensors.count"); h.u32(4); h.u32(5); }, 1,
                               [](Blob& h) { h.str("q8"); h.u32(1); h.u64(32); h.u32(8); h.u64(0); }, 1, 34);
        const fs::path p = tmp.path / "splittotal.gguf";
        spit(p, bytes);
        expect_error("split tensor total", [&] { (void)GgufModel::open({p}); }, "split.tensors.count is 5");
    }
    {
        auto bytes = make_gguf(3, [](Blob&) {}, 0, [](Blob& h) { h.str("q8"); h.u32(2); h.u64(32); h.u64(3); h.u32(8); h.u64(0); }, 1, 3 * 34);
        const fs::path p = tmp.path / "ok.gguf";
        spit(p, bytes);
        GgufModel m = GgufModel::open({p});
        const auto* t = m.find("q8");
        check(t != nullptr && t->available && t->nbytes == 102 && t->rows() == 3 && t->row_bytes() == 34 && t->data != nullptr && t->data[0] == 0xAB,
              "synthetic Q8_0 tensor");
        bytes.pop_back();
        const fs::path p2 = tmp.path / "short.gguf";
        spit(p2, bytes);
        expect_error("one byte short", [&] { (void)GgufModel::open({p2}); }, "extends past the end");
    }
}

}

int main() {
    try {
        test_type_table();
        test_half_exhaustive();
        test_goldens();
        test_reader();
        test_reader_rejects();
    } catch (const std::exception& e) {
        std::cerr << "FATAL: unexpected exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << "starlight_flash_next_gguf_test: " << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
