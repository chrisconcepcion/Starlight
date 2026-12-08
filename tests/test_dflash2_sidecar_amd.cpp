#include "core/tensor.h"
#include "targets/qwen3_6_27b/impl/config.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"

#include <starlight/targets/qwen3_6/model_view.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <array>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using starlight::targets::qwen3_6_27b::detail::DFlash2Sidecar;
using starlight::targets::qwen3_6_27b::detail::DFlash2SidecarRow;
using starlight::targets::qwen3_6_27b::detail::dflash2_require_bf16;

namespace fs = std::filesystem;

int failures = 0;
int assertions = 0;
int rejects = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        ++assertions;                                                        \
        if (!(cond)) {                                                       \
            std::printf("FAIL: %s\n", msg);                                  \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

template <typename Fn>
bool throws(Fn&& fn) {
    ++rejects;
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

template <typename Fn>
bool throws_naming(Fn&& fn, std::string_view needle) {
    ++rejects;
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string_view(e.what()).find(needle) != std::string_view::npos;
    }
    return false;
}

constexpr std::int64_t kNvN = 128;
constexpr std::int64_t kNvK = 64;
constexpr float kNvDivisor  = 2.5f;

starlight::artifact::BlockScaleGeometry nvfp4_fixture_geometry() {
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(kNvN),
                                             static_cast<std::uint64_t>(kNvK)};
    return starlight::artifact::block_scale_geometry(starlight::artifact::NumericFormat::NVFP4, shape);
}

std::string nvfp4_fixture_payload(float divisor) {
    const auto g = nvfp4_fixture_geometry();
    std::string payload(g.encoded_bytes, '\0');
    std::memset(payload.data(), 0x5A, g.code_plane_bytes);
    std::memset(payload.data() + g.scale_plane_offset, 0x38, g.scale_plane_bytes);
    std::memcpy(payload.data() + g.weight_divisor_offset, &divisor, sizeof divisor);
    return payload;
}

constexpr std::int64_t kLbN = 16;
constexpr std::int64_t kLbK = 128;

starlight::artifact::RowSplitGeometry lowbit_fixture_geometry(starlight::artifact::NumericFormat format) {
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(kLbN),
                                             static_cast<std::uint64_t>(kLbK)};
    return starlight::artifact::row_split_geometry(format, shape);
}

std::string lowbit_fixture_payload(starlight::artifact::NumericFormat format) {
    const auto g = lowbit_fixture_geometry(format);
    std::string payload(g.encoded_bytes, '\0');
    std::memset(payload.data(), 0x5A, g.low_plane_bytes);
    for (std::uint64_t i = 0; i < g.scale_plane_bytes; i += 2) {
        payload[g.scale_plane_offset + i]     = static_cast<char>(0x00);
        payload[g.scale_plane_offset + i + 1] = static_cast<char>(0x3C);
    }
    return payload;
}

std::vector<std::string> inventory_names() {
    using namespace starlight::targets::qwen3_6_27b::detail;
    std::vector<std::string> names{
        "enc.output_norm.weight", "fc.weight",         "output_norm.weight",
        "selector_hidden.weight", "selector_predecessor.weight",
        "selector_successor.weight",
    };
    const char* suffixes[] = {"attn_conv_base",  "attn_conv_proj.weight", "attn_k.weight",
                              "attn_k_norm.weight", "attn_norm.weight",   "attn_output.weight",
                              "attn_q.weight",   "attn_q_norm.weight",    "attn_v.weight",
                              "ffn_conv_base",   "ffn_conv_proj.weight",  "ffn_down.weight",
                              "ffn_gate.weight", "ffn_norm.weight",       "ffn_up.weight"};
    for (int blk = 0; blk < DFlash2Config::block_count; ++blk) {
        for (const char* s : suffixes) {
            names.push_back("blk." + std::to_string(blk) + "." + s);
        }
    }
    return names;
}

nlohmann::json drift_config() {
    using namespace starlight::targets::qwen3_6_27b::detail;
    nlohmann::json c;
    c["architecture"]    = "dflash";
    c["block_count"]     = DFlash2Config::block_count;
    c["block_size"]      = DFlash2Config::block_size;
    c["conv_kernel_size"] = DFlash2Config::conv_kernel_size;
    c["conv_group_size"] = DFlash2Config::conv_group_size;
    c["selector_rank"]   = DFlash2Config::selector_rank;
    c["selector_top_k"]  = DFlash2Config::selector_top_k;
    c["mask_token_id"]   = DFlash2Config::mask_token_id;
    c["hidden"]          = DFlash2Config::hidden;
    c["ffn"]             = DFlash2Config::ffn;
    c["heads_q"]         = DFlash2Config::heads_q;
    c["heads_kv"]        = DFlash2Config::heads_kv;
    c["head_dim"]        = DFlash2Config::head_dim;
    c["sliding_window"]  = DFlash2Config::sliding_window;
    c["rope_freq_base"]  = DFlash2Config::rope_freq_base;
    c["rms_eps"]         = DFlash2Config::rms_eps;
    c["feature_rows"]    = DFlash2Config::feature_rows;
    c["target_layers"]   = std::vector<int>(DFlash2Config::target_feature_layers.begin(),
                                            DFlash2Config::target_feature_layers.end());
    return c;
}

struct Container {
    std::string dir;
    std::string manifest_path;
    std::string bin_path;
};

Container emit_container(const std::string& dir, nlohmann::json config,
                         const std::function<void(nlohmann::json&)>& mutate = nullptr,
                         const float nvfp4_divisor = kNvDivisor, const bool lowbit_rows = false) {
    fs::create_directories(dir);
    const auto names = inventory_names();
    nlohmann::json rows = nlohmann::json::array();
    std::string bin;
    auto append = [&bin](const std::string& payload, const char fill) {
        const auto offset = (static_cast<std::uint64_t>(bin.size()) + 255) / 256 * 256;
        bin.resize(offset, '\0');
        bin.resize(offset + payload.size(), fill);
        return offset;
    };
    for (const auto& name : names) {
        const bool is_f16_tensor = name == "output_norm.weight";
        const bool is_rowsplit   = name == "blk.0.attn_q.weight";
        const bool is_nvfp4      = name == "blk.0.attn_k.weight";
        const bool is_q3         = lowbit_rows && name == "blk.0.attn_v.weight";
        const bool is_q2         = lowbit_rows && name == "blk.0.ffn_up.weight";
        nlohmann::json row;
        row["name"]     = name;
        row["gguf_type"] = (is_rowsplit || is_nvfp4 || is_q3 || is_q2) ? "Q8_0" : "F32";
        std::int64_t elements;
        if (is_q3 || is_q2) {
            const auto fmt = is_q3 ? starlight::artifact::NumericFormat::Q3G64_F16S
                                   : starlight::artifact::NumericFormat::Q2G64_F16S;
            const std::string payload = lowbit_fixture_payload(fmt);
            row["encoding"]   = is_q3 ? "q3g64_f16s" : "q2g64_f16s";
            row["ne"]         = std::vector<std::int64_t>{kLbK, kLbN};
            row["shape"]      = std::vector<std::int64_t>{kLbN, kLbK};
            row["group_size"] = 64;
            elements          = kLbN * kLbK;
            row["elements"]   = elements;
            row["offset"]     = append(payload, '\0');
            row["bytes"]      = payload.size();
            const auto off = row["offset"].get<std::uint64_t>();
            std::memcpy(bin.data() + off, payload.data(), payload.size());
        } else if (is_nvfp4) {
            const std::string payload = nvfp4_fixture_payload(nvfp4_divisor);
            row["encoding"] = "nvfp4";
            row["ne"]       = std::vector<std::int64_t>{kNvK, kNvN};
            row["shape"]    = std::vector<std::int64_t>{kNvN, kNvK};
            elements        = kNvN * kNvK;
            row["elements"] = elements;
            row["offset"]   = append(payload, '\0');
            row["bytes"]    = payload.size();
            const auto off = row["offset"].get<std::uint64_t>();
            std::memcpy(bin.data() + off, payload.data(), payload.size());
        } else if (is_f16_tensor) {
            row["encoding"] = "f16";
            row["ne"]       = std::vector<std::int64_t>{4};
            elements        = 4;
            row["elements"] = elements;
            row["offset"]   = append(std::string(elements * 2, '\0'), char(0xAB));
            row["bytes"]    = elements * 2;
        } else if (is_rowsplit) {
            row["encoding"]   = "w8g32_f16s";
            row["ne"]         = std::vector<std::int64_t>{128, 2};
            row["shape"]      = std::vector<std::int64_t>{2, 128};
            row["group_size"] = 32;
            elements          = 256;
            row["elements"]   = elements;
            row["offset"]     = append(std::string(272, '\0'), char(0xCD));
            row["bytes"]      = 272;
        } else {
            row["encoding"] = "bf16";
            row["ne"]       = std::vector<std::int64_t>{1};
            elements        = 1;
            row["elements"] = elements;
            row["offset"]   = append(std::string(2, '\0'), char(0x11));
            row["bytes"]    = 2;
        }
        rows.push_back(row);
    }
    nlohmann::json manifest;
    manifest["container_rev"] = 1;
    manifest["source_gguf"]["sha256"] =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    manifest["dflash2_config"] = std::move(config);
    manifest["alignment"]      = 256;
    manifest["tensors"]        = rows;
    if (mutate) { mutate(manifest); }
    Container c;
    c.dir           = dir;
    c.manifest_path = dir + "/case.sidecar.json";
    c.bin_path      = dir + "/case.sidecar.bin";
    std::ofstream mf(c.manifest_path);
    mf << manifest.dump();
    std::ofstream bf(c.bin_path, std::ios::binary);
    bf.write(bin.data(), static_cast<std::streamsize>(bin.size()));
    return c;
}

}

int main() {
    static_assert(std::tuple_size_v<decltype(starlight::targets::qwen3_6::DFlash2Weights::blocks)> ==
                      static_cast<std::size_t>(
                          starlight::targets::qwen3_6_27b::detail::DFlash2Config::block_count),
                  "DFlash2Weights::blocks must have DFlash2Config::block_count entries");

    const std::string dir = "/tmp/starlight_dflash2_sidecar_test";

    {
        const auto c = emit_container(dir + "/positive", drift_config());
        DFlash2Sidecar sidecar(c.manifest_path);
        CHECK(sidecar.tensors().size() == 81, "81 rows loaded");
        const starlight::Tensor t = sidecar.host_tensor("output_norm.weight");
        CHECK(t.dtype == starlight::DType::FP16, "f16 row wraps as FP16");
        CHECK(t.ne[0] == 4 && t.ne[1] == 1, "ne carried from manifest");
        CHECK(t.nb[0] == 2 && t.nb[1] == 8, "contiguous F16 strides");
        const auto* bytes = static_cast<const unsigned char*>(t.data);
        CHECK(bytes[0] == 0xAB && bytes[7] == 0xAB, "wrapped data aliases the blob bytes");
        const auto& w8 = sidecar.row("blk.0.attn_q.weight");
        {
            std::uint64_t manual = 0;
            for (const auto& r : sidecar.tensors()) { manual += r.blob_bytes; }
            CHECK(sidecar.total_row_bytes() == manual,
                  "total_row_bytes == the sum of row blob_bytes");
            std::uint64_t span_end = 0;
            for (const auto& r : sidecar.tensors()) {
                span_end = std::max<std::uint64_t>(span_end, r.offset + r.blob_bytes);
            }
            CHECK(sidecar.total_row_bytes() > 0 &&
                      sidecar.total_row_bytes() <= span_end,
                  "total_row_bytes is positive and <= the blob span (the padding is "
                  "excluded, which is the whole reason to sum rows rather than stat the bin)");
        }

        {
            const starlight::Tensor cur = sidecar.host_tensor("enc.output_norm.weight");
            CHECK(cur.dtype == starlight::DType::BF16,
                  "bf16 tensor-class row wraps as DType::BF16 (what rmsnorm/launch_conv need)");
            const starlight::Tensor legacy = sidecar.host_tensor("output_norm.weight");
            CHECK(legacy.dtype == starlight::DType::FP16,
                  "an f16 row still LOADS and reports FP16 honestly (no silent relabel)");
            CHECK(throws([&] { (void)dflash2_require_bf16(legacy, "output_norm.weight"); }),
                  "the bind guard REFUSES the legacy f16 row (E2 made loud)");
            bool ok_cur = true;
            try { (void)dflash2_require_bf16(cur, "enc.output_norm.weight"); }
            catch (...) { ok_cur = false; }
            CHECK(ok_cur, "the bind guard ACCEPTS a bf16 row (non-vacuous pair to the cell above)");
        }

        CHECK(w8.encoding == "w8g32_f16s" && w8.blob_bytes == 272,
              "row-split row validated against the engine geometry byte model");
        const auto span = sidecar.blob("blk.0.attn_q.weight");
        CHECK(span.size() == 272 && span[271] == std::byte{0xCD}, "blob span content intact");
        const starlight::Weight w = sidecar.host_weight("blk.0.attn_q.weight");
        CHECK(w.qtype == starlight::QType::W8G32_F16S && w.layout == starlight::QuantLayout::RowSplit,
              "row-split wraps as Weight{W8G32_F16S, RowSplit}");
        CHECK(w.n == 2 && w.k == 128 && w.group == 32 && w.payload_bytes == 272,
              "Weight geometry matches the engine row_split_geometry");
        CHECK(static_cast<const std::byte*>(w.scales) - static_cast<const std::byte*>(w.payload)
                  == 256 && w.qhigh == nullptr,
              "plane pointers: scales after the 256 B low plane, no high plane");

        {
            const auto geo = nvfp4_fixture_geometry();
            const auto& nv = sidecar.row("blk.0.attn_k.weight");
            CHECK(nv.encoding == "nvfp4" && nv.blob_bytes == geo.encoded_bytes,
                  "nvfp4 row validated against the engine block_scale_geometry byte model");
            CHECK(DFlash2Sidecar::is_gemv_encoding("nvfp4") &&
                      !DFlash2Sidecar::is_rowsplit_encoding("nvfp4") &&
                      DFlash2Sidecar::is_gemv_encoding("w8g32_f16s") &&
                      !DFlash2Sidecar::is_gemv_encoding("bf16"),
                  "nvfp4 is a GEMV encoding but NOT a row-split one (the planes differ)");
            const starlight::Weight wn = sidecar.host_weight("blk.0.attn_k.weight");
            CHECK(wn.qtype == starlight::QType::NVFP4 &&
                      wn.layout == starlight::QuantLayout::BlockScaleK16M128x4 &&
                      wn.scale_dtype == starlight::DType::FP8_E4M3FN,
                  "nvfp4 wraps as Weight{NVFP4, BlockScaleK16M128x4, FP8_E4M3FN scales}");
            CHECK(wn.n == kNvN && wn.k == kNvK && wn.group == 16 && wn.group_size == 16 &&
                      wn.payload_bytes == geo.encoded_bytes && wn.ndim == 2 &&
                      wn.shape[0] == kNvN && wn.shape[1] == kNvK &&
                      wn.padded_shape[0] == kNvN && wn.padded_shape[1] == kNvK,
                  "nvfp4 Weight geometry matches block_scale_geometry (N x K, group 16)");
            CHECK(static_cast<const std::byte*>(wn.scales) -
                          static_cast<const std::byte*>(wn.qdata) ==
                      static_cast<std::ptrdiff_t>(geo.scale_plane_offset) &&
                      wn.qhigh == nullptr && wn.qdata == wn.payload,
                  "nvfp4 plane pointers: codes at the row base, scales at the engine's scale_plane_offset");
            CHECK(wn.weight_scale_divisor == kNvDivisor && wn.input_scale_divisor == 1.0f,
                  "nvfp4 Weight carries the row's f32 divisor G exactly (the linear arm multiplies by 1/G)");
            const void* fake_device = reinterpret_cast<const void*>(std::uintptr_t{0x70000000});
            const starlight::Weight wd = sidecar.host_weight("blk.0.attn_k.weight", fake_device);
            CHECK(wd.qdata == fake_device &&
                      static_cast<const std::byte*>(wd.scales) ==
                          static_cast<const std::byte*>(fake_device) + geo.scale_plane_offset &&
                      wd.payload == fake_device && wd.weight_scale_divisor == kNvDivisor,
                  "nvfp4 device_base re-points the planes and keeps the divisor from the host row");
            CHECK(throws([&] { auto t = sidecar.host_tensor("blk.0.attn_k.weight"); }),
                  "an nvfp4 row must not wrap as an f16/bf16 Tensor");
            CHECK(throws([&] { auto w2 = sidecar.host_weight("enc.output_norm.weight"); }),
                  "a bf16 tensor-class row must not wrap as a Weight");
        }
    }

    {
        const auto c = emit_container(dir + "/noconfig", drift_config(),
                                      [](nlohmann::json& m) { m["dflash2_config"] = nullptr; });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "absent dflash2_config must not load");
    }

    {
        auto cfg = drift_config();
        cfg["block_count"] = 6;
        const auto c = emit_container(dir + "/drift", cfg);
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "drifted block_count must not load");
    }
    {
        auto cfg = drift_config();
        cfg["rms_eps"] = 1e-2;
        const auto c = emit_container(dir + "/drift_eps", cfg);
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "drifted rms_eps must not load");
    }
    {
        auto cfg = drift_config();
        cfg["target_layers"] = std::vector<int>{6, 20, 34, 48, 63};
        const auto c = emit_container(dir + "/drift_taps", cfg);
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "drifted target_layers must not load");
    }

    {
        const auto c = emit_container(dir + "/badenc", drift_config(),
                                      [](nlohmann::json& m) {
                                          m["tensors"][0]["encoding"] = "mxfp4";
                                      });
        CHECK(throws_naming([&] { DFlash2Sidecar s(c.manifest_path); }, "unknown encoding"),
              "unknown encoding must not load (mxfp4 has no byte/scale model here)");
    }

    {
        const auto geo = nvfp4_fixture_geometry();
        const auto bad_bytes = [&](std::uint64_t bytes, const char* tag) {
            const auto c = emit_container(dir + "/nv_bytes_" + tag, drift_config(),
                                          [&](nlohmann::json& m) {
                                              for (auto& t : m["tensors"]) {
                                                  if (t["name"] == "blk.0.attn_k.weight") {
                                                      t["bytes"] = bytes;
                                                  }
                                              }
                                          });
            return throws_naming([&] { DFlash2Sidecar s(c.manifest_path); }, "blk.0.attn_k.weight");
        };
        CHECK(bad_bytes(geo.encoded_bytes - 4, "no_trailer"),
              "nvfp4 row without its 4-byte divisor trailer must not load");
        CHECK(bad_bytes(geo.encoded_bytes + 256, "padded"),
              "nvfp4 row with extra bytes must not load (the engine geometry is exact)");
        CHECK(bad_bytes(geo.code_plane_bytes, "codes_only"),
              "nvfp4 row carrying only the code plane must not load");

        const auto bad_shape = [&](std::int64_t n, std::int64_t k, const char* tag) {
            const auto c = emit_container(dir + "/nv_shape_" + tag, drift_config(),
                                          [&](nlohmann::json& m) {
                                              for (auto& t : m["tensors"]) {
                                                  if (t["name"] == "blk.0.attn_k.weight") {
                                                      t["shape"]    = std::vector<std::int64_t>{n, k};
                                                      t["ne"]       = std::vector<std::int64_t>{k, n};
                                                      t["elements"] = n * k;
                                                  }
                                              }
                                          });
            return throws_naming([&] { DFlash2Sidecar s(c.manifest_path); }, "blk.0.attn_k.weight");
        };
        CHECK(bad_shape(kNvN, 48, "k48"),
              "nvfp4 row with K % 64 != 0 must not load (ops::linear's NVFP4 contract, at load)");
        CHECK(bad_shape(64, kNvK, "n64"),
              "nvfp4 row with N % 128 != 0 must not load (block-scale tile contract)");
        {
            const auto c = emit_container(dir + "/nv_shape_elements", drift_config(),
                                          [](nlohmann::json& m) {
                                              for (auto& t : m["tensors"]) {
                                                  if (t["name"] == "blk.0.attn_k.weight") {
                                                      t["shape"] = std::vector<std::int64_t>{kNvN, 2 * kNvK};
                                                  }
                                              }
                                          });
            CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
                  "nvfp4 row whose shape disagrees with its element count must not load");
        }

        const auto bad_divisor = [&](float g, const char* tag) {
            const auto c = emit_container(dir + "/nv_div_" + tag, drift_config(), nullptr, g);
            return throws_naming([&] { DFlash2Sidecar s(c.manifest_path); }, "divisor");
        };
        CHECK(bad_divisor(0.0f, "zero"),
              "nvfp4 divisor G == 0 must not load (linear would treat it as 'no divisor')");
        CHECK(bad_divisor(-2.5f, "negative"), "nvfp4 divisor G < 0 must not load");
        CHECK(bad_divisor(std::numeric_limits<float>::quiet_NaN(), "nan"),
              "nvfp4 divisor G == NaN must not load");
        CHECK(bad_divisor(std::numeric_limits<float>::infinity(), "inf"),
              "nvfp4 divisor G == +inf must not load");
        {
            const auto c = emit_container(dir + "/nv_div_ok", drift_config(), nullptr, 1.0e-3f);
            const DFlash2Sidecar ok(c.manifest_path);
            CHECK(ok.host_weight("blk.0.attn_k.weight").weight_scale_divisor == 1.0e-3f,
                  "a small positive divisor is carried exactly (the gate is sanity, not a range cap)");
        }
    }

    {
        using starlight::artifact::NumericFormat;
        struct LowbitCase {
            const char* name;
            const char* encoding;
            NumericFormat format;
            starlight::QType qtype;
        };
        const LowbitCase cases[] = {
            {"blk.0.attn_v.weight", "q3g64_f16s", NumericFormat::Q3G64_F16S, starlight::QType::Q3G64_F16S},
            {"blk.0.ffn_up.weight", "q2g64_f16s", NumericFormat::Q2G64_F16S, starlight::QType::Q2G64_F16S},
        };
        const auto c = emit_container(dir + "/lowbit", drift_config(), nullptr, kNvDivisor, true);
        std::unique_ptr<DFlash2Sidecar> lb;
        try {
            lb = std::make_unique<DFlash2Sidecar>(c.manifest_path);
        } catch (const std::exception& e) {
            std::printf("  (low-bit container load threw: %s)\n", e.what());
        }
        CHECK(lb != nullptr, "a container with q3g64_f16s / q2g64_f16s rows loads");
        CHECK(DFlash2Sidecar::is_rowsplit_encoding("q3g64_f16s") && DFlash2Sidecar::is_rowsplit_encoding("q2g64_f16s") &&
                  DFlash2Sidecar::is_gemv_encoding("q3g64_f16s") && DFlash2Sidecar::is_gemv_encoding("q2g64_f16s") &&
                  DFlash2Sidecar::is_rowsplit_encoding("q4g64_f16s") && !DFlash2Sidecar::is_rowsplit_encoding("q5g64_f16s"),
              "q3g64_f16s / q2g64_f16s are row-split GEMV encodings (q5g64_f16s - an artifact format the engine "
              "cannot run as a drafter row - is not)");
        if (lb) {
            for (const auto& k : cases) {
                const auto geo = lowbit_fixture_geometry(k.format);
                const auto& r  = lb->row(k.name);
                CHECK(r.encoding == k.encoding && r.blob_bytes == geo.encoded_bytes,
                      "low-bit row validated against the engine row_split_geometry byte model of ITS format");
                const starlight::Weight w = lb->host_weight(k.name);
                CHECK(w.qtype == k.qtype && w.layout == starlight::QuantLayout::RowSplit,
                      "low-bit row wraps as Weight{its own qtype, RowSplit} (never the Q4 qtype)");
                CHECK(w.n == kLbN && w.k == kLbK && w.group == 64 && w.group_size == 64 &&
                          w.payload_bytes == geo.encoded_bytes && w.ndim == 2 && w.shape[0] == kLbN &&
                          w.shape[1] == kLbK && w.padded_shape[0] == kLbN && w.padded_shape[1] == kLbK,
                      "low-bit Weight geometry matches row_split_geometry (N x K, group 64, padded K == K)");
                CHECK(w.scale_dtype == starlight::DType::FP16 && w.qhigh == nullptr && w.high_plane_bytes == 0 &&
                          w.qdata == w.payload,
                      "low-bit Weight: fp16 scales, no high plane, codes at the row base");
                CHECK(static_cast<const std::byte*>(w.scales) - static_cast<const std::byte*>(w.qdata) ==
                          static_cast<std::ptrdiff_t>(geo.scale_plane_offset),
                      "low-bit Weight: the scale plane sits at the engine's scale_plane_offset");
                const void* fake_device = reinterpret_cast<const void*>(std::uintptr_t{0x70000000});
                const starlight::Weight wd = lb->host_weight(k.name, fake_device);
                CHECK(wd.qdata == fake_device && wd.payload == fake_device &&
                          static_cast<const std::byte*>(wd.scales) ==
                              static_cast<const std::byte*>(fake_device) + geo.scale_plane_offset,
                      "low-bit device_base re-points both planes at the uploaded copy");
                CHECK(throws([&] { auto t = lb->host_tensor(k.name); }),
                      "a low-bit row must not wrap as an f16/bf16 Tensor");
            }
        }
        const auto bad_lowbit_bytes = [&](const char* row_name, std::uint64_t bytes, const char* tag) {
            const auto cb = emit_container(dir + "/lb_bytes_" + tag, drift_config(),
                                           [&](nlohmann::json& m) {
                                               for (auto& t : m["tensors"]) {
                                                   if (t["name"] == row_name) { t["bytes"] = bytes; }
                                               }
                                           },
                                           kNvDivisor, true);
            return throws_naming([&] { DFlash2Sidecar s(cb.manifest_path); }, row_name);
        };
        const auto q4_bytes = lowbit_fixture_geometry(NumericFormat::Q4G64_F16S).encoded_bytes;
        const auto q3_geo   = lowbit_fixture_geometry(NumericFormat::Q3G64_F16S);
        const auto q2_geo   = lowbit_fixture_geometry(NumericFormat::Q2G64_F16S);
        CHECK(bad_lowbit_bytes("blk.0.attn_v.weight", q4_bytes, "q3_as_q4"),
              "a q3g64 row carrying the Q4 byte count must not load (the Q4 model is not the Q3 model)");
        CHECK(bad_lowbit_bytes("blk.0.ffn_up.weight", q4_bytes, "q2_as_q4"),
              "a q2g64 row carrying the Q4 byte count must not load");
        CHECK(bad_lowbit_bytes("blk.0.attn_v.weight", q3_geo.encoded_bytes - 2, "q3_short"),
              "a q3g64 row one scale short must not load");
        CHECK(bad_lowbit_bytes("blk.0.ffn_up.weight", q2_geo.encoded_bytes + 256, "q2_padded"),
              "a q2g64 row with extra bytes must not load (the engine geometry is exact)");
        CHECK(bad_lowbit_bytes("blk.0.attn_v.weight", q3_geo.low_plane_bytes, "q3_codes_only"),
              "a q3g64 row carrying only the code plane must not load");
        {
            const auto cs = emit_container(dir + "/lb_shape_k100", drift_config(),
                                           [](nlohmann::json& m) {
                                               for (auto& t : m["tensors"]) {
                                                   if (t["name"] == "blk.0.attn_v.weight") {
                                                       t["shape"]    = std::vector<std::int64_t>{kLbN, 2 * kLbK};
                                                   }
                                               }
                                           },
                                           kNvDivisor, true);
            CHECK(throws_naming([&] { DFlash2Sidecar s(cs.manifest_path); }, "blk.0.attn_v.weight"),
                  "a low-bit row whose shape disagrees with its element count must not load");
        }
        for (const char* enc : {"q5g64_f16s", "q6g64_f16s", "q1g64_f16s"}) {
            const auto cu = emit_container(dir + std::string("/lb_unknown_") + enc, drift_config(),
                                           [&](nlohmann::json& m) {
                                               for (auto& t : m["tensors"]) {
                                                   if (t["name"] == "blk.0.attn_v.weight") { t["encoding"] = enc; }
                                               }
                                           },
                                           kNvDivisor, true);
            CHECK(throws_naming([&] { DFlash2Sidecar s(cu.manifest_path); }, "unknown encoding"),
                  "an engine-unsupported row-split encoding (q5/q6/q1) must not load as a drafter row");
        }
    }

    {
        const char* env = std::getenv("STARLIGHT_TEST_DFLASH2_SIDECARS");
        if (env == nullptr || env[0] == '\0') {
            std::printf("  skip: real low-bit sidecars (set STARLIGHT_TEST_DFLASH2_SIDECARS=<manifest>[:<manifest>...])\n");
        } else {
            std::string list = env;
            std::size_t pos = 0;
            while (pos <= list.size()) {
                const auto next = list.find(':', pos);
                const std::string path = list.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
                pos = next == std::string::npos ? list.size() + 1 : next + 1;
                if (path.empty()) { continue; }
                std::unique_ptr<DFlash2Sidecar> real;
                try {
                    real = std::make_unique<DFlash2Sidecar>(path);
                } catch (const std::exception& e) {
                    std::printf("  (real sidecar %s threw: %s)\n", path.c_str(), e.what());
                }
                CHECK(real != nullptr, "the real sidecar loads");
                if (!real) { continue; }
                std::size_t gemv_rows = 0, q3_rows = 0, q2_rows = 0, q4_rows = 0, bad_rows = 0;
                for (const auto& r : real->tensors()) {
                    if (!DFlash2Sidecar::is_gemv_encoding(r.encoding) || r.encoding == "nvfp4") { continue; }
                    ++gemv_rows;
                    const starlight::Weight w = real->host_weight(r.name);
                    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(r.shape[0]),
                                                             static_cast<std::uint64_t>(r.shape[1])};
                    const auto fmt = r.encoding == "q3g64_f16s"   ? starlight::artifact::NumericFormat::Q3G64_F16S
                                     : r.encoding == "q2g64_f16s" ? starlight::artifact::NumericFormat::Q2G64_F16S
                                     : r.encoding == "q4g64_f16s" ? starlight::artifact::NumericFormat::Q4G64_F16S
                                                                  : starlight::artifact::NumericFormat::W8G32_F16S;
                    const auto geo = starlight::artifact::row_split_geometry(fmt, shape);
                    const bool ok = w.payload_bytes == geo.encoded_bytes && w.n == r.shape[0] && w.k == r.shape[1] &&
                                    static_cast<const std::byte*>(w.scales) - static_cast<const std::byte*>(w.qdata) ==
                                        static_cast<std::ptrdiff_t>(geo.scale_plane_offset) &&
                                    w.padded_shape[1] == static_cast<std::int32_t>(geo.padded_columns) &&
                                    w.padded_shape[1] == w.k;
                    if (!ok) { ++bad_rows; }
                    q3_rows += r.encoding == "q3g64_f16s";
                    q2_rows += r.encoding == "q2g64_f16s";
                    q4_rows += r.encoding == "q4g64_f16s";
                }
                std::printf("  real sidecar %s: %zu GEMV rows (q3 %zu, q2 %zu, q4 %zu), %zu non-conformant\n", path.c_str(),
                            gemv_rows, q3_rows, q2_rows, q4_rows, bad_rows);
                CHECK(gemv_rows > 0 && bad_rows == 0,
                      "every real GEMV row wraps with the engine's byte model, plane offsets and padded K == K");
            }
        }
    }

    {
        using S = DFlash2Sidecar;
        const auto staged_prov = [](nlohmann::json& m) {
            m["provenance_nvfp4"] = {{"servable", false},
                                     {"blocker", "engine loader pending; no rename before A/B"}};
        };
        {
            const auto c = emit_container(dir + "/staged_prov", drift_config(), staged_prov);
            CHECK(throws_naming([&] { S s(c.manifest_path); }, "engine loader pending"),
                  "provenance_nvfp4.servable=false refuses AND names the recorded blocker");
            CHECK(throws_naming([&] { S s(c.manifest_path); }, "STAGED"),
                  "the staged refusal says it is a staged container (actionable from a log line)");
            CHECK(!S::unservable_refusal(nlohmann::json::parse(
                                             "{\"provenance_x\":{\"servable\":false,\"blocker\":\"b\"}}"))
                       .empty() &&
                      S::unservable_refusal(nlohmann::json::parse(
                                                "{\"provenance_x\":{\"servable\":false,\"blocker\":\"b\"}}"))
                              .find(": b") != std::string::npos,
                  "any provenance* object scopes the gate, not just provenance_nvfp4");
            ::setenv("STARLIGHT_D2_ALLOW_UNSERVABLE", "1", 1);
            bool loaded = true;
            try { S s(c.manifest_path); (void)s; } catch (...) { loaded = false; }
            ::unsetenv("STARLIGHT_D2_ALLOW_UNSERVABLE");
            CHECK(loaded, "STARLIGHT_D2_ALLOW_UNSERVABLE=1 loads a staged container (A/B runs only)");
            CHECK(throws([&] { S s(c.manifest_path); }),
                  "...and the override is per-process env, not sticky: unset -> refuses again");
        }
        {
            const auto c = emit_container(dir + "/staged_top", drift_config(),
                                          [](nlohmann::json& m) { m["servable"] = false; });
            CHECK(throws([&] { S s(c.manifest_path); }), "top-level servable=false refuses");
        }
        {
            const auto c = emit_container(dir + "/staged_str", drift_config(),
                                          [](nlohmann::json& m) { m["servable"] = "false"; });
            CHECK(throws([&] { S s(c.manifest_path); }),
                  "a MALFORMED servable (the string \"false\") fails closed, not open");
        }
        {
            const auto c = emit_container(dir + "/staged_zero", drift_config(),
                                          [](nlohmann::json& m) { m["servable"] = 0; });
            CHECK(throws([&] { S s(c.manifest_path); }), "servable=0 (not a boolean) fails closed");
        }
        {
            const auto c = emit_container(dir + "/servable_true", drift_config(),
                                          [](nlohmann::json& m) {
                                              m["servable"] = true;
                                              m["provenance_nvfp4"] = {{"servable", true}};
                                          });
            bool loaded = true;
            try { S s(c.manifest_path); (void)s; } catch (...) { loaded = false; }
            CHECK(loaded, "servable=true (top level and provenance) loads");
        }
        CHECK(S::unservable_refusal(nlohmann::json::parse("{}")).empty(),
              "an absent servable key is servable (every pre-2026-10-10 sidecar)");
    }

    {
        const auto c = emit_container(dir + "/badalign", drift_config(),
                                      [](nlohmann::json& m) { m["tensors"][0]["offset"] = 128; });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "unaligned offset must not load");
    }

    {
        const auto c = emit_container(dir + "/badbytes", drift_config(),
                                      [](nlohmann::json& m) { m["tensors"][0]["bytes"] = 8; });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "wrong byte count must not load");
    }

    {
        const auto c = emit_container(dir + "/missing", drift_config(),
                                      [](nlohmann::json& m) { m["tensors"].erase(0); });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "missing tensor must not load");
    }

    {
        const auto c = emit_container(dir + "/extra", drift_config(),
                                      [](nlohmann::json& m) {
                                          nlohmann::json ghost = m["tensors"][0];
                                          ghost["name"]        = "blk.9.attn_q.weight";
                                          m["tensors"].push_back(ghost);
                                      });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "unexpected tensor must not load");
    }

    {
        const std::string ghost = dir + "/no-such-container.sidecar.json";
        CHECK(throws([&] { DFlash2Sidecar s(ghost); }),
              "an unreadable sidecar path refuses at construction (2b-i startup gate)");
    }
    {
        const auto c = emit_container(dir + "/trunc", drift_config());
        std::error_code ec;
        const auto sz = fs::file_size(c.bin_path, ec);
        CHECK(!ec && sz > 1024, "truncated-bin fixture: the bin exists and is non-trivial");
        fs::resize_file(c.bin_path, sz / 2, ec);
        CHECK(!ec, "truncated-bin fixture: the bin was actually shortened (else the "
                   "refusal below proves nothing)");
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "a bin shorter than the manifest's coverage refuses at load, not at use");
        {
            const auto meas = DFlash2Sidecar::measure_backing_bytes(c.manifest_path);
            std::uint64_t rows_sum = 0; std::size_t n = 0;
            const auto cc = emit_container(dir + "/trunc-clean", drift_config());
            const DFlash2Sidecar clean(cc.manifest_path);
            for (const auto& r : clean.tensors()) { rows_sum += r.blob_bytes; ++n; }
            CHECK(meas == rows_sum + 256ULL * n,
                  "measure_backing_bytes == row-sum + 256 B/row slack (the backend's DeviceBuffer shape, one formula)");
            CHECK(clean.backing_bytes() == meas,
                  "instance backing_bytes() and static inlet agree on the same container");
            bool inlet_survives_trunc = false;
            try {
                inlet_survives_trunc = DFlash2Sidecar::measure_backing_bytes(c.manifest_path) == meas;
            } catch (const std::exception&) { }
            CHECK(inlet_survives_trunc,
                  "manifest-only inlet measures a truncated-bin container (never reads the bin; the LOAD still refuses it above)");
            bool inlet_refuses_ghost = false;
            try {
                (void)DFlash2Sidecar::measure_backing_bytes(dir + "/no-such-container.sidecar.json");
            } catch (const std::exception&) { inlet_refuses_ghost = true; }
            CHECK(inlet_refuses_ghost,
                  "inlet refuses an unreadable manifest (same gate as the load, no second parser)");
        }
    }

    {
        const fs::path here = fs::path(__FILE__).lexically_normal();
        const fs::path real = (fs::exists(here.parent_path().parent_path().parent_path() /
                                          "incoming/dflash2/v2_fixed.sidecar.json"))
                                  ? here.parent_path().parent_path().parent_path() /
                                        "incoming/dflash2/v2_fixed.sidecar.json"
                                  : here.parent_path().parent_path().parent_path().parent_path() /
                                        "incoming/dflash2/v2_fixed.sidecar.json";
        std::error_code ec;
        if (!fs::exists(real, ec)) {
            std::printf("  skip: v2_fixed real-container cross-check (no %s on this machine)\n",
                        real.string().c_str());
        } else {
            const auto meas = DFlash2Sidecar::measure_backing_bytes(real);
            CHECK(meas == 2044951296ULL,
                  "v2_fixed inlet == 2,044,951,296 B == the arena the 249b load allocated (byte-exact)");
            CHECK(meas >> 20 == 1950ULL,
                  "v2_fixed backing prints 1950 MiB — the figure the 'dflash2 weights' line said, and the number the retired 1134 estimate missed by 816");
        }
    }

    {
        const auto c = emit_container(dir + "/legacy", drift_config(),
                                      [](nlohmann::json& m) {
                                          m["tensors"][0]["encoding"] = "w4g64_f16s@0";
                                      });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "retired w4g64_f16s@0 model must be rejected (re-emit q4g64_f16s)");
    }

    {
        const auto c = emit_container(dir + "/wrapf16", drift_config());
        const DFlash2Sidecar sidecar(c.manifest_path);
        CHECK(throws([&] { auto w = sidecar.host_weight("output_norm.weight"); }),
              "f16 rows must not wrap as Weight");
        CHECK(throws([&] { auto t = sidecar.host_tensor("blk.0.attn_q.weight"); }),
              "row-split rows must not wrap as f16 Tensor");
    }

    {
        const auto c = emit_container(dir + "/badsha", drift_config(),
                                      [](nlohmann::json& m) {
                                          m["source_gguf"]["sha256"] = "xyz";
                                      });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "malformed provenance sha256 must not load");
    }

    {
        using S = DFlash2Sidecar;
        auto ok  = [](std::string_view kind, std::int64_t decl, std::int64_t succ, std::int64_t pred,
                      std::int64_t target) {
            return S::vocab_space_refusal(kind, decl, succ, pred, target).empty();
        };
        CHECK(ok("original", 248320, 248320, 248320, 248320),
              "original-id codebooks + full-vocab target (the NVIDIA/z-lab pairing) is accepted");
        CHECK(ok("pruned", 141312, 141312, 141312, 141312),
              "pruned-remapped codebooks + the 141312-row pruned target is accepted");
        CHECK(!ok("original", 248320, 248320, 248320, 141312),
              "REFUSED: original-indexed codebooks against a pruned (141312-row) target — the "
              "2026-10-09 organ");
        CHECK(!ok("pruned", 141312, 141312, 141312, 248320),
              "REFUSED: pruned-remapped codebooks against a full-vocab target");
        CHECK(!ok("pruned", 141312, 248320, 248320, 141312),
              "REFUSED: manifest says pruned/141312 but the codebooks still have 248320 rows");
        CHECK(!ok("original", 248320, 141312, 141312, 141312),
              "REFUSED: manifest says original but the codebooks were truncated (undeclared remap)");
        CHECK(!ok("original", 248320, 248320, 141312, 248320),
              "REFUSED: predecessor/successor codebooks disagree on row count");
        CHECK(!ok("remapped-v2", 141312, 141312, 141312, 141312),
              "REFUSED: an unknown vocab_space kind never passes by default");
        CHECK(S::vocab_space_refusal("original", 248320, 248320, 248320, 141312)
                      .find("pruned") != std::string::npos,
              "the refusal names the cause (pruned vocabulary) so it is actionable from a log line");

        const std::string shaA(64, 'a'), shaB(64, 'b');
        CHECK(S::vocab_tokenizer_refusal("pruned", shaA, shaA).empty(),
              "pruned sidecar + the SAME embedded tokenizer is accepted");
        CHECK(!S::vocab_tokenizer_refusal("pruned", shaA, shaB).empty(),
              "REFUSED: pruned sidecar built for tokenizer A, artifact embeds tokenizer B (same row count, "
              "different numbering - the class the row check cannot see)");
        CHECK(S::vocab_tokenizer_refusal("pruned", "", shaA).find("must declare") != std::string::npos,
              "REFUSED: a pruned sidecar that does not declare its tokenizer (and says why, not just 'mismatch')");
        CHECK(S::vocab_tokenizer_refusal("pruned", shaA, "").find("could not be hashed") != std::string::npos,
              "REFUSED: an artifact tokenizer that could not be hashed (unverifiable is not verified)");
        CHECK(S::vocab_tokenizer_refusal("original", "", "").empty() &&
                  S::vocab_tokenizer_refusal("original", shaA, shaB).empty(),
              "an original-id sidecar makes no tokenizer claim, so there is nothing to check");

        {
            const auto c = emit_container(dir + "/vs_absent", drift_config());
            const DFlash2Sidecar d(c.manifest_path);
            CHECK(d.vocab_space_kind() == "original" && d.vocab_space_rows() == 248320,
                  "no vocab_space block == original ids / 248320 rows (every legacy sidecar)");
            CHECK(throws([&] { d.require_vocab_space(248320); }),
                  "bind guard refuses a container whose codebooks cannot be the declared id space");
            ::setenv("STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH", "1", 1);
            bool warned_not_thrown = true;
            try { d.require_vocab_space(141312); } catch (...) { warned_not_thrown = false; }
            ::unsetenv("STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH");
            CHECK(warned_not_thrown,
                  "STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH=1 downgrades the refusal to a warning "
                  "(RED-capture runs only)");
            CHECK(throws([&] { d.require_vocab_space(141312); }),
                  "...and the override is per-process env, not sticky: unset -> refuses again");
        }
        {
            const auto c = emit_container(dir + "/vs_pruned", drift_config(), [](nlohmann::json& m) {
                m["vocab_space"] = {{"kind", "pruned"},
                                    {"rows", 141312},
                                    {"map_sha256", "ab"},
                                    {"target_tokenizer_sha256", "cd"}};
            });
            const DFlash2Sidecar d(c.manifest_path);
            CHECK(d.vocab_space_kind() == "pruned" && d.vocab_space_rows() == 141312 &&
                      d.vocab_space_tokenizer_sha256() == "cd",
                  "a declared vocab_space block round-trips through the loader");
            CHECK(throws([&] { d.require_vocab_tokenizer(std::string(64, 'e')); }),
                  "bind-time tokenizer identity refuses a different embedded tokenizer");
            CHECK(!throws([&] { d.require_vocab_tokenizer("cd"); }),
                  "bind-time tokenizer identity accepts the declared tokenizer");
        }
        {
            const auto c = emit_container(dir + "/vs_bad", drift_config(), [](nlohmann::json& m) {
                m["vocab_space"] = {{"kind", "scrambled"}, {"rows", 141312}};
            });
            CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
                  "an unknown vocab_space.kind refuses at load");
        }
    }

    if (failures != 0) {
        std::printf("dflash2 sidecar loader: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("dflash2 sidecar loader: %d assertions hold, %d of them refusal "
                "checks (computed, not asserted in prose)\n", assertions, rejects);
    return 0;
}
