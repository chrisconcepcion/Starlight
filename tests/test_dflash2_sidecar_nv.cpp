#include "core/tensor.h"
#include "runtime/tp2/dflash2_idspace.h"
#include "targets/qwen3_6_27b/impl/config.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"

#include <starlight/targets/qwen3_6/model_view.h>

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string_view>
#include <array>
#include <tuple>
#include <utility>
#include <filesystem>
#include <fstream>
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

starlight::artifact::NumericFormat test_rowsplit_format(const std::string& encoding) {
    using starlight::artifact::NumericFormat;
    if (encoding == "q4g64_f16s") { return NumericFormat::Q4G64_F16S; }
    if (encoding == "q3g64_f16s") { return NumericFormat::Q3G64_F16S; }
    if (encoding == "q2g64_f16s") { return NumericFormat::Q2G64_F16S; }
    return NumericFormat::W8G32_F16S;
}

bool test_is_iq(const std::string& encoding) {
    return encoding == "iq4_xs" || encoding == "iq3_s" || encoding == "iq3_xxs";
}
starlight::artifact::NumericFormat test_iq_format(const std::string& encoding) {
    using starlight::artifact::NumericFormat;
    if (encoding == "iq4_xs") { return NumericFormat::IQ4_XS; }
    if (encoding == "iq3_s") { return NumericFormat::IQ3_S; }
    return NumericFormat::IQ3_XXS;
}

Container emit_container(const std::string& dir, nlohmann::json config,
                         const std::function<void(nlohmann::json&)>& mutate = nullptr,
                         const std::string& rowsplit_encoding = "w8g32_f16s") {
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
        nlohmann::json row;
        row["name"]     = name;
        row["gguf_type"] = is_rowsplit ? "Q8_0" : "F32";
        std::int64_t elements;
        if (is_f16_tensor) {
            row["encoding"] = "f16";
            row["ne"]       = std::vector<std::int64_t>{4};
            elements        = 4;
            row["elements"] = elements;
            row["offset"]   = append(std::string(elements * 2, '\0'), char(0xAB));
            row["bytes"]    = elements * 2;
        } else if (is_rowsplit && test_is_iq(rowsplit_encoding)) {
            const std::array<std::uint64_t, 2> shape{2, 256};
            const auto geometry = starlight::artifact::ggml_block_geometry(test_iq_format(rowsplit_encoding), shape);
            row["encoding"]   = rowsplit_encoding;
            row["ne"]         = std::vector<std::int64_t>{256, 2};
            row["shape"]      = std::vector<std::int64_t>{2, 256};
            row["group_size"] = geometry.block_weights;
            elements          = 512;
            row["elements"]   = elements;
            row["offset"]     = append(std::string(geometry.encoded_bytes, '\0'), char(0xCD));
            row["bytes"]      = geometry.encoded_bytes;
        } else if (is_rowsplit) {
            const std::array<std::uint64_t, 2> shape{2, 128};
            const auto geometry = starlight::artifact::row_split_geometry(test_rowsplit_format(rowsplit_encoding), shape);
            row["encoding"]   = rowsplit_encoding;
            row["ne"]         = std::vector<std::int64_t>{128, 2};
            row["shape"]      = std::vector<std::int64_t>{2, 128};
            row["group_size"] = geometry.group_size;
            elements          = 256;
            row["elements"]   = elements;
            row["offset"]     = append(std::string(geometry.encoded_bytes, '\0'), char(0xCD));
            row["bytes"]      = geometry.encoded_bytes;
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

    for (const char* encoding : {"q4g64_f16s", "q3g64_f16s", "q2g64_f16s"}) {
        const std::string enc = encoding;
        const auto c = emit_container(dir + "/rowsplit_" + enc, drift_config(), nullptr, enc);
        bool loaded = true;
        try {
            DFlash2Sidecar sidecar(c.manifest_path);
            const starlight::QType want = enc == "q4g64_f16s"   ? starlight::QType::Q4G64_F16S
                                       : enc == "q3g64_f16s" ? starlight::QType::Q3G64_F16S
                                                             : starlight::QType::Q2G64_F16S;
            const starlight::Weight w = sidecar.host_weight("blk.0.attn_q.weight");
            const std::array<std::uint64_t, 2> shape{2, 128};
            const auto geometry = starlight::artifact::row_split_geometry(test_rowsplit_format(enc), shape);
            CHECK(w.qtype == want && w.layout == starlight::QuantLayout::RowSplit,
                  "low-bit row wraps as Weight{<its QType>, RowSplit}");
            CHECK(w.n == 2 && w.k == 128 && w.group == 64 && w.payload_bytes == geometry.encoded_bytes &&
                      w.high_plane_bytes == geometry.high_plane_bytes,
                  "low-bit Weight geometry matches the engine row_split_geometry");
            CHECK((w.qhigh == nullptr) == (geometry.high_plane_bytes == 0),
                  "qhigh plane pointer exists exactly when the geometry has a high plane");
            CHECK(static_cast<const std::byte*>(w.scales) > static_cast<const std::byte*>(w.qdata),
                  "scale plane follows the code planes");
        } catch (const std::exception& e) {
            std::printf("  (%s) %s\n", encoding, e.what());
            loaded = false;
        }
        CHECK(loaded, "a container carrying this row-split encoding must load");
    }
    for (const char* encoding : {"iq4_xs", "iq3_s", "iq3_xxs"}) {
        const std::string enc = encoding;
        const auto c = emit_container(dir + "/iq_" + enc, drift_config(), nullptr, enc);
        bool loaded = true;
        try {
            DFlash2Sidecar sidecar(c.manifest_path);
            const starlight::QType want = enc == "iq4_xs" ? starlight::QType::IQ4_XS
                                       : enc == "iq3_s" ? starlight::QType::IQ3_S
                                                        : starlight::QType::IQ3_XXS;
            const starlight::Weight w = sidecar.host_weight("blk.0.attn_q.weight");
            const std::array<std::uint64_t, 2> shape{2, 256};
            const auto geometry = starlight::artifact::ggml_block_geometry(test_iq_format(enc), shape);
            CHECK(w.qtype == want && w.layout == starlight::QuantLayout::GgmlBlocks,
                  "IQ row wraps as Weight{<its QType>, GgmlBlocks}");
            CHECK(w.n == 2 && w.k == 256 && w.group == 256 && w.payload_bytes == geometry.encoded_bytes &&
                      w.qdata == w.payload,
                  "IQ Weight geometry matches the engine ggml_block_geometry (no planes)");
            CHECK(sidecar.has_iq_rows(), "a container with an IQ row reports has_iq_rows() (the iq_prewarm trigger)");
            CHECK(DFlash2Sidecar::is_gemv_encoding(enc), "an IQ encoding is a GEMV encoding (host_weight, not host_tensor)");
        } catch (const std::exception& e) {
            std::printf("  (%s) %s\n", encoding, e.what());
            loaded = false;
        }
        CHECK(loaded, "a container carrying this IQ encoding must load");

        const auto bad_bytes = emit_container(dir + "/iq_bad_bytes_" + enc, drift_config(), [](nlohmann::json& m) {
            for (auto& t : m["tensors"]) {
                if (t["name"] == "blk.0.attn_q.weight") { t["bytes"] = t["bytes"].get<std::int64_t>() + 1; }
            }
        }, enc);
        CHECK(throws([&] { DFlash2Sidecar s(bad_bytes.manifest_path); }),
              "an IQ row whose byte count disagrees with ggml_block_geometry must not load");
        const auto bad_k = emit_container(dir + "/iq_bad_k_" + enc, drift_config(), [](nlohmann::json& m) {
            for (auto& t : m["tensors"]) {
                if (t["name"] == "blk.0.attn_q.weight") {
                    t["ne"] = std::vector<std::int64_t>{128, 2};
                    t["shape"] = std::vector<std::int64_t>{2, 128};
                    t["elements"] = 256;
                }
            }
        }, enc);
        CHECK(throws([&] { DFlash2Sidecar s(bad_k.manifest_path); }),
              "an IQ row with K % 256 != 0 must not load");
        bool refused_by_name = false;
        const auto wide = emit_container(dir + "/iq_wide_" + enc, drift_config(), [](nlohmann::json& m) {
            for (auto& t : m["tensors"]) {
                if (t["name"] == "blk.0.attn_q.weight") {
                    t["ne"] = std::vector<std::int64_t>{17664, 2};
                    t["shape"] = std::vector<std::int64_t>{2, 17664};
                    t["elements"] = 35328;
                }
            }
        }, enc);
        ++rejects;
        try { DFlash2Sidecar s(wide.manifest_path); } catch (const std::exception& e) {
            refused_by_name = std::string(e.what()).find("17408") != std::string::npos;
        }
        CHECK(refused_by_name, "an IQ row with K > 17408 is refused, and the message names the 17408 limit");
    }
    {
        const auto c = emit_container(dir + "/iq_negative_control", drift_config());
        DFlash2Sidecar sidecar(c.manifest_path);
        CHECK(!sidecar.has_iq_rows(), "a container without IQ rows does not report has_iq_rows() (non-vacuous pair to the cell above)");
    }
    if (const char* dir_env = std::getenv("STARLIGHT_TEST_LOWBIT_SIDECAR_DIR"); dir_env != nullptr) {
        const std::string path = std::string(dir_env) + "/qwen38_27b_dflash2_zlab_mlp3i4.sidecar.json";
        if (!fs::exists(path)) {
            std::printf("  (skip %s: not present)\n", path.c_str());
        } else {
            bool ok = true;
            std::size_t xs = 0, s3 = 0;
            try {
                DFlash2Sidecar sidecar(path);
                for (const auto& r : sidecar.tensors()) {
                    xs += r.encoding == "iq4_xs" ? 1 : 0;
                    s3 += r.encoding == "iq3_s" ? 1 : 0;
                }
                const starlight::Weight w = sidecar.host_weight("blk.0.ffn_gate.weight");
                ok = sidecar.has_iq_rows() && w.qtype == starlight::QType::IQ3_S && w.n == 17408 && w.k == 5120;
            } catch (const std::exception& e) {
                std::printf("  (mlp3i4) %s\n", e.what());
                ok = false;
            }
            CHECK(ok && xs == 30 && s3 == 15, "the shipped MLP-IQ3_S drafter sidecar loads and carries 30 iq4_xs + 15 iq3_s rows");
        }
    }
    if (const char* dir_env = std::getenv("STARLIGHT_TEST_LOWBIT_SIDECAR_DIR"); dir_env != nullptr) {
        for (const auto& [file, encoding] :
             {std::pair<const char*, const char*>{"qwen38_27b_dflash2_zlab_q3g64_pruned.sidecar.json", "q3g64_f16s"},
              std::pair<const char*, const char*>{"qwen38_27b_dflash2_zlab_q2g64_pruned.sidecar.json", "q2g64_f16s"}}) {
            const std::string path = std::string(dir_env) + "/" + file;
            if (!fs::exists(path)) {
                std::printf("  (skip %s: not present)\n", path.c_str());
                continue;
            }
            bool ok = true;
            std::size_t low = 0;
            try {
                DFlash2Sidecar sidecar(path);
                for (const auto& r : sidecar.tensors()) { low += r.encoding == encoding ? 1 : 0; }
                (void)sidecar.host_weight("blk.0.attn_q.weight");
            } catch (const std::exception& e) {
                std::printf("  (%s) %s\n", file, e.what());
                ok = false;
            }
            CHECK(ok && low == 47, "the shipped low-bit sidecar loads and carries 47 rows of its encoding");
        }
    }

    {
        const auto c = emit_container(dir + "/badenc", drift_config(),
                                      [](nlohmann::json& m) {
                                          m["tensors"][0]["encoding"] = "nvfp4";
                                      });
        CHECK(throws([&] { DFlash2Sidecar s(c.manifest_path); }),
              "unknown encoding must not load (nvfp4 has no scale-formula answer)");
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

    {
        namespace t2 = starlight::runtime::tp2;
        using D2 = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
        CHECK(t2::dflash2_effective_mask_id(248320, D2::mask_token_id) == 248070,
              "full-vocab artifact keeps the trained mask id 248070");
        CHECK(t2::dflash2_effective_mask_id(141312, D2::mask_token_id) == 141141,
              "pruned P2 artifact (141312 rows) maps the mask token to pruned id 141141");
        CHECK(t2::dflash2_effective_mask_id(141148, D2::mask_token_id) == 141141,
              "any row count <= 141312 is the pruned space (first_pad = 141148)");
        CHECK(t2::dflash2_effective_mask_id(141313, D2::mask_token_id) == 248070,
              "one row past the pruned domain is NOT the pruned space");
        CHECK(t2::dflash2_effective_mask_id(0, D2::mask_token_id) == 248070,
              "an unknown row count is treated as the original id space");
        CHECK(t2::dflash2_effective_mask_id(141312, D2::mask_token_id) < 141312,
              "the pruned mask id is inside the pruned artifact's rows (the old probe's range check was not)");
        CHECK(D2::mask_token_id >= 141312,
              "the original-space mask id is OUTSIDE a pruned artifact's rows (the premise of the 2026-10-11 fix)");
    }

    if (failures != 0) {
        std::printf("dflash2 sidecar loader: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("dflash2 sidecar loader: %d assertions hold, %d of them refusal "
                "checks (computed, not asserted in prose)\n", assertions, rejects);
    return 0;
}
