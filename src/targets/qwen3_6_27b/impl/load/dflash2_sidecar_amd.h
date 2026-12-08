#pragma once
#include "backend/hip/ops/q4_dot4_tags.h"

#include "artifact/reader.h"
#include "core/tensor.h"
#include "targets/qwen3_6_27b/impl/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::targets::qwen3_6_27b::detail {

[[nodiscard]] inline Tensor dflash2_require_bf16(const Tensor& t, const std::string& name) {
    if (t.dtype != DType::BF16) {
        throw std::runtime_error("DFlash2 bind: row '" + name + "' is stored as dtype " +
                                 std::to_string(static_cast<int>(t.dtype)) +
                                 " but its consumer requires BF16 (" +
                                 std::to_string(static_cast<int>(DType::BF16)) +
                                 "). Re-emit the sidecar: emit_sidecar.py writes "
                                 "tensor-class rows as bf16 since");
    }
    return t;
}

struct DFlash2SidecarRow {
    std::string name;
    std::string gguf_type;
    std::string encoding;
    std::array<std::int64_t, 4> ne{1, 1, 1, 1};
    std::int64_t elements    = 0;
    std::uint64_t offset     = 0;
    std::uint64_t blob_bytes = 0;
    std::array<std::int64_t, 2> shape{0, 0};
    std::int64_t group_size = 0;
};

class DFlash2Sidecar {
public:
    static constexpr int kContainerRev          = 1;
    static constexpr std::uint64_t kAlignment   = 256;
    static constexpr std::string_view kF16      = "f16";
    static constexpr std::string_view kBF16     = "bf16";
    static constexpr std::string_view kW4G64    = "w4g64_f16s@0";
    static constexpr std::string_view kW8G32    = "w8g32_f16s";
    static constexpr std::string_view kQ4G64    = "q4g64_f16s";
    static constexpr std::string_view kQ3G64    = "q3g64_f16s";
    static constexpr std::string_view kQ2G64    = "q2g64_f16s";
    bool q4_hadamard_rotated_ = false;
    static constexpr std::string_view kIQ4XS    = "iq4_xs";
    static constexpr std::string_view kIQ3S     = "iq3_s";
    static constexpr std::string_view kIQ3XXS   = "iq3_xxs";
    static constexpr std::string_view kNVFP4    = "nvfp4";
    static constexpr std::string_view kArchitecture = "dflash";

    explicit DFlash2Sidecar(const std::filesystem::path& manifest_path)
        : DFlash2Sidecar(manifest_path, true) {}

    [[nodiscard]] static std::uint64_t measure_backing_bytes(
        const std::filesystem::path& manifest_path) {
        DFlash2Sidecar probe(manifest_path, false);
        return probe.backing_bytes();
    }

    [[nodiscard]] std::uint64_t backing_bytes() const {
        return total_row_bytes() + kAlignment * static_cast<std::uint64_t>(rows_.size());
    }

 private:
    explicit DFlash2Sidecar(const std::filesystem::path& manifest_path, const bool load_blob) {
        std::ifstream mf(manifest_path);
        if (!mf.is_open()) {
            throw std::runtime_error("DFlash2 sidecar: cannot open manifest " +
                                     manifest_path.string());
        }
        nlohmann::json manifest;
        try {
            mf >> manifest;
        } catch (const nlohmann::json::exception& e) {
            throw std::runtime_error(std::string("DFlash2 sidecar: malformed manifest JSON: ") +
                                     e.what());
        }
        parse_and_validate(manifest, manifest_path);
        q4_hadamard_rotated_ = manifest.value("q4_hadamard_rotated", false);
        if (load_blob) load_blob_file(manifest_path);
    }

 public:

    const std::vector<DFlash2SidecarRow>& tensors() const { return rows_; }

    [[nodiscard]] const std::string& vocab_space_kind() const { return vocab_space_kind_; }
    [[nodiscard]] std::int64_t vocab_space_rows() const { return vocab_space_rows_; }
    [[nodiscard]] const std::string& vocab_space_tokenizer_sha256() const {
        return vocab_space_tokenizer_sha_;
    }

    [[nodiscard]] static std::string vocab_space_refusal(std::string_view kind,
                                                        std::int64_t declared_rows,
                                                        std::int64_t succ_rows,
                                                        std::int64_t pred_rows,
                                                        std::int64_t target_rows) {
        constexpr std::int64_t kOriginalRows = 248320;
        if (succ_rows != pred_rows) {
            return "selector_successor rows " + std::to_string(succ_rows) +
                   " != selector_predecessor rows " + std::to_string(pred_rows);
        }
        if (kind == "original") {
            if (succ_rows != kOriginalRows) {
                return "manifest declares original ids but the codebooks have " +
                       std::to_string(succ_rows) + " rows (expected " +
                       std::to_string(kOriginalRows) + ")";
            }
            if (target_rows != kOriginalRows) {
                return "the sidecar's selector codebooks are indexed by ORIGINAL token ids (" +
                       std::to_string(kOriginalRows) + " rows) but the target artifact has " +
                       std::to_string(target_rows) +
                       " rows — a pruned vocabulary that renumbers ids, so every codebook gather "
                       "would read another token's row (acceptance collapses ~25%, silently)";
            }
            return {};
        }
        if (kind == "pruned") {
            if (succ_rows != declared_rows) {
                return "manifest vocab_space.rows " + std::to_string(declared_rows) +
                       " != codebook rows " + std::to_string(succ_rows);
            }
            if (declared_rows != target_rows) {
                return "the sidecar's codebooks were remapped for a " +
                       std::to_string(declared_rows) + "-row pruned vocabulary but the target "
                       "artifact has " + std::to_string(target_rows) + " rows";
            }
            return {};
        }
        return "unknown vocab_space.kind '" + std::string(kind) + "'";
    }

    [[nodiscard]] static std::string vocab_tokenizer_refusal(std::string_view kind,
                                                             std::string_view declared_sha,
                                                             std::string_view artifact_sha) {
        if (kind != "pruned") { return {}; }
        if (declared_sha.empty()) {
            return "a pruned vocab_space block must declare target_tokenizer_sha256 (the numbering the "
                   "codebooks follow)";
        }
        if (artifact_sha.empty()) {
            return "the target artifact's tokenizer could not be hashed, so the codebook numbering "
                   "cannot be verified";
        }
        if (declared_sha != artifact_sha) {
            return "the sidecar's codebooks follow the tokenizer " + std::string(declared_sha.substr(0, 16)) +
                   "... but the target artifact embeds tokenizer " + std::string(artifact_sha.substr(0, 16)) +
                   "... (a different pruning of the vocabulary: every row would still be the wrong token's)";
        }
        return {};
    }

    void require_vocab_tokenizer(std::string_view artifact_tokenizer_sha256) const {
        const std::string why = vocab_tokenizer_refusal(vocab_space_kind_, vocab_space_tokenizer_sha_,
                                                        artifact_tokenizer_sha256);
        if (why.empty()) { return; }
        const std::string msg = "DFlash2 sidecar id-space mismatch: " + why +
                                ". Re-emit the sidecar against THIS artifact's tokenizer "
                                ".";
        const char* allow = std::getenv("STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH");
        if (allow != nullptr && allow[0] == '1') {
            std::fprintf(stderr, "[dflash2] WARNING (STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH=1): %s\n",
                         msg.c_str());
            return;
        }
        throw std::runtime_error(msg);
    }

    void require_vocab_space(std::int64_t target_rows) const {
        const std::string why = vocab_space_refusal(
            vocab_space_kind_, vocab_space_rows_, row("selector_successor.weight").shape[0],
            row("selector_predecessor.weight").shape[0], target_rows);
        if (why.empty()) { return; }
        const std::string msg =
            "DFlash2 sidecar id-space mismatch: " + why +
            ". Re-emit the sidecar for this artifact: tools/convert/qwen3_8_27b/dflash2/"
            "emit_sidecar_from_recipe.py --vocab-map <vocab_map.py output> "
            ".";
        const char* allow = std::getenv("STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH");
        if (allow != nullptr && allow[0] == '1') {
            std::fprintf(stderr, "[dflash2] WARNING (STARLIGHT_D2_ALLOW_VOCAB_SPACE_MISMATCH=1): %s\n",
                         msg.c_str());
            return;
        }
        throw std::runtime_error(msg);
    }

    [[nodiscard]] const DFlash2SidecarRow& row(const std::string& name) const {
        for (const auto& r : rows_) {
            if (r.name == name) { return r; }
        }
        throw std::runtime_error("DFlash2 sidecar: unknown tensor '" + name + "'");
    }

    [[nodiscard]] std::span<const std::byte> blob(const std::string& name) const {
        const DFlash2SidecarRow& r = row(name);
        if (r.offset + r.blob_bytes > bin_.size()) {
            throw std::runtime_error("DFlash2 sidecar: row '" + name +
                                     "' range exceeds the blob file");
        }
        return std::span<const std::byte>(bin_.data() + r.offset, r.blob_bytes);
    }

    [[nodiscard]] Tensor host_tensor(const std::string& name,
                                     void* device_base = nullptr) const {
        const DFlash2SidecarRow& r = row(name);
        if (r.encoding != kF16 && r.encoding != kBF16) {
            throw std::runtime_error(
                "DFlash2 sidecar: row '" + name + "' uses encoding '" + r.encoding +
                "'; tensor wrap requires f16 or bf16");
        }
        const std::size_t elem_bytes = 2;
        Tensor t;
        t.data  = device_base != nullptr ? device_base
                                         : const_cast<std::byte*>(blob(name).data());
        if (r.encoding == kBF16) {
            t.dtype = DType::BF16;
        } else if (r.encoding == kF16) {
            t.dtype = DType::FP16;
        } else {
            throw std::runtime_error("DFlash2 sidecar: row '" + name +
                                     "' has no tensor dtype mapping (encoding '" +
                                     r.encoding + "')");
        }
        for (std::size_t i = 0; i < 4; ++i) { t.ne[i] = r.ne[i]; }
        t.nb[0] = elem_bytes;
        for (std::size_t i = 1; i < 4; ++i) { t.nb[i] = t.nb[i - 1] * t.ne[i - 1]; }
        return t;
    }

    [[nodiscard]] std::uint64_t total_row_bytes() const {
        std::uint64_t total = 0;
        for (const auto& r : rows_) {
            if (total > std::numeric_limits<std::uint64_t>::max() - r.blob_bytes) {
                throw std::overflow_error("DFlash2 sidecar: row byte total overflows uint64");
            }
            total += r.blob_bytes;
        }
        return total;
    }

    [[nodiscard]] Weight host_weight(const std::string& name,
                                     const void* device_base = nullptr) const {
        const DFlash2SidecarRow& r = row(name);
        if (r.encoding == kNVFP4) { return host_weight_nvfp4(r, device_base); }
        if (is_iq_encoding(r.encoding)) { return host_weight_iq(r, device_base); }
        const auto format      = rowsplit_format(r.encoding);
        const auto rows        = static_cast<std::int32_t>(r.shape[0]);
        const auto columns     = static_cast<std::int32_t>(r.shape[1]);
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(rows),
                                                 static_cast<std::uint64_t>(columns)};
        const artifact::RowSplitGeometry geometry = artifact::row_split_geometry(format, shape);
        if (r.blob_bytes != geometry.encoded_bytes) {
            throw std::runtime_error("DFlash2 sidecar: row '" + name + "' bytes " +
                                     std::to_string(r.blob_bytes) +
                                     " != engine row_split_geometry encoded_bytes " +
                                     std::to_string(geometry.encoded_bytes) +
                                     " (container/engine layout disagreement)");
        }
        const std::byte* bytes = device_base != nullptr
                                     ? static_cast<const std::byte*>(device_base)
                                     : blob(name).data();
        Weight out{};
        out.payload          = bytes;
        out.payload_bytes    = geometry.encoded_bytes;
        out.high_plane_bytes = geometry.high_plane_bytes;
        out.qtype            = qtype_for(format);
        out.layout           = QuantLayout::RowSplit;
        out.group_size       = static_cast<std::uint32_t>(geometry.group_size);
        out.qdata            = bytes;
        out.qhigh            = geometry.high_plane_bytes == 0 ? nullptr
                                                              : bytes + geometry.high_plane_offset;
        out.scales           = bytes + geometry.scale_plane_offset;
        out.n                = rows;
        out.k                = columns;
        out.group            = static_cast<std::int32_t>(geometry.group_size);
        out.scale_dtype      = DType::FP16;
        out.ndim             = 2;
        out.shape[0]         = rows;
        out.shape[1]         = columns;
        out.padded_shape[0]  = rows;
        out.padded_shape[1]  = static_cast<std::int32_t>(geometry.padded_columns);
        if (out.qtype == QType::Q4G64_F16S) {
            const bool tag = q4_hadamard_rotated_ &&
                             std::getenv("DOT4_SIDECAR_UNTAGGED") == nullptr;
            if (std::getenv("DOT4_ADDR_TRACE") != nullptr) {
                std::fprintf(stderr, "[X060] sidecar %s qdata=%p bytes=%zu tag=%d\n",
                             name.c_str(), static_cast<const void*>(out.qdata),
                             static_cast<std::size_t>(out.n) * out.padded_shape[1] / 2,
                             static_cast<int>(tag));
            }
            hip_backend::ops::q4_dot4_tag_weight_range(
                out.qdata, static_cast<std::size_t>(out.n) * out.padded_shape[1] / 2, tag);
        }
        return out;
    }

    [[nodiscard]] static bool is_rowsplit_encoding(std::string_view encoding) {
        return encoding == kW8G32 || encoding == kQ4G64 || encoding == kQ3G64 || encoding == kQ2G64;
    }

    [[nodiscard]] static bool is_iq_encoding(std::string_view encoding) {
        return encoding == kIQ4XS || encoding == kIQ3S || encoding == kIQ3XXS;
    }

    [[nodiscard]] static bool is_gemv_encoding(std::string_view encoding) {
        return is_rowsplit_encoding(encoding) || encoding == kNVFP4 || is_iq_encoding(encoding);
    }

    [[nodiscard]] bool has_iq_rows() const {
        return std::any_of(rows_.begin(), rows_.end(),
                           [](const DFlash2SidecarRow& r) { return is_iq_encoding(r.encoding); });
    }

private:
    [[nodiscard]] Weight host_weight_iq(const DFlash2SidecarRow& r, const void* device_base) const {
        const artifact::GgmlBlockGeometry geometry = iq_geometry(r);
        if (r.blob_bytes != geometry.encoded_bytes) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' bytes " +
                                     std::to_string(r.blob_bytes) +
                                     " != engine ggml_block_geometry encoded_bytes " +
                                     std::to_string(geometry.encoded_bytes) +
                                     " (container/engine layout disagreement)");
        }
        const std::byte* bytes = device_base != nullptr
                                     ? static_cast<const std::byte*>(device_base)
                                     : blob(r.name).data();
        const auto rows    = static_cast<std::int32_t>(r.shape[0]);
        const auto columns = static_cast<std::int32_t>(r.shape[1]);
        Weight out{};
        out.payload         = bytes;
        out.payload_bytes   = geometry.encoded_bytes;
        out.qtype           = qtype_for(iq_format(r.encoding));
        out.layout          = QuantLayout::GgmlBlocks;
        out.group_size      = static_cast<std::uint32_t>(geometry.block_weights);
        out.qdata           = bytes;
        out.n               = rows;
        out.k               = columns;
        out.group           = static_cast<std::int32_t>(geometry.block_weights);
        out.ndim            = 2;
        out.shape[0]        = rows;
        out.shape[1]        = columns;
        out.padded_shape[0] = rows;
        out.padded_shape[1] = columns;
        return out;
    }

    [[nodiscard]] static artifact::NumericFormat iq_format(std::string_view encoding) {
        if (encoding == kIQ4XS) { return artifact::NumericFormat::IQ4_XS; }
        if (encoding == kIQ3S) { return artifact::NumericFormat::IQ3_S; }
        if (encoding == kIQ3XXS) { return artifact::NumericFormat::IQ3_XXS; }
        throw std::runtime_error("DFlash2 sidecar: not an IQ encoding");
    }

    [[nodiscard]] static artifact::GgmlBlockGeometry iq_geometry(const DFlash2SidecarRow& r) {
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(r.shape[0]),
                                                 static_cast<std::uint64_t>(r.shape[1])};
        try {
            return artifact::ggml_block_geometry(iq_format(r.encoding), shape);
        } catch (const std::exception& e) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' cannot be an " + r.encoding +
                                     " row: " + e.what());
        }
    }

    [[nodiscard]] Weight host_weight_nvfp4(const DFlash2SidecarRow& r,
                                           const void* device_base) const {
        const artifact::BlockScaleGeometry geometry = nvfp4_geometry(r);
        if (r.blob_bytes != geometry.encoded_bytes) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' bytes " +
                                     std::to_string(r.blob_bytes) +
                                     " != engine block_scale_geometry encoded_bytes " +
                                     std::to_string(geometry.encoded_bytes) +
                                     " (container/engine layout disagreement)");
        }
        const std::span<const std::byte> host = blob(r.name);
        const float divisor = nvfp4_divisor(r, host);
        const std::byte* bytes = device_base != nullptr
                                     ? static_cast<const std::byte*>(device_base)
                                     : host.data();
        const auto rows    = static_cast<std::int32_t>(r.shape[0]);
        const auto columns = static_cast<std::int32_t>(r.shape[1]);
        Weight out{};
        out.payload             = bytes;
        out.payload_bytes       = geometry.encoded_bytes;
        out.qtype               = QType::NVFP4;
        out.layout              = QuantLayout::BlockScaleK16M128x4;
        out.group_size          = 16;
        out.qdata               = bytes;
        out.scales              = bytes + geometry.scale_plane_offset;
        out.n                   = rows;
        out.k                   = columns;
        out.group               = 16;
        out.scale_dtype         = DType::FP8_E4M3FN;
        out.ndim                = 2;
        out.shape[0]            = rows;
        out.shape[1]            = columns;
        out.padded_shape[0]     = rows;
        out.padded_shape[1]     = columns;
        out.weight_scale_divisor = divisor;
        out.input_scale_divisor  = 1.0f;
        return out;
    }

public:
    [[nodiscard]] static std::string unservable_refusal(const nlohmann::json& manifest) {
        const auto describe = [](const nlohmann::json& holder, std::string_view where) {
            std::string why = "the manifest (" + std::string(where) +
                              ") does not declare servable=true";
            if (const auto b = holder.find("blocker"); b != holder.end() && b->is_string()) {
                why += ": " + b->get<std::string>();
            }
            return why;
        };
        const auto is_staged = [](const nlohmann::json& holder) {
            const auto s = holder.find("servable");
            return s != holder.end() && !(s->is_boolean() && s->get<bool>());
        };
        if (is_staged(manifest)) { return describe(manifest, "top level"); }
        for (const auto& [key, value] : manifest.items()) {
            if (key.rfind("provenance", 0) == 0 && value.is_object() && is_staged(value)) {
                return describe(value, key);
            }
        }
        return {};
    }

private:
    static constexpr std::array<std::string_view, 6> kGlobalNames{
        "enc.output_norm.weight", "fc.weight",         "output_norm.weight",
        "selector_hidden.weight", "selector_predecessor.weight",
        "selector_successor.weight",
    };
    static constexpr std::array<std::string_view, 15> kPerBlockSuffixes{
        "attn_conv_base",  "attn_conv_proj.weight", "attn_k.weight",
        "attn_k_norm.weight", "attn_norm.weight",   "attn_output.weight",
        "attn_q.weight",   "attn_q_norm.weight",    "attn_v.weight",
        "ffn_conv_base",   "ffn_conv_proj.weight",  "ffn_down.weight",
        "ffn_gate.weight", "ffn_norm.weight",       "ffn_up.weight",
    };

    void parse_and_validate(const nlohmann::json& manifest,
                            const std::filesystem::path& manifest_path) {
        if (!manifest.is_object()) {
            throw std::runtime_error("DFlash2 sidecar: manifest is not a JSON object");
        }
        if (manifest.value("container_rev", 0) != kContainerRev) {
            throw std::runtime_error("DFlash2 sidecar: unsupported container_rev " +
                                     std::to_string(manifest.value("container_rev", 0)));
        }
        const auto alignment = manifest.value("alignment", std::uint64_t{0});
        if (alignment != kAlignment) {
            throw std::runtime_error("DFlash2 sidecar: alignment " + std::to_string(alignment) +
                                     " != 256");
        }
        if (const std::string staged = unservable_refusal(manifest); !staged.empty()) {
            const char* allow = std::getenv("STARLIGHT_D2_ALLOW_UNSERVABLE");
            if (allow != nullptr && allow[0] == '1') {
                std::fprintf(stderr,
                             "[dflash2] WARNING (STARLIGHT_D2_ALLOW_UNSERVABLE=1): %s - "
                             "A/B / diagnostic use only, never a served config\n",
                             staged.c_str());
            } else {
                throw std::runtime_error(
                    "DFlash2 sidecar: " + manifest_path.string() + " is a STAGED container: " +
                    staged + " (rename/flag it only after its A/B banks; "
                    "STARLIGHT_D2_ALLOW_UNSERVABLE=1 overrides for A/B runs)");
            }
        }
        const auto& source = manifest.at("source_gguf");
        const auto sha = source.value("sha256", std::string{});
        if (sha.size() != 64 ||
            sha.find_first_not_of("0123456789abcdef") != std::string::npos) {
            throw std::runtime_error("DFlash2 sidecar: source_gguf.sha256 missing/malformed");
        }

        const auto cfg_it = manifest.find("dflash2_config");
        if (cfg_it == manifest.end() || cfg_it->is_null()) {
            throw std::runtime_error(
                "DFlash2 sidecar: manifest dflash2_config absent — an incomplete "
                "container must not load (emit with a current emit_sidecar.py)");
        }
        if (cfg_it->value("architecture", std::string{}) != std::string(kArchitecture)) {
            throw std::runtime_error("DFlash2 sidecar: dflash2_config.architecture drift");
        }
        require_config_field(*cfg_it, "block_count", DFlash2Config::block_count);
        require_config_field(*cfg_it, "block_size", DFlash2Config::block_size);
        require_config_field(*cfg_it, "conv_kernel_size", DFlash2Config::conv_kernel_size);
        require_config_field(*cfg_it, "conv_group_size", DFlash2Config::conv_group_size);
        require_config_field(*cfg_it, "selector_rank", DFlash2Config::selector_rank);
        require_config_field(*cfg_it, "selector_top_k", DFlash2Config::selector_top_k);
        require_config_field(*cfg_it, "mask_token_id", DFlash2Config::mask_token_id);
        require_config_field(*cfg_it, "hidden", DFlash2Config::hidden);
        require_config_field(*cfg_it, "ffn", DFlash2Config::ffn);
        require_config_field(*cfg_it, "heads_q", DFlash2Config::heads_q);
        require_config_field(*cfg_it, "heads_kv", DFlash2Config::heads_kv);
        require_config_field(*cfg_it, "head_dim", DFlash2Config::head_dim);
        require_config_field(*cfg_it, "sliding_window", DFlash2Config::sliding_window);
        require_config_field(*cfg_it, "rope_freq_base", DFlash2Config::rope_freq_base);
        require_config_field(*cfg_it, "rms_eps", DFlash2Config::rms_eps);
        require_config_field(*cfg_it, "feature_rows", DFlash2Config::feature_rows);
        if (const auto layers_it = cfg_it->find("target_layers");
            layers_it == cfg_it->end() || !layers_it->is_array() ||
            layers_it->size() != DFlash2Config::target_feature_layers.size()) {
            throw std::runtime_error("DFlash2 sidecar: dflash2_config.target_layers drift");
        }
        for (std::size_t i = 0; i < DFlash2Config::target_feature_layers.size(); ++i) {
            const int declared = (*cfg_it)["target_layers"][i].get<int>();
            if (declared != DFlash2Config::target_feature_layers[i]) {
                const int expected_boundary = DFlash2Config::target_feature_layers[i] + 1;
                if (declared != expected_boundary) {
                    throw std::runtime_error("DFlash2 sidecar: dflash2_config.target_layers[" +
                                             std::to_string(i) + "] drift");
                }
            }
        }

        if (const auto vs = manifest.find("vocab_space"); vs != manifest.end() && vs->is_object()) {
            vocab_space_kind_ = vs->value("kind", std::string{});
            vocab_space_rows_ = vs->value("rows", std::int64_t{0});
            vocab_space_tokenizer_sha_ = vs->value("target_tokenizer_sha256", std::string{});
            if (vocab_space_kind_ != "original" && vocab_space_kind_ != "pruned") {
                throw std::runtime_error("DFlash2 sidecar: vocab_space.kind '" + vocab_space_kind_ +
                                         "' is neither 'original' nor 'pruned'");
            }
        }

        const auto& tensors = manifest.at("tensors");
        if (!tensors.is_array() || tensors.empty()) {
            throw std::runtime_error("DFlash2 sidecar: tensor table empty");
        }
        rows_.reserve(tensors.size());
        std::vector<std::string> seen;
        seen.reserve(tensors.size());
        for (const auto& t : tensors) {
            DFlash2SidecarRow r;
            r.name      = t.at("name").get<std::string>();
            r.gguf_type = t.value("gguf_type", std::string{});
            r.encoding  = t.at("encoding").get<std::string>();
            const auto& ne = t.at("ne");
            if (!ne.is_array() || ne.empty() || ne.size() > 4) {
                throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' bad ne");
            }
            for (std::size_t i = 0; i < 4; ++i) {
                r.ne[i] = i < ne.size() ? ne[i].get<std::int64_t>() : 1;
                if (r.ne[i] < 1) {
                    throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                             "' non-positive ne");
                }
            }
            r.elements   = t.at("elements").get<std::int64_t>();
            r.offset     = t.at("offset").get<std::uint64_t>();
            r.blob_bytes = t.at("bytes").get<std::uint64_t>();
            if (const auto it = t.find("shape"); it != t.end() && it->is_array()) {
                r.shape[0] = (*it)[0].get<std::int64_t>();
                r.shape[1] = (*it)[1].get<std::int64_t>();
            }
            if (const auto it = t.find("group_size"); it != t.end()) {
                r.group_size = it->get<std::int64_t>();
            }
            validate_row(r);
            seen.push_back(r.name);
            rows_.push_back(std::move(r));
        }

        if (seen.size() !=
            kGlobalNames.size() + DFlash2Config::block_count * kPerBlockSuffixes.size()) {
            throw std::runtime_error("DFlash2 sidecar: expected " +
                                     std::to_string(kGlobalNames.size() +
                                                    DFlash2Config::block_count *
                                                        kPerBlockSuffixes.size()) +
                                     " tensors, manifest has " + std::to_string(seen.size()));
        }
        std::vector<std::string> expected;
        expected.reserve(seen.size());
        for (const auto g : kGlobalNames) { expected.emplace_back(g); }
        for (int blk = 0; blk < DFlash2Config::block_count; ++blk) {
            for (const auto s : kPerBlockSuffixes) {
                expected.emplace_back("blk." + std::to_string(blk) + "." + std::string(s));
            }
        }
        for (const auto& want : expected) {
            bool found = false;
            for (const auto& got : seen) { found = found || got == want; }
            if (!found) {
                throw std::runtime_error("DFlash2 sidecar: manifest missing tensor '" + want +
                                         "'");
            }
        }
        for (const auto& got : seen) {
            bool known = false;
            for (const auto& want : expected) { known = known || got == want; }
            if (!known) {
                throw std::runtime_error("DFlash2 sidecar: manifest has unexpected tensor '" +
                                         got + "'");
            }
        }

    }

    void load_blob_file(const std::filesystem::path& manifest_path) {
        std::filesystem::path bin_path = manifest_path;
        bin_path.replace_extension(".bin");
        std::ifstream bf(bin_path, std::ios::binary);
        if (!bf.is_open()) {
            throw std::runtime_error("DFlash2 sidecar: cannot open blob file " +
                                     bin_path.string());
        }
        bf.seekg(0, std::ios::end);
        const auto bin_bytes = static_cast<std::uint64_t>(bf.tellg());
        bf.seekg(0, std::ios::beg);
        std::uint64_t tail = 0;
        for (const auto& r : rows_) { tail = std::max(tail, r.offset + r.blob_bytes); }
        if (bin_bytes < tail) {
            throw std::runtime_error("DFlash2 sidecar: blob file " + std::to_string(bin_bytes) +
                                     " B < manifest coverage " + std::to_string(tail) + " B");
        }
        bin_.resize(bin_bytes);
        if (!bf.read(reinterpret_cast<char*>(bin_.data()), static_cast<std::streamsize>(bin_.size()))) {
            throw std::runtime_error("DFlash2 sidecar: short read on " + bin_path.string());
        }
        for (const auto& r : rows_) {
            if (r.encoding == kNVFP4) { (void)nvfp4_divisor(r, blob(r.name)); }
        }
    }

    void validate_row(const DFlash2SidecarRow& r) const {
        if (r.encoding == kW4G64) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' uses the RETIRED "
                                     "w4g64_f16s@0 model (biased nibbles — not engine-conformant, "
                                     "§22.12); re-emit with q4g64_f16s");
        }
        if (r.encoding != kF16 && r.encoding != kBF16 && !is_gemv_encoding(r.encoding)) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' unknown encoding '" + r.encoding + "'");
        }
        if (r.offset % kAlignment != 0) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' offset not 256-aligned");
        }
        std::int64_t product = 1;
        for (const auto d : r.ne) { product *= d; }
        if (product != r.elements) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' elements != prod(ne)");
        }
        std::uint64_t want = 0;
        if (r.encoding == kF16 || r.encoding == kBF16) {
            want = static_cast<std::uint64_t>(r.elements) * 2;
        } else if (r.encoding == kNVFP4) {
            if (r.shape[0] <= 0 || r.shape[1] <= 0 || r.elements != r.shape[0] * r.shape[1]) {
                throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                         "' nvfp4 shape inconsistent with elements");
            }
            want = nvfp4_geometry(r).encoded_bytes;
        } else if (is_iq_encoding(r.encoding)) {
            if (r.shape[0] <= 0 || r.shape[1] <= 0 || r.elements != r.shape[0] * r.shape[1]) {
                throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                         "' iq shape inconsistent with elements");
            }
            if (r.shape[1] > 17408) {
                throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' is an " + r.encoding +
                                         " row with K = " + std::to_string(r.shape[1]) +
                                         " > 17408 (the IQ activation scratch): keep this row Q4G64");
            }
            want = iq_geometry(r).encoded_bytes;
        } else {
            if (r.shape[0] <= 0 || r.shape[1] <= 0 || r.elements != r.shape[0] * r.shape[1]) {
                throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                         "' row-split shape inconsistent with elements");
            }
            const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(r.shape[0]),
                                                     static_cast<std::uint64_t>(r.shape[1])};
            want = artifact::row_split_geometry(rowsplit_format(r.encoding), shape).encoded_bytes;
        }
        if (r.blob_bytes != want) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name + "' bytes " +
                                     std::to_string(r.blob_bytes) + " != encoding model " +
                                     std::to_string(want));
        }
    }

    [[nodiscard]] static artifact::NumericFormat rowsplit_format(std::string_view encoding) {
        if (encoding == kW8G32) { return artifact::NumericFormat::W8G32_F16S; }
        if (encoding == kQ4G64) { return artifact::NumericFormat::Q4G64_F16S; }
        if (encoding == kQ3G64) { return artifact::NumericFormat::Q3G64_F16S; }
        if (encoding == kQ2G64) { return artifact::NumericFormat::Q2G64_F16S; }
        throw std::runtime_error("DFlash2 sidecar: not a row-split encoding");
    }

    [[nodiscard]] static artifact::BlockScaleGeometry nvfp4_geometry(const DFlash2SidecarRow& r) {
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(r.shape[0]),
                                                 static_cast<std::uint64_t>(r.shape[1])};
        try {
            return artifact::block_scale_geometry(artifact::NumericFormat::NVFP4, shape);
        } catch (const std::exception& e) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' cannot be an nvfp4 row: " + e.what());
        }
    }

    [[nodiscard]] static float nvfp4_divisor(const DFlash2SidecarRow& r,
                                             std::span<const std::byte> host_row) {
        const artifact::BlockScaleGeometry geometry = nvfp4_geometry(r);
        if (geometry.weight_divisor_offset + 4 > host_row.size()) {
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' is shorter than its divisor trailer");
        }
        std::uint32_t bits = 0;
        for (int i = 3; i >= 0; --i) {
            bits = (bits << 8) | std::to_integer<std::uint32_t>(
                                     host_row[geometry.weight_divisor_offset + static_cast<std::size_t>(i)]);
        }
        const float divisor = std::bit_cast<float>(bits);
        if (!std::isfinite(divisor) || !(divisor > 0.0f)) {
            char hex[16];
            std::snprintf(hex, sizeof hex, "%08x", static_cast<unsigned>(bits));
            throw std::runtime_error("DFlash2 sidecar: row '" + r.name +
                                     "' nvfp4 divisor G is not finite and positive (bits 0x" +
                                     std::string(hex) + ")");
        }
        return divisor;
    }

    [[nodiscard]] static QType qtype_for(artifact::NumericFormat format) {
        switch (format) {
        case artifact::NumericFormat::W8G32_F16S: return QType::W8G32_F16S;
        case artifact::NumericFormat::Q4G64_F16S: return QType::Q4G64_F16S;
        case artifact::NumericFormat::Q3G64_F16S: return QType::Q3G64_F16S;
        case artifact::NumericFormat::Q2G64_F16S: return QType::Q2G64_F16S;
        case artifact::NumericFormat::IQ4_XS: return QType::IQ4_XS;
        case artifact::NumericFormat::IQ3_S: return QType::IQ3_S;
        case artifact::NumericFormat::IQ3_XXS: return QType::IQ3_XXS;
        default: throw std::runtime_error("DFlash2 sidecar: unmapped numeric format");
        }
    }

    template <typename T>
    void require_config_field(const nlohmann::json& cfg, const char* field, T want) const {
        const auto it = cfg.find(field);
        if (it == cfg.end()) {
            throw std::runtime_error(std::string("DFlash2 sidecar: dflash2_config.") + field +
                                     " absent");
        }
        const T got = it->get<T>();
        if (got != want) {
            throw std::runtime_error(std::string("DFlash2 sidecar: dflash2_config.") + field +
                                     " drift: manifest " + std::to_string(got) +
                                     " != config " + std::to_string(want));
        }
    }

    std::vector<DFlash2SidecarRow> rows_;
    std::vector<std::byte> bin_;
    std::string vocab_space_kind_ = "original";
    std::int64_t vocab_space_rows_ = 248320;
    std::string vocab_space_tokenizer_sha_;
};

}
