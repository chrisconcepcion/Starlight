#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"


#include <filesystem>
#include <iostream>
#include <array>
#include <algorithm>
#include <variant>
#include <cstdint>

using namespace starlight;
using namespace starlight::targets::qwen3_6_27b;
using namespace starlight::targets::qwen3_6_27b::detail;

int main() {
    const std::filesystem::path path =
        "/coringa/junkers/models/qwen3_8_27b.starlight";

    if (!std::filesystem::is_regular_file(path)) {
        std::cerr << "artifact not found: " << path << "\n";
        return 2;
    }

    artifact::Reader reader(path);

    const auto profile =
        WeightsProfile::Qwen38GroupwiseInt;

    artifact::Binder binder(reader);

    starlight::targets::qwen3_6::StartupFeatures features{
        .vision = false,
        .speculative = SpeculativeBackend::None,
        .proposal_head = ProposalHead::Full,
    };

    ArtifactLoadPlan plan =
        bind_artifact(
            binder,
            profile,
            features);

    const auto& m = plan.materialization;

    if (plan.bindings.text_layers.size() != 64) {
        std::cerr << "FAIL layer count\n";
        return 4;
    }

    if (m.object_count == 0 ||
        m.device_objects.empty() ||
        m.device_capacity_bytes == 0) {
        std::cerr << "FAIL empty materialization plan\n";
        return 5;
    }

    std::size_t full_attn = 0;
    std::size_t gdn = 0;

    for (const auto& layer : plan.bindings.text_layers) {
        if (layer.is_full_attention)
            ++full_attn;
        else
            ++gdn;
    }

    if (full_attn != 16 || gdn != 48) {
        std::cerr
            << "FAIL layer topology full_attn="
            << full_attn
            << " gdn="
            << gdn
            << "\n";
        return 6;
    }


    std::vector<std::uint64_t> object_bytes(m.object_count, 0);

    for (const auto& dm : m.device_objects) {
        if (dm.object.index >= object_bytes.size()) {
            std::cerr << "FAIL invalid materialization handle\n";
            return 7;
        }
        object_bytes[dm.object.index] = dm.bytes;
    }

    const auto hbytes = [&](artifact::ObjectHandle h) -> std::uint64_t {
        if (h.index >= object_bytes.size()) {
            std::cerr << "FAIL handle outside object table: " << h.index << "\n";
            std::exit(8);
        }
        return object_bytes[h.index];
    };

    const auto wbytes = [&](const WeightPlan& w) -> std::uint64_t {
        return hbytes(w.object);
    };

    std::array<std::uint64_t, 64> layer_bytes{};

    for (std::size_t i = 0; i < plan.bindings.text_layers.size(); ++i) {
        const auto& layer = plan.bindings.text_layers[i];
        std::uint64_t bytes = 0;

        bytes += hbytes(layer.input_norm);

        if (layer.is_full_attention) {
            std::visit(
                [&](const auto& projection) {
                    using P = std::decay_t<decltype(projection)>;

                    if constexpr (std::is_same_v<P, SplitAttentionProjectionPlan>) {
                        bytes += wbytes(projection.query_key);
                        bytes += wbytes(projection.gate_value);
                    } else {
                        bytes += wbytes(projection.query_key_gate_value);
                    }
                },
                layer.attention.projection);

            bytes += hbytes(layer.attention.query_norm);
            bytes += hbytes(layer.attention.key_norm);
            bytes += wbytes(layer.attention.output);
        } else {
            bytes += hbytes(layer.gdn.a_log);
            bytes += hbytes(layer.gdn.dt_bias);
            bytes += hbytes(layer.gdn.convolution);

            std::visit(
                [&](const auto& projection) {
                    using P = std::decay_t<decltype(projection)>;

                    if constexpr (std::is_same_v<P, SplitGdnControlProjectionPlan>) {
                        bytes += wbytes(projection.a_projection);
                        bytes += wbytes(projection.b_projection);
                    } else {
                        bytes += wbytes(projection.a_b_projection);
                    }
                },
                layer.gdn.control_projection);

            std::visit(
                [&](const auto& projection) {
                    using P = std::decay_t<decltype(projection)>;

                    if constexpr (std::is_same_v<P, SplitGdnInputProjectionPlan>) {
                        bytes += wbytes(projection.query_key);
                        bytes += wbytes(projection.value_z);
                    } else {
                        bytes += wbytes(projection.query_key_value_z);
                    }
                },
                layer.gdn.input_projection);

            bytes += hbytes(layer.gdn.norm);
            bytes += wbytes(layer.gdn.output);
        }

        bytes += hbytes(layer.post_attention_norm);
        bytes += wbytes(layer.mlp.gate_up);
        bytes += wbytes(layer.mlp.down);

        layer_bytes[i] = bytes;
    }

    const std::uint64_t embedding_bytes =
        wbytes(plan.bindings.token_embedding);

    const std::uint64_t final_norm_bytes =
        hbytes(plan.bindings.final_norm);

    const std::uint64_t output_head_bytes =
        wbytes(plan.bindings.output_head);

    std::cout << "\n=== TEXT RESIDENCY ===\n";
    std::cout << "embedding=" << embedding_bytes << "\n";
    std::cout << "final_norm=" << final_norm_bytes << "\n";
    std::cout << "output_head=" << output_head_bytes << "\n";

    std::uint64_t text_layer_total = 0;

    for (std::size_t i = 0; i < layer_bytes.size(); ++i) {
        text_layer_total += layer_bytes[i];

        std::cout
            << "layer[" << i << "]="
            << layer_bytes[i]
            << (plan.bindings.text_layers[i].is_full_attention ? " full" : " gdn")
            << "\n";
    }

    std::cout
        << "layers_total=" << text_layer_total
        << "\n";

    std::uint64_t prefix = 0;

    std::uint64_t best_max = UINT64_MAX;
    std::size_t best_cut = 0;
    std::uint64_t best_gpu0 = 0;
    std::uint64_t best_gpu1 = 0;

    std::cout << "\n=== CUT CANDIDATES ===\n";

    for (std::size_t cut = 0; cut <= 64; ++cut) {
        if (cut > 0)
            prefix += layer_bytes[cut - 1];

        const std::uint64_t suffix =
            text_layer_total - prefix;

        const std::uint64_t gpu0 =
            embedding_bytes + prefix;

        const std::uint64_t gpu1 =
            suffix + final_norm_bytes + output_head_bytes;

        const std::uint64_t peak =
            std::max(gpu0, gpu1);

        if (peak < best_max) {
            best_max = peak;
            best_cut = cut;
            best_gpu0 = gpu0;
            best_gpu1 = gpu1;
        }

        if (cut >= 24 && cut <= 40) {
            std::cout
                << "cut=" << cut
                << " gpu0=" << gpu0
                << " gpu1=" << gpu1
                << " max=" << peak
                << "\n";
        }
    }

    constexpr double GiB =
        1024.0 * 1024.0 * 1024.0;

    std::cout
        << "\n=== BEST CUT ===\n"
        << "cut=" << best_cut
        << " gpu0_bytes=" << best_gpu0
        << " gpu1_bytes=" << best_gpu1
        << " gpu0_GiB=" << (double(best_gpu0) / GiB)
        << " gpu1_GiB=" << (double(best_gpu1) / GiB)
        << " max_GiB=" << (double(best_max) / GiB)
        << "\n\n";

    std::cout
        << "PASS Qwen3.8 real artifact load plan"
        << " objects=" << m.object_count
        << " device_objects=" << m.device_objects.size()
        << " host_objects=" << m.host_objects.size()
        << " device_bytes=" << m.device_capacity_bytes
        << " full_attn=" << full_attn
        << " gdn=" << gdn
        << "\n";

    return 0;
}
