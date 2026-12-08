#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "core/device.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

using namespace starlight;
using namespace starlight::targets::qwen3_6_27b::detail;

namespace {

constexpr std::size_t kLayerCut = 32;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime  = 1099511628211ULL;

void hip_check(hipError_t error, const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
    }
}

std::uint64_t checksum(std::span<const std::byte> bytes) {
    std::uint64_t result = kFnvOffset;
    for (const std::byte byte : bytes) {
        result ^= std::to_integer<std::uint8_t>(byte);
        result *= kFnvPrime;
    }
    return result;
}

std::vector<std::byte> representative_bytes(std::span<const std::byte> bytes) {
    constexpr std::size_t kRange = 4096;
    if (bytes.size() <= 3 * kRange) { return std::vector<std::byte>(bytes.begin(), bytes.end()); }
    std::vector<std::byte> result;
    result.reserve(3 * kRange);
    result.insert(result.end(), bytes.begin(), bytes.begin() + kRange);
    result.insert(result.end(), bytes.begin() + bytes.size() / 2,
                  bytes.begin() + bytes.size() / 2 + kRange);
    result.insert(result.end(), bytes.end() - kRange, bytes.end());
    return result;
}

struct Representative {
    const char* label;
    artifact::ObjectHandle object;
    const void* pointer;
    std::uint64_t bytes;
    int expected_device;
};

void mark_handle(std::vector<int>& owners, artifact::ObjectHandle handle, int device) {
    if (handle.index >= owners.size()) { throw std::runtime_error("invalid Qwen object handle"); }
    if (owners[handle.index] != -1 && owners[handle.index] != device) {
        throw std::runtime_error("Qwen object received conflicting device placements");
    }
    owners[handle.index] = device;
}

void mark_weight(std::vector<int>& owners, const WeightPlan& weight, int device) {
    mark_handle(owners, weight.object, device);
}

void mark_layer(std::vector<int>& owners, const TextLayerPlan& layer, int device) {
    mark_handle(owners, layer.input_norm, device);
    if (layer.is_full_attention) {
        std::visit(
            [&](const auto& projection) {
                using Projection = std::decay_t<decltype(projection)>;
                if constexpr (std::is_same_v<Projection, SplitAttentionProjectionPlan>) {
                    mark_weight(owners, projection.query_key, device);
                    mark_weight(owners, projection.gate_value, device);
                } else {
                    mark_weight(owners, projection.query_key_gate_value, device);
                }
            },
            layer.attention.projection);
        mark_handle(owners, layer.attention.query_norm, device);
        mark_handle(owners, layer.attention.key_norm, device);
        mark_weight(owners, layer.attention.output, device);
    } else {
        mark_handle(owners, layer.gdn.a_log, device);
        mark_handle(owners, layer.gdn.dt_bias, device);
        mark_handle(owners, layer.gdn.convolution, device);
        std::visit(
            [&](const auto& projection) {
                using Projection = std::decay_t<decltype(projection)>;
                if constexpr (std::is_same_v<Projection, SplitGdnControlProjectionPlan>) {
                    mark_weight(owners, projection.a_projection, device);
                    mark_weight(owners, projection.b_projection, device);
                } else {
                    mark_weight(owners, projection.a_b_projection, device);
                }
            },
            layer.gdn.control_projection);
        std::visit(
            [&](const auto& projection) {
                using Projection = std::decay_t<decltype(projection)>;
                if constexpr (std::is_same_v<Projection, SplitGdnInputProjectionPlan>) {
                    mark_weight(owners, projection.query_key, device);
                    mark_weight(owners, projection.value_z, device);
                } else {
                    mark_weight(owners, projection.query_key_value_z, device);
                }
            },
            layer.gdn.input_projection);
        mark_handle(owners, layer.gdn.norm, device);
        mark_weight(owners, layer.gdn.output, device);
    }
    mark_handle(owners, layer.post_attention_norm, device);
    mark_weight(owners, layer.mlp.gate_up, device);
    mark_weight(owners, layer.mlp.down, device);
}

std::vector<int> qwen38_split_owners(const ArtifactLoadPlan& plan) {
    std::vector<int> owners(plan.materialization.object_count, -1);
    mark_weight(owners, plan.bindings.token_embedding, 0);
    for (std::size_t layer = 0; layer < plan.bindings.text_layers.size(); ++layer) {
        mark_layer(owners, plan.bindings.text_layers[layer], layer < kLayerCut ? 0 : 1);
    }
    mark_handle(owners, plan.bindings.final_norm, 1);
    mark_weight(owners, plan.bindings.output_head, 1);
    for (const auto& object : plan.materialization.device_objects) {
        if (owners[object.object.index] < 0) {
            throw std::runtime_error("device object was not assigned a Qwen placement");
        }
    }
    return owners;
}

std::vector<Representative> representatives(const ArtifactLoadPlan& plan,
                                             const artifact::MaterializedArtifact& materialized) {
    const auto make_weight = [&](const char* label, const WeightPlan& weight, int device,
                                 std::int32_t rows, std::int32_t columns) {
        const Weight view = artifact::materialized_weight(materialized, weight.object, weight.format,
                                                          rows, columns);
        return Representative{label, weight.object, view.payload, view.payload_bytes, device};
    };
    std::vector<Representative> result;
    result.push_back(make_weight("embedding", plan.bindings.token_embedding, 0, 248320, 5120));
    const auto& layer0 = plan.bindings.text_layers[0];
    const auto& layer31 = plan.bindings.text_layers[31];
    const auto& layer32 = plan.bindings.text_layers[32];
    const auto& layer63 = plan.bindings.text_layers[63];
    result.push_back(make_weight("layer0", layer0.gdn.output, 0, 5120, 6144));
    result.push_back(make_weight("layer31", layer31.attention.output, 0, 5120, 6144));
    result.push_back(make_weight("layer32", layer32.gdn.output, 1, 5120, 6144));
    result.push_back(make_weight("layer63", layer63.attention.output, 1, 5120, 6144));
    const Tensor final_norm = artifact::materialized_tensor(materialized, plan.bindings.final_norm,
                                                            artifact::NumericFormat::BF16, {5120});
    result.push_back(Representative{"final_norm", plan.bindings.final_norm, final_norm.data,
                                    final_norm.bytes(), 1});
    result.push_back(make_weight("lm_head", plan.bindings.output_head, 1, 248320, 5120));
    return result;
}

std::vector<std::uint64_t> verify_materialization(
    const artifact::Reader& reader, const ArtifactLoadPlan& plan,
    const artifact::MaterializedArtifact& materialized, bool print_lines) {
    std::vector<std::uint64_t> checksums;
    for (const Representative& representative : representatives(plan, materialized)) {
        hipPointerAttribute_t attributes{};
        hip_check(hipPointerGetAttributes(&attributes, representative.pointer),
                  "hipPointerGetAttributes");
        if (attributes.device != representative.expected_device) {
            throw std::runtime_error(std::string("pointer for ") + representative.label +
                                     " belongs to unexpected device");
        }
        if (print_lines) {
            std::cout << "PASS " << representative.label << " device=" << attributes.device << '\n';
        }

        const auto payload = reader.payload(reader.objects().at(representative.object.index)).data;
        if (payload.size() != representative.bytes) {
            throw std::runtime_error(std::string("payload size mismatch for ") + representative.label);
        }
        const std::vector<std::byte> expected = representative_bytes(payload);
        std::vector<std::byte> actual(expected.size());
        const std::size_t range = expected.size() == payload.size() ? 0 : 4096;
        if (expected.size() == payload.size()) {
            hip_check(hipSetDevice(representative.expected_device), "hipSetDevice copy");
            hip_check(hipMemcpy(actual.data(), representative.pointer, actual.size(), hipMemcpyDeviceToHost),
                      "hipMemcpy representative");
        } else {
            const std::array<std::size_t, 3> offsets{0, payload.size() / 2, payload.size() - range};
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                hip_check(hipSetDevice(representative.expected_device), "hipSetDevice copy");
                hip_check(hipMemcpy(actual.data() + i * range,
                                    static_cast<const std::byte*>(representative.pointer) + offsets[i],
                                    range, hipMemcpyDeviceToHost),
                          "hipMemcpy representative");
            }
        }
        if (actual != expected) {
            throw std::runtime_error(std::string("artifact/GPU byte mismatch for ") +
                                     representative.label);
        }
        const std::uint64_t digest = checksum(expected);
        checksums.push_back(digest);
        if (print_lines) {
            std::cout << "PASS " << representative.label << " bytes checksum=0x" << std::hex
                      << digest << std::dec << '\n';
        }
    }
    return checksums;
}

std::vector<std::uint64_t> materialize_once(const artifact::Reader& reader,
                                            const ArtifactLoadPlan& plan,
                                            const std::vector<int>& owners,
                                            DeviceContext& gpu0, DeviceContext& gpu1,
                                            bool print_lines) {
    std::array<DeviceContext*, 2> devices{&gpu0, &gpu1};
    artifact::DevicePlacement placement = [&](artifact::ObjectHandle object) {
        return static_cast<std::size_t>(owners.at(object.index));
    };
    auto materialized = artifact::materialize(reader, plan.materialization,
                                               std::span<DeviceContext*>(devices),
                                               std::move(placement));
    const auto capacities = materialized.device_capacity_by_device();
    if (capacities.size() != 2 || capacities[0] == 0 || capacities[1] == 0) {
        throw std::runtime_error("split materialization did not allocate both devices");
    }
    std::uint64_t payload_bytes = 0;
    for (const auto& object : plan.materialization.device_objects) {
        payload_bytes += object.bytes;
    }
    const std::uint64_t total_capacity = materialized.stats().device_capacity_bytes;
    const std::uint64_t alignment_budget =
        256ULL * plan.materialization.device_objects.size() + 4096ULL;
    if (capacities[0] >= payload_bytes || capacities[1] >= payload_bytes ||
        total_capacity > payload_bytes + alignment_budget) {
        throw std::runtime_error("split allocation is consistent with a duplicated model");
    }
    if (print_lines) {
        std::cout << "PASS split allocation gpu0_bytes=" << capacities[0]
                  << " gpu1_bytes=" << capacities[1] << " total=" << total_capacity
                  << " payload=" << payload_bytes << '\n';
    }
    return verify_materialization(reader, plan, materialized, print_lines);
}

}

int main() {
    try {
        constexpr const char* kArtifact = "/coringa/junkers/models/qwen3_8_27b.starlight";
        artifact::Reader reader(kArtifact);
        if (reader.identity().model_id != "qwen3.8-27b" ||
            reader.identity().weights_id != "groupwise-int") {
            throw std::runtime_error("unexpected artifact identity");
        }
        artifact::Binder binder(reader);
        const targets::qwen3_6::StartupFeatures features{
            .vision = false, .speculative = SpeculativeBackend::None, .proposal_head = ProposalHead::Full};
        ArtifactLoadPlan plan = bind_artifact(binder, WeightsProfile::Qwen38GroupwiseInt, features);
        const std::vector<int> owners = qwen38_split_owners(plan);

        DeviceContext gpu0(0);
        DeviceContext gpu1(1);
        const auto first = materialize_once(reader, plan, owners, gpu0, gpu1, true);
        const auto second = materialize_once(reader, plan, owners, gpu0, gpu1, false);
        if (first != second) { throw std::runtime_error("rematerialized bytes changed"); }
        std::cout << "PASS no full-model duplication total="
                  << plan.materialization.device_capacity_bytes << '\n';
        std::cout << "PASS rematerialization\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
