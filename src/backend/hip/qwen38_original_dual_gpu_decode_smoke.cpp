#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/gpu_runtime.h"
#include <starlight/targets/qwen3_6/runtime.h>
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace starlight;
using namespace starlight::targets::qwen3_6_27b::detail;
namespace qwen3_6 = starlight::targets::qwen3_6;

#define STARLIGHT_QWEN36_VARIANT ::starlight::targets::qwen3_6_27b::detail::Variant
#define STARLIGHT_QWEN36_RUNTIME_NS qwen3_6_27b_runtime
#include "targets/qwen3_6/impl/runtime/program.h"

namespace qwen_runtime =
    starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime;

namespace {

constexpr std::size_t kCut = 32;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kChecksum64 = 0xfb8f5975d677c5caULL;
constexpr std::uint64_t kChecksum128 = 0xf1e8349349ec36b6ULL;
constexpr std::uint64_t kChecksum256 = 0xee08fb293204c455ULL;

std::uint64_t logits_checksum(const Tensor& logits, DeviceContext& device) {
    constexpr std::size_t rows = static_cast<std::size_t>(Variant::TextConfig::output_rows);
    if (logits.dtype != DType::BF16 || logits.data == nullptr || logits.ne[0] != rows ||
        !logits.is_contiguous()) {
        throw std::runtime_error("original runtime logits tensor is invalid");
    }

    std::vector<std::uint16_t> host(rows);
    STARLIGHT_GPU_CHECK(gpu_set_device(device.device));
    STARLIGHT_GPU_CHECK(gpu_memcpy(host.data(), logits.data, host.size() * sizeof(host.front()),
                                GpuMemcpyDeviceToHost));

    std::uint64_t checksum = kFnvOffset;
    for (const std::uint16_t bits : host) {
        checksum ^= bits;
        checksum *= kFnvPrime;
    }
    return checksum;
}

void fold_decode_result(std::uint64_t& checksum, int position, TokenId token,
                        std::uint64_t logits) {
    checksum ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(position));
    checksum *= kFnvPrime;
    checksum ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(token));
    checksum *= kFnvPrime;
    checksum ^= logits;
    checksum *= kFnvPrime;
}

void mark(std::vector<int>& owners, artifact::ObjectHandle object, int device) {
    if (object.index >= owners.size()) { throw std::runtime_error("invalid artifact handle"); }
    if (owners[object.index] >= 0 && owners[object.index] != device) {
        throw std::runtime_error("conflicting object placement");
    }
    owners[object.index] = device;
}

void mark_weight(std::vector<int>& owners, const WeightPlan& weight, int device) {
    mark(owners, weight.object, device);
}

template <class Projection>
void mark_attention_projection(std::vector<int>& owners, const Projection& projection, int device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, SplitAttentionProjectionPlan>) {
        mark_weight(owners, projection.query_key, device);
        mark_weight(owners, projection.gate_value, device);
    } else {
        mark_weight(owners, projection.query_key_gate_value, device);
    }
}

template <class Projection>
void mark_gdn_control(std::vector<int>& owners, const Projection& projection, int device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, SplitGdnControlProjectionPlan>) {
        mark_weight(owners, projection.a_projection, device);
        mark_weight(owners, projection.b_projection, device);
    } else {
        mark_weight(owners, projection.a_b_projection, device);
    }
}

template <class Projection>
void mark_gdn_input(std::vector<int>& owners, const Projection& projection, int device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, SplitGdnInputProjectionPlan>) {
        mark_weight(owners, projection.query_key, device);
        mark_weight(owners, projection.value_z, device);
    } else {
        mark_weight(owners, projection.query_key_value_z, device);
    }
}

void mark_mlp(std::vector<int>& owners, const MlpPlan& mlp, int device) {
    mark_weight(owners, mlp.gate_up, device);
    mark_weight(owners, mlp.down, device);
}

std::vector<int> split_owners(const ArtifactLoadPlan& plan) {
    std::vector<int> owners(plan.materialization.object_count, -1);
    mark_weight(owners, plan.bindings.token_embedding, 0);
    for (std::size_t layer = 0; layer < plan.bindings.text_layers.size(); ++layer) {
        const auto& item = plan.bindings.text_layers[layer];
        const int device = layer < kCut ? 0 : 1;
        mark(owners, item.input_norm, device);
        mark(owners, item.post_attention_norm, device);
        mark_mlp(owners, item.mlp, device);
        if (item.is_full_attention) {
            std::visit([&](const auto& p) { mark_attention_projection(owners, p, device); },
                       item.attention.projection);
            mark(owners, item.attention.query_norm, device);
            mark(owners, item.attention.key_norm, device);
            mark_weight(owners, item.attention.output, device);
        } else {
            mark(owners, item.gdn.a_log, device);
            mark(owners, item.gdn.dt_bias, device);
            mark(owners, item.gdn.convolution, device);
            mark(owners, item.gdn.norm, device);
            mark_weight(owners, item.gdn.output, device);
            std::visit([&](const auto& p) { mark_gdn_control(owners, p, device); },
                       item.gdn.control_projection);
            std::visit([&](const auto& p) { mark_gdn_input(owners, p, device); },
                       item.gdn.input_projection);
        }
    }
    mark(owners, plan.bindings.final_norm, 1);
    mark_weight(owners, plan.bindings.output_head, 1);
    for (const auto& object : plan.materialization.device_objects) {
        if (owners[object.object.index] < 0) {
            throw std::runtime_error("unplaced materialization object");
        }
    }
    return owners;
}

int main_impl() {
    constexpr const char* artifact_path = "/coringa/junkers/models/qwen3_8_27b.starlight";
    artifact::Reader reader(artifact_path);
    artifact::Binder binder(reader);
    const qwen3_6::StartupFeatures features{
        .vision = false, .speculative = SpeculativeBackend::None, .proposal_head = ProposalHead::Full};
    ArtifactLoadPlan load_plan =
        bind_artifact(binder, WeightsProfile::Qwen38GroupwiseInt, features);
    const std::vector<int> owners = split_owners(load_plan);

    DeviceContext gpu0(0);
    DeviceContext gpu1(1);
    std::array<DeviceContext*, 2> devices{&gpu0, &gpu1};
    artifact::DevicePlacement placement = [&](artifact::ObjectHandle object) {
        return static_cast<std::size_t>(owners.at(object.index));
    };
    auto materialized = artifact::materialize(reader, load_plan.materialization,
                                               std::span<DeviceContext*>(devices),
                                               std::move(placement));
    LoadedModelData model(std::move(load_plan.bindings), std::move(materialized));

    EngineOptions options;
    options.device = 0;
    options.max_context = 256;
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(256);
    options.max_concurrency = 1;
    options.prefill_chunk = 128;
    options.use_cuda_graph = false;
    options.speculative.backend = SpeculativeBackend::None;
    auto planner = qwen3_6::make_sequence_planner<Variant>(
        gpu0, options, WeightsProfile::Qwen38GroupwiseInt);
    const std::uint32_t page_groups = planner.capacity_curve().minimum_main_page_groups;
    auto sequence_plan = std::move(planner).finalize(page_groups);
    qwen_runtime::ProgramImplCore program(model.runtime, *sequence_plan.impl_, gpu0, &gpu1);

    auto frontend = qwen3_6::make_frontend(
        model.frontend, qwen3_6::FrontendOptions{.vision_enabled = false, .max_context = 256});
    auto prompt = frontend.prepare_tokens({0});
    auto prompt_data = qwen3_6::PreparedPromptAccess::take(std::move(prompt));
    runtime::ResolvedExecutionOptions execution;
    execution.sampling.temperature = 0.0F;
    execution.sampling.top_k = 1;
    execution.sampling.top_p = 1.0F;
    execution.sampling.min_p = 0.0F;
    execution.requested_output_tokens = 256;
    auto base = program.plan_request_base(prompt_data, execution);
    auto request = program.plan_request_for_lane(0, prompt_data, base);
    std::vector<std::byte> transient(request.summary().transient_bytes);
    runtime::TransientRegion region{transient.data(), transient.size(),
                                    request.summary().transient_alignment};
    auto first =
        program.start_prefill_lane(0, std::move(prompt_data), std::move(request), region);
    if (first.round.tokens.size() != 1 || first.round.tokens.front() != 49276) {
        throw std::runtime_error("original dual-GPU token0 mismatch");
    }
    gpu0.synchronize();
    gpu1.synchronize();
    std::uint64_t sequence_checksum = kFnvOffset;
    fold_decode_result(sequence_checksum, 0, first.round.tokens.front(),
                       logits_checksum(program.io.logits, gpu0));
    std::cout << "PASS ORIGINAL DUAL GPU TOKEN0 output_token=49276\n";

    program.resolve_prefill_lane(0, false);
    const std::array<std::uint32_t, 1> lanes{0};
    const std::array<std::uint32_t, 1> accepted{1};
    const std::array<std::uint8_t, 1> not_terminal{0};
    const std::array<std::uint8_t, 1> terminal{1};
    const std::array<std::uint8_t, 1> not_cancelled{0};

    for (int position = 1; position < 256; ++position) {
        const std::array<runtime::RoundBudget, 1> budgets{{runtime::RoundBudget{
            .generated_tokens_remaining = static_cast<std::uint32_t>(256 - position)}}};
        const auto round = program.decode_batch(lanes, budgets);
        gpu0.synchronize();
        gpu1.synchronize();
        if (round.tokens.size() != 1) {
            throw std::runtime_error("original dual-GPU decode returned an invalid extent");
        }
        const TokenId token = round.tokens.front();
        if (position == 1 && token != 2349) {
            throw std::runtime_error("original dual-GPU token1 mismatch");
        }
        fold_decode_result(sequence_checksum, position, token,
                           logits_checksum(program.io.ordinary->logits, gpu0));

        if (position == 1) {
            std::cout << "PASS ORIGINAL DUAL GPU SECOND TOKEN output_token=2349\n";
        }
        if (position == 63) {
            if (token != 15 || sequence_checksum != kChecksum64) {
                throw std::runtime_error("original dual-GPU 64-position divergence token=" +
                                         std::to_string(token) + " checksum=0x" + [&] {
                                             char buf[17];
                                             std::snprintf(buf, sizeof(buf), "%llx",
                                                           static_cast<unsigned long long>(
                                                               sequence_checksum));
                                             return std::string(buf);
                                         }());
            }
            std::cout << "PASS ORIGINAL DUAL GPU 64 positions=64 final_token=15 checksum=0x"
                      << std::hex << sequence_checksum << std::dec << '\n';
        } else if (position == 127) {
            if (token != 15 || sequence_checksum != kChecksum128) {
                throw std::runtime_error("original dual-GPU 128-position divergence");
            }
            std::cout << "PASS ORIGINAL DUAL GPU 128 positions=128 final_token=15 checksum=0x"
                      << std::hex << sequence_checksum << std::dec << '\n';
        } else if (position == 255) {
            if (token != 15 || sequence_checksum != kChecksum256) {
                throw std::runtime_error("original dual-GPU 256-position divergence");
            }
            std::cout << "PASS ORIGINAL DUAL GPU 256 positions=256 final_token=15 checksum=0x"
                      << std::hex << sequence_checksum << std::dec << '\n';
        }

        program.resolve_pending_batch(lanes, accepted,
                                      position == 255 ? terminal : not_terminal, not_cancelled);
    }
    return 0;
}

}

int main() {
    try {
        return main_impl();
    } catch (const std::exception& error) {
        std::cerr << "FAIL ORIGINAL DUAL GPU " << error.what() << '\n';
        return 1;
    }
}
