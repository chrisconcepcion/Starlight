#include <starlight/targets/qwen3_6_27b/package.h>
#include <starlight/targets/qwen3_6/frontend_resources.h>
#include <starlight/targets/qwen3_6/prepared_prompt.h>

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_bind.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"
#include "targets/qwen3_6/impl/frontend/digest.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <stdexcept>
#include <string_view>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace starlight::targets::qwen3_6_27b::detail {

class LoadPlan::Impl {
public:
    Impl(WeightsProfile weights_profile_in, ArtifactLoadPlan target_plan)
        : weights_profile(weights_profile_in), plan(std::move(target_plan)) {}

    WeightsProfile weights_profile;
    ArtifactLoadPlan plan;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    if (impl_ == nullptr) { throw std::logic_error("target load plan is empty"); }
    return impl_->plan.materialization;
}

const qwen3_6::VocabDomain& LoadPlan::vocab_domain() const {
    if (impl_ == nullptr) { throw std::logic_error("target load plan is empty"); }
    return impl_->plan.bindings.vocab_domain;
}

LoadedModel::LoadedModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadedModel::~LoadedModel() = default;

}

namespace starlight::targets::qwen3_6_27b {
namespace {

constexpr ModelSamplingDefaults kQwen3_6Defaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 20,
                     .top_p             = 0.95F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 0.7F,
                     .top_k             = 20,
                     .top_p             = 0.80F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 1.5F,
                     .frequency_penalty = 0.0F},
};

constexpr ModelSamplingDefaults kQwen3_8Defaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 20,
                     .top_p             = 0.95F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 0.7F,
                     .top_k             = 20,
                     .top_p             = 0.80F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 1.5F,
                     .frequency_penalty = 0.0F},
};

constexpr std::size_t kQwen38DualGpuLayerCut = 32;

void mark_owner(std::vector<std::size_t>& owners, artifact::ObjectHandle object,
                std::size_t device) {
    if (object.index >= owners.size()) {
        throw std::logic_error("Qwen3.8 materialization handle is out of range");
    }
    const std::size_t unplaced = std::numeric_limits<std::size_t>::max();
    if (owners[object.index] != unplaced && owners[object.index] != device) {
        throw std::logic_error("Qwen3.8 materialization object has conflicting placement");
    }
    owners[object.index] = device;
}

void mark_weight_owner(std::vector<std::size_t>& owners, const detail::WeightPlan& weight,
                       std::size_t device) {
    mark_owner(owners, weight.object, device);
}

template <class Projection>
void mark_attention_projection_owner(std::vector<std::size_t>& owners,
                                     const Projection& projection, std::size_t device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, detail::SplitAttentionProjectionPlan>) {
        mark_weight_owner(owners, projection.query_key, device);
        mark_weight_owner(owners, projection.gate_value, device);
    } else {
        mark_weight_owner(owners, projection.query_key_gate_value, device);
    }
}

template <class Projection>
void mark_gdn_control_owner(std::vector<std::size_t>& owners, const Projection& projection,
                            std::size_t device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, detail::SplitGdnControlProjectionPlan>) {
        mark_weight_owner(owners, projection.a_projection, device);
        mark_weight_owner(owners, projection.b_projection, device);
    } else {
        mark_weight_owner(owners, projection.a_b_projection, device);
    }
}

template <class Projection>
void mark_gdn_input_owner(std::vector<std::size_t>& owners, const Projection& projection,
                          std::size_t device) {
    using T = std::decay_t<Projection>;
    if constexpr (std::is_same_v<T, detail::SplitGdnInputProjectionPlan>) {
        mark_weight_owner(owners, projection.query_key, device);
        mark_weight_owner(owners, projection.value_z, device);
    } else {
        mark_weight_owner(owners, projection.query_key_value_z, device);
    }
}

void mark_mlp_owner(std::vector<std::size_t>& owners, const detail::MlpPlan& mlp,
                    std::size_t device) {
    mark_weight_owner(owners, mlp.gate_up, device);
    mark_weight_owner(owners, mlp.down, device);
}

}

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kQwen3_6Defaults; }
    if (model == qwen3_8_model_id) { return kQwen3_8Defaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

bool admits_source_pinned_namespace(std::string_view weights_id) {
    static constexpr std::string_view prefix{"NEW groupwise-"};
    static constexpr std::string_view tail{"-src"};
    static constexpr std::array<std::string_view, 8> kSourceClasses{"r2c2", "q2-tier", "q3-tier",
                                                                    "user-recipe",
                                                                    "user-recipe-qmtp",
                                                                    "q1-tier",
                                                                    "q2-tier-l2",
                                                                    "user-recipe-q2emb"};
    if (weights_id.size() <= prefix.size() + tail.size() + 9) {
        return false;
    }
    if (weights_id.compare(0, prefix.size(), prefix) != 0) { return false; }
    const auto at = weights_id.rfind('@');
    if (at == std::string::npos || at + 1 + 8 != weights_id.size()) { return false; }
    if (weights_id.compare(at - tail.size(), tail.size(), tail) != 0) { return false; }
    const std::string_view cls = weights_id.substr(prefix.size(),
                                                   at - tail.size() - prefix.size());
    const std::string_view rev = weights_id.substr(at + 1);
    const auto is_hex = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    };
    if (!std::ranges::all_of(rev, is_hex)) { return false; }
    return std::find(kSourceClasses.begin(), kSourceClasses.end(), cls) !=
           kSourceClasses.end();
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id == model_id && identity.weights_id == "groupwise-int") {
        return WeightsProfile::Qwen36GroupwiseInt;
    }
    if (identity.model_id == qwen3_8_model_id &&
        (identity.weights_id == "groupwise-int" || identity.weights_id == "groupwise-q4-gptq" ||
         identity.weights_id == "groupwise-q4-rtn" || identity.weights_id == "groupwise-q3" ||
         identity.weights_id == "groupwise-int-5080" ||
         identity.weights_id == "NEW groupwise-r2c2-src@017b9c7a" ||
         identity.weights_id == "NEW groupwise-q2-tier-src@017b9c7a" ||
         identity.weights_id == "NEW groupwise-q3-tier-src@017b9c7a" ||
         admits_source_pinned_namespace(identity.weights_id))) {
        return WeightsProfile::Qwen38GroupwiseInt;
    }
    if (identity.model_id == model_id && identity.weights_id == "nvfp4") {
        return WeightsProfile::Qwen36Nvfp4;
    }
    if (identity.model_id == qwen3_8_model_id && identity.weights_id == "mxfp4") {
        return WeightsProfile::Qwen38Nvfp4;
    }
    if (identity.model_id == qwen3_8_model_id && identity.weights_id == "mxfp4v2") {
        return WeightsProfile::Qwen38Nvfp4;
    }
    if (identity.model_id == qwen3_8_model_id && identity.weights_id == "nvfp4") {
        return WeightsProfile::Qwen38Nvfp4;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return LoadPlan(std::make_unique<LoadPlan::Impl>(
        weights_profile,
        detail::bind_artifact(binder, weights_profile, qwen3_6::startup_features(options))));
}

std::unique_ptr<Package::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("target load plan is empty"); }
    auto impl = std::make_unique<LoadedModel::Impl>(
        plan.impl_->weights_profile, std::move(plan.impl_->plan.bindings), std::move(materialized));
    plan.impl_.reset();
    return std::unique_ptr<LoadedModel>(new LoadedModel(std::move(impl)));
}

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    if (options.speculative.backend == SpeculativeBackend::DFlash2) {
        if (options.dflash2_sidecar.empty()) {
            throw std::invalid_argument("DFlash2 backend requires --dflash2-sidecar");
        }
        static std::unique_ptr<starlight::DeviceBuffer> d2_backing;
        static std::unique_ptr<starlight::DeviceArena> d2_arena;
        const std::uint64_t d2_bytes =
            detail::DFlash2Sidecar::measure_backing_bytes(options.dflash2_sidecar);
        d2_backing = std::make_unique<starlight::DeviceBuffer>(
            static_cast<std::size_t>(d2_bytes));
        d2_arena   = std::make_unique<starlight::DeviceArena>(
            DeviceSpan{d2_backing->p, d2_backing->bytes});
        detail::DFlash2Sidecar sidecar(options.dflash2_sidecar);
        sidecar.require_vocab_tokenizer(
            sidecar.vocab_space_kind() == "pruned"
                ? qwen3_6::frontend_internal::sha256_hex(qwen3_6::frontend_internal::sha256(
                      std::string_view(model.impl_->data.frontend.tokenizer_json)))
                : std::string());
        detail::bind_dflash2_modelview(sidecar, model.impl_->data.runtime, *d2_arena);
    }
    return qwen3_6::make_frontend(model.impl_->data.frontend,
                                  qwen3_6::FrontendOptions{
                                      .vision_enabled = model.impl_->data.runtime.features.vision,
                                      .max_context    = options.max_context,
                                      .media_cache_bytes        = options.media_cache_bytes,
                                      .media_live_bytes         = options.media_live_bytes,
                                      .media_preprocess_threads = options.media_preprocess_threads,
                                      .vocab_rows               = static_cast<std::size_t>(model.impl_->data.runtime.vocab_domain.rows),
                                  });
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile weights_profile,
                                                        std::uint32_t output_rows) {
    return qwen3_6::make_sequence_planner<detail::Variant>(device, options, weights_profile,
                                                           output_rows);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return qwen3_6::create_program<detail::Variant>(
        model.impl_->data.runtime, model.impl_->weights_profile, std::move(plan), device);
}

}
