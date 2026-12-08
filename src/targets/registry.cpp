#include "targets/registry.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/gpu_runtime.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace starlight::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".starlight") {
        throw std::invalid_argument("Starlight accepts only .starlight artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

artifact::LoadProgress artifact_progress(const LoadProgress& progress) {
    return artifact::LoadProgress{.callback = progress.callback};
}

std::size_t free_device_bytes(DeviceContext& device) {
    const int previous = gpu_current_device();
    STARLIGHT_GPU_CHECK(gpu_set_device(device.device));
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    STARLIGHT_GPU_CHECK(gpu_mem_get_info(&free_bytes, &total_bytes));
    if (previous >= 0 && previous != device.device) { STARLIGHT_GPU_CHECK(gpu_set_device(previous)); }
    return free_bytes;
}

std::size_t runtime_bytes_after_planned_weights(std::uint64_t weight_bytes,
                                                DeviceContext& device) {
    const std::size_t free_bytes = free_device_bytes(device);
    if (weight_bytes > free_bytes) {
        throw std::invalid_argument("model weights require " + std::to_string(weight_bytes) +
                                    " bytes of device memory, but only " +
                                    std::to_string(free_bytes) +
                                    " bytes are free before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

template <class Planner>
runtime::KvCapacityResolution resolve_with_host_tier(const EngineOptions& options,
                                                     const runtime::SequenceCapacityCurve& curve,
                                                     const Planner& planner,
                                                     std::size_t available_runtime_bytes) {
    if (options.kv_capacity.mode != KvCapacityMode::Explicit) {
        throw std::invalid_argument(
            "--kv-host-tier needs an explicit --kv-capacity: the tier is sized for a stated capacity, not for \"whatever fits\"");
    }
    runtime::KvCapacityResolution resolution = runtime::resolve_kv_capacity(
        options.kv_capacity, curve, std::numeric_limits<std::size_t>::max());
    constexpr std::uint32_t quantum = Planner::host_tier_quantum();
    if (resolution.main_page_groups % quantum != 0) {
        throw std::invalid_argument("--kv-host-tier needs a --kv-capacity that is a multiple of " +
                                    std::to_string(quantum * curve.main_page_tokens) + " tokens (" +
                                    std::to_string(quantum) + " page groups, one 2 MiB VMM granule of a KV code plane); " +
                                    std::to_string(options.kv_capacity.explicit_tokens) + " resolves to " +
                                    std::to_string(resolution.main_page_groups) + " page groups");
    }
    runtime::KvHostTierPolicy policy;
    policy.main_page_groups        = resolution.main_page_groups;
    policy.quantum                 = quantum;
    policy.forced_host_page_groups = options.kv_host_tier_pages;
    policy.headroom_bytes          = options.kv_host_tier_headroom_bytes;
    policy.minimum_device_page_groups = quantum;
    const runtime::KvHostTierResolution tier = runtime::resolve_kv_host_tier(
        policy, available_runtime_bytes, [&planner](std::uint32_t pages, std::uint32_t host) {
            return planner.device_reservation_bytes_for(pages, host);
        });
    resolution.runtime_reservation_bytes    = tier.device_reservation_bytes;
    resolution.available_after_weights_bytes = available_runtime_bytes;
    resolution.automatic_headroom_bytes     = options.kv_host_tier_headroom_bytes;
    resolution.planned_slack_bytes          = tier.headroom_applied_bytes;
    resolution.host_page_groups             = tier.host_page_groups;
    return resolution;
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& options, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    const auto& identity                          = reader.identity();
    const auto weights_profile                    = Target::resolve_weights(identity);
    const ModelSamplingDefaults sampling_defaults = Target::sampling_defaults(identity.model_id);

    artifact::Binder binder(reader);
    auto load_plan        = Target::plan_load(binder, options, weights_profile);
    auto sequence_planner = Target::make_sequence_planner(
        device, options, weights_profile,
        static_cast<std::uint32_t>(load_plan.vocab_domain().rows));
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();
    const std::size_t preflight_runtime_bytes =
        runtime_bytes_after_planned_weights(load_plan.materialization().device_capacity_bytes,
                                            device);
    if (!options.kv_host_tier) {
        (void)runtime::resolve_kv_capacity(options.kv_capacity, curve, preflight_runtime_bytes);
    }

    auto progress     = artifact_progress(options.load_progress);
    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              progress.callback ? &progress : nullptr);
    const artifact::MaterializationStats stats = materialized.stats();

    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    auto loaded = std::make_unique<Loaded>(std::move(model), options);
    device.synchronize();
    runtime::KvCapacityResolution capacity_resolution =
        options.kv_host_tier
            ? resolve_with_host_tier(options, curve, sequence_planner, free_device_bytes(device))
            : runtime::resolve_kv_capacity(options.kv_capacity, curve, free_device_bytes(device));
    if (options.kv_host_tier && options.kv_host_tier_pages != 0 && capacity_resolution.host_page_groups != options.kv_host_tier_pages) {
        throw std::logic_error("--kv-host-tier-pages " + std::to_string(options.kv_host_tier_pages) + " was accepted but the resolution placed " +
                               std::to_string(capacity_resolution.host_page_groups) + " page groups in host memory");
    }
    auto sequence_plan = std::move(sequence_planner)
                             .finalize(capacity_resolution.main_page_groups, capacity_resolution.host_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens ||
        sequence_plan.host_page_groups() != capacity_resolution.host_page_groups) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    capacity_resolution.host_bytes = sequence_plan.host_bytes();
    auto instance = std::make_unique<Instance>(std::move(loaded), capacity_resolution,
                                               std::move(sequence_plan), device);
    device.synchronize();
    instance->kv_capacity_resolution.available_after_startup_bytes = free_device_bytes(device);

    LoadSummary summary;
    summary.target               = std::string(target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.host_mapped_bytes    = stats.host_mapped_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    return ConstructedTarget{.active            = ActiveTarget(std::move(instance)),
                             .load              = std::move(summary),
                             .sampling_defaults = sampling_defaults};
}

}

LoadedQwen3_6_27B::LoadedQwen3_6_27B(std::unique_ptr<Qwen3_6_27B::LoadedModel> stable_model,
                                     const EngineOptions& options)
    : model(std::move(stable_model)), frontend(Qwen3_6_27B::make_frontend(*model, options)) {}

LoadedQwen3_6_27B::~LoadedQwen3_6_27B() = default;

Qwen3_6_27BInstance::Qwen3_6_27BInstance(std::unique_ptr<LoadedQwen3_6_27B> stable_loaded,
                                         runtime::KvCapacityResolution resolution,
                                         Qwen3_6_27B::SequencePlan sequence_plan,
                                         DeviceContext& device,
                                         std::unique_ptr<DeviceContext> suffix)
    : suffix_device(std::move(suffix)), loaded(std::move(stable_loaded)),
      kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Qwen3_6_27B::create_program(*loaded->model, std::move(sequence_plan), device)) {}

Qwen3_6_27BInstance::~Qwen3_6_27BInstance() {
    if (suffix_device != nullptr) {
        try {
            suffix_device->synchronize();
        } catch (...) {}
    }
}

#if !defined(STARLIGHT_USE_HIP)
LoadedQwen3_6_35BA3B::LoadedQwen3_6_35BA3B(
    std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> stable_model, const EngineOptions& options)
    : model(std::move(stable_model)), frontend(Qwen3_6_35BA3B::make_frontend(*model, options)) {}

LoadedQwen3_6_35BA3B::~LoadedQwen3_6_35BA3B() = default;

Qwen3_6_35BA3BInstance::Qwen3_6_35BA3BInstance(std::unique_ptr<LoadedQwen3_6_35BA3B> stable_loaded,
                                               runtime::KvCapacityResolution resolution,
                                               Qwen3_6_35BA3B::SequencePlan sequence_plan,
                                               DeviceContext& device)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Qwen3_6_35BA3B::create_program(*loaded->model, std::move(sequence_plan), device)) {}

Qwen3_6_35BA3BInstance::~Qwen3_6_35BA3BInstance() = default;
#endif

ConstructedTarget construct_target(const EngineOptions& options, DeviceContext& device) {
    validate_options(options);
    const auto load_start = Clock::now();

    artifact::Reader reader(options.artifact_path);
    const auto& identity = reader.identity();
#if defined(STARLIGHT_USE_HIP)
    int device_count = 0;
    STARLIGHT_GPU_CHECK(gpu_get_device_count(&device_count));
    if (identity.model_id == Qwen3_6_27B::qwen3_8_model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::qwen3_8_target_key);
    }
    if (identity.model_id == Qwen3_6_27B::model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::target_key);
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" +
                             identity.weights_id +
                             "' is not supported by the current HIP product route");
#else
    if (identity.model_id == Qwen3_6_27B::model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::target_key);
    }
    if (identity.model_id == Qwen3_6_27B::qwen3_8_model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::qwen3_8_target_key);
    }
    if (identity.model_id == Qwen3_6_35BA3B::model_id) {
        return construct_registered<Qwen3_6_35BA3B, LoadedQwen3_6_35BA3B, Qwen3_6_35BA3BInstance>(
            options, device, reader, load_start, Qwen3_6_35BA3B::target_key);
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target for this device");
#endif
}

}
