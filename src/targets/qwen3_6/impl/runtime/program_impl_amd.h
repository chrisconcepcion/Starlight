#include "core/gpu_runtime.h"

#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/program.h"

#include "targets/qwen3_6/impl/runtime/schedule.h"
#include "runtime/tp2/mtp_ngram_mod.h"
#include "starlight/ops/gdn_replay.h"
#include "starlight/ops/linear_scope.h"
#include "starlight/ops/prepare_ragged_prefix.h"
#include "starlight/ops/scatter.h"
#include "starlight/ops/speculative_round.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS {
namespace {

using Clock = std::chrono::steady_clock;

std::int32_t checked_i32(std::uint32_t value, const char* label) {
    if (value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::size_t ws_pad_capacity(std::size_t plan_bytes) {
    const char* v = std::getenv("STARLIGHT_WS_PAD");
    if (v == nullptr || v[0] == '\0') { return plan_bytes; }
    const long mib = std::strtol(v, nullptr, 10);
    return mib > 0 ? plan_bytes + (static_cast<std::size_t>(mib) << 20) : plan_bytes;
}

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

std::shared_ptr<starlight::runtime::tp2::MtpNgramMod> ngram_pool() {
    static std::shared_ptr<starlight::runtime::tp2::MtpNgramMod> pool;
    if (!pool) {
        pool = std::make_shared<starlight::runtime::tp2::MtpNgramMod>(24, 4194304);
    }
    return pool;
}

void ngram_train_range(std::vector<std::int32_t>& history, std::size_t from,
                      std::size_t to) {
    if (std::getenv("STARLIGHT_NGRAM_DRAFTING") == nullptr || from >= to || to <= 24) {
        return;
    }
    auto& pool = *ngram_pool();
    for (std::size_t i = std::max<std::size_t>(24, from); i < to; ++i) {
        pool.add(&history[i - 24]);
    }
}

schedule::MtpGqaEnvelopes mtp_gqa_envelopes(std::uint32_t max_frontier, std::uint32_t k,
                                            std::uint32_t capacity) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    schedule::MtpGqaEnvelopes out;
    out.target_verify = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + 1ULL)};
    out.batch         = out.target_verify;
    for (std::uint32_t step = 0; step + 1 < k; ++step) {
        out.ar[step] = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + step + 2ULL)};
    }
    return out;
}

schedule::DFlashEnvelopes dflash_envelopes(std::uint32_t min_frontier, std::uint32_t max_frontier,
                                           std::uint32_t k) {
    (void)min_frontier;
    return schedule::DFlashEnvelopes{
        .local  = {0, max_frontier},
        .full   = {0, max_frontier},
        .append = {0, k + 1},
    };
}

DecodeGraphProfile& select_graph_profile(DecodeGraphFamily& family, std::uint32_t batch_size,
                                         std::uint32_t frontier, const char* label) {
    const auto it = std::find_if(
        family.profiles.begin(), family.profiles.end(), [&](const DecodeGraphProfile& profile) {
            return profile.batch_size == batch_size && profile.min_execution_frontier <= frontier &&
                   frontier <= profile.max_execution_frontier;
        });
    if (it == family.profiles.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage is incomplete");
    }
    return *it;
}

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

DecodeGraphTopology& select_graph_topology(DecodeGraphFamily& family, std::uint32_t topology_class,
                                           const char* label) {
    const auto it = std::find_if(family.topologies.begin(), family.topologies.end(),
                                 [topology_class](const DecodeGraphTopology& topology) {
                                     return topology.topology_class == topology_class;
                                 });
    if (it == family.topologies.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph topology is unavailable");
    }
    return *it;
}

DecodeGraphExecutable& install_graph_profile(DecodeGraphFamily& family, DecodeGraphProfile& profile,
                                             const char* label) {
    DecodeGraphTopology& topology   = select_graph_topology(family, profile.topology_class, label);
    const std::size_t profile_index = static_cast<std::size_t>(&profile - family.profiles.data());
    if (topology.installed_profile != profile_index) {
        topology.executable.update(profile.definition);
        topology.installed_profile = profile_index;
    }
    return topology.executable;
}

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            topology.executable.update(profile.definition);
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    DecodeGraphProfile& profile = family.profiles[i];
                    prepare(profile.min_execution_frontier, profile.batch_size);
                    device.synchronize();
                    topology.executable.launch(device.stream);
                    device.synchronize();
                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

std::optional<HostTierBacking> make_persistent_vmm(const SequencePlanImpl& plan) {
    if (plan.persistent.host_ranges.empty()) { return std::nullopt; }
    std::vector<HostBackedRange> ranges;
    ranges.reserve(plan.persistent.host_ranges.size());
    for (const LayoutRegion& range : plan.persistent.host_ranges) { ranges.push_back({range.offset, range.bytes}); }
    return std::make_optional<HostTierBacking>(plan.persistent.bytes, ranges);
}

}

ProgramImplCore::ProgramImplCore(const LoadedModelData& model_in, const SequencePlanImpl& plan,
                                 DeviceContext& device_in, DeviceContext* suffix_device_in)
    : model(model_in), device(device_in), capacity(plan.capacity), kv_capacity(plan.kv_capacity),
      max_concurrency(plan.max_concurrency), prefill_chunk(plan.prefill_chunk),
      prefix_ckpt_stride(
          (plan.speculative_backend == SpeculativeBackend::DFlash || suffix_device_in != nullptr)
              ? 0U
              : plan.prefix_ckpt_stride),
      prefix_ckpt_host_mib(plan.prefix_ckpt_host_mib), draft_window(plan.draft_window),
      chain_window(plan.chain_window != 0 ? plan.chain_window : plan.draft_window),
      speculative_backend(plan.speculative_backend),
      kv_dtype(plan.kv_dtype), kv_quant_group(plan.kv_quant_group),
      proposal_head(plan.proposal_head), vision_enabled(plan.features.vision),
#if defined(STARLIGHT_USE_HIP)
      use_cuda_graph(plan.use_cuda_graph && suffix_device_in == nullptr),
#else
      use_cuda_graph(plan.use_cuda_graph),
#endif
      kv_payload_bytes(plan.persistent.kv_payload_bytes),
      graph_allowance_bytes(plan.graph_allowance_bytes), workspace_plan(plan.workspace),
      persistent_vmm(make_persistent_vmm(plan)),
      persistent(persistent_vmm.has_value()
                     ? DeviceArena(DeviceSpan{persistent_vmm->base(), persistent_vmm->bytes()})
                     : DeviceArena(plan.persistent.bytes, device_in.device, "primary persistent")),
      workspace_storage(ws_pad_capacity(plan.workspace.capacity), device_in.device, "workspace"),
      work(DeviceSpan{workspace_storage.base(), workspace_storage.capacity()}),
      suffix_device(suffix_device_in),
      round_host(sizeof(TokenId)),
      ordinary_host(
          plan.speculative_backend == SpeculativeBackend::None
              ? std::make_optional<PinnedHostBuffer>(sizeof(qwen3_6::OrdinaryDecodeIngress) +
                                                     sizeof(qwen3_6::OrdinaryDecodeEgress))
              : std::nullopt),
      mtp_host(plan.speculative_backend == SpeculativeBackend::Mtp
                   ? std::make_optional<PinnedHostBuffer>(sizeof(qwen3_6::MtpDecodeIngress) +
                                                          sizeof(qwen3_6::MtpDecodeEgress))
                   : std::nullopt),
      dflash_host((plan.speculative_backend == SpeculativeBackend::DFlash ||
                   plan.speculative_backend == SpeculativeBackend::DFlash2)
                      ? std::make_optional<PinnedHostBuffer>(sizeof(qwen3_6::DFlashDecodeIngress) +
                                                             sizeof(qwen3_6::DFlashDecodeEgress))
                      : std::nullopt) {
    if (model.weights_arena == nullptr) {
        throw std::invalid_argument("Qwen3.6 model view has no owning weight arena");
    }
    if (model.features != plan.features || model.mtp.has_value() != plan.features.mtp() ||
        model.dflash.has_value() != plan.features.dflash() ||
        model.optimized_proposal.has_value() != plan.features.optimized_proposal() ||
        model.vision.has_value() != plan.features.vision) {
        throw std::invalid_argument(
            "Qwen3.6 loaded weights do not match the frozen startup features");
    }
    if (model.mtp.has_value() && model.dflash.has_value()) {
        throw std::invalid_argument("MTP and DFlash model views are mutually exclusive");
    }
    if (model.dflash.has_value() && model.vision.has_value()) {
        throw std::invalid_argument("DFlash and Vision model views are mutually exclusive");
    }
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
    gpu_diagnostic_memory_checkpoint("before primary persistent allocation");
#endif
    const DeviceSpan backing = persistent.alloc_bytes(plan.persistent.bytes, 256);
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
    gpu_diagnostic_memory_checkpoint("after primary persistent allocation");
#endif
    if (suffix_device != nullptr) {
        if (plan.features.dflash() || plan.features.vision) {
            throw std::invalid_argument(
                "dual-GPU bring-up currently supports ordinary text and MTP only");
        }
        const std::size_t kSuffixMetadataStagingBytes =
            std::max<std::size_t>(4096, static_cast<std::size_t>(prefill_chunk) *
                                            sizeof(std::int32_t) * 4);
        suffix_workspace_storage.emplace(plan.workspace.capacity + kSuffixMetadataStagingBytes,
                                          suffix_device->device, "workspace");
        const std::uint32_t verify_columns =
            (plan.speculative_backend == SpeculativeBackend::Mtp ? draft_window + 1U : 1U) *
            max_concurrency;
        const std::size_t logits_bytes = static_cast<std::size_t>(schedule::kCfg.vocab) *
                                         static_cast<std::size_t>(verify_columns) *
                                         sizeof(std::uint16_t);
        const std::size_t output_hidden_bytes =
            static_cast<std::size_t>(schedule::kCfg.hidden) *
            static_cast<std::size_t>(std::max(prefill_chunk, verify_columns)) *
            sizeof(std::uint16_t);
        const std::size_t output_logits_bytes = logits_bytes;
        suffix_output_storage.emplace(output_hidden_bytes + output_logits_bytes + 4096,
                                      suffix_device->device, "suffix output");
        suffix_boundary_host.emplace(
            std::max(output_hidden_bytes + kSuffixMetadataStagingBytes, logits_bytes));
        dual_gpu_execution = schedule::DualGpuTextExecution{
            .suffix_device = suffix_device,
            .suffix_workspace = &*suffix_workspace_storage,
            .suffix_output = &*suffix_output_storage,
            .boundary_host = &*suffix_boundary_host,
        };

        const auto& decoder_layout = plan.persistent.decoder;
        std::size_t suffix_state_bytes = 0;
        for (std::size_t layer = decoder_layout.text_kv.layers / 2;
             layer < decoder_layout.text_kv.layers; ++layer) {
            suffix_state_bytes += decoder_layout.text_kv.layer_payload_bytes(layer);
        }
        for (std::size_t layer = decoder_layout.linear_attention.spec.layers / 2;
             layer < decoder_layout.linear_attention.spec.layers; ++layer) {
            suffix_state_bytes += decoder_layout.linear_attention.layer_payload_bytes(layer);
        }
        suffix_persistent.emplace(suffix_state_bytes + decoder_layout.text_kv.pool.metadata_bytes() + 256 *
                                      (decoder_layout.text_kv.layers +
                                       decoder_layout.linear_attention.spec.layers),
                                  suffix_device->device, "split state");

        const auto pool_base_for = [](const auto& regions, std::size_t layer,
                                      std::size_t layer_count) {
            const std::size_t per_layer = regions.size() / layer_count;
            const std::size_t first = layer * per_layer;
            std::size_t base = std::numeric_limits<std::size_t>::max();
            for (std::size_t i = first; i < first + per_layer; ++i) {
                base = std::min(base, regions[i].storage.region.offset);
            }
            return base;
        };
        const auto layout_base_for = [](const auto& conv, const auto& recurrent,
                                        std::size_t layer) {
            const std::size_t base = std::min(conv[layer].offset, recurrent[layer].offset);
            return base;
        };
        split_text_kv_layers.reserve(decoder_layout.text_kv.layers);
        for (std::size_t layer = 0; layer < decoder_layout.text_kv.layers; ++layer) {
            const std::size_t bytes = decoder_layout.text_kv.layer_payload_bytes(layer);
            if (layer < decoder_layout.text_kv.layers / 2) {
                split_text_kv_layers.push_back(
                    {static_cast<std::byte*>(backing.data) +
                         pool_base_for(decoder_layout.text_kv.pool.planes, layer,
                                       decoder_layout.text_kv.layers),
                     bytes});
            } else {
                split_text_kv_layers.push_back(suffix_persistent->alloc_bytes(bytes));
            }
        }
        split_text_kv_metadata = {
            decoder_layout.text_kv.pool.block_tables.bind(backing).data,
            decoder_layout.text_kv.pool.metadata_bytes()};
        split_text_kv_suffix_metadata = suffix_persistent->alloc_bytes(
            decoder_layout.text_kv.pool.metadata_bytes());

        split_linear_attention_layers.reserve(decoder_layout.linear_attention.spec.layers);
        for (std::size_t layer = 0; layer < decoder_layout.linear_attention.spec.layers; ++layer) {
            const std::size_t bytes = decoder_layout.linear_attention.layer_payload_bytes(layer);
            if (layer < decoder_layout.linear_attention.spec.layers / 2) {
                split_linear_attention_layers.push_back(
                    {static_cast<std::byte*>(backing.data) +
                         layout_base_for(decoder_layout.linear_attention.conv,
                                         decoder_layout.linear_attention.recurrent, layer),
                     bytes});
            } else {
                split_linear_attention_layers.push_back(suffix_persistent->alloc_bytes(bytes));
            }
        }
        if (decoder_layout.mtp_kv) {
            split_mtp_kv_layers.reserve(decoder_layout.mtp_kv->layers);
            for (std::size_t layer = 0; layer < decoder_layout.mtp_kv->layers; ++layer) {
                const std::size_t bytes = decoder_layout.mtp_kv->layer_payload_bytes(layer);
                split_mtp_kv_layers.push_back(
                    {static_cast<std::byte*>(backing.data) +
                         pool_base_for(decoder_layout.mtp_kv->pool.planes, layer,
                                       decoder_layout.mtp_kv->layers),
                     bytes});
            }
            split_mtp_kv_metadata = {decoder_layout.mtp_kv->pool.block_tables.bind(backing).data,
                                     decoder_layout.mtp_kv->pool.metadata_bytes()};
        }
        decoder = std::make_unique<qwen3_6::DecoderState>(
            qwen3_6::DecoderStateBacking{
                .text_kv_layers = split_text_kv_layers,
                .text_kv_metadata = split_text_kv_metadata,
                .text_kv_suffix_metadata = split_text_kv_suffix_metadata,
                .mtp_kv_layers = split_mtp_kv_layers,
                .mtp_kv_metadata = split_mtp_kv_metadata,
                .linear_attention_layers = split_linear_attention_layers,
            },
            decoder_layout);
    } else {
        decoder = std::make_unique<qwen3_6::DecoderState>(backing, plan.persistent.decoder);
    }
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
    if (suffix_device != nullptr) {
        gpu_diagnostic_memory_checkpoint("after split DecoderState/state allocation");
        gpu_diagnostic_memory_checkpoint("after workspace allocation");
    }
#endif
    if (plan.persistent.replay_records) {
        replay_records.emplace(backing, *plan.persistent.replay_records);
        if (suffix_device != nullptr) {
            LayoutBuilder suffix_replay_builder;
            const GdnReplayRecordLayout suffix_layout = plan_gdn_replay_records(
                suffix_replay_builder, plan.persistent.replay_records->spec);
            const std::size_t suffix_replay_bytes = suffix_replay_builder.finish(256);
            suffix_replay_storage.emplace(suffix_replay_bytes + 4096, suffix_device->device,
                                          "suffix replay records");
            suffix_replay_records.emplace(
                suffix_replay_storage->alloc_bytes(suffix_replay_bytes, 256), suffix_layout);
            dual_gpu_execution.suffix_replay_records = &*suffix_replay_records;
        }
    }
    if (replay_records.has_value() != (speculative_backend != SpeculativeBackend::None)) {
        throw std::logic_error("ReplaySSM records do not match the sequence plan");
    }
    if (plan.persistent.dflash) { dflash.emplace(backing, *plan.persistent.dflash); }
    if (dflash.has_value() != plan.features.dflash()) {
        throw std::logic_error("DFlash state does not match the frozen sequence plan");
    }
    if (plan.persistent.dflash2) { dflash2.emplace(backing, *plan.persistent.dflash2); }
    if (dflash2.has_value() != plan.features.dflash2()) {
        throw std::logic_error("DFlash2 state does not match the sequence plan backend");
    }

    io = qwen3_6::RoundState(backing, plan.persistent.round);
    if (io.mtp.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("round-state MTP extension does not match the sequence plan");
    }
    if (io.mtp_decode.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("MTP decode frame does not match the sequence plan");
    }
    if (io.ordinary.has_value() != (speculative_backend == SpeculativeBackend::None)) {
        throw std::logic_error("ordinary decode frame does not match the sequence plan");
    }
    if (io.dflash_prefill.has_value() !=
        (speculative_backend == SpeculativeBackend::DFlash ||
         speculative_backend == SpeculativeBackend::DFlash2)) {
        throw std::logic_error("DFlash prefill scratch does not match the sequence plan");
    }
    if (io.dflash_decode.has_value() !=
        (speculative_backend == SpeculativeBackend::DFlash ||
         speculative_backend == SpeculativeBackend::DFlash2)) {
        throw std::logic_error("DFlash decode frame does not match the sequence plan");
    }
    prefill_hidden                  = plan.persistent.prefill_hidden.bind(backing);
    token_counts                    = plan.persistent.token_counts.bind(backing);
    sampling_config                 = plan.persistent.sampling_config.bind(backing);
    tail_hidden_store               = plan.persistent.tail_hidden.bind(backing);
    rewrite_checkpoint_hidden_store = plan.persistent.rewrite_checkpoint_hidden.bind(backing);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        SequenceState& sequence = sequences[lane];
        sequence.lane           = lane;
        sequence.tail_hidden    = tail_hidden_store.slice(1, static_cast<std::int32_t>(lane), 1);
        sequence.rewrite_checkpoint_hidden =
            rewrite_checkpoint_hidden_store.slice(1, static_cast<std::int32_t>(lane), 1);
        sequence.ledger.reserve(static_cast<std::size_t>(capacity) + 1ULL);
        sequence.prefix_identity.reserve(static_cast<std::size_t>(capacity) + 1ULL);
    }

    dflash2_ring_image_bytes = dflash2.has_value() ? dflash2->local.lane_image_bytes() : 0U;
    if (prefix_ckpt_stride != 0) {
        prefix_ckpt_state_bytes = decoder->linear_attention.slot_image_bytes();
        const std::size_t hidden_bytes = sequences[0].rewrite_checkpoint_hidden.bytes();
        const std::size_t image_bytes  = prefix_ckpt_state_bytes + hidden_bytes + dflash2_ring_image_bytes;
        const std::size_t budget       = static_cast<std::size_t>(prefix_ckpt_host_mib) << 20U;
        const std::size_t per_lane     = budget / image_bytes / max_concurrency;
        if (per_lane >= 1) {
            prefix_ckpt_image_bytes = image_bytes;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                sequences[lane].host_checkpoints.set_capacity(per_lane);
            }
            std::fprintf(stderr,
                         "[prefix-ckpt] stride=%u tokens: %zu host snapshots of %.1f MiB per lane "
                         "(budget %u MiB, pinned host memory, no VRAM)\n",
                         prefix_ckpt_stride, per_lane,
                         static_cast<double>(image_bytes) / (1024.0 * 1024.0), prefix_ckpt_host_mib);
        } else {
            std::fprintf(stderr,
                         "[prefix-ckpt] disabled: the %u MiB host budget holds no %.1f MiB snapshot\n",
                         prefix_ckpt_host_mib,
                         static_cast<double>(image_bytes) / (1024.0 * 1024.0));
        }
    }

    set_device_i32(io.text_kv_table_row, 0);
    set_device_i32(io.backend_kv_table_row, 0);

    host_tokens = static_cast<TokenId*>(round_host.data());
    if (ordinary_host) {
        ordinary_host_ingress = static_cast<qwen3_6::OrdinaryDecodeIngress*>(ordinary_host->data());
        ordinary_host_egress  = reinterpret_cast<qwen3_6::OrdinaryDecodeEgress*>(
            static_cast<unsigned char*>(ordinary_host->data()) +
            sizeof(qwen3_6::OrdinaryDecodeIngress));
        *ordinary_host_ingress = {};
        *ordinary_host_egress  = {};
    }
    if (mtp_host) {
        mtp_host_ingress = static_cast<qwen3_6::MtpDecodeIngress*>(mtp_host->data());
        mtp_host_egress  = reinterpret_cast<qwen3_6::MtpDecodeEgress*>(
            static_cast<unsigned char*>(mtp_host->data()) + sizeof(qwen3_6::MtpDecodeIngress));
        *mtp_host_ingress = {};
        *mtp_host_egress  = {};
    }
    if (dflash_host) {
        dflash_host_ingress = static_cast<qwen3_6::DFlashDecodeIngress*>(dflash_host->data());
        dflash_host_egress  = reinterpret_cast<qwen3_6::DFlashDecodeEgress*>(
            static_cast<unsigned char*>(dflash_host->data()) +
            sizeof(qwen3_6::DFlashDecodeIngress));
        *dflash_host_ingress = {};
        *dflash_host_egress  = {};
    }
    if (io.dflash_prefill) {
        STARLIGHT_GPU_CHECK(gpu_memset_async(io.dflash_prefill->produced_count.data, 0,
                                   io.dflash_prefill->produced_count.bytes(), device.stream));
    }
    STARLIGHT_GPU_CHECK(gpu_memset_async(io.rope_delta.data, 0, io.rope_delta.bytes(), device.stream));
    if (io.mtp) {
        STARLIGHT_GPU_CHECK(gpu_memset_async(io.mtp->position.data, 0, io.mtp->position.bytes(), device.stream));
    }
    STARLIGHT_GPU_CHECK(gpu_memset_async(token_counts.data, 0, token_counts.bytes(), device.stream));
    STARLIGHT_GPU_CHECK(gpu_memset_async(sampling_config.data, 0, sampling_config.bytes(), device.stream));
    device.synchronize();
    prepare_graphs();
    work.reset();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
}

ProgramImplCore::~ProgramImplCore() noexcept {
    if (device.stream != nullptr) { (void)gpu_stream_synchronize(device.stream); }
}

bool ProgramImplCore::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= max_concurrency || plan.impl_ == nullptr) { return false; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        return false;
    }
    const SequenceState& sequence = sequences[lane];
    const auto can_replace        = [](const PagedKVPool& pool, std::uint32_t old_pages,
                                std::uint32_t new_pages) {
        return old_pages <= pool.entitled_pages() && new_pages <= pool.logical_page_capacity() &&
               new_pages <= pool.page_group_count() - (pool.entitled_pages() - old_pages);
    };
    const std::uint32_t old_text = sequence.kv ? sequence.kv->text.page_entitlement() : 0;
    if (!can_replace(decoder->text_kv.pool(), old_text, plan.impl_->text_kv_page_entitlement)) {
        return false;
    }
    const qwen3_6::PagedKVCache* backend = backend_kv_cache();
    if (backend == nullptr) { return plan.impl_->backend_kv_page_entitlement == 0; }
    const std::uint32_t old_backend =
        sequence.kv && sequence.kv->backend ? sequence.kv->backend->page_entitlement() : 0;
    return can_replace(backend->pool(), old_backend, plan.impl_->backend_kv_page_entitlement);
}

bool ProgramImplCore::can_admit_lane_after_retained_eviction(
    std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= max_concurrency || plan.impl_ == nullptr) { return false; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        return false;
    }

    std::uint32_t reclaimable_text    = 0;
    std::uint32_t reclaimable_backend = 0;
    for (std::uint32_t other = 0; other < max_concurrency; ++other) {
        if (other == lane || !sequences[other].retained || !sequences[other].kv) { continue; }
        reclaimable_text += sequences[other].kv->text.page_entitlement();
        if (sequences[other].kv->backend) {
            reclaimable_backend += sequences[other].kv->backend->page_entitlement();
        }
    }

    const auto can_replace = [](const PagedKVPool& pool, std::uint32_t old_pages,
                                std::uint32_t reclaimable_pages, std::uint32_t new_pages) {
        if (old_pages > pool.entitled_pages() ||
            reclaimable_pages > pool.entitled_pages() - old_pages ||
            new_pages > pool.logical_page_capacity()) {
            return false;
        }
        const std::uint32_t committed = pool.entitled_pages() - old_pages - reclaimable_pages;
        return new_pages <= pool.page_group_count() - committed;
    };

    const SequenceState& sequence = sequences[lane];
    const std::uint32_t old_text  = sequence.kv ? sequence.kv->text.page_entitlement() : 0;
    if (!can_replace(decoder->text_kv.pool(), old_text, reclaimable_text,
                     plan.impl_->text_kv_page_entitlement)) {
        return false;
    }

    const qwen3_6::PagedKVCache* backend = backend_kv_cache();
    if (backend == nullptr) { return plan.impl_->backend_kv_page_entitlement == 0; }
    const std::uint32_t old_backend =
        sequence.kv && sequence.kv->backend ? sequence.kv->backend->page_entitlement() : 0;
    return can_replace(backend->pool(), old_backend, reclaimable_backend,
                       plan.impl_->backend_kv_page_entitlement);
}

runtime::AdmissionResources ProgramImplCore::admission_capacity() const noexcept {
    const qwen3_6::PagedKVCache* backend = backend_kv_cache();
    return runtime::AdmissionResources{
        .active_lanes     = speculative_backend == SpeculativeBackend::DFlash2 ? 1U : max_concurrency,
        .main_kv_pages    = decoder->text_kv.pool().page_group_count(),
        .backend_kv_pages = backend != nullptr ? backend->pool().page_group_count() : 0U,
    };
}

runtime::PrefillStepResult ProgramImplCore::start_prefill_lane(std::uint32_t lane,
                                                               PreparedPromptData&& prompt,
                                                               RequestPlan&& plan,
                                                               runtime::TransientRegion transient) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    STARLIGHT_GPU_CHECK(gpu_set_device(device.device));
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (plan.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
    RequestPlanImpl& request_plan = *plan.impl_;
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("staged prefill requires a free request lane");
    }

    const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (prompt_tokens != request_plan.summary.prompt_tokens ||
        (request_plan.vision.has_value() && !prompt.has_media())) {
        throw std::invalid_argument("request plan does not describe the prepared prompt");
    }
    if (prompt.identity.rewrite_checkpoint &&
        (prompt.identity.rewrite_checkpoint->frontier == 0 ||
         prompt.identity.rewrite_checkpoint->frontier > prompt_tokens)) {
        throw std::invalid_argument("prepared prompt has an invalid rewrite checkpoint");
    }
    const std::optional<RewriteCheckpointSpec> effective_checkpoint =
        effective_rewrite_checkpoint(prompt);
    const bool suffix_has_visual = std::any_of(
        prompt.token_types.begin() + static_cast<std::ptrdiff_t>(request_plan.reuse_base),
        prompt.token_types.end(), [](std::uint8_t type) { return type != 0; });
    if (suffix_has_visual != request_plan.vision.has_value()) {
        throw std::invalid_argument("request plan does not describe the prompt suffix modality");
    }
    if (request_plan.summary.transient_bytes != 0 &&
        (transient.data == nullptr || transient.size < request_plan.summary.transient_bytes ||
         transient.alignment < request_plan.summary.transient_alignment)) {
        throw std::invalid_argument("request transient region does not satisfy the plan");
    }
    if (request_plan.reuse != ReusePath::FullReset &&
        (!sequence.retained ||
         !qwen3_6::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          request_plan.reuse_base))) {
        throw std::logic_error("planned resident prefix is no longer reusable");
    }
    if (request_plan.reuse == ReusePath::RestoreHostCheckpoint) {
        restore_host_checkpoint(sequence, request_plan.reuse_base);
    }
    if (is_rewrite_checkpoint_restore(request_plan.reuse) &&
        (!sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.frontier != request_plan.reuse_base ||
         (request_plan.reuse != restore_path(sequence.rewrite_checkpoint.kind) &&
          request_plan.reuse != ReusePath::RestoreHostCheckpoint))) {
        throw std::logic_error("planned rewrite checkpoint is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::KeepExisting &&
        (!effective_checkpoint || !sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.kind != effective_checkpoint->kind ||
         sequence.rewrite_checkpoint.frontier != effective_checkpoint->frontier ||
         request_plan.reuse == ReusePath::FullReset ||
         !qwen3_6::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          sequence.rewrite_checkpoint.frontier))) {
        throw std::logic_error("planned rewrite checkpoint retention is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::ReclassifyExisting &&
        (!effective_checkpoint || !sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.kind == effective_checkpoint->kind ||
         sequence.rewrite_checkpoint.frontier != effective_checkpoint->frontier ||
         request_plan.reuse == ReusePath::FullReset ||
         !qwen3_6::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          sequence.rewrite_checkpoint.frontier))) {
        throw std::logic_error("planned rewrite checkpoint reclassification is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew &&
        (!request_plan.rewrite_checkpoint_capture || !effective_checkpoint ||
         request_plan.rewrite_checkpoint_capture->kind != effective_checkpoint->kind ||
         request_plan.rewrite_checkpoint_capture->frontier != effective_checkpoint->frontier ||
         request_plan.rewrite_checkpoint_capture->frontier <= request_plan.reuse_base ||
         request_plan.rewrite_checkpoint_capture->frontier > prompt_tokens)) {
        throw std::logic_error("planned rewrite checkpoint capture is invalid");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::Drop &&
        effective_checkpoint) {
        throw std::logic_error("planned rewrite checkpoint drop does not describe the prompt");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::DeferCapture &&
        (!effective_checkpoint || request_plan.reuse == ReusePath::FullReset ||
         effective_checkpoint->frontier > request_plan.reuse_base)) {
        throw std::logic_error("planned rewrite checkpoint deferral is invalid");
    }

    const auto started       = Clock::now();
    const std::uint32_t base = request_plan.reuse_base;
    const std::uint32_t initial_mtp_extent =
        speculative_backend == SpeculativeBackend::Mtp
            ? std::min({draft_window,
                        request_plan.summary.effective_output_tokens > 1
                            ? request_plan.summary.effective_output_tokens - 2
                            : 0U,
                        capacity - prompt_tokens > 0 ? capacity - prompt_tokens - 1 : 0U})
            : 0U;
    request.lifecycle = Lifecycle::Empty;
    sequence.retained = false;
    try {
        if (request_plan.reuse == ReusePath::FullReset) {
            sequence.kv.reset();
            ordered_reset(sequence);
            sequence.ledger.clear();
            sequence.host_checkpoints.clear();
            sequence.text_kv_valid = 0;
            sequence.mtp_kv_valid  = 0;
            reserve_sequence_kv(sequence, request_plan.text_kv_page_entitlement,
                                request_plan.backend_kv_page_entitlement);
        } else if (request_plan.reuse == ReusePath::AppendAtFrontier) {
            if (!sequence.kv) {
                throw std::logic_error("resident prefix has no KV allocation bundle");
            }
            if (sequence.text_kv_valid < base) {
                throw std::logic_error("resident Text KV is shorter than the append frontier");
            }
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error("resident MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (speculative_backend == SpeculativeBackend::DFlash &&
                       sequence.dflash_context_frontier != base) {
                throw std::logic_error("resident DFlash context is not at the append frontier");
            }
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            sequence.text_kv_valid = base;
            sequence.ledger.resize(base);
            sequence.host_checkpoints.drop_above(base);
        } else if (is_rewrite_checkpoint_restore(request_plan.reuse)) {
            if (!sequence.kv || sequence.text_kv_valid < base) {
                throw std::logic_error("resident rewrite checkpoint has no complete KV allocation");
            }
            sequence.text_kv_valid = base;
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const bool retained = request_plan.mtp_bridge == MtpBridgeMode::RetainedEntry;
                const std::uint32_t mtp_base = retained ? base : (base == 0 ? 0 : base - 1);
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error(
                        "rewrite-checkpoint MTP KV is shorter than the bridge frontier");
                }
                if (retained &&
                    !qwen3_6::detail::prefix_matches(prompt, sequence.ledger,
                                                     sequence.prefix_identity,
                                                     static_cast<std::size_t>(base) + 1U)) {
                    throw std::logic_error(
                        "retained MTP bridge entry no longer matches the resident ledger");
                }
                sequence.mtp_kv_valid = mtp_base;
                if (retained) {
                    std::fprintf(stderr,
                                 "[mtp-bridge] retained draft-KV entry at %u (resident ledger agrees "
                                 "through the token at %u): no T=1 recompute\n",
                                 base - 1U, base);
                    std::fflush(stderr);
                }
            } else if (speculative_backend == SpeculativeBackend::DFlash) {
                if (!dflash || !sequence.kv->backend || sequence.dflash_context_frontier < base) {
                    throw std::logic_error("planned DFlash rewrite checkpoint is unavailable");
                }
                dflash->restore_rewrite_checkpoint(static_cast<std::int32_t>(sequence.lane),
                                                   device.stream);
                sequence.dflash_context_frontier = base;
            } else if (speculative_backend == SpeculativeBackend::DFlash2) {
                restore_dflash2_ring_checkpoint(sequence, base);
                sequence.dflash_context_frontier = base;
            }
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            decoder->linear_attention.copy_slot(
                LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency),
                LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                device.stream);
            if (base == prompt_tokens) { copy_tail(sequence, sequence.rewrite_checkpoint_hidden); }
            sequence.ledger.resize(base);
            sequence.host_checkpoints.drop_above(base);
        } else {
            throw std::logic_error("request plan has an invalid prefix reuse path");
        }

        trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
        bind_sequence_kv(sequence);
        const std::uint32_t backend_materialized =
            speculative_backend == SpeculativeBackend::Mtp
                ? std::min(capacity,
                           prompt_tokens + (initial_mtp_extent == 0 ? 0U : initial_mtp_extent - 1U))
            : speculative_backend == SpeculativeBackend::DFlash ? prompt_tokens
                                                                : 0U;
        materialize_sequence_kv(sequence, prompt_tokens, backend_materialized);
        install_sampling(sequence, request, request_plan.sampling);
        sequence.rope_delta = prompt.rope_delta;
        set_device_i32(io.rope_delta, sequence.rope_delta);

        if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::Drop ||
            request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew) {
            sequence.rewrite_checkpoint        = {};
            sequence.dflash2_ring_ckpt_frontier = 0;
        } else if (request_plan.rewrite_checkpoint_action ==
                   RewriteCheckpointAction::ReclassifyExisting) {
            sequence.rewrite_checkpoint.kind = effective_checkpoint->kind;
        }
        request.timings            = {};
        request.pending            = {};
        sequence.mtp_draft_count   = 0;
        sequence.tail_hidden_valid = base == prompt_tokens && sequence.tail_hidden_valid;
        sequence.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
        sequence.prefix_identity.assign(prompt);

        if (speculative_backend == SpeculativeBackend::DFlash) {
            if (!dflash || !io.dflash_decode || !sequence.kv->backend) {
                throw std::logic_error("DFlash prefill state is incomplete");
            }
            *dflash_host_ingress                         = {};
            dflash_host_ingress->lanes[0]                = static_cast<std::int32_t>(sequence.lane);
            dflash_host_ingress->dflash_kv_table_rows[0] = sequence.kv->backend->bound_row();
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(io.dflash_decode->ingress.data, dflash_host_ingress,
                                       sizeof(qwen3_6::DFlashDecodeIngress), GpuMemcpyHostToDevice,
                                       device.stream));
        }

        if (request_plan.vision) {
            std::vector<bool> used(prompt.media_payloads.size(), false);
            for (const VisionUseSpan& use : request_plan.vision->uses) {
                if (use.item_index >= used.size()) {
                    throw std::logic_error("Vision plan references a missing media payload");
                }
                used[use.item_index] = true;
            }
            for (std::size_t i = 0; i < used.size(); ++i) {
                if (!used[i]) { prompt.media_payloads[i].reset(); }
            }
        }
        if (prompt.has_media() && !request_plan.vision) { prompt.release_all_media_payloads(); }

        RequestControl::Prefill prefill{
            .prompt                     = std::move(prompt),
            .vision_plan                = std::move(request_plan.vision),
            .vision                     = nullptr,
            .transient                  = transient,
            .rewrite_checkpoint_capture = request_plan.rewrite_checkpoint_capture,
            .base                       = base,
            .cursor                     = base,
            .prompt_tokens              = prompt_tokens,
            .initial_mtp_extent         = initial_mtp_extent,
            .elapsed_seconds            = 0.0,
            .prepare_mtp                = request_plan.prepare_mtp,
            .reuse                      = request_plan.reuse,
            .mtp_bridge                 = request_plan.mtp_bridge,
        };
        request.prefill.emplace(std::move(prefill));
        auto& staged = *request.prefill;
        if (staged.vision_plan) {
            staged.vision = std::make_unique<schedule::VisionPrefillSession>(
                device, model, work, staged.prompt, *staged.vision_plan, staged.transient);
        }
        staged.elapsed_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        request.lifecycle      = Lifecycle::Prefilling;
        return advance_prefill(sequence, request);
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

runtime::PrefillStepResult ProgramImplCore::advance_prefill_lane(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    return advance_prefill(sequences[lane], requests[lane]);
}

void ProgramImplCore::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("resolve_prefill_lane requires a pending prefill token");
    }
    resolve_non_speculative_pending(sequences[lane], requests[lane], 1, terminal);
}

inline bool tail_sync_skip_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_TAIL_SYNC_SKIP");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

void ProgramImplCore::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                            std::span<const std::uint32_t> accepted_tokens,
                                            std::span<const std::uint8_t> terminal,
                                            std::span<const std::uint8_t> cancelled) {
    if (lanes.empty() || lanes.size() > max_concurrency || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || cancelled.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }

    if (speculative_backend == SpeculativeBackend::None) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (cancelled[row]) {
                clear_lane(sequences[lane], requests[lane]);
            } else {
                resolve_non_speculative_pending(sequences[lane], requests[lane],
                                                accepted_tokens[row], terminal[row] != 0);
            }
        }
        return;
    }

    if (!replay_records) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
    std::array<std::int32_t, kMaximumConcurrency> hidden_selectors{};
    bool needs_hidden_correction = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        const SequenceState& sequence   = sequences[lane];
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.prefix_identity.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (speculative_backend == SpeculativeBackend::DFlash &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = cancelled[row] ? 0U : accepted_tokens[row];
        if ((cancelled[row] && accepted_tokens[row] != 0) ||
            (!cancelled[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        fold_rows[row] = ops::GdnReplayFoldRow{
            .linear_state_slot = LinearStateSlots::current_state_slot(lane, max_concurrency),
            .commit_columns    = static_cast<std::int32_t>(committed),
        };
        const bool partial_terminal =
            !cancelled[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    const auto tail_started = Clock::now();
    try {
        if (suffix_device != nullptr) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const std::int32_t committed = fold_rows[row].commit_columns;
                if (committed <= 1) { continue; }
                const std::int32_t current = fold_rows[row].linear_state_slot;
                decoder->linear_attention.copy_slot(current + committed - 1, current);
            }
            STARLIGHT_GPU_CHECK(gpu_set_device(device.device));
        } else {
            ops::gdn_replay_fold(
                *replay_records, decoder->linear_attention,
                std::span<const ops::GdnReplayFoldRow>(fold_rows.data(), lanes.size()),
                device.stream);
        }

        if (needs_hidden_correction) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if (speculative_backend == SpeculativeBackend::Mtp && io.mtp_decode) {
                qwen3_6::MtpDecodeState& frame = *io.mtp_decode;
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.lanes.slice(0, 0, batch);
            } else if ((speculative_backend == SpeculativeBackend::DFlash ||
                        speculative_backend == SpeculativeBackend::DFlash2) && io.dflash_decode) {
                qwen3_6::DFlashDecodeState& frame = *io.dflash_decode;
                selector_tensor                   = frame.proposal_extents.slice(0, 0, batch);
                hidden                            = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.lanes.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(selector_tensor.data, hidden_selectors.data(),
                                       lanes.size() * sizeof(std::int32_t), GpuMemcpyHostToDevice,
                                       device.stream));
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, tail_hidden_store, device.stream);
        }

        if (speculative_backend == SpeculativeBackend::DFlash) {
            std::array<std::uint32_t, kMaximumConcurrency> append_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> append_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!cancelled[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
            }
        }

        const bool skip_tail_sync = tail_sync_skip_enabled() && !needs_hidden_correction &&
                                    speculative_backend != SpeculativeBackend::DFlash;
        if (!skip_tail_sync) {
            device.synchronize();
        } else {
            static std::atomic<bool> skip_announced{false};
            if (!skip_announced.exchange(true)) {
                std::fprintf(stderr, "[tail-sync] post-fold barrier skipped (STARLIGHT_TAIL_SYNC_SKIP=1, experimental)\n");
            }
        }
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    const std::uint32_t width = draft_window + 1U;
    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = sequences[lanes[row]];
            RequestControl& request = requests[lanes[row]];
            if (cancelled[row]) {
                clear_lane(sequence, request);
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            const TokenId* token_base =
                speculative_backend == SpeculativeBackend::Mtp
                    ? mtp_host_egress->licensed_tokens.data() + row * width
                    : dflash_host_egress->licensed_tokens.data() + row * width;
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            sequence.prefix_identity.append_generated(committed, sequence.rope_delta);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count = 0;
                } else {
                    const std::int32_t next  = mtp_host_egress->next_extents[row];
                    sequence.mtp_draft_count = static_cast<std::uint32_t>(next);
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        sequence.mtp_drafts[step] =
                            mtp_host_egress->next_drafts[step * max_concurrency + row];
                    }
                }
            } else {
                sequence.dflash_context_frontier =
                    terminal[row] ? sequence.execution_frontier : pending.base_E;
            }

            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            if (terminal[row]) {
                release_sequence_growth_entitlement(sequence);
                unbind_sequence_kv(sequence);
                sequence.retained = true;
                request.lifecycle = Lifecycle::Complete;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
        }
    } catch (...) {
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

void ProgramImplCore::abort_lane(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency) { return; }
    clear_lane(sequences[lane], requests[lane]);
}

bool ProgramImplCore::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency && sequences[lane].retained;
}

std::uint32_t ProgramImplCore::retained_lane_tokens(std::uint32_t lane) const noexcept {
    if (!has_retained_lane(lane)) { return 0; }
    return std::max(sequences[lane].execution_frontier, sequences[lane].ledger_frontier);
}

void ProgramImplCore::evict_retained_lane(std::uint32_t lane) noexcept {
    if (!has_retained_lane(lane)) { return; }
    clear_lane(sequences[lane], requests[lane]);
}

GenerationTimings ProgramImplCore::generation_timings_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency ? requests[lane].timings : GenerationTimings{};
}

SpeculativeStats ProgramImplCore::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency ? requests[lane].speculative_stats : SpeculativeStats{};
}

void ProgramImplCore::capture_host_checkpoint(SequenceState& sequence, std::uint32_t frontier,
                                              std::uint32_t last_column) {
    auto* entry = sequence.host_checkpoints.acquire(frontier);
    if (entry == nullptr) { return; }
    if (!entry->buffer.has_value()) {
        try {
            entry->buffer.emplace(prefix_ckpt_image_bytes);
        } catch (const std::exception& error) {
            sequence.host_checkpoints.drop_above(frontier - 1U);
            prefix_ckpt_failed = true;
            std::fprintf(stderr,
                         "[prefix-ckpt] pinned host allocation of %zu bytes failed (%s): periodic "
                         "checkpoints are off for the rest of this server's life\n",
                         prefix_ckpt_image_bytes, error.what());
            return;
        }
    }
    auto* image = static_cast<unsigned char*>(entry->buffer->data());
    decoder->linear_attention.copy_slot_to_host(
        LinearStateSlots::current_state_slot(sequence.lane, max_concurrency), image,
        prefix_ckpt_state_bytes, device.stream);
    const Tensor boundary = prefill_hidden.slice(1, static_cast<std::int32_t>(last_column), 1);
    if (prefix_ckpt_state_bytes + boundary.bytes() + dflash2_ring_image_bytes !=
        prefix_ckpt_image_bytes) {
        throw std::logic_error("host checkpoint image size does not match the boundary hidden");
    }
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(image + prefix_ckpt_state_bytes, boundary.data,
                                      boundary.bytes(), GpuMemcpyDeviceToHost, device.stream));
    if (dflash2_ring_image_bytes != 0) {
        dflash2->local.copy_lane_to_host(static_cast<std::int32_t>(sequence.lane),
                                         image + prefix_ckpt_state_bytes + boundary.bytes(),
                                         dflash2_ring_image_bytes, device.stream);
    }
}

void ProgramImplCore::restore_host_checkpoint(SequenceState& sequence, std::uint32_t frontier) {
    const auto* entry = sequence.host_checkpoints.find(frontier);
    if (entry == nullptr || !entry->buffer.has_value()) {
        throw std::logic_error("planned host checkpoint is unavailable");
    }
    const auto* image = static_cast<const unsigned char*>(entry->buffer->data());
    decoder->linear_attention.copy_slot_from_host(
        LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency), image,
        prefix_ckpt_state_bytes, device.stream);
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(sequence.rewrite_checkpoint_hidden.data,
                                      image + prefix_ckpt_state_bytes,
                                      sequence.rewrite_checkpoint_hidden.bytes(),
                                      GpuMemcpyHostToDevice, device.stream));
    device.synchronize();
    if (dflash2_ring_image_bytes != 0) {
        if (!sequence.dflash2_ring_ckpt.has_value()) {
            sequence.dflash2_ring_ckpt.emplace(dflash2_ring_image_bytes);
        }
        std::memcpy(sequence.dflash2_ring_ckpt->data(),
                    image + prefix_ckpt_state_bytes + sequence.rewrite_checkpoint_hidden.bytes(),
                    dflash2_ring_image_bytes);
        sequence.dflash2_ring_ckpt_frontier = frontier;
    }
    sequence.rewrite_checkpoint = RewriteCheckpoint{
        .valid = true, .kind = RewriteCheckpointKind::TurnClosure, .frontier = frontier};
    sequence.host_checkpoints.drop_above(frontier);
    std::fprintf(stderr, "[prefix-ckpt] lane %u resumes from the host snapshot at token %u (%zu snapshots kept at or below it)\n",
                 sequence.lane, frontier, sequence.host_checkpoints.size());
}

void ProgramImplCore::capture_dflash2_ring_checkpoint(SequenceState& sequence,
                                                      std::uint32_t frontier) {
    if (!dflash2.has_value() || dflash2_ring_image_bytes == 0) {
        throw std::logic_error("DFlash2 ring checkpoint requested without a DFlash2 drafter");
    }
    if (!sequence.dflash2_ring_ckpt.has_value()) {
        sequence.dflash2_ring_ckpt.emplace(dflash2_ring_image_bytes);
    }
    dflash2->local.copy_lane_to_host(static_cast<std::int32_t>(sequence.lane),
                                     sequence.dflash2_ring_ckpt->data(), dflash2_ring_image_bytes,
                                     device.stream);
    sequence.dflash2_ring_ckpt_frontier = frontier;
}

void ProgramImplCore::restore_dflash2_ring_checkpoint(SequenceState& sequence,
                                                      std::uint32_t frontier) {
    if (!dflash2.has_value() || dflash2_ring_image_bytes == 0 || frontier == 0 ||
        !sequence.dflash2_ring_ckpt.has_value() || sequence.dflash2_ring_ckpt_frontier != frontier) {
        throw std::logic_error("planned DFlash2 rewrite checkpoint has no drafter-ring image");
    }
    dflash2->local.copy_lane_from_host(static_cast<std::int32_t>(sequence.lane),
                                       sequence.dflash2_ring_ckpt->data(), dflash2_ring_image_bytes,
                                       device.stream);
}

void ProgramImplCore::clear_lane(SequenceState& sequence, RequestControl& request) noexcept {
    request.prefill.reset();
    sequence.kv.reset();
    request.lifecycle           = Lifecycle::Empty;
    sequence.execution_frontier = 0;
    sequence.ledger_frontier    = 0;
    sequence.ledger.clear();
    sequence.prefix_identity.clear();
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
    sequence.mtp_draft_count         = 0;
    sequence.tail_hidden_valid       = false;
    sequence.retained                = false;
    sequence.rewrite_checkpoint      = {};
    sequence.dflash2_ring_ckpt_frontier = 0;
    sequence.host_checkpoints.clear();
    sequence.ngram_prime_frontier    = 0;
    request.pending                  = {};
    decode_progress_tokens_[sequence.lane] = 0;
    decode_progress_rounds_[sequence.lane] = 0;
}

qwen3_6::PagedKVCache* ProgramImplCore::backend_kv_cache() noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash) { return &dflash->full; }
    return nullptr;
}

const qwen3_6::PagedKVCache* ProgramImplCore::backend_kv_cache() const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash) { return &dflash->full; }
    return nullptr;
}

std::uint32_t ProgramImplCore::backend_kv_valid(const SequenceState& sequence) const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return sequence.mtp_kv_valid; }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        return sequence.dflash_context_frontier;
    }
    return 0;
}

void ProgramImplCore::reserve_sequence_kv(SequenceState& sequence, std::uint32_t text_pages,
                                          std::uint32_t backend_pages) {
    if (sequence.kv) { throw std::logic_error("sequence already owns a KV allocation bundle"); }
    if (text_pages == 0 || (backend_kv_cache() == nullptr) != (backend_pages == 0)) {
        throw std::invalid_argument("KV allocation entitlement does not match the active backend");
    }

    std::array<PagedKVReservation, 2> reservations{};
    std::size_t count     = 0;
    reservations[count++] = PagedKVReservation{
        .pool             = &decoder->text_kv.pool(),
        .page_entitlement = text_pages,
    };
    if (qwen3_6::PagedKVCache* backend = backend_kv_cache(); backend != nullptr) {
        reservations[count++] = PagedKVReservation{
            .pool             = &backend->pool(),
            .page_entitlement = backend_pages,
        };
    }

    std::vector<PagedKVAllocation> allocations =
        reserve_paged_kv_bundle(std::span<const PagedKVReservation>(reservations.data(), count));
    SequenceKVBundle bundle;
    bundle.text = std::move(allocations[0]);
    if (count == 2) { bundle.backend.emplace(std::move(allocations[1])); }
    sequence.kv.emplace(std::move(bundle));
}

void ProgramImplCore::resize_sequence_kv_entitlement(SequenceState& sequence,
                                                     std::uint32_t text_pages,
                                                     std::uint32_t backend_pages) {
    if (!sequence.kv || text_pages == 0 ||
        (sequence.kv->backend.has_value() != (backend_pages != 0))) {
        throw std::invalid_argument("KV resize entitlement does not match the sequence bundle");
    }
    std::array<PagedKVResize, 2> changes{};
    std::size_t count = 0;
    changes[count++]  = PagedKVResize{
         .allocation       = &sequence.kv->text,
         .mapped_pages     = sequence.kv->text.mapped_page_count(),
         .page_entitlement = text_pages,
    };
    if (sequence.kv->backend) {
        changes[count++] = PagedKVResize{
            .allocation       = &*sequence.kv->backend,
            .mapped_pages     = sequence.kv->backend->mapped_page_count(),
            .page_entitlement = backend_pages,
        };
    }
    resize_paged_kv_bundle(std::span<PagedKVResize>(changes.data(), count));
}

void ProgramImplCore::bind_sequence_kv(SequenceState& sequence) {
    if (!sequence.kv || sequence.kv->text.bound_row() >= 0 ||
        (sequence.kv->backend && sequence.kv->backend->bound_row() >= 0)) {
        throw std::logic_error("KV allocation bundle is unavailable or already bound");
    }
    const std::int32_t row = static_cast<std::int32_t>(sequence.lane);
    sequence.kv->text.bind_row(row, device.stream);
    try {
        if (sequence.kv->backend) { sequence.kv->backend->bind_row(row, device.stream); }
        set_device_i32(io.text_kv_table_row, sequence.kv->text.bound_row());
        set_device_i32(io.backend_kv_table_row,
                       sequence.kv->backend ? sequence.kv->backend->bound_row() : 0);
    } catch (...) {
        if (sequence.kv->backend && sequence.kv->backend->bound_row() >= 0) {
            sequence.kv->backend->unbind_row();
        }
        sequence.kv->text.unbind_row();
        throw;
    }
}

void ProgramImplCore::unbind_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    if (sequence.kv->backend) { sequence.kv->backend->unbind_row(); }
    sequence.kv->text.unbind_row();
}

void ProgramImplCore::materialize_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                              std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity) {
        throw std::logic_error("KV materialization request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV materialization requested without an allocation");
    }
    if (main_tokens > sequence.kv->text.mapped_token_capacity()) {
        sequence.kv->text.materialize_tokens(main_tokens, device.stream);
    }
    if (backend_tokens != 0 && backend_tokens > sequence.kv->backend->mapped_token_capacity()) {
        sequence.kv->backend->materialize_tokens(backend_tokens, device.stream);
    }
}

void ProgramImplCore::trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                       std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > main_tokens) {
        throw std::logic_error("KV trim request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV trim requested without an allocation");
    }
    sequence.kv->text.trim_tokens(main_tokens);
    if (sequence.kv->backend) { sequence.kv->backend->trim_tokens(backend_tokens); }
}

void ProgramImplCore::release_sequence_growth_entitlement(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    sequence.kv->text.cancel_unmapped_entitlement();
    if (sequence.kv->backend) { sequence.kv->backend->cancel_unmapped_entitlement(); }
}

qwen3_6::PagedKVCacheView ProgramImplCore::text_kv_view(const SequenceState& sequence) const {
    if (!sequence.kv) { throw std::logic_error("sequence has no KV allocation bundle"); }
    return decoder->text_kv.execution_view(sequence.kv->text);
}

qwen3_6::PagedKVCacheView ProgramImplCore::mtp_kv_view(const SequenceState& sequence) const {
    if (speculative_backend != SpeculativeBackend::Mtp) { return {}; }
    if (decoder->mtp_cache() == nullptr || !sequence.kv || !sequence.kv->backend) {
        throw std::logic_error("sequence has no MTP KV allocation");
    }
    return decoder->mtp_cache()->execution_view(*sequence.kv->backend);
}

void ProgramImplCore::set_device_i32(Tensor& tensor, std::int32_t value) {
    STARLIGHT_GPU_CHECK(gpu_set_device(device.device));
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(tensor.data, &value, sizeof(value), GpuMemcpyHostToDevice, device.stream));
}

void ProgramImplCore::ordered_reset(SequenceState& sequence) {
    decoder->linear_attention.zero_slot(
        LinearStateSlots::current_state_slot(sequence.lane, max_concurrency), device.stream);
    work.reset();
    set_device_i32(io.pos, 0);
    set_device_i32(io.rope_pos, 0);
    set_device_i32(io.rope_delta, 0);
    if (io.mtp) { set_device_i32(io.mtp->position, 0); }
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
}

void ProgramImplCore::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    SequenceState& sequence = sequences[0];

    std::vector<PagedKVAllocation> text_capture_allocations;
    std::vector<PagedKVAllocation> mtp_capture_allocations;
    std::vector<PagedKVAllocation> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](qwen3_6::PagedKVCache& cache,
                                          std::vector<PagedKVAllocation>& allocations,
                                          const char* label) {
        PagedKVPool& pool = cache.pool();
        if (pool.page_group_count() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        allocations.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            allocations.push_back(pool.reserve(1));
            PagedKVAllocation& allocation = allocations.back();
            allocation.bind_row(static_cast<std::int32_t>(row), device.stream);
            allocation.materialize_pages(1, device.stream);

            const std::int32_t page = allocation.page_ids().front();
            std::vector<std::int32_t> repeated(pool.logical_page_capacity(), page);
            Tensor table = pool.block_table_row(static_cast<std::int32_t>(row));
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(table.data, repeated.data(), table.bytes(),
                                       GpuMemcpyHostToDevice, device.stream));
        }
    };
    reserve_capture_rows(decoder->text_kv, text_capture_allocations, "target KV cache");
    if (speculative_backend == SpeculativeBackend::Mtp) {
        reserve_capture_rows(*decoder->mtp_cache(), mtp_capture_allocations, "MTP KV cache");
    } else if (speculative_backend == SpeculativeBackend::DFlash) {
        reserve_capture_rows(dflash->full, dflash_capture_allocations, "DFlash Full KV cache");
    }
    device.synchronize();

    std::size_t free_before = 0;
    std::size_t total_bytes = 0;
    STARLIGHT_GPU_CHECK(gpu_mem_get_info(&free_before, &total_bytes));

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->produced_count); }
        for (const Tensor& tensor : controls) {
            STARLIGHT_GPU_CHECK(gpu_memset_async(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages = [&](qwen3_6::PagedKVCache& cache,
                                        const std::vector<PagedKVAllocation>& allocations,
                                        std::uint32_t batch_size) {
        std::vector<std::int32_t> pages;
        pages.reserve(batch_size);
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            pages.push_back(allocations[row].page_ids().front());
        }
        cache.pool().zero_pages(pages, device.stream);
    };
    const auto zero_cyclic_lane = [&](CyclicKVCache& cache, std::uint32_t lane) {
        for (std::uint32_t layer = 0; layer < cache.layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = cache.layer_view(layer);
            const Tensor k                    = view.k.slice(3, static_cast<std::int32_t>(lane), 1);
            const Tensor v                    = view.v.slice(3, static_cast<std::int32_t>(lane), 1);
            STARLIGHT_GPU_CHECK(gpu_memset_async(k.data, 0, k.bytes(), device.stream));
            STARLIGHT_GPU_CHECK(gpu_memset_async(v.data, 0, v.bytes(), device.stream));
        }
    };

    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size) {
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, text_capture_allocations, batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), mtp_capture_allocations, batch_size);
        }
        if (dflash) { zero_capture_pages(dflash->full, dflash_capture_allocations, batch_size); }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            decoder->linear_attention.zero_slot(
                LinearStateSlots::current_state_slot(row, max_concurrency), device.stream);
            if (dflash) {
                zero_cyclic_lane(dflash->local, row);
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                STARLIGHT_GPU_CHECK(gpu_memset_async(pending.data, 0, pending.bytes(), device.stream));
            }
            if (dflash2) {
                zero_cyclic_lane(dflash2->local, row);
                const Tensor pending =
                    dflash2->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                STARLIGHT_GPU_CHECK(gpu_memset_async(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            const std::uint32_t extent = std::min(chain_window, capacity - frontier - 1U);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                dflash_host_ingress->text_kv_table_rows[row]   = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row] = static_cast<std::int32_t>(row);
                dflash_host_ingress->lanes[row]                = static_cast<std::int32_t>(row);
                dflash_host_ingress->sampling[row]             = {};
            }
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(io.dflash_decode->ingress.data, dflash_host_ingress,
                                              sizeof(qwen3_6::DFlashDecodeIngress),
                                              GpuMemcpyHostToDevice, device.stream));
            STARLIGHT_GPU_CHECK(gpu_memset_async(io.dflash_decode->draft_tokens.data, 0,
                                              io.dflash_decode->draft_tokens.bytes(),
                                              device.stream));
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < draft_window; ++step) {
                    mtp_host_ingress->current_drafts[row * draft_window + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]  = static_cast<std::int32_t>(row);
                mtp_host_ingress->lanes[row]              = static_cast<std::int32_t>(row);
                mtp_host_ingress->rope_deltas[row]        = 0;
                mtp_host_ingress->sampling[row]           = {};
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->lanes[row]              = static_cast<std::int32_t>(row);
                ordinary_host_ingress->sampling[row]           = {};
            }
        }
    };
    const auto execution_core = [&] {
        return schedule::ExecutionCore{device,
                                       model,
                                       work,
                                       decoder->linear_attention,
                                       replay_records ? &*replay_records : nullptr,
                                       io,
                                       prefill_hidden,
                                       prefill_chunk,
                                       proposal_head,
                                       suffix_device != nullptr ? &dual_gpu_execution : nullptr};
    };

    if (speculative_backend == SpeculativeBackend::None) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        const std::uint32_t ordinary_batch_limit = max_concurrency;
        schedule::OrdinaryBatchContext ordinary_state{execution_core(),      decoder->text_kv,
                                                      *io.ordinary,          *ordinary_host_ingress,
                                                      *ordinary_host_egress, tail_hidden_store};
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        schedule::ordinary_decode_batch(ordinary_state, 1, {code_warm.min + 1, code_warm.max + 1},
                                        nullptr);
        device.synchronize();

        ordinary_graphs.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
        for (std::uint32_t batch_size = 1; batch_size <= ordinary_batch_limit; ++batch_size) {
            for (const GraphExecutionProfile planned : ordinary_profiles) {
                ordinary_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = ordinary_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                const ops::GqaExecutionEnvelope envelope{planned.min + 1, planned.max + 1};
                schedule::capture_ordinary_decode_batch(ordinary_state,
                                                        static_cast<std::int32_t>(batch_size),
                                                        envelope, profile.definition);
            }
        }
    }

    if (speculative_backend == SpeculativeBackend::Mtp) {
        const auto planned_profiles = mtp_graph_profiles(capacity, draft_window);
        validate_graph_profiles(planned_profiles, capacity - 1, "MTP");
        schedule::MtpBatchContext mtp_state{
            execution_core(),  decoder->text_kv, *decoder->mtp_cache(), *io.mtp_decode,
            *mtp_host_ingress, *mtp_host_egress, tail_hidden_store};
        const GraphExecutionProfile code_warm = planned_profiles.front();
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        schedule::mtp_decode_batch(mtp_state, 1, draft_window,
                                   mtp_gqa_envelopes(code_warm.max, draft_window, capacity),
                                   nullptr);
        device.synchronize();

        mtp_graphs.profiles.reserve(planned_profiles.size() * max_concurrency);
        for (std::uint32_t batch_size = 1; batch_size <= max_concurrency; ++batch_size) {
            for (const GraphExecutionProfile planned : planned_profiles) {
                mtp_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = mtp_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * max_concurrency + (batch_size - 1U);
                schedule::capture_mtp_decode_batch(
                    mtp_state, static_cast<std::int32_t>(batch_size), draft_window,
                    mtp_gqa_envelopes(planned.max, draft_window, capacity), profile.definition);
            }
        }
        if (std::getenv("STARLIGHT_DUMP_GRAPH") != nullptr) {
            std::fprintf(stderr, "[graph-dump] work arena base=%p cap=%zu used=%zu\n",
                         work.base(), work.capacity(), work.used());
            for (const DecodeGraphProfile& profile : mtp_graphs.profiles) {
                if (!profile.definition.ready()) { continue; }
                std::size_t n = 0;
                hipGraphGetNodes(profile.definition.handle(), nullptr, &n);
                std::vector<hipGraphNode_t> nodes(n);
                if (n != 0) { hipGraphGetNodes(profile.definition.handle(), nodes.data(), &n); }
                std::fprintf(stderr, "[graph-dump] frontier [%u..%u] nodes=%zu\n",
                             profile.min_execution_frontier, profile.max_execution_frontier, n);
                for (std::size_t i = 0; i < n; ++i) {
                    hipGraphNodeType type = hipGraphNodeTypeEmpty;
                    hipGraphNodeGetType(nodes[i], &type);
                    if (type != hipGraphNodeTypeKernel) { continue; }
                    hipKernelNodeParams params{};
                    if (hipGraphKernelNodeGetParams(nodes[i], &params) != hipSuccess) {
                        continue;
                    }
                    std::fprintf(stderr, "  node %zu grid %ux%ux%u block %ux%ux%u args:",
                                 i, params.gridDim.x, params.gridDim.y, params.gridDim.z,
                                 params.blockDim.x, params.blockDim.y, params.blockDim.z);
                    if (params.kernelParams != nullptr) {
                        for (unsigned a = 0; a < 10; ++a) {
                            const void* slot = params.kernelParams[a];
                            const auto slot_addr = reinterpret_cast<std::uintptr_t>(slot);
                            if (slot_addr < 0x1000 || slot_addr > 0x800000000000ULL) { break; }
                            unsigned long long v = 0;
                            std::memcpy(&v, slot, sizeof(v));
                            std::fprintf(stderr, " [%u]=%016llx", a, v);
                        }
                    }
                    std::fprintf(stderr, "\n");
                }
            }
            std::fflush(stderr);
        }
    }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        const auto batch_one_profiles = dflash_graph_profiles(capacity, draft_window, 1);
        validate_graph_profiles(batch_one_profiles, capacity - 1, "DFlash");
        schedule::DFlashBatchContext dflash_state{
            execution_core(),     decoder->text_kv,    *dflash,          *io.dflash_decode,
            *dflash_host_ingress, *dflash_host_egress, tail_hidden_store};
        const GraphExecutionProfile code_warm = batch_one_profiles.front();
        const ops::GqaExecutionEnvelope code_warm_target{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(code_warm.max) + draft_window + 1ULL))};
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        schedule::dflash_decode_batch(dflash_state, 1, draft_window,
                                      dflash_envelopes(code_warm.min, code_warm.max, draft_window),
                                      code_warm_target, nullptr);
        device.synchronize();

        dflash_graphs.profiles.reserve(batch_one_profiles.size() * max_concurrency);
        for (std::uint32_t batch_size = 1; batch_size <= max_concurrency; ++batch_size) {
            const auto planned_profiles =
                batch_size == 1 ? batch_one_profiles
                                : dflash_graph_profiles(capacity, draft_window, batch_size);
            validate_graph_profiles(planned_profiles, capacity - 1, "DFlash");
            for (const GraphExecutionProfile planned : planned_profiles) {
                dflash_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = dflash_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * max_concurrency + (batch_size - 1U);
                const ops::GqaExecutionEnvelope target_envelope{
                    1,
                    static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        capacity, static_cast<std::uint64_t>(planned.max) + draft_window + 1ULL))};

                schedule::capture_dflash_decode_batch(
                    dflash_state, static_cast<std::int32_t>(batch_size), draft_window,
                    dflash_envelopes(planned.min, planned.max, draft_window), target_envelope,
                    profile.definition);
            }
        }
    }
    if (speculative_backend == SpeculativeBackend::DFlash2) {
        const auto batch_one_profiles = dflash_graph_profiles(capacity, chain_window, 1);
        validate_graph_profiles(batch_one_profiles, capacity - 1, "DFlash2");
        schedule::DFlash2BatchContext dflash2_state{
            execution_core(),     decoder->text_kv,    *dflash2,         *io.dflash_decode,
            *dflash_host_ingress, *dflash_host_egress, tail_hidden_store};
        const GraphExecutionProfile code_warm = batch_one_profiles.front();
        const ops::GqaExecutionEnvelope code_warm_target{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(code_warm.max) + chain_window + 1ULL))};
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        static const bool s_d2_round_graph = [] {
            const char* v = std::getenv("STARLIGHT_D2_ROUND_GRAPH");
#if defined(STARLIGHT_GFX1100)
            return v == nullptr || v[0] != '0';
#else
            return v != nullptr && v[0] == '1';
#endif
        }();
        if (s_d2_round_graph) {
            auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
            runtime::tp2::DFlash2ChainStaging chain_staging{};
            chain_staging.mask_id = 141141;
            for (int j = 0; j < 8; ++j) { chain_staging.positions[j] = j; }
            chain_staging.hist_lo = 0;
            chain_staging.hist_hi = 0;
            chain_staging.chain_front = 0;
            runtime::tp2::dflash2_lookup_ring_write_chain_staging(ring, chain_staging);
            runtime::tp2::dflash2_lookup_ring_write_params(
                ring, runtime::tp2::DFlash2RoundParamsDev{
                          .lookup = {0, 0, 0, 0, 0, chain_window},
                          .length = 0,
                          .last_accepted = 0,
                          .licensed = static_cast<std::int32_t>(chain_window),
                          .fallback_extent = 0});
            auto warm_body = schedule::dflash2_round_batch_body(dflash2_state, 1, chain_window,
                                                                 code_warm_target);
            warm_body();
        } else {
            auto warm_body = schedule::dflash2_verify_batch_body(dflash2_state, 1, chain_window,
                                                                 code_warm_target);
            warm_body();
        }
        device.synchronize();

        const int fallback_k = schedule::dflash2_fallback_extent();
        if (!s_d2_round_graph && fallback_k > 0 && fallback_k < static_cast<int>(chain_window)) {
            auto warm_fallback = schedule::dflash2_verify_batch_body(
                dflash2_state, 1, static_cast<std::uint32_t>(fallback_k), code_warm_target);
            warm_fallback();
            device.synchronize();
        }

        dflash2_graphs.profiles.reserve(batch_one_profiles.size());
        for (const GraphExecutionProfile planned : batch_one_profiles) {
            dflash2_graphs.profiles.emplace_back();
            DecodeGraphProfile& profile    = dflash2_graphs.profiles.back();
            profile.batch_size             = 1;
            profile.min_execution_frontier = planned.min;
            profile.max_execution_frontier = planned.max;
            profile.topology_class         = planned.topology_class;
            const ops::GqaExecutionEnvelope target_envelope{
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(planned.max) + chain_window + 1ULL))};

            if (s_d2_round_graph) {
                schedule::capture_dflash2_round_batch(
                    dflash2_state, 1, chain_window, target_envelope, profile.definition);
            } else {
                schedule::capture_dflash2_verify_batch(
                    dflash2_state, 1, chain_window, target_envelope, profile.definition);
            }
        }

        if (!s_d2_round_graph && fallback_k > 0 && fallback_k < static_cast<int>(chain_window)) {
            dflash2_fallback_graphs.profiles.reserve(batch_one_profiles.size());
            for (const GraphExecutionProfile planned : batch_one_profiles) {
                dflash2_fallback_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = dflash2_fallback_graphs.profiles.back();
                profile.batch_size             = 1;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class         = planned.topology_class;
                const ops::GqaExecutionEnvelope target_envelope{
                    1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                           capacity, static_cast<std::uint64_t>(planned.max) + chain_window + 1ULL))};
                schedule::capture_dflash2_verify_batch(
                    dflash2_state, 1, static_cast<std::uint32_t>(fallback_k), target_envelope,
                    profile.definition);
            }
        }
    }

    if (!ordinary_graphs.profiles.empty()) {
        instantiate_graph_family(ordinary_graphs, "ordinary", device, prepare_representative);
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        instantiate_graph_family(mtp_graphs, "MTP", device, prepare_representative);
    }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        instantiate_graph_family(dflash_graphs, "DFlash", device, prepare_representative);
    }
    if (speculative_backend == SpeculativeBackend::DFlash2) {
        instantiate_graph_family(dflash2_graphs, "DFlash2", device, prepare_representative);
        if (!dflash2_fallback_graphs.profiles.empty()) {
            instantiate_graph_family(dflash2_fallback_graphs, "DFlash2-fallback", device,
                                     prepare_representative);
        }
    }

    ordered_reset(sequence);
    clear_stable_controls();
    for (Tensor& tensor : decoder->linear_attention.conv) {
        STARLIGHT_GPU_CHECK(gpu_memset_async(tensor.data, 0, tensor.bytes(), device.stream));
    }
    for (Tensor& tensor : decoder->linear_attention.recurrent) {
        STARLIGHT_GPU_CHECK(gpu_memset_async(tensor.data, 0, tensor.bytes(), device.stream));
    }
    if (dflash2) {
        const auto zero_d2_cyclic = [&](CyclicKVCache& cache) {
            for (std::uint32_t layer = 0; layer < cache.layer_count(); ++layer) {
                const CyclicKVCacheLayerView view = cache.layer_view(layer);
                STARLIGHT_GPU_CHECK(gpu_memset_async(view.k.data, 0, view.k.bytes(), device.stream));
                STARLIGHT_GPU_CHECK(gpu_memset_async(view.v.data, 0, view.v.bytes(), device.stream));
            }
        };
        zero_d2_cyclic(dflash2->local);
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash2->prefill_features.data, 0,
                                   dflash2->prefill_features.bytes(), device.stream));
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash2->prefill_positions.data, 0,
                                   dflash2->prefill_positions.bytes(), device.stream));
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash2->pending_features.data, 0,
                                   dflash2->pending_features.bytes(), device.stream));
    }
    if (dflash) {
        const auto zero_cyclic_cache = [&](CyclicKVCache& cache) {
            for (std::uint32_t layer = 0; layer < cache.layer_count(); ++layer) {
                const CyclicKVCacheLayerView view = cache.layer_view(layer);
                STARLIGHT_GPU_CHECK(gpu_memset_async(view.k.data, 0, view.k.bytes(), device.stream));
                STARLIGHT_GPU_CHECK(gpu_memset_async(view.v.data, 0, view.v.bytes(), device.stream));
            }
        };
        zero_cyclic_cache(dflash->local);
        zero_cyclic_cache(dflash->rewrite_checkpoint_local);
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        STARLIGHT_GPU_CHECK(gpu_memset_async(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    STARLIGHT_GPU_CHECK(gpu_memset_async(token_counts.data, 0, token_counts.bytes(), device.stream));
    device.synchronize();

    std::size_t free_after = 0;
    STARLIGHT_GPU_CHECK(gpu_mem_get_info(&free_after, &total_bytes));
    const std::size_t consumed = free_before > free_after ? free_before - free_after : 0;
    graph_observed_bytes       = consumed;
    if (consumed > graph_allowance_bytes) {
        throw std::runtime_error("CUDA Graph preparation consumed " + std::to_string(consumed) +
                                 " bytes, exceeding the planned allowance of " +
                                 std::to_string(graph_allowance_bytes) + " bytes");
    }
    for (PagedKVAllocation& allocation : dflash_capture_allocations) { allocation.unbind_row(); }
    dflash_capture_allocations.clear();
    for (PagedKVAllocation& allocation : mtp_capture_allocations) { allocation.unbind_row(); }
    mtp_capture_allocations.clear();
    for (PagedKVAllocation& allocation : text_capture_allocations) { allocation.unbind_row(); }
    text_capture_allocations.clear();
}

void ProgramImplCore::install_sampling(SequenceState& sequence, RequestControl& request,
                                       const ops::SamplingConfig& config) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({TextConfig::token_domain});
    STARLIGHT_GPU_CHECK(gpu_memset_async(counts.data, 0, counts.bytes(), device.stream));
    request.sampling_host     = config;
    request.speculative_stats = SpeculativeStats{
        .backend               = speculative_backend,
        .enabled               = speculative_backend != SpeculativeBackend::None,
        .draft_window          = draft_window,
        .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0),
    };
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F;
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(config_lane.data, &request.sampling_host,
                               sizeof(request.sampling_host), GpuMemcpyHostToDevice,
                               device.stream));
}

void ProgramImplCore::copy_tail(SequenceState& sequence, const Tensor& source) {
    if (source.dtype != DType::BF16 || source.ne[0] != TextConfig::hidden || source.ne[1] != 1) {
        throw std::logic_error("target tail hidden has an invalid shape");
    }
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(sequence.tail_hidden.data, source.data, sequence.tail_hidden.bytes(),
                               GpuMemcpyDeviceToDevice, device.stream));
    sequence.tail_hidden_valid = true;
}

void ProgramImplCore::copy_round_token() {
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(host_tokens, io.token.data, sizeof(TokenId), GpuMemcpyDeviceToHost,
                               device.stream));
}

void ProgramImplCore::mark_workspace_usage(std::size_t phase_bytes) noexcept {
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

void ProgramImplCore::enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                                    std::span<const std::uint32_t> starts,
                                                    std::span<const std::uint32_t> counts) {
    if (speculative_backend != SpeculativeBackend::DFlash || !dflash || !io.dflash_decode ||
        lanes.empty() || lanes.size() > max_concurrency || starts.size() != lanes.size() ||
        counts.size() != lanes.size()) {
        throw std::logic_error("DFlash context append has invalid membership");
    }

    std::uint32_t minimum_count = draft_window + 1U;
    std::uint32_t maximum_count = 0;
    *dflash_host_ingress        = {};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || counts[row] == 0 || counts[row] > draft_window + 1U ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("DFlash context append contains an invalid row");
        }
        SequenceState& sequence   = sequences[lane];
        const std::uint32_t start = starts[row];
        const std::uint64_t end64 = static_cast<std::uint64_t>(start) + counts[row];
        const std::uint32_t end   = static_cast<std::uint32_t>(end64);
        if (!sequence.kv || !sequence.kv->backend || sequence.kv->text.bound_row() < 0 ||
            sequence.kv->backend->bound_row() < 0 || end64 > capacity) {
            throw std::logic_error("DFlash context append is outside retained target storage");
        }
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(start, "DFlash append context frontier");
        dflash_host_ingress->execution_frontiers[row] =
            checked_i32(end, "DFlash append target frontier");
        dflash_host_ingress->dflash_kv_table_rows[row] = sequence.kv->backend->bound_row();
        dflash_host_ingress->lanes[row]                = static_cast<std::int32_t>(lane);
        materialize_sequence_kv(sequence, std::max(sequence.text_kv_valid, end), end);
        minimum_count = std::min(minimum_count, counts[row]);
        maximum_count = std::max(maximum_count, counts[row]);
    }

    qwen3_6::DFlashDecodeState& frame = *io.dflash_decode;
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(frame.ingress.data, dflash_host_ingress,
                               sizeof(qwen3_6::DFlashDecodeIngress), GpuMemcpyHostToDevice,
                               device.stream));
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    Tensor lane_tensor   = frame.lanes.slice(0, 0, batch);
    Tensor device_starts = frame.context_frontiers.slice(0, 0, batch);
    Tensor device_ends   = frame.execution_frontiers.slice(0, 0, batch);
    Tensor table_rows    = frame.dflash_kv_table_rows.slice(0, 0, batch);
    Tensor positions     = frame.append_positions.slice(1, 0, batch);
    Tensor device_counts = frame.append_counts.slice(0, 0, batch);

    work.reset();
    Tensor features =
        work.alloc(DType::BF16, {DFlashConfig::feature_rows,
                                 static_cast<std::int32_t>(draft_window + 1U), batch});
    ops::prepare_ragged_prefix(dflash->pending_features, lane_tensor, device_starts, device_ends,
                               features, positions, device_counts, device.stream);

    schedule::DFlashAppendContext state{{device, model, work, decoder->linear_attention,
                                         replay_records ? &*replay_records : nullptr, io,
                                         prefill_hidden, prefill_chunk, proposal_head},
                                        *dflash};
    mark_workspace_usage(workspace_plan.dflash_context);
    schedule::dflash_append_context(state, features, positions, device_counts, lane_tensor,
                                    table_rows, {minimum_count, maximum_count});
}

void ProgramImplCore::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= TextConfig::token_domain) {
            throw std::runtime_error("target returned a token outside the 248077-token domain");
        }
    }
}

runtime::PrefillStepResult ProgramImplCore::advance_prefill(SequenceState& sequence,
                                                            RequestControl& request) {
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }

#if defined(STARLIGHT_GFX1100)
    const ops::LinearThroughputScope throughput_scope;
#endif
    RequestControl::Prefill& staged = *request.prefill;
    const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                        .reused_prompt_tokens = staged.base,
                                        .prefix_reuse_path    = staged.reuse};
    std::uint32_t processed_prompt_tokens = 0;
    const auto started                    = Clock::now();
    try {
        schedule::PrefillContext schedule_state{
            {device, model, work, decoder->linear_attention,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, suffix_device != nullptr ? &dual_gpu_execution : nullptr},
            text_kv_view(sequence),
            mtp_kv_view(sequence),
            decoder->text_kv,
            decoder->mtp_cache(),
            dflash ? &*dflash : nullptr,
            staged.cursor,
            static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
            &sequence.rewrite_checkpoint_hidden,
            LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
            LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency),
            staged.initial_mtp_extent,
            dflash_host_ingress,
            dflash2 ? &*dflash2 : nullptr};

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = is_rewrite_checkpoint_restore(staged.reuse)
                                                ? sequence.rewrite_checkpoint_hidden
                                                : sequence.tail_hidden;
            const schedule::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            if (staged.vision) {
                schedule::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                bridge);
            } else {
                Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                const TokenId token = staged.prompt.token_ids[staged.base];
                STARLIGHT_GPU_CHECK(gpu_memcpy_async(bridge_token.data, &token, sizeof(token),
                                           GpuMemcpyHostToDevice, device.stream));
                schedule::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                 bridge.position, bridge.rope_position, false);
            }
            sequence.mtp_kv_valid = staged.base;
            staged.mtp_bridge     = MtpBridgeMode::None;
        }

        if (staged.cursor < staged.prompt_tokens) {
            std::uint32_t nominal = std::min(prefill_chunk, staged.prompt_tokens - staged.cursor);
            const bool host_ckpt = prefix_ckpt_enabled() && !staged.vision;
            if (host_ckpt) {
                nominal = qwen3_6::detail::clamp_chunk_to_stride(staged.cursor, nominal,
                                                                 prefix_ckpt_stride);
            }
            const bool final_candidate = staged.cursor + nominal == staged.prompt_tokens;
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            if (speculative_backend == SpeculativeBackend::DFlash) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            schedule::PrefillChunkResult result;
            const std::optional<std::uint32_t> rewrite_checkpoint_capture_frontier =
                staged.rewrite_checkpoint_capture
                    ? std::optional<std::uint32_t>(staged.rewrite_checkpoint_capture->frontier)
                    : std::nullopt;
            if (staged.vision) {
                mark_workspace_usage(workspace_plan.vision_encode);
                result = schedule::prefill_multimodal_chunk(
                    schedule_state, staged.prompt, *staged.vision, nominal,
                    rewrite_checkpoint_capture_frontier, final_candidate);
            } else {
                result = schedule::prefill_text_chunk(
                    schedule_state, std::span<const TokenId>(staged.prompt.token_ids), nominal,
                    rewrite_checkpoint_capture_frontier, final_candidate);
            }
            if (result.processed_tokens == 0 || result.processed_tokens > nominal) {
                throw std::logic_error("ordinary prefill chunk made invalid progress");
            }
            processed_prompt_tokens = result.processed_tokens;
            if (staged.vision) { staged.vision->release_encoded_media_payloads(); }
            staged.cursor += result.processed_tokens;
            const double chunk_sec = std::chrono::duration<double>(Clock::now() - started).count();
            const double chunk_tps = chunk_sec > 0.0 ? static_cast<double>(result.processed_tokens) / chunk_sec : 0.0;
            std::fprintf(stderr, "[prefill] %u / %u tokens (chunk=%u, %.2f tok/s, chunk_time=%.2fs, total_elapsed=%.2fs)\n",
                         staged.cursor, staged.prompt_tokens, result.processed_tokens, chunk_tps,
                         chunk_sec, staged.elapsed_seconds + chunk_sec);
            std::fflush(stderr);
            sequence.text_kv_valid = staged.cursor;
            if (staged.prepare_mtp) { sequence.mtp_kv_valid = staged.cursor; }
            if (speculative_backend == SpeculativeBackend::DFlash ||
                speculative_backend == SpeculativeBackend::DFlash2) {
                sequence.dflash_context_frontier = staged.cursor;
            }
            if (speculative_backend == SpeculativeBackend::DFlash2 &&
                rewrite_checkpoint_capture_frontier &&
                staged.cursor == *rewrite_checkpoint_capture_frontier) {
                capture_dflash2_ring_checkpoint(sequence, staged.cursor);
            }
            if (host_ckpt && !result.finalized &&
                qwen3_6::detail::is_capture_site(staged.cursor, staged.prompt_tokens,
                                                 prefix_ckpt_stride)) {
                capture_host_checkpoint(sequence, staged.cursor, result.processed_tokens - 1U);
            }

            if (!result.finalized) {
                if (staged.cursor == staged.prompt_tokens) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                return runtime::PrefillStepResult{
                    .summary = summary, .processed_prompt_tokens = processed_prompt_tokens};
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
        } else {
            mark_workspace_usage(workspace_plan.ordinary_round);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            schedule::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                         checked_i32(staged.prompt_tokens, "sample position"),
                                         ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (staged.prepare_mtp) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill);
                const auto bridge_rope =
                    prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                schedule::mtp_bridge_and_propose(
                    schedule_state, io.token, sequence.tail_hidden,
                    checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                    bridge_rope, staged.initial_mtp_extent != 0);
                sequence.mtp_kv_valid = staged.prompt_tokens;
                staged.mtp_bridge     = MtpBridgeMode::None;
            }
        }

        copy_round_token();
        std::array<TokenId, qwen3_6::kMtpDecodeMaximumDrafts> initial_drafts{};
        if (staged.prepare_mtp && staged.initial_mtp_extent != 0) {
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(initial_drafts.data(), io.mtp->draft_tokens.data,
                                       staged.initial_mtp_extent * sizeof(TokenId),
                                       GpuMemcpyDeviceToHost, device.stream));
        }
        device.synchronize();
        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        const double vision_seconds = staged.vision ? staged.vision->elapsed_seconds() : 0.0;
        const std::optional<RewriteCheckpointSpec> rewrite_checkpoint_capture =
            staged.rewrite_checkpoint_capture;
        const std::uint32_t prompt_tokens = staged.prompt_tokens;

        validate_licensed_tokens(std::span<const TokenId>(host_tokens, 1));
        if (sequence.ledger.size() != prompt_tokens) {
            throw std::logic_error("candidate token ledger does not match prompt length");
        }
        sequence.ledger.push_back(host_tokens[0]);
        sequence.prefix_identity.append_generated(1, sequence.rope_delta);
        sequence.text_kv_valid = prompt_tokens;
        if (staged.prepare_mtp) {
            if (sequence.mtp_kv_valid != prompt_tokens) {
                throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
            }
            sequence.mtp_draft_count = staged.initial_mtp_extent;
            std::copy_n(initial_drafts.begin(), staged.initial_mtp_extent,
                        sequence.mtp_drafts.begin());
        } else if (speculative_backend == SpeculativeBackend::DFlash &&
                   sequence.dflash_context_frontier != prompt_tokens) {
            throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
        } else if (speculative_backend == SpeculativeBackend::DFlash2) {
            if (sequence.dflash_context_frontier != prompt_tokens) {
                throw std::logic_error("staged DFlash2 prefill did not reach the prompt frontier");
            }
            constexpr std::uint32_t kD2Window = 2048;
            sequence.dflash2_prompt_frontier =
                prompt_tokens >= kD2Window ? prompt_tokens - kD2Window : 0;
        }
        sequence.tail_hidden_valid      = true;
        request.timings.vision_seconds  = vision_seconds;
        request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
        if (rewrite_checkpoint_capture) {
            const std::uint32_t frontier = rewrite_checkpoint_capture->frontier;
            if (frontier == 0 || frontier > prompt_tokens || sequence.text_kv_valid < frontier) {
                throw std::logic_error("rewrite checkpoint was not materialized by Text prefill");
            }
            if (speculative_backend == SpeculativeBackend::Mtp &&
                (!staged.prepare_mtp || sequence.mtp_kv_valid < frontier - 1)) {
                throw std::logic_error("rewrite checkpoint has no complete MTP prefix");
            }
            if (speculative_backend == SpeculativeBackend::DFlash &&
                (!dflash || !sequence.kv || !sequence.kv->backend ||
                 sequence.dflash_context_frontier < frontier)) {
                throw std::logic_error("rewrite checkpoint has no complete DFlash prefix");
            }
            if (speculative_backend == SpeculativeBackend::DFlash2 &&
                (!dflash2 || sequence.dflash2_ring_ckpt_frontier != frontier ||
                 !sequence.dflash2_ring_ckpt.has_value())) {
                throw std::logic_error("rewrite checkpoint has no DFlash2 drafter-ring image");
            }
            sequence.rewrite_checkpoint = RewriteCheckpoint{
                .valid = true, .kind = rewrite_checkpoint_capture->kind, .frontier = frontier};
        }

        staged.prompt.release_all_media_payloads();

        request.prefill.reset();
        request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                             .base_E        = 0,
                                             .base_S        = 0,
                                             .prompt_tokens = prompt_tokens,
                                             .produced      = 1};
        request.lifecycle = Lifecycle::Pending;
        return runtime::PrefillStepResult{
            .summary = summary,
            .round   = runtime::GeneratedRound{.tokens = std::span<const TokenId>(host_tokens, 1)},
            .processed_prompt_tokens = processed_prompt_tokens,
            .complete                = true,
        };
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                                       std::span<const runtime::RoundBudget> budgets) {
    if (speculative_backend != SpeculativeBackend::None) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("ordinary batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("ordinary batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            sequence.kv->text.bound_row() < 0 || sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto start = Clock::now();
    try {
        DecodeGraphExecutable* executable = nullptr;
        ops::GqaExecutionEnvelope envelope{maximum_frontier + 1, maximum_frontier + 1};
        if (use_cuda_graph &&
            !(suffix_device != nullptr && dual_gpu_execution.ordinary_prefix_exec.ready())) {
            DecodeGraphProfile& profile =
                select_graph_profile(ordinary_graphs, static_cast<std::uint32_t>(lanes.size()),
                                     maximum_frontier, "ordinary batch");
            executable = &install_graph_profile(ordinary_graphs, profile, "ordinary batch");
            envelope   = {profile.min_execution_frontier + 1, profile.max_execution_frontier + 1};
        }

        const bool step_trace = std::getenv("STARLIGHT_MTP_STEP_TRACE") != nullptr;
        const Clock::time_point tt0 = Clock::now();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence            = sequences[lanes[row]];
            const RequestControl& request      = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "ordinary batch RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] = sequence.kv->text.bound_row();
            ordinary_host_ingress->lanes[row]    = static_cast<std::int32_t>(sequence.lane);
            ordinary_host_ingress->sampling[row] = request.sampling_host;
            materialize_sequence_kv(sequence, frontier + 1, 0);
        }

        schedule::OrdinaryBatchContext schedule_state{
            {device, model, work, decoder->linear_attention,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, suffix_device != nullptr ? &dual_gpu_execution : nullptr},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            tail_hidden_store};

        mark_workspace_usage(workspace_plan.ordinary_round);
        const Clock::time_point tt1 = Clock::now();
        schedule::ordinary_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                        envelope, executable);
        device.synchronize();
        const Clock::time_point tt2 = Clock::now();

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (step_trace) {
            static thread_local Clock::time_point prev_tt2{};
            const double gap = prev_tt2.time_since_epoch().count() == 0
                ? 0.0
                : std::chrono::duration<double>(tt0 - prev_tt2).count() * 1e3;
            prev_tt2 = tt2;
            std::fprintf(stderr,
                         "[plain-step] total=%.3f ingress=%.3f dispatch+sync=%.3f "
                         "inter-round=%.3f\n",
                         std::chrono::duration<double>(tt2 - tt0).count() * 1e3,
                         std::chrono::duration<double>(tt1 - tt0).count() * 1e3,
                         std::chrono::duration<double>(tt2 - tt1).count() * 1e3, gap);
            std::fflush(stderr);
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = sequences[lanes[row]];
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            const TokenId token        = ordinary_host_egress->sampled_tokens[row];
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            sequence.text_kv_valid     = base_E + 1;
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens = std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(),
                                               lanes.size())};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_mtp_batch(std::span<const std::uint32_t> lanes,
                                  std::span<const runtime::RoundBudget> budgets) {
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }

    const std::uint32_t width      = draft_window + 1;
    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("MTP batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            sequence.kv->text.bound_row() < 0 || sequence.kv->backend->bound_row() < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.mtp_draft_count > draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto started = Clock::now();
    try {
        DecodeGraphExecutable* executable = nullptr;
        schedule::MtpGqaEnvelopes envelopes =
            mtp_gqa_envelopes(maximum_frontier, draft_window, capacity);
        if (use_cuda_graph) {
            DecodeGraphProfile& profile =
                select_graph_profile(mtp_graphs, static_cast<std::uint32_t>(lanes.size()),
                                     maximum_frontier, "MTP batch");
            executable = &install_graph_profile(mtp_graphs, profile, "MTP batch");
            envelopes  = mtp_gqa_envelopes(profile.max_execution_frontier, draft_window, capacity);
        }

        const bool step_trace = std::getenv("STARLIGHT_MTP_STEP_TRACE") != nullptr;
        const Clock::time_point tt0 = Clock::now();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = sequences[lanes[row]];
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1
                                                    : 0;
            const std::uint32_t extent_plain =
                std::min({sequence.mtp_draft_count, draft_window, max_by_budget,
                          capacity - sequence.execution_frontier - 1});
            std::vector<std::int32_t> ngram_drafts;
            std::uint32_t              extent = extent_plain;
            if (std::getenv("STARLIGHT_NGRAM_DRAFTING") != nullptr) {
                std::vector<std::int32_t> history(sequence.ledger.begin(),
                                                  sequence.ledger.end());
                if (sequence.ngram_prime_frontier < history.size()) {
                    ngram_train_range(history, sequence.ngram_prime_frontier,
                                      history.size());
                    sequence.ngram_prime_frontier = history.size();
                }
                if (history.size() > 24) {
                    ngram_pool()->roll(history, history.size() - 1, 1,
                                       static_cast<int>(draft_window), ngram_drafts);
                }
                if (!ngram_drafts.empty()) {
                    extent = std::min({static_cast<std::uint32_t>(ngram_drafts.size()),
                                       max_by_budget,
                                       capacity - sequence.execution_frontier - 1});
                }
            }
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < draft_window; ++j) {
                if (!ngram_drafts.empty() && j < extent) {
                    mtp_host_ingress->current_drafts[row * draft_window + j] = ngram_drafts[j];
                } else {
                    mtp_host_ingress->current_drafts[row * draft_window + j] =
                        j < extent ? sequence.mtp_drafts[j] : sequence.ledger.back();
                }
            }
            for (std::uint32_t j = 0; j < width; ++j) {
                const std::uint32_t position = frontier + std::min(j, extent);
                mtp_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "MTP batch RoPE position") + sequence.rope_delta;
            }
            mtp_host_ingress->text_kv_table_rows[row] = sequence.kv->text.bound_row();
            mtp_host_ingress->mtp_kv_table_rows[row]  = sequence.kv->backend->bound_row();
            mtp_host_ingress->lanes[row]              = static_cast<std::int32_t>(sequence.lane);
            mtp_host_ingress->rope_deltas[row]        = sequence.rope_delta;
            mtp_host_ingress->sampling[row]           = request.sampling_host;
            materialize_sequence_kv(sequence, frontier + extent + 1,
                                    std::min(capacity, frontier + extent + draft_window));
        }

        schedule::MtpBatchContext schedule_state{{device, model, work, decoder->linear_attention,
                                                  replay_records ? &*replay_records : nullptr, io,
                                                  prefill_hidden, prefill_chunk, proposal_head,
                                                  suffix_device != nullptr ? &dual_gpu_execution
                                                                           : nullptr},
                                                 decoder->text_kv,
                                                 *decoder->mtp_cache(),
                                                 *io.mtp_decode,
                                                 *mtp_host_ingress,
                                                 *mtp_host_egress,
                                                 tail_hidden_store};

        mark_workspace_usage(workspace_plan.mtp_round);
        const Clock::time_point tt1 = Clock::now();
        schedule::mtp_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                   draft_window, envelopes, executable);
        device.synchronize();
        const Clock::time_point tt2 = Clock::now();

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        if (step_trace) {
            static thread_local Clock::time_point prev_tt2{};
            const double gap = prev_tt2.time_since_epoch().count() == 0
                ? 0.0
                : std::chrono::duration<double>(tt0 - prev_tt2).count() * 1e3;
            prev_tt2 = tt2;
            std::fprintf(stderr,
                         "[mtp-step] total=%.3f ingress=%.3f dispatch+sync=%.3f inter-round=%.3f\n",
                         std::chrono::duration<double>(tt2 - tt0).count() * 1e3,
                         std::chrono::duration<double>(tt1 - tt0).count() * 1e3,
                         std::chrono::duration<double>(tt2 - tt1).count() * 1e3, gap);
            std::fflush(stderr);
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = sequences[lanes[row]];
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(draft_window) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            std::fprintf(stderr,
                         "[mtp-diag] row=%zu base_E=%u cur_ext=%d drafts=[%u,%u,%u] -> acc=%d licensed=[",
                         row, base_E, mtp_host_ingress->current_extents[row],
                         mtp_host_ingress->current_drafts[row * draft_window],
                         mtp_host_ingress->current_drafts[row * draft_window + 1],
                         mtp_host_ingress->current_drafts[row * draft_window + 2],
                         accepted_i);
            for (std::int32_t c = 0; c < count_i; ++c) {
                std::fprintf(stderr, "%u%s",
                             mtp_host_egress->licensed_tokens[row * width + c],
                             c + 1 == count_i ? "" : ",");
            }
            std::fprintf(stderr, "] next_ext=%d next_drafts=[%u,%u,%u]\n",
                         next_i,
                         mtp_host_egress->next_drafts[0 * max_concurrency + row],
                         mtp_host_egress->next_drafts[1 * max_concurrency + row],
                         mtp_host_egress->next_drafts[2 * max_concurrency + row]);
            std::fflush(stderr);
            const std::uint32_t pcur =
                static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (pcur == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += pcur;
                request.speculative_stats.proposed_tokens += pcur;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            request.pending = PendingCandidate{
                .kind          = PendingKind::Speculative,
                .base_E        = base_E,
                .base_S        = base_S,
                .prompt_tokens = 0,
                .produced      = static_cast<std::uint32_t>(count_i),
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_dflash_batch(std::span<const std::uint32_t> lanes,
                                     std::span<const runtime::RoundBudget> budgets) {
    if (speculative_backend != SpeculativeBackend::DFlash || !io.dflash_decode || !dflash) {
        throw std::logic_error("DFlash batch execution requires the DFlash backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DFlash batch membership is invalid");
    }

    const std::uint32_t width           = draft_window + 1U;
    std::uint32_t maximum_frontier      = 0;
    std::uint32_t maximum_target_tokens = 1;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("DFlash batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            sequence.kv->text.bound_row() < 0 || sequence.kv->backend->bound_row() < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            sequence.dflash_context_frontier > sequence.execution_frontier ||
            sequence.execution_frontier - sequence.dflash_context_frontier > width ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier) {
            throw std::logic_error("DFlash batch row is not decode-ready");
        }
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1U
                                                : 0U;
        const std::uint32_t extent =
            std::min({draft_window, max_by_budget, capacity - sequence.execution_frontier - 1U});
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
        maximum_target_tokens =
            std::max(maximum_target_tokens, sequence.execution_frontier + extent + 1U);
    }

    const auto started = Clock::now();
    try {
        DecodeGraphExecutable* executable   = nullptr;
        schedule::DFlashEnvelopes envelopes = dflash_envelopes(0, maximum_frontier, draft_window);
        ops::GqaExecutionEnvelope target_envelope{1, maximum_target_tokens};
        if (use_cuda_graph) {
            DecodeGraphProfile& profile =
                select_graph_profile(dflash_graphs, static_cast<std::uint32_t>(lanes.size()),
                                     maximum_frontier, "DFlash batch");
            executable      = &install_graph_profile(dflash_graphs, profile, "DFlash batch");
            envelopes       = dflash_envelopes(profile.min_execution_frontier,
                                               profile.max_execution_frontier, draft_window);
            target_envelope = {
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(profile.max_execution_frontier) +
                                     draft_window + 1ULL))};
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = sequences[lanes[row]];
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1U
                                                    : 0U;
            const std::uint32_t extent =
                std::min({draft_window, max_by_budget, capacity - frontier - 1U});
            dflash_host_ingress->anchors[row] = sequence.ledger.back();
            dflash_host_ingress->execution_frontiers[row] =
                checked_i32(frontier, "DFlash batch frontier");
            dflash_host_ingress->context_frontiers[row] =
                checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
            dflash_host_ingress->proposal_extents[row]     = static_cast<std::int32_t>(extent);
            dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            dflash_host_ingress->text_kv_table_rows[row]   = sequence.kv->text.bound_row();
            dflash_host_ingress->dflash_kv_table_rows[row] = sequence.kv->backend->bound_row();
            dflash_host_ingress->lanes[row]    = static_cast<std::int32_t>(sequence.lane);
            dflash_host_ingress->sampling[row] = request.sampling_host;
            materialize_sequence_kv(sequence, frontier + extent + 1U, frontier);
        }

        schedule::DFlashBatchContext schedule_state{{device, model, work, decoder->linear_attention,
                                                     replay_records ? &*replay_records : nullptr,
                                                     io, prefill_hidden, prefill_chunk,
                                                     proposal_head, suffix_device != nullptr ? &dual_gpu_execution : nullptr},
                                                    decoder->text_kv,
                                                    *dflash,
                                                    *io.dflash_decode,
                                                    *dflash_host_ingress,
                                                    *dflash_host_egress,
                                                    tail_hidden_store};

        mark_workspace_usage(workspace_plan.dflash_round);
        schedule::dflash_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                      draft_window, envelopes, target_envelope, executable);
        device.synchronize();

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = sequences[lanes[row]];
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = dflash_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[row];
            const std::uint32_t extent =
                static_cast<std::uint32_t>(dflash_host_ingress->proposal_extents[row]);
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || accepted_i > static_cast<std::int32_t>(extent) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("DFlash batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(dflash_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (extent == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += extent;
                request.speculative_stats.proposed_tokens += extent;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            sequence.dflash_context_frontier = base_E;
            request.pending                  = PendingCandidate{
                                 .kind          = PendingKind::Speculative,
                                 .base_E        = base_E,
                                 .base_S        = base_S,
                                 .prompt_tokens = 0,
                                 .produced      = static_cast<std::uint32_t>(count_i),
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_dflash2_batch(std::span<const std::uint32_t> lanes,
                                      std::span<const runtime::RoundBudget> budgets) {
    if (speculative_backend != SpeculativeBackend::DFlash2 || !io.dflash_decode || !dflash2 ||
        !model.dflash2.has_value()) {
        throw std::logic_error("DFlash2 batch execution requires the DFlash2 backend");
    }
    if (lanes.size() != 1 || budgets.size() != 1) {
        throw std::invalid_argument("DFlash2 rounds are single-lane");
    }
    const std::uint32_t lane = lanes[0];
    SequenceState& sequence  = sequences[lane];
    RequestControl& request  = requests[lane];
    if (request.lifecycle != Lifecycle::Active || budgets[0].generated_tokens_remaining == 0 ||
        !sequence.kv || sequence.kv->text.bound_row() < 0 ||
        sequence.execution_frontier >= capacity ||
        sequence.text_kv_valid != sequence.execution_frontier ||
        sequence.dflash_context_frontier > sequence.execution_frontier ||
        sequence.execution_frontier - sequence.dflash_context_frontier > draft_window + 1U ||
        sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier) {
        throw std::logic_error("DFlash2 row is not decode-ready");
    }

    const std::uint32_t frontier      = sequence.execution_frontier;
    const std::uint32_t max_by_budget = budgets[0].generated_tokens_remaining > 1
                                            ? budgets[0].generated_tokens_remaining - 1U
                                            : 0U;
    const std::uint32_t extent =
        std::min({draft_window, max_by_budget, capacity - frontier - 1U});
    const auto started = Clock::now();
    try {
        mark_workspace_usage(workspace_plan.dflash2_round);
        DecodeGraphExecutable* verify_executable = nullptr;
        DecodeGraphExecutable* fallback_executable = nullptr;
        ops::GqaExecutionEnvelope target_envelope{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(frontier) + chain_window + 1ULL))};
        ops::GqaExecutionEnvelope extended_envelope{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1ULL))};
        if (use_cuda_graph) {
            DecodeGraphProfile& profile =
                select_graph_profile(dflash2_graphs, 1, frontier, "DFlash2 batch");
            verify_executable = &install_graph_profile(dflash2_graphs, profile, "DFlash2 batch");
            if (!dflash2_fallback_graphs.profiles.empty()) {
                DecodeGraphProfile& fb_profile =
                    select_graph_profile(dflash2_fallback_graphs, 1, frontier, "DFlash2 fallback batch");
                fallback_executable =
                    &install_graph_profile(dflash2_fallback_graphs, fb_profile, "DFlash2 fallback batch");
            }
            target_envelope   = {
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(profile.max_execution_frontier) +
                                     chain_window + 1ULL))};
            extended_envelope = {
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(profile.max_execution_frontier) +
                                     draft_window + 1ULL))};
        }
        extended_envelope.chunk_wide_verify = schedule::dflash2_wide_gqa_chunk();

        dflash_host_ingress->anchors[0]               = sequence.ledger.back();
        dflash_host_ingress->execution_frontiers[0]   = checked_i32(frontier, "DFlash2 frontier");
        dflash_host_ingress->context_frontiers[0] =
            checked_i32(sequence.dflash_context_frontier, "DFlash2 context frontier");
        dflash_host_ingress->proposal_extents[0]      = static_cast<std::int32_t>(extent);
        dflash_host_ingress->target_valid_columns[0]  = static_cast<std::int32_t>(extent + 1U);
        dflash_host_ingress->text_kv_table_rows[0]    = sequence.kv->text.bound_row();
        dflash_host_ingress->dflash_kv_table_rows[0] =
            checked_i32(sequence.dflash2_prompt_frontier, "DFlash2 pool floor");
        dflash_host_ingress->lanes[0]                 = static_cast<std::int32_t>(sequence.lane);
        dflash_host_ingress->sampling[0]              = request.sampling_host;
        materialize_sequence_kv(sequence, frontier + extent + 1U, 0);
        static const bool s_d2_falsify_rope = [] {
            const char* v = std::getenv("STARLIGHT_D2_FALSIFY_ROPE_DELTA");
            return v != nullptr && v[0] == '1';
        }();
        set_device_i32(io.rope_delta, s_d2_falsify_rope ? 0 : sequence.rope_delta);

        schedule::DFlash2BatchContext schedule_state{{device, model, work,
                                                      decoder->linear_attention,
                                                      replay_records ? &*replay_records : nullptr,
                                                      io, prefill_hidden, prefill_chunk,
                                                      proposal_head},
                                                     decoder->text_kv,
                                                     *dflash2,
                                                     *io.dflash_decode,
                                                     *dflash_host_ingress,
                                                     *dflash_host_egress,
                                                     tail_hidden_store,
                                                     std::span<const TokenId>(sequence.ledger)};
        static const bool s_d2_round_graph = [] {
            const char* v = std::getenv("STARLIGHT_D2_ROUND_GRAPH");
#if defined(STARLIGHT_GFX1100)
            return v == nullptr || v[0] != '0';
#else
            return v != nullptr && v[0] == '1';
#endif
        }();
        schedule::dflash2_decode_batch(schedule_state, 1, draft_window, target_envelope,
                                       extended_envelope,
                                       sequence.dflash2_prompt_frontier, verify_executable,
                                       s_d2_round_graph, fallback_executable);
        device.synchronize();

        const double seconds       = std::chrono::duration<double>(Clock::now() - started).count();
        const std::uint32_t base_E = sequence.execution_frontier;
        const std::uint32_t base_S = sequence.ledger_frontier;
        const std::int32_t count_i    = dflash_host_egress->licensed_counts[0];
        const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[0];
        if (count_i <= 0 || count_i > static_cast<std::int32_t>(draft_window + 1U) ||
            accepted_i < 0 || accepted_i + 1 != count_i ||
            accepted_i > static_cast<std::int32_t>(extent) ||
            static_cast<std::uint32_t>(count_i) > budgets[0].generated_tokens_remaining ||
            base_E + static_cast<std::uint32_t>(count_i) > capacity) {
            throw std::runtime_error("DFlash2 round returned invalid row metadata");
        }
        const std::span<const TokenId> row_tokens(dflash_host_egress->licensed_tokens.data(),
                                                  static_cast<std::size_t>(count_i));
        validate_licensed_tokens(row_tokens);
        std::fprintf(stderr, "[D2-EGRESS] count=%d acc=%d lic=[", count_i, accepted_i);
        for (std::size_t ti = 0; ti < row_tokens.size(); ++ti) {
            std::fprintf(stderr, "%s%d", ti ? " " : "", row_tokens[ti]);
        }
        std::fprintf(stderr, "]\n");
        if (extent == 0) {
            request.speculative_stats.fallback_steps += 1;
        } else {
            request.speculative_stats.rounds += 1;
            request.speculative_stats.drafted_tokens += extent;
            request.speculative_stats.proposed_tokens +=
                schedule_state.proposed_extent >= 0
                    ? static_cast<std::uint32_t>(schedule_state.proposed_extent)
                    : extent;
            request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
            for (std::int32_t i = 0; i < accepted_i; ++i) {
                request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] += 1;
            }
        }
        request.pending = PendingCandidate{
                     .kind          = PendingKind::Speculative,
                     .base_E        = base_E,
                     .base_S        = base_S,
                     .prompt_tokens = 0,
                     .produced      = static_cast<std::uint32_t>(count_i),
        };
        request.lifecycle              = Lifecycle::Pending;
        request.timings.decode_seconds += seconds;
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   draft_window + 1U),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        1),
            .row_stride = draft_window + 1U};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, requests[lane]);
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_batch(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets) {
    const bool progress = !lanes.empty() && lanes[0] < kMaximumConcurrency;
    const std::uint32_t lane0 = progress ? lanes[0] : 0;
    if (progress && decode_progress_rounds_[lane0] == 0) {
        decode_progress_tokens_[lane0] = 1;
        decode_progress_start_[lane0]  = Clock::now();
    }
    const Clock::time_point round_start = Clock::now();
    runtime::BatchedGeneratedRound round;
    if (speculative_backend == SpeculativeBackend::None) {
        round = decode_ordinary_batch(lanes, budgets);
    } else if (speculative_backend == SpeculativeBackend::Mtp) {
        round = decode_mtp_batch(lanes, budgets);
    } else if (speculative_backend == SpeculativeBackend::DFlash2) {
        round = decode_dflash2_batch(lanes, budgets);
    } else {
        round = decode_dflash_batch(lanes, budgets);
    }
    if (progress && !round.row_counts.empty() && round.row_counts[0] > 0) {
        decode_progress_rounds_[lane0] += 1;
        decode_progress_tokens_[lane0] += static_cast<std::uint32_t>(round.row_counts[0]);
        const double round_ms =
            std::chrono::duration<double>(Clock::now() - round_start).count() * 1e3;
        const double elapsed =
            std::chrono::duration<double>(Clock::now() - decode_progress_start_[lane0]).count();
        const double inner_secs = requests[lane0].timings.decode_seconds;
        const std::uint32_t total = decode_progress_tokens_[lane0];
        const double tps = inner_secs > 0.0 && total > 1
                               ? static_cast<double>(total - 1) / inner_secs
                               : 0.0;
        const SpeculativeStats& spec = requests[lane0].speculative_stats;
        std::fprintf(stderr,
                     "[decode] %u tokens (round=%u, +%d tok, acc=%llu/%llu, %.2f tok/s, "
                     "round_ms=%.1f, elapsed=%.2fs)\n",
                     total, decode_progress_rounds_[lane0], round.row_counts[0],
                     static_cast<unsigned long long>(spec.accepted_tokens),
                     static_cast<unsigned long long>(spec.drafted_tokens), tps, round_ms, elapsed);
        std::fflush(stderr);
    }
    return round;
}

void ProgramImplCore::resolve_non_speculative_pending(SequenceState& sequence,
                                                      RequestControl& request,
                                                      std::uint32_t accepted_tokens,
                                                      bool terminal) {
    if (request.lifecycle != Lifecycle::Pending) {
        throw std::logic_error("pending resolution requires a pending generated round");
    }
    if ((request.pending.kind != PendingKind::Begin &&
         request.pending.kind != PendingKind::Ordinary) ||
        request.pending.produced != 1 || accepted_tokens != 1) {
        throw std::logic_error("non-speculative pending round must commit its single token");
    }

    switch (request.pending.kind) {
    case PendingKind::Begin:
        sequence.execution_frontier = request.pending.prompt_tokens;
        sequence.ledger_frontier    = request.pending.prompt_tokens + 1;
        break;
    case PendingKind::Ordinary:
        sequence.execution_frontier = request.pending.base_E + request.pending.produced;
        sequence.ledger_frontier    = request.pending.base_S + request.pending.produced;
        break;
    case PendingKind::Speculative:
    case PendingKind::None:
        throw std::logic_error("non-speculative pending round has an invalid kind");
    }
    if (sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier) {
        throw std::logic_error("resolved round did not establish a valid frontier");
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    if (terminal) {
        sequence.mtp_draft_count = 0;
        release_sequence_growth_entitlement(sequence);
        unbind_sequence_kv(sequence);
        sequence.retained = true;
    }
    request.lifecycle = terminal ? Lifecycle::Complete : Lifecycle::Active;
    request.pending   = {};
}

MemorySummary ProgramImplCore::memory_summary() const noexcept {
    MemorySummary out;
    out.device      = device.device;
    out.max_context = capacity;
    out.kv_capacity = kv_capacity;
    out.kv_cache = kv_dtype == DType::BF16   ? KvCacheStorage::BFloat16
                   : kv_dtype == DType::I4   ? KvCacheStorage::Int4Group64
                                             : KvCacheStorage::Int8Group64;
    DeviceArena& weights = *model.weights_arena;
    out.weights = ArenaMemorySummary{weights.capacity(), weights.used(), weights.peak_used()};
    if (model.suffix_weights_arena != nullptr) {
        DeviceArena& suffix = *model.suffix_weights_arena;
        out.weights.capacity_bytes += suffix.capacity();
        out.weights.used_bytes += suffix.used();
        out.weights.peak_used_bytes += suffix.peak_used();
    }
    out.sequence =
        ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
    out.workspace = ArenaMemorySummary{workspace_storage.capacity(), work.used(), work.peak_used()};
    out.workspace_logical_peak_bytes = workspace_logical_peak_bytes;
    out.cuda_graph_allowance_bytes   = graph_allowance_bytes;
    out.cuda_graph_observed_bytes    = graph_observed_bytes;
    out.kv_payload_bytes             = kv_payload_bytes;
    return out;
}

void ProgramImplCore::reset_memory_peaks() noexcept {
    model.weights_arena->reset_peak();
    if (model.suffix_weights_arena != nullptr) { model.suffix_weights_arena->reset_peak(); }
    persistent.reset_peak();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
}

}
