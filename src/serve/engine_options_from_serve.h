#pragma once

#include "serve/serve_options.h"
#include "starlight/types.h"

namespace starlight::serve {

[[nodiscard]] inline starlight::EngineOptions engine_options_from_serve(const ServeOptions& options_) {
    starlight::EngineOptions engine_options;
    engine_options.artifact_path            = options_.artifact_path;
    engine_options.device                   = options_.device;
    engine_options.devices                  = options_.devices;
    engine_options.max_context              = options_.max_context;
    engine_options.max_context_explicit     = options_.max_context_explicit;
    engine_options.kv_capacity              = options_.kv_capacity;
    engine_options.max_concurrency          = options_.max_concurrency;
    engine_options.max_pending_requests     = options_.max_pending_requests;
    engine_options.pending_timeout_ms       = options_.pending_timeout_ms;
    engine_options.prefill_chunk            = options_.prefill_chunk;
    engine_options.kv_cache                 = options_.kv_cache;
    engine_options.cache_type_k_bits        = options_.cache_type_k_bits;
    engine_options.cache_type_v_bits        = options_.cache_type_v_bits;
    engine_options.enable_vision            = options_.enable_vision;
    engine_options.embedding_host_mapped    = options_.embedding_host_mapped;
    engine_options.kv_host_tier             = options_.kv_host_tier;
    engine_options.kv_host_tier_pages       = options_.kv_host_tier_pages;
    engine_options.kv_host_tier_headroom_bytes = options_.kv_host_tier_headroom_bytes;
    engine_options.vision_max_tokens        = options_.vision_max_tokens;
    engine_options.use_cuda_graph           = options_.use_cuda_graph;
    engine_options.lookup                   = options_.lookup;
    engine_options.prefix_cache             = options_.prefix_cache && options_.allow_prefix_reuse;
    engine_options.mb_prefix_cache          = options_.mb_prefix_cache;
    engine_options.prefix_cache_capacity    = options_.prefix_cache_capacity;
    engine_options.host_kv_mib              = options_.host_kv_mib;
    engine_options.host_state_slots         = options_.host_state_slots;
    engine_options.host_kv_min_pages        = options_.host_kv_min_pages;
    engine_options.prefix_checkpoint_stride   = engine_options.prefix_cache ? options_.prefix_checkpoint_stride : 0U;
    engine_options.prefix_checkpoint_host_mib = options_.prefix_checkpoint_host_mib;
    engine_options.speculative              = options_.speculative;
    engine_options.dflash2_sidecar          = options_.dflash2_sidecar;
    engine_options.media_cache_bytes        = options_.media_cache_bytes;
    engine_options.media_live_bytes         = options_.media_live_bytes;
    engine_options.media_preprocess_threads = options_.media_preprocess_threads;
    return engine_options;
}

}
