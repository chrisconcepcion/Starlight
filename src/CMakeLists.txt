function(starlight_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
endfunction()

function(starlight_cuda_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

add_library(starlight_core STATIC
  core/arena.cu
  core/device.cu
  core/dtype.cpp
  core/host_worker_pool.cpp
  core/gdn_replay_records.cpp
  core/cyclic_kv_cache.cpp
  core/host_kv_arena.cpp
  core/host_tier_backing.cpp
  core/paged_kv_cache.cpp
  core/linear_attention_state.cpp
  core/layout.cpp
  core/tensor.cpp
  core/decode_graph.cpp
  core/multi_gpu/tp_group.cpp
  core/multi_gpu/weight_shard.cpp
  core/multi_gpu/one_shot_allreduce.cu
  core/multi_gpu/one_shot_argmax.cu
  core/multi_gpu/r1_argmax.cu
  runtime/engine/admission_policy.cpp
  runtime/engine/kv_capacity.cpp
  runtime/engine/public_types.cpp
  runtime/engine/request_memory.cpp)
starlight_internal_includes(starlight_core)
starlight_cuda_archive(starlight_core)
target_link_libraries(starlight_core PUBLIC CUDA::cudart CUDA::cuda_driver CUDA::nvtx3 Threads::Threads)
set_source_files_properties(core/host_kv_arena.cpp PROPERTIES COMPILE_DEFINITIONS STARLIGHT_HAS_CUDA=1)
option(STARLIGHT_WITH_NCCL "Link NCCL for multi-GPU TpGroup collectives (OFF = TP1-only flavor with a stub nccl.h)" ON)
if(STARLIGHT_WITH_NCCL)
  find_library(STARLIGHT_NCCL_LIB NAMES nccl PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda-13.1/lib64 /usr/local/cuda/lib64)
  find_path(STARLIGHT_NCCL_INC nccl.h PATHS /usr/include /usr/local/cuda-13.1/include /usr/local/cuda/include)
  if(STARLIGHT_NCCL_LIB AND STARLIGHT_NCCL_INC)
    target_include_directories(starlight_core PUBLIC ${STARLIGHT_NCCL_INC})
    target_link_libraries(starlight_core PUBLIC ${STARLIGHT_NCCL_LIB})
  else()
    message(WARNING "NCCL not found; multi_gpu (TpGroup) will not link")
  endif()
else()
  target_include_directories(starlight_core BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/common/nccl_stub)
  message(STATUS "STARLIGHT_WITH_NCCL=OFF: TP1-only flavor (stub nccl.h; multi-GPU collectives return ncclInvalidUsage)")
endif()

add_library(starlight_artifact STATIC
  artifact/reader.cpp
  artifact/storage_layouts.cpp
  artifact/binder.cpp
  artifact/materializer.cpp
  artifact/typed_binding.cpp
  artifact/gguf_reader.cpp)
starlight_internal_includes(starlight_artifact)
target_link_libraries(starlight_artifact PUBLIC starlight_core)

add_library(starlight_nvfp4_tma STATIC
  ops/linear/nvfp4/nvfp4_w4a4_tma.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_w4a4_tma.cu
  ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_kernel.cu
  ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_fast_kernel.cu)
set_source_files_properties(ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_fast_kernel.cu
  PROPERTIES COMPILE_OPTIONS "-Xptxas;--register-usage-level=0")
starlight_internal_includes(starlight_nvfp4_tma)
set_target_properties(starlight_nvfp4_tma PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_compile_options(starlight_nvfp4_tma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(starlight_nvfp4_tma PRIVATE starlight_core CUDA::cudart CUDA::cuda_driver)

include(${PROJECT_SOURCE_DIR}/cmake/CheckCudaIqSources.cmake)
starlight_check_cuda_iq_sources("${PROJECT_SOURCE_DIR}")
add_library(starlight_iq_linear STATIC
  ops/linear/iq/iq_format.cpp
  ops/linear/iq/iq_verify_nv.cu)
starlight_internal_includes(starlight_iq_linear)
set_target_properties(starlight_iq_linear PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_compile_options(starlight_iq_linear PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(starlight_iq_linear PRIVATE starlight_core CUDA::cudart)

include(${PROJECT_SOURCE_DIR}/src/kernels/gguf/starlight_ggml_kernels.cmake)

add_library(starlight_ops STATIC
  ops/launcher/add_bias.cu
  ops/launcher/argmax.cu
  ops/launcher/cast.cu
  ops/launcher/causal_conv1d.cu
  ops/launcher/embed_gather.cu
  ops/launcher/gdn_gating.cu
  ops/launcher/gelu.cu
  ops/launcher/bidirectional_gqa_attention.cu
  ops/launcher/swa.cu
  ops/launcher/gqa_attention_decode.cu
  ops/launcher/gqa_attention_kvarn.cu
  ops/launcher/gqa_attention_prefill.cu
  ops/launcher/kv_cache_append_prefix.cu
  ops/launcher/l2norm.cu
  ops/launcher/layer_norm.cu
  ops/launcher/mtp_pack.cu
  ops/launcher/mtp_round.cu
  ops/launcher/mtp_input_affine.cu
  ops/launcher/speculative_round.cu
  ops/launcher/position.cu
  ops/launcher/prepare_ragged_prefix.cu
  ops/launcher/prepare_masked_block.cu
  ops/launcher/residual_add.cu
  ops/launcher/rmsnorm.cu
  ops/launcher/rope.cu
  ops/launcher/sampling.cu
  ops/launcher/scalar.cu
  ops/launcher/scatter.cu
  ops/launcher/sigmoid_gate_mul.cu
  ops/launcher/silu_and_mul.cu
  ops/launcher/vision_attention.cu
  ops/launcher/vision_pos_embed.cu
  ops/linear_attention/gated_delta_net/gated_delta_net.cpp
  ops/linear_attention/gated_delta_net/replay.cpp
  ops/linear_attention/gated_delta_net/recurrent.cu
  ops/linear_attention/gated_delta_net/chunked/launch.cu
  ops/linear_attention/gated_delta_net/chunked/prepare_wy_wu.cu
  ops/linear_attention/gated_delta_net/chunked/state_passing.cu
  ops/linear_attention/gated_delta_net/chunked/output.cu
  ops/attn_input_proj/bf16/bf16_attn_input_decode.cu
  ops/attn_input_proj/bf16/bf16_attn_input_gemm_mma.cu
  ops/attn_input_proj/bf16/bf16_attn_input_small_t.cu
  ops/attn_input_proj/bf16/bf16_attn_input_plan.cpp
  ops/attn_input_proj/fp8/fp8_attn_input_decode.cu
  ops/attn_input_proj/fp8/fp8_attn_input_small_t.cu
  ops/attn_input_proj/fp8/fp8_attn_input_a8.cu
  ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_decode.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_small_t.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_w4a4.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_gemm_mma.cu
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_small_t.cu
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.cpp
  ops/attn_input_proj/w8/w8_attn_input_decode.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_mma.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_simt.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_splitk.cu
  ops/attn_input_proj/w8/w8_attn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_input_decode.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_small_t.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_a8.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_conv_fused.cu
  ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.cpp
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_small_t.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_w4a4.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp
  ops/hyper_connection/hyper_connection.cpp
  ops/hyper_connection/launch.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_small_t.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_post.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.cpp
  ops/gdn_input_proj/q2/q2_gdn_input_independent.cu
  ops/gdn_input_proj/q2/q2_gdn_input_plan.cpp
  ops/gdn_input_proj/q3/q3_gdn_input_independent.cu
  ops/gdn_input_proj/q3/q3_gdn_input_plan.cpp
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_gemm_mma.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_independent.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_conv_snapshot.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.cpp
  ops/gdn_input_proj/gdn_projected_conv.cu
  ops/gdn_input_proj/w8/w8_gdn_input_decode.cu
  ops/gdn_input_proj/w8/w8_gdn_input_gemm_mma.cu
  ops/gdn_input_proj/w8/w8_gdn_input_gemm_splitk.cu
  ops/gdn_input_proj/w8/w8_gdn_input_plan.cpp
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.cu
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.cpp
  ops/linear/bf16/bf16_gemv.cu
  ops/linear/bf16/bf16_gemm_mma.cu
  ops/linear/bf16/bf16_small_t.cu
  ops/linear/bf16/bf16_dispatch.cpp
  ops/linear/fp8/fp8_format.cpp
  ops/linear/fp8/fp8_gemv.cu
  ops/linear/fp8/fp8_small_t.cu
  ops/linear/fp8/fp8_a16_mma.cu
  ops/linear/fp8/fp8_a8.cu
  ops/linear/fp8/fp8_dispatch.cpp
  ops/linear/iq/iq_format.cpp
  ops/linear/nvfp4/nvfp4_format.cpp
  ops/linear/nvfp4/nvfp4_gemv.cu
  ops/linear/nvfp4/nvfp4_small_t.cu
  ops/linear/nvfp4/nvfp4_small_t_mma.cu
  ops/linear/nvfp4/nvfp4_w4a4.cu
  ops/linear/nvfp4/nvfp4_dispatch.cpp
  ops/linear/q4/q4_small_t_mma.cu
  ops/linear/q4/q4_serve_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_simt.cu
  ops/linear/q4/q4_verify_f8mma.cu
  ops/linear/q2/q2_verify_f8mma.cu
  ops/linear/q2/q1_dispatch.cu
  ops/linear/q4/q4_rowsplit_gemv.cu
  ops/linear/q4/q4_dispatch.cpp
  ops/linear/q5/q5_dispatch.cpp
  ops/linear/q5/q5_rowsplit_gemm_mma.cu
  ops/linear/q5/q5_verify_f8mma.cu
  ops/linear/q3/q3_verify_f8mma.cu
  ops/linear/q3/q3_rowsplit_gemm_mma.cu
  ops/linear/q3/q3_linear_small_t_mma.cu
  ops/linear/q2/q2_mma_launch.cu
  ops/linear/q5/q5_rowsplit_gemm_simt.cu
  ops/linear/q5/q5_small_t_mma.cu
  ops/linear/q5/q5_rowsplit_gemv.cu
  ops/linear_add/bf16/bf16_linear_add_decode.cu
  ops/linear_add/bf16/bf16_linear_add_gemm_mma.cu
  ops/linear_add/bf16/bf16_linear_add_small_t.cu
  ops/linear_add/bf16/bf16_linear_add_plan.cpp
  ops/linear_add/nvfp4/nvfp4_linear_add_decode.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_small_t.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_w4a4.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp
  ops/linear_add/fp8/fp8_linear_add_decode.cu
  ops/linear_add/fp8/fp8_linear_add_small_t.cu
  ops/linear_add/fp8/fp8_linear_add_a8.cu
  ops/linear_add/fp8/fp8_linear_add_plan.cpp
  ops/linear_add/q5/q5_linear_add_gemm_mma.cu
  ops/linear_add/q5/q5_linear_add_gemm_simt.cu
  ops/linear_add/q5/q5_linear_add_gemv.cu
  ops/linear_add/q5/q5_linear_add_plan.cpp
  ops/linear_add/q3/q3_linear_add_gemv.cu
  ops/linear_add/q3/q3_linear_add_plan.cpp
  ops/linear_add/q2/q2_linear_add_gemv.cu
  ops/linear_add/q2/q2_linear_add_plan.cpp
  ops/linear_add/w8/w8_linear_add_gemm_mma.cu
  ops/linear_add/w8/w8_linear_add_gemm_simt.cu
  ops/linear_add/w8/w8_linear_add_gemm_splitk.cu
  ops/linear_add/w8/w8_linear_add_plan.cpp
  ops/linear_swiglu/q3/q3_linear_swiglu_gemv.cu
  ops/linear_swiglu/q3/q3_swiglu_small_t_mma.cu
  ops/linear_swiglu/q3/q3_linear_swiglu_gemm_mma.cu
  ops/linear_swiglu/q3/q3_linear_swiglu_plan.cpp
  ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma.cu
  ops/linear_swiglu/q4/q4_linear_swiglu_gemm_mma.cu
  ops/linear_swiglu/q4/q4_linear_swiglu_gemv.cu
  ops/linear_swiglu/q4/q4_linear_swiglu_plan.cpp
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_small_t.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_w4a4.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp
  ops/linear_swiglu/fp8/fp8_linear_swiglu_decode.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_small_t.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.cpp
  ops/linear_swiglu/w8/w8_linear_swiglu_decode.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_gemm_mma.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_gemm_splitk.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_plan.cpp
  ops/linear/q6/q6_dispatch.cpp
  ops/linear/q6/q6_rowsplit_gemm_mma.cu
  ops/linear/q6/q6_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_rowsplit_gemm_mma.cu
  ops/linear/w8/w8_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_rowsplit_gemm_decode.cu
  ops/linear/w8/w8_small_t.cu
  ops/linear/w8/w8_rowsplit_gemm_splitk.cu
  ops/linear/w8/w8_dispatch.cpp
  core/multi_gpu/tp_kernel.cu
  ops/linear_pair/w8/w8_pair_decode.cu
  ops/linear_pair/w8/w8_pair_gemm_concat.cu
  ops/linear_pair/w8/w8_pair_gemm_mma.cu
  ops/linear_pair/w8/w8_pair_gemm_splitk.cu
  ops/linear_pair/w8/w8_pair_plan.cpp
  ops/sparse_moe/decode/sparse_moe_decode_kernels.cu
  ops/sparse_moe/decode/sparse_moe_decode_plan.cpp
  ops/sparse_moe/prefill/sparse_moe_prefill_kernels.cu
  ops/sparse_moe/prefill/sparse_moe_prefill_plan.cpp
  ops/sparse_moe/small_t/sparse_moe_small_t_kernels.cu
  ops/sparse_moe/small_t/sparse_moe_small_t_plan.cpp
  ops/linear/linear.cpp
  ops/wrapper/add_bias.cpp
  ops/wrapper/argmax.cpp
  ops/wrapper/cast.cpp
  ops/wrapper/causal_conv1d_silu.cpp
  ops/wrapper/embedding.cpp
  ops/wrapper/gdn_gating.cpp
  ops/wrapper/gdn_gating_proj.cpp
  ops/wrapper/gdn_input_proj.cpp
  ops/wrapper/gelu.cpp
  ops/wrapper/bidirectional_gqa_attention.cpp
  ops/wrapper/swa.cpp
  ops/wrapper/gqa_attention.cpp
  ops/wrapper/kv_cache_append_prefix.cpp
  ops/wrapper/attn_input_proj.cpp
  ops/wrapper/l2norm.cpp
  ops/wrapper/layer_norm.cpp
  ops/wrapper/linear_add.cpp
  ops/wrapper/linear_pair.cpp
  ops/wrapper/linear_swiglu.cpp
  ops/wrapper/mtp_pack.cpp
  ops/wrapper/mtp_round.cpp
  ops/wrapper/speculative_round.cpp
  ops/wrapper/position.cpp
  ops/wrapper/prepare_ragged_prefix.cpp
  ops/wrapper/prepare_masked_block.cpp
  ops/wrapper/residual_add.cpp
  ops/wrapper/rmsnorm.cpp
  ops/wrapper/rope.cpp
  ops/wrapper/sampling.cpp
  ops/wrapper/scalar.cpp
  ops/wrapper/scatter.cpp
  ops/wrapper/sigmoid_mul.cpp
  ops/wrapper/silu_mul.cpp
  ops/wrapper/sparse_moe.cpp
  ops/wrapper/vision_attention.cpp
  ops/wrapper/vision_pos_embed.cpp
  ops/kvarn/kvarn_codec.cpp
  ops/kvarn/kvarn_tile_cuda.cu
  ops/kvarn/kvarn_workspace.cpp
  ops/kvarn/kvarn_workspace.cu
  ops/dflash2/dflash2_block.cu
  ops/dflash2/dflash2_attention.cu
  ops/dflash2/dflash2_topk.cu)
starlight_internal_includes(starlight_ops)
starlight_cuda_archive(starlight_ops)
target_link_libraries(starlight_ops PUBLIC starlight_core PRIVATE starlight_nvfp4_tma starlight_iq_linear CUDA::cuda_driver)
if(NOT DEFINED KSINKHORN_ITERS)
  set(KSINKHORN_ITERS 4)
endif()
target_compile_definitions(starlight_ops PRIVATE KSINKHORN_ITERS=${KSINKHORN_ITERS})

add_library(starlight_text STATIC
  text/unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c)
starlight_internal_includes(starlight_text)

if(STARLIGHT_HAVE_FFMPEG)
  add_library(starlight_media_decode STATIC
    media/decode/decode.cpp)
  starlight_internal_includes(starlight_media_decode)
  target_link_libraries(starlight_media_decode PRIVATE PkgConfig::FFMPEG)
else()
  add_library(starlight_media_decode STATIC
    media/decode/decode_stub.cpp)
  starlight_internal_includes(starlight_media_decode)
endif()

if(STARLIGHT_BUILD_MEDIA_ACQUIRE)
  add_library(starlight_media_acquire STATIC
    product/media_acquire/acquire.cpp)
  starlight_internal_includes(starlight_media_acquire)
  target_link_libraries(starlight_media_acquire PRIVATE PkgConfig::LIBCURL)
endif()

if(STARLIGHT_BUILD_PROMPT_INPUT)
  add_library(starlight_product_prompt_input STATIC
    product/prompt_input/prompt_input.cpp)
  starlight_internal_includes(starlight_product_prompt_input)
  target_link_libraries(starlight_product_prompt_input PRIVATE starlight_media_acquire)
endif()

if(STARLIGHT_BUILD_APPS OR BUILD_TESTING)
  add_library(starlight_product_load_progress STATIC
    product/load_progress/load_progress.cpp)
  starlight_internal_includes(starlight_product_load_progress)
  add_library(starlight_engine_family STATIC
    product/engine_family/engine_family.cpp)
  starlight_internal_includes(starlight_engine_family)
endif()

add_library(starlight_engine STATIC
  targets/registry.cpp
  runtime/contract/sampling.cpp
  runtime/engine/engine.cpp
  runtime/tp2/tp2_backend.cpp
  runtime/tp2/tp2_request.cpp
  runtime/tp2/tp_engine.cpp
  runtime/tp2/dflash2_round.cu
  runtime/tp2/dflash2_context_append.cu
  runtime/tp2/host_kv_parked.cpp)
starlight_internal_includes(starlight_engine)
target_include_directories(starlight_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_subdirectory(targets/qwen3_6)
add_subdirectory(targets/qwen3_6_27b)
add_subdirectory(targets/qwen3_6_35b_a3b)
add_subdirectory(targets/qwen3_8_flash_next)

target_link_libraries(starlight_engine
  PRIVATE
    starlight_artifact
    starlight_core
    starlight_ops
    starlight_text
    starlight_media_decode)
add_library(starlight::engine ALIAS starlight_engine)

if(STARLIGHT_BUILD_SERVE)
  add_library(starlight_serve STATIC
    serve/openai_schema.cpp
    serve/responses_schema.cpp
    serve/anthropic_schema.cpp
    serve/response_store.cpp
    serve/tool_call_parser.cpp
    serve/translate.cpp
    serve/console_log.cpp
    serve/generation_service.cpp
    serve/api_keys.cpp
    serve/compaction.cpp
    serve/api_keys.cpp
    serve/request_history.cpp
    serve/request_log.cpp
    serve/http_server.cpp
    serve/responses_http.cpp
    serve/serve_options.cpp)
  starlight_internal_includes(starlight_serve)
  target_include_directories(starlight_serve PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  target_link_libraries(starlight_serve
    PUBLIC starlight_engine Threads::Threads
    PRIVATE starlight_media_acquire CUDA::cudart)
endif()
