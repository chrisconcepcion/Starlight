find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
find_package(Threads REQUIRED)

add_compile_options(-O3)

add_library(starlight_hip_backend STATIC
  iq_linear.cpp
  ../../ops/linear/iq/iq_format.cpp
  ../../core/tensor.cpp
  ../../core/dtype.cpp
  device.cpp
  arena.cpp
  ops/rmsnorm.cpp
  ops/residual_add.cpp
  ops/rope.cpp
  ops/q4g64.cpp
  ops/q4g64_gemv.cpp
  ops/q4_dot4_gemv.cpp
  ops/qlow_g64_gemv.cpp
  ops/qgemm_wmma.cpp
  ops/linear.cpp
  w8_linear.cpp
  mxfp4_quant.cpp
  ../../core/tensor.cpp
  ../../core/dtype.cpp
)

set_source_files_properties(
  device.cpp
  arena.cpp
  ops/rmsnorm.cpp
  mxfp4_quant.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_hip_backend
  PUBLIC
    ${PROJECT_SOURCE_DIR}/src
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

set_target_properties(starlight_hip_backend PROPERTIES
  HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-device-smoke
  device_smoke.cpp
)

set_source_files_properties(
  device_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-device-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight-hip-device-smoke PROPERTIES
  HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-split-smoke
  split_smoke.cpp
)

set_source_files_properties(
  split_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-split-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight-hip-split-smoke PROPERTIES
  HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-rmsnorm-smoke
  rmsnorm_smoke.cpp
)

set_source_files_properties(
  rmsnorm_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-rmsnorm-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-rmsnorm-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)



add_executable(starlight-hip-rmsnorm-bench
  rmsnorm_bench.cpp
)

add_executable(starlight-hip-qgemm-t16-bench
  qgemm_t16_bench.cpp
)

set_source_files_properties(
  qgemm_t16_bench.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-qgemm-t16-bench
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-qgemm-t16-bench
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  rmsnorm_bench.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-rmsnorm-bench
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-rmsnorm-bench
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  ops/residual_add.cpp
  PROPERTIES LANGUAGE HIP
)


add_executable(starlight-hip-residual-add-smoke
  residual_add_smoke.cpp
)

set_source_files_properties(
  residual_add_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-residual-add-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-residual-add-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  ops/rope.cpp
  PROPERTIES
    LANGUAGE HIP
    COMPILE_FLAGS "-O3"
)


add_executable(starlight-hip-rope-smoke
  rope_smoke.cpp
)

set_source_files_properties(
  rope_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-rope-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-rope-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-rope-bench
  rope_bench.cpp
)

set_source_files_properties(
  rope_bench.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-rope-bench
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-rope-bench
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-sigmoid-gate-mul-bench
  sigmoid_gate_mul_bench.cpp
)

set_source_files_properties(
  sigmoid_gate_mul_bench.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-sigmoid-gate-mul-bench
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-sigmoid-gate-mul-bench
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

add_executable(starlight-hip-sigmoid-gate-mul-smoke
  sigmoid_gate_mul_smoke.cpp
  sigmoid_gate_mul.cpp
)

set_source_files_properties(
  sigmoid_gate_mul_smoke.cpp
  sigmoid_gate_mul.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-sigmoid-gate-mul-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-sigmoid-gate-mul-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  ops/q4g64.cpp
  PROPERTIES LANGUAGE HIP
)


add_executable(starlight-hip-q4g64-smoke
  q4g64_smoke.cpp
)

set_source_files_properties(
  q4g64_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-q4g64-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-q4g64-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  ops/q4g64_gemv.cpp
  PROPERTIES LANGUAGE HIP
)

set_source_files_properties(
  ops/qlow_g64_gemv.cpp
  ops/qgemm_wmma.cpp
  PROPERTIES LANGUAGE HIP
)


add_executable(
  starlight-hip-q4g64-gemv-smoke
  q4g64_gemv_smoke.cpp
)

set_source_files_properties(
  q4g64_gemv_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-q4g64-gemv-smoke
  PRIVATE starlight_hip_backend
)

target_include_directories(
  starlight-hip-q4g64-gemv-smoke
  PRIVATE ${PROJECT_SOURCE_DIR}/include
)

set_target_properties(
  starlight-hip-q4g64-gemv-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

set_source_files_properties(
  ops/linear.cpp
  PROPERTIES LANGUAGE HIP
)


add_executable(
  starlight-hip-linear-smoke
  linear_smoke.cpp
)

set_source_files_properties(
  linear_smoke.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(
  starlight-hip-linear-smoke
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-linear-smoke
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

target_compile_definitions(
  starlight_hip_backend
  PUBLIC STARLIGHT_USE_HIP=1
)

add_executable(
  starlight-hip-qwen-runtime-compile-probe
  qwen_runtime_compile_probe.cpp
)

set_source_files_properties(
  qwen_runtime_compile_probe.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-hip-qwen-runtime-compile-probe
  PRIVATE STARLIGHT_USE_HIP=1
)

target_link_libraries(
  starlight-hip-qwen-runtime-compile-probe
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-qwen-runtime-compile-probe
  PROPERTIES HIP_ARCHITECTURES gfx1201
)

target_include_directories(
  starlight-hip-qwen-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party

    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

set_target_properties(
  starlight-hip-qwen-runtime-compile-probe
  PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_library(
  starlight-hip-qwen-runtime-impl-probe
  OBJECT
  qwen_runtime_impl_probe.cpp
)

set_source_files_properties(
  qwen_runtime_impl_probe.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-hip-qwen-runtime-impl-probe
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight-hip-qwen-runtime-impl-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight-hip-qwen-runtime-impl-probe
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-qwen-runtime-impl-probe
  PROPERTIES
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_library(
  starlight-hip-qwen-full-runtime-compile-probe
  OBJECT
  qwen_full_runtime_compile_probe.cpp
)

set_source_files_properties(
  qwen_full_runtime_compile_probe.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE starlight_hip_backend
)

set_target_properties(
  starlight-hip-qwen-full-runtime-compile-probe
  PROPERTIES
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/core/cyclic_kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/core/gdn_replay_records.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    ${PROJECT_SOURCE_DIR}/src/core/linear_attention_state.cpp
    ${PROJECT_SOURCE_DIR}/src/core/paged_kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/core/host_worker_pool.cpp
    ${PROJECT_SOURCE_DIR}/src/core/host_tier_backing.cpp
    ${PROJECT_SOURCE_DIR}/src/media/decode/decode.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/engine/kv_capacity.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp
    ${PROJECT_SOURCE_DIR}/src/text/unicode.cpp
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/chat_template.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/digest.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/frontend.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/media_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/processor.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/runtime/prefix_identity.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/decoder_state.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/round_state.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/runtime/visual_scatter.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/control.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/tokenizer.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/core/cyclic_kv_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/core/gdn_replay_records.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  ${PROJECT_SOURCE_DIR}/src/core/linear_attention_state.cpp
  ${PROJECT_SOURCE_DIR}/src/core/paged_kv_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/core/host_worker_pool.cpp
  ${PROJECT_SOURCE_DIR}/src/core/host_tier_backing.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/engine/kv_capacity.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp
  ${PROJECT_SOURCE_DIR}/src/text/unicode.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/chat_template.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/digest.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/frontend.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/media_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/processor.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/runtime/prefix_identity.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/decoder_state.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/round_state.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/runtime/visual_scatter.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/control.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/tokenizer.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/decode_graph_stub.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/decode_graph_stub.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/variant.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/variant.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/add_bias.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/argmax.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/attn_input_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/causal_conv1d_silu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/embedding.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gdn_gating_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gdn_input_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gelu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gqa_attention.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/layer_norm.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_pair.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/position.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/prepare_ragged_prefix.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/scalar.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/scatter.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sigmoid_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/silu_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_attention.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_pos_embed.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/linear/fp8/fp8_format.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/linear/nvfp4/nvfp4_format.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/linear/iq/iq_format.cpp
)

set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/add_bias.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/argmax.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/attn_input_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/causal_conv1d_silu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/embedding.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gdn_gating_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gdn_input_proj.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gelu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gqa_attention.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/layer_norm.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_pair.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/position.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/prepare_ragged_prefix.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/scalar.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/scatter.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sigmoid_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/silu_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_attention.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_pos_embed.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/linear/fp8/fp8_format.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/linear/nvfp4/nvfp4_format.cpp
  ${PROJECT_SOURCE_DIR}/src/ops/linear/iq/iq_format.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/add_bias.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/argmax.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_sequence.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_q6.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_q3.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_projected_conv.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_replay.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gelu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_cached.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_kv_append.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_prompt_bridge.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/layer_norm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/position.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/prepare_ragged_prefix.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/scalar.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/scatter.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/silu_and_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_attention.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_pos_embed.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_gdn_input_plan.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_pair.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q3_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/weight_prefetch.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/add_bias.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/argmax.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_attn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_linear_add.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_sequence.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_q6.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_q3.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_attn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_gdn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_linear_add.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_projected_conv.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_replay.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gelu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_cached.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_kv_append.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_prompt_bridge.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/layer_norm.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_pack.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_round.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_attn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_gdn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_linear_add.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/position.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/prepare_ragged_prefix.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/scalar.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/scatter.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/silu_and_mul.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_attention.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_pos_embed.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_attn_input.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_gdn_input_plan.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear_add.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_pair.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q3_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/weight_prefetch.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/iq_linear.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-embed-w8-smoke)
  add_executable(
    starlight-hip-embed-w8-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-embed-w8-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-embed-w8-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-embed-w8-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-embed-w8-smoke PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-q4q5-attn-smoke)
  add_executable(
    starlight-hip-q4q5-attn-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q4q5-attn-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q4q5-attn-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q4q5-attn-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q4q5-attn-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gqa-policy-marker)
  add_library(starlight-hip-gqa-policy-marker INTERFACE)

  target_sources(
    starlight-hip-qwen-full-runtime-compile-probe
    PRIVATE
      ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    PROPERTIES LANGUAGE HIP
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-gqa-t1-smoke)
  add_executable(
    starlight-hip-gqa-t1-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_t1_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_t1_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gqa-t1-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gqa-t1-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gqa-t1-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gqa-t1-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gqa-small-t-decode-smoke)
  add_executable(
    starlight-hip-gqa-small-t-decode-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t_decode_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t_decode_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(starlight-hip-gqa-small-t-decode-smoke PRIVATE STARLIGHT_USE_HIP=1)
  target_include_directories(
    starlight-hip-gqa-small-t-decode-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )
  set_target_properties(
    starlight-hip-gqa-small-t-decode-smoke
    PROPERTIES HIP_ARCHITECTURES gfx1201 HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES
  )
endif()

if(NOT TARGET starlight-hip-mtp-ops-smoke)
  add_executable(
    starlight-hip-mtp-ops-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_ops_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_ops_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/mtp_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(starlight-hip-mtp-ops-smoke PRIVATE STARLIGHT_USE_HIP=1)
  target_include_directories(
    starlight-hip-mtp-ops-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
  )
  set_target_properties(
    starlight-hip-mtp-ops-smoke
    PROPERTIES HIP_ARCHITECTURES gfx1201 HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES
  )
endif()

if(NOT TARGET starlight-hip-gqa-prefill-smoke)
  add_executable(
    starlight-hip-gqa-prefill-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_prefill_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_prefill_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(starlight-hip-gqa-prefill-smoke PRIVATE STARLIGHT_USE_HIP=1)
  target_include_directories(
    starlight-hip-gqa-prefill-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )
  set_target_properties(
    starlight-hip-gqa-prefill-smoke
    PROPERTIES HIP_ARCHITECTURES gfx1201 HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
  PROPERTIES LANGUAGE HIP
)

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-q5-linear-add-smoke)
  add_executable(
    starlight-hip-q5-linear-add-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q5-linear-add-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q5-linear-add-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q5-linear-add-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q5-linear-add-smoke PRIVATE cxx_std_20
  )

  target_link_libraries(
    starlight-hip-q5-linear-add-smoke PRIVATE starlight_hip_backend
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-q4-swiglu-smoke)
  add_executable(
    starlight-hip-q4-swiglu-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/silu_and_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/ops/wrapper/silu_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q4-swiglu-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q4-swiglu-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q4-swiglu-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q4-swiglu-smoke PRIVATE cxx_std_20
  )

  target_link_libraries(
    starlight-hip-q4-swiglu-smoke PRIVATE starlight_hip_backend
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-q4q5-gdn-input-smoke)
  add_executable(
    starlight-hip-q4q5-gdn-input-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q4q5-gdn-input-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q4q5-gdn-input-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q4q5-gdn-input-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q4q5-gdn-input-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-q4-g64-gemv-donor-smoke)
  add_executable(
    starlight-hip-q4-g64-gemv-donor-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_g64_gemv_donor_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_g64_gemv_donor.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_g64_gemv_donor_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_g64_gemv_donor.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(
    starlight-hip-q4-g64-gemv-donor-smoke PRIVATE STARLIGHT_USE_HIP=1
  )
  target_include_directories(
    starlight-hip-q4-g64-gemv-donor-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )
  set_property(
    TARGET starlight-hip-q4-g64-gemv-donor-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )
  target_compile_features(
    starlight-hip-q4-g64-gemv-donor-smoke PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-causal-conv-decode-smoke)
  add_executable(
    starlight-hip-causal-conv-decode-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_sequence.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_decode.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/causal_conv1d_sequence.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-causal-conv-decode-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-causal-conv-decode-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-causal-conv-decode-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-causal-conv-decode-smoke PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-gdn-recurrent-smoke)
  add_executable(
    starlight-hip-gdn-recurrent-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gdn-recurrent-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gdn-recurrent-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gdn-recurrent-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gdn-recurrent-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gdn-recurrent-prefill-smoke)
  add_executable(
    starlight-hip-gdn-recurrent-prefill-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_recurrent_prefill_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_recurrent_prefill_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_recurrent.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(
    starlight-hip-gdn-recurrent-prefill-smoke PRIVATE STARLIGHT_USE_HIP=1)
  target_include_directories(
    starlight-hip-gdn-recurrent-prefill-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )
  set_target_properties(
    starlight-hip-gdn-recurrent-prefill-smoke
    PROPERTIES HIP_ARCHITECTURES gfx1201 HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-bf16-gdn-gating-smoke)
  add_executable(
    starlight-hip-bf16-gdn-gating-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-bf16-gdn-gating-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-bf16-gdn-gating-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-bf16-gdn-gating-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-bf16-gdn-gating-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gqa-partial-share-smoke)
  add_executable(
    starlight-hip-gqa-partial-share-smoke
    ${PROJECT_SOURCE_DIR}/tests/gqa_partial_share_main.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/gqa_partial_share_main.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gqa-partial-share-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gqa-partial-share-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gqa-partial-share-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gqa-partial-share-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-bf16-gdn-norm-gating-smoke)
  add_executable(
    starlight-hip-bf16-gdn-norm-gating-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_norm_gating_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_norm_gating_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-bf16-gdn-norm-gating-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-bf16-gdn-norm-gating-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-bf16-gdn-norm-gating-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-bf16-gdn-norm-gating-smoke PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-gated-rmsnorm-smoke)
  add_executable(
    starlight-hip-gated-rmsnorm-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gated-rmsnorm-smoke PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gated-rmsnorm-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gated-rmsnorm-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gated-rmsnorm-smoke PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gated-rmsnorm-bench)
  add_executable(
    starlight-hip-gated-rmsnorm-bench
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm_bench.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm_bench.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gated-rmsnorm-bench PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gated-rmsnorm-bench PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gated-rmsnorm-bench
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gated-rmsnorm-bench PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-q4q5-gdn-snapshot-smoke)
  add_executable(
    starlight-hip-q4q5-gdn-snapshot-smoke

    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_projected_conv.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_projected_conv.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q4q5-gdn-snapshot-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q4q5-gdn-snapshot-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q4q5-gdn-snapshot-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q4q5-gdn-snapshot-smoke
    PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-gdn-snapshot-smoke)
  add_executable(
    starlight-hip-gdn-snapshot-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gdn-snapshot-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gdn-snapshot-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gdn-snapshot-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gdn-snapshot-smoke
    PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-q5-linear-add-k17408-smoke)
  add_executable(
    starlight-hip-q5-linear-add-k17408-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add_k17408_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add_k17408_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-q5-linear-add-k17408-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-q5-linear-add-k17408-smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-q5-linear-add-k17408-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-q5-linear-add-k17408-smoke
    PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-q5-fp8-gemv-microbench)
  add_executable(
    starlight-hip-q5-fp8-gemv-microbench
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_fp8_gemv_microbench.cpp
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_fp8_gemv_microbench.cpp
    PROPERTIES LANGUAGE HIP
  )
  target_compile_definitions(
    starlight-hip-q5-fp8-gemv-microbench PRIVATE STARLIGHT_USE_HIP=1
  )
  target_include_directories(
    starlight-hip-q5-fp8-gemv-microbench PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  set_property(
    TARGET starlight-hip-q5-fp8-gemv-microbench
    PROPERTY HIP_ARCHITECTURES gfx1201
  )
  target_compile_features(
    starlight-hip-q5-fp8-gemv-microbench PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-gdn-verify-layer-e2e-smoke)
  add_executable(
    starlight-hip-gdn-verify-layer-e2e-smoke

    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_verify_layer_e2e_smoke.cpp

    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp

    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp

    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_verify_layer_e2e_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/bf16_gdn_gating.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_delta_net_snapshot.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gated_rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q5_linear_add.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-gdn-verify-layer-e2e-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-gdn-verify-layer-e2e-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-gdn-verify-layer-e2e-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-gdn-verify-layer-e2e-smoke
    PRIVATE cxx_std_20
  )
endif()

target_sources(
  starlight-hip-qwen-full-runtime-compile-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
  PROPERTIES LANGUAGE HIP
)

if(NOT TARGET starlight-hip-w8-lm-head-smoke)
  add_executable(
    starlight-hip-w8-lm-head-smoke

    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_lm_head_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp

    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_lm_head_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-w8-lm-head-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-w8-lm-head-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
  )

  set_property(
    TARGET starlight-hip-w8-lm-head-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_features(
    starlight-hip-w8-lm-head-smoke
    PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-qwen38-real-load-plan-smoke)
  add_executable(
    starlight-hip-qwen38-real-load-plan-smoke

    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_real_load_plan_smoke.cpp

    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp

    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp

    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  )


  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_real_load_plan_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-qwen38-real-load-plan-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-qwen38-real-load-plan-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  )


  set_property(
    TARGET starlight-hip-qwen38-real-load-plan-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )


  target_compile_options(
    starlight-hip-qwen38-real-load-plan-smoke
    PRIVATE
      -ffunction-sections
      -fdata-sections
  )

  target_link_options(
    starlight-hip-qwen38-real-load-plan-smoke
    PRIVATE
      -Wl,--gc-sections
  )

  target_compile_features(
    starlight-hip-qwen38-real-load-plan-smoke
    PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-qwen38-split-materialize-smoke)
  add_executable(
    starlight-hip-qwen38-split-materialize-smoke

    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_split_materialize_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp

    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp

    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp

    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/residual_add.cpp
)

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_split_materialize_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  )

  set_property(
    TARGET starlight-hip-qwen38-split-materialize-smoke
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_options(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE -ffunction-sections -fdata-sections
  )

  target_link_options(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE -Wl,--gc-sections
  )

  target_compile_features(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE cxx_std_20
  )
endif()

if(NOT TARGET starlight-hip-qwen38-original-split-materialize-smoke)
  add_executable(
    starlight-hip-qwen38-original-split-materialize-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_original_split_materialize_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/materializer.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_original_split_materialize_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/materializer.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-qwen38-original-split-materialize-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-qwen38-original-split-materialize-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  )

  target_link_libraries(
    starlight-hip-qwen38-original-split-materialize-smoke
    PRIVATE starlight_hip_backend
  )

  set_target_properties(
    starlight-hip-qwen38-original-split-materialize-smoke
    PROPERTIES
      HIP_ARCHITECTURES gfx1201
      HIP_STANDARD 20
      HIP_STANDARD_REQUIRED YES
  )

  target_compile_options(
    starlight-hip-qwen38-original-split-materialize-smoke
    PRIVATE -ffunction-sections -fdata-sections
  )

  target_link_options(
    starlight-hip-qwen38-original-split-materialize-smoke
    PRIVATE -Wl,--gc-sections
  )
endif()

if(NOT TARGET starlight-hip-qwen38-split-state-smoke)
  add_executable(
    starlight-hip-qwen38-split-state-smoke
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_split_state_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    ${PROJECT_SOURCE_DIR}/src/core/paged_kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/core/linear_attention_state.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/decoder_state.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  )

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_split_state_smoke.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
    ${PROJECT_SOURCE_DIR}/src/core/paged_kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/core/linear_attention_state.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/state/decoder_state.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-qwen38-split-state-smoke
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-qwen38-split-state-smoke
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  )

  target_link_libraries(
    starlight-hip-qwen38-split-state-smoke
    PRIVATE starlight_hip_backend
  )

  set_target_properties(
    starlight-hip-qwen38-split-state-smoke
    PROPERTIES
      HIP_ARCHITECTURES gfx1201
      HIP_STANDARD 20
      HIP_STANDARD_REQUIRED YES
  )
endif()

if(
  TARGET starlight-hip-qwen38-split-materialize-smoke
  AND TARGET starlight-hip-gdn-verify-layer-e2e-smoke
)
  get_target_property(
    _starlight_gdn_e2e_sources
    starlight-hip-gdn-verify-layer-e2e-smoke
    SOURCES
  )

  list(
    FILTER _starlight_gdn_e2e_sources
    EXCLUDE REGEX "gdn_verify_layer_e2e_smoke\\.cpp$"
  )

  target_sources(
    starlight-hip-qwen38-split-materialize-smoke
    PRIVATE ${_starlight_gdn_e2e_sources}
  )

  unset(_starlight_gdn_e2e_sources)
endif()

if(NOT TARGET starlight-hip-qwen38-dual-gpu-runner)
  add_executable(
    starlight-hip-qwen38-dual-gpu-runner

    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_dual_gpu_runner.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_decoder.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen_hip_decode_ops.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp

    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp

    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp

    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/residual_add.cpp
)

  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen38_dual_gpu_runner.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_attn_input.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_small_t.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/gqa_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/sigmoid_gate_mul.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp
    ${PROJECT_SOURCE_DIR}/src/backend/hip/embed_gather_w8.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
    ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    PROPERTIES LANGUAGE HIP
  )

  target_compile_definitions(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE STARLIGHT_USE_HIP=1
  )

  target_include_directories(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${PROJECT_SOURCE_DIR}/third_party
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
      ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  )

  set_property(
    TARGET starlight-hip-qwen38-dual-gpu-runner
    PROPERTY HIP_ARCHITECTURES gfx1201
  )

  target_compile_options(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE -ffunction-sections -fdata-sections
  )

  target_link_options(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE -Wl,--gc-sections
  )

  target_compile_features(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE cxx_std_20
  )
endif()

if(
  TARGET starlight-hip-qwen38-dual-gpu-runner
  AND TARGET starlight-hip-gdn-verify-layer-e2e-smoke
)
  get_target_property(
    _starlight_runner_gdn_e2e_sources
    starlight-hip-gdn-verify-layer-e2e-smoke
    SOURCES
  )

  list(
    FILTER _starlight_runner_gdn_e2e_sources
    EXCLUDE REGEX "gdn_verify_layer_e2e_smoke\\.cpp$"
  )

  target_sources(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE ${_starlight_runner_gdn_e2e_sources}
  )

  target_link_libraries(
    starlight-hip-qwen38-dual-gpu-runner
    PRIVATE starlight_hip_backend
  )

  unset(_starlight_runner_gdn_e2e_sources)
endif()


set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
  PROPERTIES LANGUAGE HIP
)

set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen_hip_decode_ops.cpp
    PROPERTIES
        LANGUAGE HIP
)

get_target_property(
  STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES
  starlight-hip-qwen-full-runtime-compile-probe
  SOURCES
)

list(REMOVE_ITEM
  STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES
  qwen_full_runtime_compile_probe.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/qwen_full_runtime_compile_probe.cpp
)

add_executable(
  starlight-hip-qwen-full-runtime-link-probe
  qwen_full_runtime_link_probe.cpp
  ${STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES}
)

set_source_files_properties(
  qwen_full_runtime_link_probe.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-hip-qwen-full-runtime-link-probe
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight-hip-qwen-full-runtime-link-probe
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight-hip-qwen-full-runtime-link-probe
  PRIVATE starlight_hip_backend PkgConfig::FFMPEG
)

set_target_properties(
  starlight-hip-qwen-full-runtime-link-probe
  PROPERTIES
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_executable(
  starlight-hip-qwen38-original-dual-gpu-decode-smoke
  qwen38_original_dual_gpu_decode_smoke.cpp
  ${STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES}
  ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/materializer.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
)

set_source_files_properties(
  qwen38_original_dual_gpu_decode_smoke.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/materializer.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-hip-qwen38-original-dual-gpu-decode-smoke
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight-hip-qwen38-original-dual-gpu-decode-smoke
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight-hip-qwen38-original-dual-gpu-decode-smoke
  PRIVATE starlight_hip_backend PkgConfig::FFMPEG
)

set_target_properties(
  starlight-hip-qwen38-original-dual-gpu-decode-smoke
  PROPERTIES
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

set(STARLIGHT_HIP_DFLASH2_SOURCES
  ${PROJECT_SOURCE_DIR}/src/runtime/tp2/dflash2_round.cu
  ${PROJECT_SOURCE_DIR}/src/runtime/tp2/dflash2_context_append.cu
  ${PROJECT_SOURCE_DIR}/src/ops/dflash2/dflash2_block.cu
  ${PROJECT_SOURCE_DIR}/src/ops/dflash2/dflash2_attention.cu
  ${PROJECT_SOURCE_DIR}/src/ops/dflash2/dflash2_topk.cu
  ${PROJECT_SOURCE_DIR}/src/ops/draft_head/draft_head_int2.cu
)

set(STARLIGHT_HIP_APP_SOURCES
  ${PROJECT_SOURCE_DIR}/apps/cli/main.cpp
  ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  ${PROJECT_SOURCE_DIR}/src/product/load_progress/load_progress.cpp
  ${PROJECT_SOURCE_DIR}/src/product/prompt_input/prompt_input.cpp
  ${PROJECT_SOURCE_DIR}/src/product/media_acquire/acquire.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/contract/sampling.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/engine/admission_policy.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/engine/request_memory.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/engine/engine.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/registry.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/reader.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/binder.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/storage_layouts.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/materializer.cpp
  ${PROJECT_SOURCE_DIR}/src/artifact/typed_binding.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/resources.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/vision/bindings.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/load/bindings.cpp
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl/package.cpp
)

add_executable(
  starlight
  ${STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES}
  ${STARLIGHT_HIP_DFLASH2_SOURCES}
  ${STARLIGHT_HIP_APP_SOURCES}
)
set_source_files_properties(${STARLIGHT_HIP_DFLASH2_SOURCES} PROPERTIES LANGUAGE HIP)

set_source_files_properties(
  ${STARLIGHT_HIP_APP_SOURCES}
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight
  PRIVATE
    starlight_hip_backend
    PkgConfig::FFMPEG
    PkgConfig::LIBCURL
    Threads::Threads
)

set_target_properties(
  starlight
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/apps
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_executable(starlight_phase_gate_amd
  ${PROJECT_SOURCE_DIR}/tests/phase_gate_amd.cpp
  embed_gather_q3.cpp
  q3_linear_swiglu.cpp
  sampling.cpp
  argmax.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/phase_gate_amd.cpp
  embed_gather_q3.cpp
  q3_linear_swiglu.cpp
  sampling.cpp
  argmax.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_phase_gate_amd
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
)

add_executable(starlight_mxfp4_w4a8_parity_test
  ${PROJECT_SOURCE_DIR}/tests/mxfp4_w4a8_parity_test.cpp
  mxfp4_quant.cpp
)
set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/mxfp4_w4a8_parity_test.cpp
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(mxfp4_quant.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(starlight_mxfp4_w4a8_parity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/third_party
)
target_compile_definitions(starlight_mxfp4_w4a8_parity_test PRIVATE STARLIGHT_USE_HIP=1)

target_link_libraries(starlight_phase_gate_amd
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight_phase_gate_amd
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_executable(starlight_scratch_retire_amd
  ${PROJECT_SOURCE_DIR}/tests/scratch_retire_amd.cpp
  q3_linear_swiglu.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/scratch_retire_amd.cpp
  q3_linear_swiglu.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_scratch_retire_amd
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(starlight_scratch_retire_amd
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight_scratch_retire_amd
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)


add_executable(starlight_ttile_equiv_amd
  ${PROJECT_SOURCE_DIR}/tests/ttile_equiv_amd.cpp
  q3_linear_swiglu.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/ttile_equiv_amd.cpp
  q3_linear_swiglu.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_ttile_equiv_amd
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(starlight_ttile_equiv_amd
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight_ttile_equiv_amd
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_executable(starlight_rate_bench_amd
  ${PROJECT_SOURCE_DIR}/tests/rate_bench_amd.cpp
  q3_linear_swiglu.cpp
  bf16_gdn_gating.cpp
  ops/rmsnorm.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/rate_bench_amd.cpp
  q3_linear_swiglu.cpp
  bf16_gdn_gating.cpp
  ops/rmsnorm.cpp
  core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_rate_bench_amd
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(starlight_rate_bench_amd
  PRIVATE starlight_hip_backend
)

set_target_properties(starlight_rate_bench_amd
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

add_executable(starlight_mxfp4_requant_amd
  ${PROJECT_SOURCE_DIR}/tests/mxfp4_requant_amd.cpp
)

set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/tests/mxfp4_requant_amd.cpp
  PROPERTIES LANGUAGE HIP
)

target_include_directories(starlight_mxfp4_requant_amd
  PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
)

set_target_properties(starlight_mxfp4_requant_amd
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

set(STARLIGHT_HIP_SERVE_SOURCES
  ${PROJECT_SOURCE_DIR}/apps/serve/main.cpp
  ${PROJECT_SOURCE_DIR}/src/product/load_progress/load_progress.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/openai_schema.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/responses_schema.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/anthropic_schema.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/response_store.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/tool_call_parser.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/translate.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/console_log.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/generation_service.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/compaction.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/api_keys.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/request_history.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/request_log.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/http_server.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/responses_http.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/serve_options.cpp
)

set(STARLIGHT_HIP_SERVE_APP_SOURCES ${STARLIGHT_HIP_APP_SOURCES})
list(REMOVE_ITEM STARLIGHT_HIP_SERVE_APP_SOURCES
  ${PROJECT_SOURCE_DIR}/apps/cli/main.cpp
  ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp)

add_executable(
  starlight-serve
  ${STARLIGHT_HIP_SERVE_SOURCES}
  ${STARLIGHT_HIP_DFLASH2_SOURCES}
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/tool_call_parser.cpp
  ${STARLIGHT_HIP_QWEN_RUNTIME_LINK_SOURCES}
  ${STARLIGHT_HIP_SERVE_APP_SOURCES}
)

set_source_files_properties(
  ${STARLIGHT_HIP_SERVE_SOURCES}
  ${STARLIGHT_HIP_SERVE_APP_SOURCES}
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl/frontend/tool_call_parser.cpp
  PROPERTIES LANGUAGE HIP
)

target_compile_definitions(
  starlight-serve
  PRIVATE STARLIGHT_USE_HIP=1
)

target_include_directories(
  starlight-serve
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
)

target_link_libraries(
  starlight-serve
  PRIVATE
    starlight_hip_backend
    PkgConfig::FFMPEG
    PkgConfig::LIBCURL
    Threads::Threads
)

set_target_properties(
  starlight-serve
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/apps
    HIP_ARCHITECTURES gfx1201
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED YES
)

function(starlight_hip_cell name)
  cmake_parse_arguments(C "" "" "SOURCES;HIP_SOURCES" ${ARGN})
  add_executable(${name} ${C_SOURCES} ${C_HIP_SOURCES})
  set_source_files_properties(${C_SOURCES} ${C_HIP_SOURCES} PROPERTIES LANGUAGE HIP)
  target_compile_definitions(${name} PRIVATE STARLIGHT_USE_HIP=1)
  target_include_directories(${name} PRIVATE
    ${PROJECT_SOURCE_DIR}/src/common/hip_shim
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/src/backend/hip/cells)
  set_property(TARGET ${name} PROPERTY HIP_ARCHITECTURES gfx1201)
  target_compile_features(${name} PRIVATE cxx_std_20)
endfunction()

set(STARLIGHT_HIP_CELL_CORE
  ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/device.cpp
  ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
  ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp)

starlight_hip_cell(starlight-hip-cell-gdn-gating
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_gating_bitexact.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gdn-gating-wide
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_gating_wide_scope.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gdn-gating-wmma-v2
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_gating_wmma_v2.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rmsnorm.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gqa-wide-chunk
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_wide_chunk.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gqa_attention.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gqa-append-valid
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_append_valid_columns.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gqa_attention.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-mxfp4-rowquant
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_mxfp4_rowquant_bitexact.cpp
          ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-rope-mrope
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_rope_mrope.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-cyclic-lane-host-image
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_cyclic_lane_host_image.cpp
          ${PROJECT_SOURCE_DIR}/src/core/cyclic_kv_cache.cpp ${PROJECT_SOURCE_DIR}/src/core/layout.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gdn-replay-fold
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_replay_fold_bitexact.cpp
          ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gdn-replay-record
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_replay_record_bitexact.cpp
          ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-dflash2-block-attn
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_dflash2_block_attn_oracle.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/dflash2/dflash2_attention.cu)

add_executable(starlight-hip-cell-linear-lowbit
  cells/cell_linear_lowbit.cpp
)
set_source_files_properties(cells/cell_linear_lowbit.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-cell-linear-lowbit PRIVATE starlight_hip_backend)
target_include_directories(starlight-hip-cell-linear-lowbit PRIVATE ${PROJECT_SOURCE_DIR}/include)
set_target_properties(starlight-hip-cell-linear-lowbit PROPERTIES HIP_ARCHITECTURES gfx1201)

starlight_hip_cell(starlight-hip-cell-state-stream-order
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_state_stream_order.cpp
          ${PROJECT_SOURCE_DIR}/src/core/linear_attention_state.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-vision-pos-embed
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_vision_pos_embed.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_pos_embed.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_pos_embed.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-vision-rope
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_vision_rope.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/ops/rope.cpp ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-vision-attention
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_vision_attention.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/vision_attention.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/vision_attention.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp ${STARLIGHT_HIP_CELL_CORE})
add_executable(starlight-hip-cell-qgemm-wmma
  cells/cell_qgemm_wmma.cpp
)
set_source_files_properties(cells/cell_qgemm_wmma.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-cell-qgemm-wmma PRIVATE starlight_hip_backend)
target_include_directories(starlight-hip-cell-qgemm-wmma PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src/backend/hip/cells)
set_target_properties(starlight-hip-cell-qgemm-wmma PROPERTIES HIP_ARCHITECTURES gfx1201)

set(STARLIGHT_FLASH_VENDORED_FLAGS -ffp-contract=off -DNDEBUG)
starlight_hip_cell(starlight-hip-cell-flash-router
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_flash_router.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/flash/flash_router.cpp
          ${PROJECT_SOURCE_DIR}/third_party/r9700_stack/kernels/r9k_router.hip)
set_source_files_properties(${PROJECT_SOURCE_DIR}/third_party/r9700_stack/kernels/r9k_router.hip
  PROPERTIES COMPILE_OPTIONS "${STARLIGHT_FLASH_VENDORED_FLAGS}")

add_custom_target(starlight-hip-cells DEPENDS
  starlight-hip-linear-smoke starlight-hip-q4q5-attn-smoke
  starlight-hip-q4q5-gdn-input-smoke starlight-hip-q4-swiglu-smoke
  starlight-hip-q5-linear-add-smoke
  starlight-hip-cell-flash-router
  starlight-hip-cell-gdn-gating starlight-hip-cell-mxfp4-rowquant
  starlight-hip-cell-gdn-replay-fold starlight-hip-cell-gdn-replay-record starlight-hip-cell-dflash2-block-attn starlight-hip-cell-gqa-wmma-ab starlight-hip-cell-gqa-wmma-chunk starlight-hip-cell-gqa-wmma-chunk-prod starlight-hip-cell-sampling-seed starlight-hip-cell-speculative-proposal starlight-hip-cell-host-tier-backing
  starlight-hip-cell-dflash2-stack-extend starlight-hip-cell-gdn-gating-wide starlight-hip-cell-gdn-gating-wmma-v2 starlight-hip-cell-gqa-wide-chunk starlight-hip-cell-gqa-append-valid
  starlight-hip-cell-weight-prefetch starlight-hip-cell-bf16-rne-exhaustive starlight-hip-cell-gqa-stager-exhaustive
  starlight-hip-cell-gqa-prefill-ab starlight-hip-cell-gdn-chunk-ab starlight-hip-cell-gdn-wmma-ab starlight-hip-cell-gdn-seq-v3 starlight-hip-cell-conv1d-prefill-v2 starlight-hip-cell-gdn-prepare-v4 starlight-hip-cell-w4a8-dequant-lut starlight-hip-cell-w4a8-pipe-ab starlight-hip-cell-w4a8-k31-ab
  starlight-hip-cell-q3-lut-dequant starlight-hip-cell-q3-lut-ab starlight-hip-cell-q3-atiled-ab starlight-hip-cell-rope-mrope starlight-hip-cell-cyclic-lane-host-image
  starlight-hip-q4g64-gemv-smoke starlight-hip-bf16-gdn-gating-smoke starlight-hip-cell-linear-lowbit starlight-hip-cell-state-stream-order
  starlight-hip-cell-vision-pos-embed starlight-hip-cell-vision-rope starlight-hip-cell-vision-attention starlight-hip-cell-qgemm-wmma)

starlight_hip_cell(starlight-hip-cell-gqa-wmma-bench
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_wmma_partial_bench.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gqa-prefill-bench
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_prefill_bench.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-mxfp4-decode-sweep
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_mxfp4_decode_sweep.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gqa-wmma-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_wmma_partial_ab.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gqa-wmma-chunk
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_wmma_chunk_verify.cpp
          ${STARLIGHT_HIP_CELL_CORE})
starlight_hip_cell(starlight-hip-cell-gqa-wmma-chunk-prod
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_wmma_chunk_verify.cpp
          ${STARLIGHT_HIP_CELL_CORE})
target_compile_definitions(starlight-hip-cell-gqa-wmma-chunk-prod PRIVATE CELL_K27_NOHOOKS=1)

starlight_hip_cell(starlight-hip-cell-gqa-prefill-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_prefill_ab.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-chunk-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_chunk_ab.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-wmma-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_wmma_ab.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-seq-v3
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_seq_v3.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-conv1d-prefill-v2
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_conv1d_prefill_v2.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-prepare-v4
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_prepare_v4.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-prepare-occ-probe
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_prepare_occ_probe.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gdn-chunk-bench
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_chunk_bench.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-w4a8-dequant-lut
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_w4a8_dequant_lut.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-w4a8-pipe-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_w4a8_pipe_ab.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-w4a8-k31-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_w4a8_k31_ab.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-w4a8-bench
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_w4a8_bench.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-q3-lut-dequant
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_q3_lut_dequant.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-q3-lut-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_q3_lut_ab.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-q3-atiled-ab
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_q3_atiled_ab.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-q3-bench
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_q3_bench.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/mxfp4_quant.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-dflash2-stack-extend
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_dflash2_stack_extend.cpp
          ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
          ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp)

starlight_hip_cell(starlight-hip-cell-sampling-seed
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_sampling_seed.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-speculative-proposal
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_speculative_proposal.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/sampling.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/speculative_select.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/sampling.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/speculative_round.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})
target_include_directories(starlight-hip-cell-speculative-proposal PRIVATE ${PROJECT_SOURCE_DIR}/tests)

starlight_hip_cell(starlight-hip-cell-host-tier-backing
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_host_tier_backing.cpp
          ${PROJECT_SOURCE_DIR}/src/core/host_tier_backing.cpp)

starlight_hip_cell(starlight-hip-cell-weight-prefetch
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_weight_prefetch.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/weight_prefetch.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-bf16-rne-exhaustive
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_bf16_rne_exhaustive.cpp
          ${STARLIGHT_HIP_CELL_CORE})

starlight_hip_cell(starlight-hip-cell-gqa-stager-exhaustive
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gqa_stager_exhaustive.cpp
          ${STARLIGHT_HIP_CELL_CORE})

add_executable(starlight-hip-q4-gemv-thru-bench
  ops/q4_gemv_thru_bench.cpp
)

set_source_files_properties(
  ops/q4_gemv_thru_bench.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-q4-gemv-thru-bench
  PRIVATE starlight_hip_backend
)

add_executable(starlight-hip-q4-x052-arms-cell
  q4_x052_arms_cell.cpp
)

set_source_files_properties(
  q4_x052_arms_cell.cpp
  PROPERTIES LANGUAGE HIP
)

target_link_libraries(starlight-hip-q4-x052-arms-cell
  PRIVATE starlight_hip_backend
)


add_executable(starlight-hip-q4-areg-cell q4_areg_cell.cpp)
target_link_libraries(starlight-hip-q4-areg-cell PRIVATE starlight_hip_backend)

add_executable(starlight-hip-q4-f16ops-cell q4_f16ops_cell.cpp)
set_source_files_properties(q4_f16ops_cell.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-q4-f16ops-cell PRIVATE starlight_hip_backend)

add_executable(starlight-hip-q4-bw-probe ops/q4_bw_probe.cpp)
set_source_files_properties(ops/q4_bw_probe.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-q4-bw-probe PRIVATE starlight_hip_backend)

set_source_files_properties(
  ops/q4_dot4_gemv.cpp
  PROPERTIES LANGUAGE HIP
)


add_executable(starlight-hip-q4-dot4-thru-bench ops/q4_dot4_thru_bench.cpp)
set_source_files_properties(ops/q4_dot4_thru_bench.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-q4-dot4-thru-bench PRIVATE starlight_hip_backend)

add_executable(starlight-hip-cell-hadamard-routes
  cells/cell_hadamard_routes.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/silu_and_mul.cpp
  ${PROJECT_SOURCE_DIR}/src/ops/wrapper/silu_mul.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
)
set_source_files_properties(
  cells/cell_hadamard_routes.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_linear_swiglu.cpp
  ${PROJECT_SOURCE_DIR}/src/backend/hip/core_arena.cpp
  PROPERTIES LANGUAGE HIP
)
target_include_directories(starlight-hip-cell-hadamard-routes PRIVATE
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(starlight-hip-cell-hadamard-routes PRIVATE starlight_hip_backend)
add_dependencies(starlight-hip-cells starlight-hip-cell-hadamard-routes)

add_executable(starlight-hip-rot-probe ops/rot_probe.cpp)
set_source_files_properties(ops/rot_probe.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-rot-probe PRIVATE starlight_hip_backend)

add_executable(starlight-hip-q3-thru-bench ops/q3_thru_bench.cpp)
set_source_files_properties(ops/q3_thru_bench.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(starlight-hip-q3-thru-bench PRIVATE starlight_hip_backend)

starlight_hip_cell(starlight-hip-cell-gdn-conv-record-offsets
  SOURCES ${PROJECT_SOURCE_DIR}/src/backend/hip/cells/cell_gdn_conv_record_offsets.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/wrapper/gdn_input_proj.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/q4_q5_gdn_input_snapshot.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/nvfp4_gdn_input.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/fp8_gdn_input.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_gdn_input_plan.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/gdn_projected_conv.cpp
          ${PROJECT_SOURCE_DIR}/src/backend/hip/w8_linear.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/linear/fp8/fp8_format.cpp
          ${PROJECT_SOURCE_DIR}/src/ops/linear/nvfp4/nvfp4_format.cpp
          ${PROJECT_SOURCE_DIR}/src/core/layout.cpp
          ${STARLIGHT_HIP_CELL_CORE})

target_link_libraries(starlight-hip-cell-gdn-conv-record-offsets PRIVATE starlight_hip_backend)
