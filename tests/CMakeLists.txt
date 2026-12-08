find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME starlight_verify_prefill_reporting_cpu_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_verify_prefill_reporting.py)

add_test(NAME starlight_tp2_staging_source_contract_cpu_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_tp2_staging_source_contract.py)

if(NOT STARLIGHT_BACKEND STREQUAL "hip")
  add_test(NAME starlight_iq_cuda_source_contract
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_iq_cuda_source_contract.py)
  add_executable(starlight_iq_verify_identity_test cuda/test_iq_verify_identity.cpp)
  target_include_directories(starlight_iq_verify_identity_test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(starlight_iq_verify_identity_test PRIVATE starlight_iq_linear CUDA::cudart)
  add_test(NAME starlight_iq_verify_identity_test COMMAND starlight_iq_verify_identity_test)
  add_test(NAME starlight_iq_verify_identity_unscoped_falsifier COMMAND starlight_iq_verify_identity_test --unscoped)
  set_tests_properties(starlight_iq_verify_identity_test starlight_iq_verify_identity_unscoped_falsifier
    PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  set_tests_properties(starlight_iq_verify_identity_unscoped_falsifier PROPERTIES WILL_FAIL TRUE)
endif()

add_executable(starlight_iq_verify_scope_test test_iq_verify_scope.cpp)
target_include_directories(starlight_iq_verify_scope_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(starlight_iq_verify_scope_test PRIVATE Threads::Threads)
add_test(NAME starlight_iq_verify_scope_test COMMAND starlight_iq_verify_scope_test)

add_executable(starlight_paired_event_stats_test test_paired_event_stats.cpp)
target_include_directories(starlight_paired_event_stats_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME starlight_paired_event_stats_test COMMAND starlight_paired_event_stats_test)

add_executable(starlight_host_kv_arena_test core/test_host_kv_arena.cpp)
target_include_directories(starlight_host_kv_arena_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(starlight_host_kv_arena_test PRIVATE starlight_core)
add_test(NAME starlight_host_kv_arena_test COMMAND starlight_host_kv_arena_test)
add_executable(starlight_public_api_test test_public_api.cpp)
target_include_directories(starlight_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_public_api_test COMMAND starlight_public_api_test)

add_executable(starlight_mtp_ngram_mod_test test_mtp_ngram_mod.cpp)
target_include_directories(starlight_mtp_ngram_mod_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_mtp_ngram_mod_test COMMAND starlight_mtp_ngram_mod_test)

add_executable(starlight_mtp_ngram_seed_test test_mtp_ngram_seed.cpp)
target_include_directories(starlight_mtp_ngram_seed_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_mtp_ngram_seed_test COMMAND starlight_mtp_ngram_seed_test)

add_executable(starlight_mtp_adaptive_test test_mtp_adaptive.cpp)
target_include_directories(starlight_mtp_adaptive_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_mtp_adaptive_test COMMAND starlight_mtp_adaptive_test)

add_executable(starlight_mtp_d21_depth_test test_mtp_d21_depth.cpp)
target_include_directories(starlight_mtp_d21_depth_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_mtp_d21_depth_test COMMAND starlight_mtp_d21_depth_test)

add_executable(starlight_mtp_confidence_break_test test_mtp_confidence_break.cpp)
target_include_directories(starlight_mtp_confidence_break_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_mtp_confidence_break_test COMMAND starlight_mtp_confidence_break_test)

add_executable(starlight_tier_shape_table_test test_tier_shape_table.cpp)
target_include_directories(starlight_tier_shape_table_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_tier_shape_table_test COMMAND starlight_tier_shape_table_test)

add_executable(starlight_unit_scheduler_test test_unit_scheduler.cpp)
target_include_directories(starlight_unit_scheduler_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_unit_scheduler_test COMMAND starlight_unit_scheduler_test)

add_executable(starlight_piece_share_test test_piece_share.cpp)
target_include_directories(starlight_piece_share_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_piece_share_test COMMAND starlight_piece_share_test)

add_executable(starlight_flash_piece_controller_test test_flash_piece_controller.cpp)
target_include_directories(starlight_flash_piece_controller_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_flash_piece_controller_test COMMAND starlight_flash_piece_controller_test)

add_executable(starlight_flash_piece_controller_gfx1100_test test_flash_piece_controller.cpp)
target_compile_definitions(starlight_flash_piece_controller_gfx1100_test PRIVATE STARLIGHT_FN_GFX1100)
target_include_directories(starlight_flash_piece_controller_gfx1100_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_flash_piece_controller_gfx1100_test COMMAND starlight_flash_piece_controller_gfx1100_test)

function(starlight_add_test name)
  cmake_parse_arguments(arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES" ${ARGN})
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
  if(arg_LIBRARIES)
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  else()
    target_link_libraries(${name} PRIVATE starlight_core)
  endif()
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      STARLIGHT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      STARLIGHT_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

function(starlight_add_op_test name)
  starlight_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(starlight_add_linear_test name source)
  starlight_add_op_test(${name}
    SOURCES ${source}
            ops/linear/linear_test_common.cpp
    LIBRARIES starlight_ops)
endfunction()

function(starlight_add_fused_linear_test name source common)
  starlight_add_op_test(${name}
    SOURCES ${source} ${common}
    LIBRARIES starlight_ops)
endfunction()

starlight_add_test(starlight_artifact_reader_test
  SOURCES test_starlight_artifact_reader.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_gguf_legacy_keys_test
  SOURCES flash_next/test_gguf_legacy_keys.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_gguf_overlay_test
  SOURCES flash_next/test_gguf_overlay.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_artifact_materialization_test
  SOURCES test_artifact_materialization.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_artifact_provenance_consumption_cpu_test
  SOURCES test_provenance_consumption_cpu.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_vocab_output_counter_test
  SOURCES test_vocab_output_counter.cpp
  LIBRARIES starlight_artifact)
starlight_add_test(starlight_flash_next_gguf_test
  SOURCES test_flash_next_gguf.cpp
  LIBRARIES starlight_artifact
  NEEDS_SOURCE_DIR)
target_compile_options(starlight_flash_next_gguf_test PRIVATE -ffp-contract=off)
starlight_add_op_test(starlight_hyper_connection_test
  SOURCES ops/hyper_connection/test_hyper_connection.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_ggml_mmvq_test
  SOURCES ops/ggml/test_ggml_mmvq.cpp
  LIBRARIES starlight_ggml_kernels)
starlight_add_op_test(starlight_flash_next_layers_test
  SOURCES flash_next/test_flash_next_layers.cpp
  LIBRARIES starlight_flash_next)

starlight_add_op_test(starlight_flash_next_consistency_test
  SOURCES flash_next/test_flash_next_consistency.cpp
  LIBRARIES starlight_flash_next)

starlight_add_op_test(starlight_flash_next_hc_fused_test
  SOURCES flash_next/test_flash_next_hc_fused.cpp
  LIBRARIES starlight_flash_next)
starlight_add_test(starlight_media_decode_test
  SOURCES test_media_decode.cpp
  LIBRARIES starlight_media_decode)
starlight_add_test(starlight_q2_mma_gate1_cpu_test SOURCES ops/linear/test_q2_mma_gate1_cpu.cpp)
starlight_add_test(starlight_q2_mma_gate1_k5120_cpu_test SOURCES ops/linear/test_q2_mma_gate1_k5120_cpu.cpp)

starlight_add_test(starlight_q3_q2_gdn_numerics_fence_cpu_test
  SOURCES ops/gdn_input_proj/test_q3_q2_gdn_numerics_fence_cpu.cpp)

starlight_add_test(starlight_device_test       SOURCES test_device.cpp)
starlight_add_test(starlight_sku_launch_config_test SOURCES test_sku_launch_config.cpp)
starlight_add_test(starlight_decode_graph_test SOURCES test_decode_graph.cpp)
starlight_add_test(starlight_tensor_test       SOURCES test_tensor.cpp)
starlight_add_test(starlight_dflash2_lane_view_cpu_test SOURCES test_dflash2_lane_view.cpp)
starlight_add_test(starlight_arena_test        SOURCES test_arena.cpp)
starlight_add_test(starlight_arena_trace_cpu_test SOURCES test_arena_trace_cpu.cpp)
add_executable(starlight_q4_swiglu_band_bounded_cpu_test EXCLUDE_FROM_ALL test_q4_swiglu_band_bounded_cpu.cpp)
target_include_directories(starlight_q4_swiglu_band_bounded_cpu_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
target_link_libraries(starlight_q4_swiglu_band_bounded_cpu_test PRIVATE starlight_ops)
starlight_add_test(starlight_request_memory_test SOURCES test_request_memory.cpp)
starlight_add_test(starlight_admission_policy_test SOURCES test_admission_policy.cpp)
starlight_add_test(starlight_kv_capacity_test SOURCES test_kv_capacity.cpp)

starlight_add_test(starlight_178_geometry_witness_cpu_test SOURCES test_178_geometry_witness_cpu.cpp)

starlight_add_test(starlight_q2_encode_law_v2_cpu_test
  SOURCES ops/linear/test_q2_encode_law_v2_cpu.cpp)
starlight_add_test(starlight_q3_f16_host_boundaries_cpu_test
  SOURCES ops/linear/test_q3_f16_host_boundaries_cpu.cpp)
starlight_add_test(starlight_q2_codebook_cpu_test
  SOURCES ops/linear/test_q2_codebook_cpu.cpp)
starlight_add_test(starlight_q2_gdn_pair_family_cpu_test
  SOURCES ops/gdn_input_proj/test_q2_gdn_pair_family_cpu.cpp
  LIBRARIES starlight_core starlight_artifact)
starlight_add_test(starlight_q3_gdn_pair_family_cpu_test
  SOURCES ops/gdn_input_proj/test_q3_gdn_pair_family_cpu.cpp)
starlight_add_test(starlight_q3_gdn_pair_cpu_test
  SOURCES ops/gdn_input_proj/test_q3_gdn_pair_cpu.cpp)
starlight_add_test(starlight_q3_gdn_simt_parity_test
  SOURCES ops/gdn_input_proj/test_q3_gdn_simt_parity.cu
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(starlight_host_tier_backing_test
  SOURCES core/test_host_tier_backing.cu
  LIBRARIES starlight_core CUDA::cudart)
starlight_add_test(starlight_simt_rowsplit_codec_parity_test
  SOURCES ops/linear/test_simt_rowsplit_codec_parity.cu
  LIBRARIES starlight_ops CUDA::cudart)
add_custom_target(starlight_simt_rowslot_codec_parity_test
  DEPENDS starlight_simt_rowsplit_codec_parity_test)
starlight_add_op_test(starlight_bench_linear_routes
  SOURCES ops/linear/bench_linear_routes.cpp ops/linear/bench_read_anchor.cu ops/linear/linear_test_common.cpp
  LIBRARIES starlight_ops CUDA::cudart)
set_tests_properties(starlight_bench_linear_routes PROPERTIES DISABLED TRUE)
starlight_add_op_test(starlight_bench_gdn_gating_routes
  SOURCES ops/bench_gdn_gating_routes.cpp
  LIBRARIES starlight_ops CUDA::cudart)
set_tests_properties(starlight_bench_gdn_gating_routes PROPERTIES DISABLED TRUE)
starlight_add_test(starlight_tp2_budget_test SOURCES test_tp2_budget.cpp)
starlight_add_test(starlight_tp2_media_ledger_test SOURCES test_tp2_media_ledger.cpp)
starlight_add_test(starlight_tp2_lane_plan_test
  SOURCES test_tp2_lane_plan.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact)
target_include_directories(starlight_tp2_lane_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl)
starlight_add_test(starlight_mtp_stage_set_test SOURCES test_mtp_stage_set.cpp)
if(NOT STARLIGHT_BACKEND STREQUAL "hip")
  starlight_add_test(starlight_tp2_dflash_staging_cpu_test
    SOURCES test_tp2_dflash_staging.cpp LIBRARIES starlight_serve starlight_ops)
  target_include_directories(starlight_tp2_dflash_staging_cpu_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl)
endif()
starlight_add_test(starlight_host_kv_layout_test SOURCES test_host_kv_layout.cpp)
starlight_add_test(starlight_kvarn_sizing_test SOURCES test_kvarn_sizing.cpp)
starlight_add_test(starlight_kvarn_packed_verify_test SOURCES test_kvarn_packed_verify.cpp)
starlight_add_test(starlight_kvarn_f3_agreement_test
  SOURCES test_kvarn_f3_agreement.cu
  LIBRARIES starlight_core starlight_ops CUDA::cudart)
starlight_add_test(starlight_dflash2_config_test
  SOURCES test_dflash2_config.cpp)
target_include_directories(starlight_dflash2_config_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
starlight_add_test(starlight_dflash2_sidecar_test
  SOURCES test_dflash2_sidecar.cpp
  LIBRARIES starlight_artifact)

starlight_add_test(starlight_dflash2_conv_layout_test
  SOURCES test_dflash2_conv_layout.cpp
  LIBRARIES)

starlight_add_test(starlight_dflash2_walk_bitexact_test
  SOURCES dflash2_walk_bitexact_test.cpp
  LIBRARIES)

target_include_directories(starlight_dflash2_sidecar_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
starlight_add_test(starlight_speculative_backend_enum_test
  SOURCES test_speculative_backend_enum.cpp
  LIBRARIES starlight_engine)
target_compile_options(starlight_speculative_backend_enum_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Werror=switch>)
target_include_directories(starlight_speculative_backend_enum_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
target_link_libraries(starlight_speculative_backend_enum_test PRIVATE CUDA::cudart)
set_tests_properties(starlight_speculative_backend_enum_test PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_single_device_graph_policy_test
  SOURCES single_device_graph_policy_test.cpp)
target_compile_options(starlight_single_device_graph_policy_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Werror=switch>)

starlight_add_test(starlight_prefill_input_layout_test
  SOURCES prefill_input_layout_test.cpp
  LIBRARIES starlight_ops)

starlight_add_test(starlight_dflash2_block_ref_test
  SOURCES ../tools/convert/qwen3_8_27b/dflash2/test_dflash2_block_ref.cpp
  NEEDS_SOURCE_DIR)
starlight_add_test(starlight_tp2_concurrency_budget_test SOURCES test_tp2_concurrency_budget.cpp)
starlight_add_test(starlight_kvarn_tile_cuda_test
  SOURCES test_kvarn_tile_cuda.cpp
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(starlight_kvarn_write_path_test
  SOURCES test_kvarn_write_path.cpp
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(starlight_kvarn_gqa_test
  SOURCES test_kvarn_gqa.cpp
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(bench_kvarn_mma
  SOURCES bench_kvarn_mma.cpp
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(bench_kvarn_2pass
  SOURCES bench_kvarn_2pass.cu
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(bench_kvarn_attention
  SOURCES bench_kvarn_attention.cu
  LIBRARIES starlight_ops CUDA::cudart)
if(NOT DEFINED KVARN_DBG_SKIP)
  set(KVARN_DBG_SKIP 0)
endif()
target_compile_definitions(bench_kvarn_attention PRIVATE KVARN_DBG_SKIP=${KVARN_DBG_SKIP})
starlight_add_test(bench_kvarn_quantize
  SOURCES bench_kvarn_quantize.cu
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(starlight_kvarn_codec_test
  SOURCES test_kvarn_codec.cpp
  LIBRARIES starlight_ops)

add_executable(starlight_kvarn_layout_test test_kvarn_layout.cpp)
add_test(NAME starlight_kvarn_layout_test COMMAND starlight_kvarn_layout_test)

add_executable(starlight_kvarn_budget_test test_kvarn_budget.cpp)
add_test(NAME starlight_kvarn_budget_test COMMAND starlight_kvarn_budget_test)

add_executable(starlight_kvarn_codec_edge_test
  test_kvarn_codec_edge.cpp
  ${PROJECT_SOURCE_DIR}/src/ops/kvarn/kvarn_codec.cpp)
target_include_directories(starlight_kvarn_codec_edge_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_kvarn_codec_edge_test COMMAND starlight_kvarn_codec_edge_test)

add_executable(starlight_kvarn_codec_width_test
  test_kvarn_codec_widths.cpp
  ${PROJECT_SOURCE_DIR}/src/ops/kvarn/kvarn_codec.cpp)
target_include_directories(starlight_kvarn_codec_width_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_kvarn_codec_width_test COMMAND starlight_kvarn_codec_width_test)

add_executable(starlight_kvarn_k3v3_bank_test test_kvarn_k3v3_bank.cpp)
add_test(NAME starlight_kvarn_k3v3_bank_test COMMAND starlight_kvarn_k3v3_bank_test)

add_executable(starlight_i4_kv_codec_cpu_test test_i4_kv_codec_cpu.cpp)
target_include_directories(starlight_i4_kv_codec_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_i4_kv_codec_cpu_test COMMAND starlight_i4_kv_codec_cpu_test)

starlight_add_test(starlight_sampling_defaults_test
  SOURCES test_sampling_defaults.cpp
  LIBRARIES starlight_engine)
target_include_directories(starlight_sampling_defaults_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
starlight_add_test(starlight_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES starlight_core)
starlight_add_test(starlight_paged_kv_host_mirror_test
  SOURCES core/test_paged_kv_host_mirror.cpp
  LIBRARIES starlight_core)
starlight_add_test(starlight_state_store_test
  SOURCES test_state_store.cpp
  LIBRARIES starlight_core)
starlight_add_test(starlight_gdn_replay_records_test
  SOURCES test_gdn_replay_records.cpp
  LIBRARIES starlight_core)
set_tests_properties(
  starlight_artifact_materialization_test
  starlight_device_test
  starlight_decode_graph_test
  starlight_arena_test
  starlight_request_memory_test
  starlight_kv_cache_test
  starlight_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)
starlight_add_test(starlight_qwen3_6_frontend_test
  SOURCES targets/qwen3_6/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_qwen3_6_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)

starlight_add_test(starlight_qwen3_6_frontend_keep_test
  SOURCES targets/qwen3_6/test_frontend_keep.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_qwen3_6_frontend_keep_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)

starlight_add_test(starlight_pruned_vocab_domain_host_test
  SOURCES test_pruned_vocab_domain_host.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_pruned_vocab_domain_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
starlight_add_test(starlight_qwen3_6_froggeric_render_test
  SOURCES targets/qwen3_6/test_froggeric_render.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_qwen3_6_froggeric_render_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
starlight_add_test(starlight_tool_call_parser_test
  SOURCES test_tool_call_parser.cpp
  LIBRARIES starlight_engine)
starlight_add_test(starlight_qwen3_6_runtime_mechanisms_test
  SOURCES targets/qwen3_6/test_runtime_mechanisms.cpp
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_qwen3_6_runtime_mechanisms_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
starlight_add_test(starlight_qwen3_6_27b_prefix_real_test
  SOURCES targets/qwen3_6_27b/test_engine_prefix_real.cpp
  LIBRARIES starlight_engine)
set_tests_properties(starlight_qwen3_6_27b_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
starlight_add_test(starlight_qwen3_6_27b_load_plan_test
  SOURCES targets/qwen3_6_27b/test_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine)
target_include_directories(starlight_qwen3_6_27b_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
target_link_libraries(starlight_qwen3_6_27b_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(starlight_qwen3_6_27b_load_plan_test PROPERTIES SKIP_RETURN_CODE 77)
starlight_add_op_test(starlight_logit_dump_emitter_cpu_test SOURCES ops/test_logit_dump_emitter_cpu.cpp LIBRARIES starlight_ops)
add_dependencies(starlight_logit_dump_emitter_cpu_test)
starlight_add_test(starlight_qwen3_6_27b_route_labels_cpu_test
  SOURCES targets/qwen3_6_27b/test_route_labels_cpu.cpp
  LIBRARIES starlight_engine)
target_link_libraries(starlight_qwen3_6_27b_route_labels_cpu_test PRIVATE CUDA::cudart)
starlight_add_test(starlight_one_shot_census_merge_cpu_test SOURCES core/test_one_shot_census_merge_cpu.cpp)
add_executable(starlight_q2_mma_band_door_cpu_test ops/linear/test_q2_mma_band_door_cpu.cpp)
target_include_directories(starlight_q2_mma_band_door_cpu_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_q2_mma_band_door_cpu_test COMMAND starlight_q2_mma_band_door_cpu_test)
target_link_libraries(starlight_q2_mma_band_door_cpu_test PRIVATE CUDA::cudart)
starlight_add_test(starlight_qwen3_6_35b_a3b_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_real.cpp
  LIBRARIES starlight_engine)
set_tests_properties(starlight_qwen3_6_35b_a3b_real_test PROPERTIES SKIP_RETURN_CODE 77)
starlight_add_test(starlight_qwen3_6_35b_a3b_dflash_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_dflash_real.cpp
  LIBRARIES starlight_engine)
set_tests_properties(starlight_qwen3_6_35b_a3b_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
starlight_add_test(starlight_qwen3_6_35b_a3b_dflash_load_plan_test
  SOURCES targets/qwen3_6_35b_a3b/test_dflash_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine)
target_include_directories(starlight_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
target_link_libraries(starlight_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(starlight_qwen3_6_35b_a3b_dflash_load_plan_test
  PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_openai_schema_test
  SOURCES test_openai_schema.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_responses_schema_test
  SOURCES test_responses_schema.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_response_store_test
  SOURCES test_response_store.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_anthropic_schema_test
  SOURCES test_anthropic_schema.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_serve_tool_call_parser_legacy_cpu_test
  SOURCES test_serve_tool_call_parser_legacy_cpu.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_serve_tool_region_loop_cpu_test
  SOURCES test_serve_tool_region_loop_cpu.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_chat_template_registry_cpu_test
  SOURCES targets/qwen3_6/test_chat_template_registry_cpu.cpp
  LIBRARIES starlight_engine)
target_include_directories(starlight_chat_template_registry_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
starlight_add_test(starlight_qwen3_6_continue_thinking_cpu_test
  SOURCES targets/qwen3_6/test_continue_thinking.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_qwen3_6_continue_thinking_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
starlight_add_test(starlight_continue_final_message_cpu_test
  SOURCES test_continue_final_message.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_chat_template_inlet_cpu_test
  SOURCES targets/qwen3_6/test_chat_template_inlet_cpu.cpp
  LIBRARIES starlight_engine)
target_include_directories(starlight_chat_template_inlet_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
starlight_add_test(starlight_serve_tool_call_fixtures_cpu_test
  SOURCES test_serve_tool_call_fixtures.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_parser_convergence_cpu_test
  SOURCES test_parser_convergence_cpu.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_compaction_test
  SOURCES test_compaction.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_serve_options_test
  SOURCES test_serve_options.cpp
  LIBRARIES starlight_serve)
if(TARGET starlight_engine_family)
  starlight_add_test(starlight_engine_family_test
    SOURCES test_engine_family.cpp
    LIBRARIES starlight_engine_family)
endif()
starlight_add_test(starlight_engine_admission_test
  SOURCES test_engine_admission.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_api_keys_test
  SOURCES test_api_keys.cpp
  LIBRARIES starlight_serve)
target_include_directories(starlight_api_keys_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
starlight_add_test(starlight_request_history_test
  SOURCES test_request_history.cpp
  LIBRARIES starlight_serve)
starlight_add_test(starlight_http_error_handler_test
  SOURCES test_http_error_handler.cpp
  LIBRARIES starlight_serve)
target_include_directories(starlight_http_error_handler_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
starlight_add_test(starlight_http_auth_test
  SOURCES test_http_auth.cpp
  LIBRARIES starlight_serve)
target_include_directories(starlight_http_auth_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
starlight_add_test(starlight_bench_support_test
  SOURCES test_starlight_bench_support.cpp
          ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b/starlight_bench_support.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_engine)
target_include_directories(starlight_bench_support_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b)

set(starlight_op_tests
  add_bias
  gelu
  silu_mul
  residual_add
  sigmoid_mul
  rmsnorm
  gated_rmsnorm
  l2norm
  gated_delta_net
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  gdn_gating
  gdn_gating_proj
  gdn_gating_column_invariance
  rope
  vision_pos_embed
  vision_attention
  sampling
  scalar
  cast
  scatter
  position)
foreach(op IN LISTS starlight_op_tests)
  starlight_add_op_test(starlight_${op}_test
    SOURCES ops/test_${op}.cpp
    LIBRARIES starlight_ops)
endforeach()
add_test(NAME starlight_gdn_gating_column_invariance_tokpar_routing_falsifier
         COMMAND starlight_gdn_gating_column_invariance_test)
set_tests_properties(starlight_gdn_gating_column_invariance_tokpar_routing_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_GDN_GATING_TOKPAR=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
add_test(NAME starlight_gdn_gating_column_invariance_wide24_falsifier
         COMMAND starlight_gdn_gating_column_invariance_test)
set_tests_properties(starlight_gdn_gating_column_invariance_wide24_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_GDN_GATING_WIDE24=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)

starlight_add_op_test(starlight_gqa_attention_test
  SOURCES ops/test_gqa_attention.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gqa_q_stage_identity_test
  SOURCES ops/test_gqa_q_stage_identity.cu
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_gqa_q_stage_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_gqa_prefill_i4_fill_test
  SOURCES ops/test_gqa_prefill_i4_fill.cu
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_gqa_prefill_i4_fill_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_gqa_prefill_i4_parity_test
  SOURCES ops/test_gqa_prefill_i4_parity.cu
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_gqa_prefill_i4_parity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_gqa_reduce_staged_identity_test
  SOURCES test_gqa_reduce_staged_identity.cu
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_gqa_reduce_staged_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_bidirectional_gqa_attention_test
  SOURCES ops/test_bidirectional_gqa_attention.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_swa_test
  SOURCES ops/test_swa.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_kv_cache_append_prefix_test
  SOURCES ops/test_kv_cache_append_prefix.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_prepare_masked_block_test
  SOURCES ops/test_prepare_masked_block.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_sparse_moe_test
  SOURCES ops/test_sparse_moe.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_mtp_pack_test
  SOURCES ops/test_mtp_pack.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_mtp_round_test
  SOURCES ops/test_mtp_round.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_speculative_round_test
  SOURCES ops/test_speculative_round.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_accept_greedy_determinism_test
  SOURCES ops/test_accept_greedy_determinism.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_speculative_proposal_test
  SOURCES ops/test_speculative_proposal.cpp
  LIBRARIES starlight_ops)
starlight_add_linear_test(starlight_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
starlight_add_op_test(starlight_q4_drafter_swap_test
  SOURCES ops/linear/test_q4_drafter_swap.cpp
          ops/linear/linear_test_common.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_bench_q4_drafter_smallt
  SOURCES ops/linear/bench_q4_drafter_smallt.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_bench_q4_drafter_smallt PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_bench_q3_smallt_decode
  SOURCES ops/linear/bench_q3_smallt_decode.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_bench_q3_smallt_decode PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_linear_test(starlight_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
starlight_add_linear_test(starlight_linear_q3_a16_test ops/linear/test_q3_a16.cpp)
starlight_add_linear_test(starlight_linear_q2_a16_test ops/linear/test_q2_a16.cpp)
starlight_add_linear_test(starlight_linear_q3_q2_measure ops/linear/test_q3_q2_measure.cpp)
starlight_add_linear_test(starlight_linear_q3_m2_large_t_test ops/linear/test_q3_m2_large_t.cpp)
starlight_add_linear_test(starlight_linear_q3_m2_wide_t_test ops/linear/test_q3_m2_wide_large_t.cpp)

starlight_add_linear_test(starlight_linear_q3_pair_narrow_t4_test ops/linear/test_q3_pair_narrow_t4.cpp)

starlight_add_linear_test(starlight_linear_q3_pair_ksplit_t4_test ops/linear/test_q3_pair_ksplit_t4.cpp)

starlight_add_linear_test(starlight_linear_q3_c128_verify_a16_test ops/linear/test_q3_c128_verify_a16.cpp)

add_executable(starlight_linear_q3_a16_cpu_test ops/linear/test_q3_a16_cpu.cpp)
target_include_directories(starlight_linear_q3_a16_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
target_compile_options(starlight_linear_q3_a16_cpu_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_linear_q3_a16_cpu_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_linear_q3_a16_cpu_test COMMAND starlight_linear_q3_a16_cpu_test)

add_executable(starlight_linear_q2_a16_cpu_test ops/linear/test_q2_a16_cpu.cpp)
target_include_directories(starlight_linear_q2_a16_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
target_compile_options(starlight_linear_q2_a16_cpu_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_linear_q2_a16_cpu_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_linear_q2_a16_cpu_test COMMAND starlight_linear_q2_a16_cpu_test)

add_executable(starlight_linear_q3_mma_gate1_cpu_test ops/linear/test_q3_mma_gate1_cpu.cpp)
target_include_directories(starlight_linear_q3_mma_gate1_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
target_compile_options(starlight_linear_q3_mma_gate1_cpu_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_linear_q3_mma_gate1_cpu_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_linear_q3_mma_gate1_cpu_test COMMAND starlight_linear_q3_mma_gate1_cpu_test)

add_executable(starlight_linear_q3_c128_verify_door_cpu_test ops/linear/test_q3_c128_verify_door_cpu.cpp)
target_include_directories(starlight_linear_q3_c128_verify_door_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_linear_q3_c128_verify_door_cpu_test COMMAND starlight_linear_q3_c128_verify_door_cpu_test)

add_executable(starlight_linear_q2_wire_alphabet_cpu_test ops/linear/test_q2_wire_alphabet_cpu.cpp)
execute_process(COMMAND git rev-parse HEAD OUTPUT_VARIABLE GATE186_TIP_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git status --porcelain --untracked-files=no
  OUTPUT_VARIABLE GATE186_DIRTY_RAW OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(GATE186_DIRTY_RAW)
  set(GATE186_TREE_DIRTY "1")
else()
  set(GATE186_TREE_DIRTY "0")
endif()
if(NOT GATE186_TIP_SHA)
  set(GATE186_TIP_SHA "")
endif()
target_compile_definitions(starlight_linear_q2_wire_alphabet_cpu_test PRIVATE
  GATE186_BUILD_SHA="${GATE186_TIP_SHA}"
  GATE186_TREE_DIRTY=${GATE186_TREE_DIRTY})
target_include_directories(starlight_linear_q2_wire_alphabet_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
target_compile_options(starlight_linear_q2_wire_alphabet_cpu_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_linear_q2_wire_alphabet_cpu_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_linear_q2_wire_alphabet_cpu_test
  COMMAND starlight_linear_q2_wire_alphabet_cpu_test)

add_executable(starlight_q3_quantizer_cpu_test ops/quantized_weight_q3_test.cpp)
target_include_directories(starlight_q3_quantizer_cpu_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/tests)
target_compile_options(starlight_q3_quantizer_cpu_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_q3_quantizer_cpu_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_q3_quantizer_cpu_test COMMAND starlight_q3_quantizer_cpu_test)

add_executable(starlight_quant_recipe_test ops/quant_recipe_test.cpp)
target_include_directories(starlight_quant_recipe_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/tests)
target_compile_options(starlight_quant_recipe_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(starlight_quant_recipe_test PRIVATE -fno-fast-math)
endif()
add_test(NAME starlight_quant_recipe_test COMMAND starlight_quant_recipe_test)
starlight_add_linear_test(starlight_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
starlight_add_linear_test(starlight_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
starlight_add_op_test(starlight_w8_tp2_route_census_cpu_test
  SOURCES ops/linear/test_w8_tp2_route_census_cpu.cpp
  LIBRARIES starlight_ops)
add_test(NAME starlight_w8_tp2_route_census_routing_falsifier
         COMMAND starlight_w8_tp2_route_census_cpu_test)
set_tests_properties(starlight_w8_tp2_route_census_routing_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_W8_TP2_SMALL_T=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
starlight_add_linear_test(starlight_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
starlight_add_linear_test(starlight_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
starlight_add_linear_test(starlight_nvfp4_small_t_mma_decode_test ops/linear/test_nvfp4_small_t_mma_decode.cpp)
starlight_add_linear_test(starlight_q5_small_t_mma_decode_test ops/linear/test_q5_small_t_mma_decode.cpp)
add_test(NAME starlight_q5_small_t_mma_decode_arm_off_falsifier
         COMMAND starlight_q5_small_t_mma_decode_test)
set_tests_properties(starlight_q5_small_t_mma_decode_arm_off_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_Q5_DECODE_MMA=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
starlight_add_linear_test(starlight_q4_serve_mma_identity_test ops/linear/test_q4_serve_mma_identity.cpp)
starlight_add_linear_test(starlight_q4_column_invariance_test ops/linear/test_q4_column_invariance.cpp)
starlight_add_op_test(starlight_q3_swiglu_small_t_mma_test
  SOURCES ops/linear_swiglu/test_q3_swiglu_small_t_mma.cu
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_op_test(starlight_q3_linear_small_t_mma_test
  SOURCES ops/linear/test_q3_linear_small_t_mma.cpp
          ops/linear/test_q3_linear_small_t_mma_wrong.cu
          ops/linear/linear_test_common.cpp
  LIBRARIES starlight_ops CUDA::cudart)
add_test(NAME starlight_q3_linear_small_t_mma_door_simt_falsifier
         COMMAND starlight_q3_linear_small_t_mma_test --door=simt)
set_tests_properties(starlight_q3_linear_small_t_mma_door_simt_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_Q3_LINEAR_SMALL_T_MMA=0"
  SKIP_RETURN_CODE 77)
get_filename_component(_starlight_cuda_bin_mma "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(STARLIGHT_CUOBJDUMP cuobjdump HINTS "${_starlight_cuda_bin_mma}" /usr/local/cuda/bin)
if(STARLIGHT_CUOBJDUMP)
else()
  add_test(NAME starlight_mma_arms_no_spill COMMAND ${CMAKE_COMMAND} -E false)
  message(WARNING "cuobjdump not found: starlight_mma_arms_no_spill will FAIL (it cannot read the resource usage)")
endif()
starlight_add_linear_test(starlight_linear_nvfp4_head_schedule_test ops/linear/test_nvfp4_head_schedule.cpp)
starlight_add_op_test(starlight_nvfp4_unpack_exact_test
  SOURCES ops/linear/test_nvfp4_unpack_exact.cu
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_nvfp4_unpack_exact_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_gdn_gating_smallt_identity_test
  SOURCES ops/test_gdn_gating_smallt_identity.cpp
  LIBRARIES starlight_ops)
starlight_add_linear_test(starlight_linear_fp8_a16_test ops/linear/test_fp8_a16.cpp)
starlight_add_linear_test(starlight_linear_fp8_a8_test ops/linear/test_fp8_a8.cpp)
starlight_add_op_test(starlight_linear_bf16_a16_test
  SOURCES ops/linear/test_bf16_a16.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_attn_input_proj_test
  SOURCES ops/test_attn_input_proj.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_input_proj_test
  SOURCES ops/test_gdn_input_proj.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_199c_mirror_golden_cpu_test
  SOURCES ops/gdn_input_proj/test_199c_mirror_golden_cpu.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_215_q2_mirror_golden_cpu_test
  SOURCES ops/gdn_input_proj/test_215_q2_mirror_golden_cpu.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_233_pair_c16_golden_dense_cpu_test
  SOURCES ops/gdn_input_proj/test_233_pair_c16_golden_dense_cpu.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_252_q2_pair_c16_golden_dense_cpu_test SOURCES ops/gdn_input_proj/test_252_q2_pair_c16_golden_dense_cpu.cpp LIBRARIES starlight_ops)


add_executable(starlight_bench_mirror_gate2 EXCLUDE_FROM_ALL
  ops/gdn_input_proj/bench_mirror_gate2.cpp
  ops/gdn_input_proj/bench_mirror_gate2_kernels.cu)
target_link_libraries(starlight_bench_mirror_gate2 PRIVATE starlight_ops CUDA::cudart)
starlight_add_op_test(starlight_buffer_refusal_test
  SOURCES core/test_buffer_refusal.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_input_proj_conv_snapshot_test
  SOURCES ops/test_gdn_input_proj_conv_snapshot.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_input_proj_conv_record_test
  SOURCES ops/test_gdn_input_proj_conv_record.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_conv_post_identity_test
  SOURCES ops/test_gdn_conv_post_identity.cpp
  LIBRARIES starlight_ops)
target_include_directories(starlight_gdn_conv_post_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_dflash2_topk_identity_test
  SOURCES ops/test_dflash2_topk_identity.cpp
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_dflash2_topk_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_dflash2_edge_scores_identity_test
  SOURCES ops/test_dflash2_edge_scores_identity.cpp
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_dflash2_edge_scores_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
starlight_add_op_test(starlight_gated_delta_net_replay_record_test
  SOURCES ops/test_gated_delta_net_replay_record.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_replay_fold_test
  SOURCES ops/test_gdn_replay_fold.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_gdn_state_scan_compose_law_test
  SOURCES ops/test_gdn_state_scan_compose_law.cpp)
starlight_add_fused_linear_test(
  starlight_linear_add_q5_a16_test
  ops/linear_add/test_q5_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_add_bf16_a16_test
  ops/linear_add/test_bf16_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_add_w8_a16_test
  ops/linear_add/test_w8_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_add_q2_a16_prefill_test
  ops/linear_add/test_q2_a16_prefill.cpp
  ops/linear_add/linear_add_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_add_q3_c16pair_addresidual_test
  ops/linear_add/test_q3_c16pair_addresidual.cpp
  ops/linear_add/linear_add_test_common.cpp)
starlight_add_op_test(starlight_linear_add_q2_admission_cpu_test
  SOURCES ops/linear_add/test_q2_admission_cpu.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_linear_add_nvfp4_test
  SOURCES ops/linear_add/test_nvfp4.cpp
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_linear_add_fp8_test
  SOURCES ops/linear_add/test_fp8.cpp
  LIBRARIES starlight_ops)
starlight_add_fused_linear_test(
  starlight_linear_pair_w8_a16_test
  ops/linear_pair/test_w8_a16.cpp
  ops/linear_pair/linear_pair_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_q4_a16_test
  ops/linear_swiglu/test_q4_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_q3_a16_test
  ops/linear_swiglu/test_q3_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_q3_small_t_atom_test
  ops/linear_swiglu/test_q3_small_t_atom.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
add_test(NAME starlight_linear_swiglu_q3_small_t_atom_wp4_off_test
         COMMAND starlight_linear_swiglu_q3_small_t_atom_test)
set_tests_properties(starlight_linear_swiglu_q3_small_t_atom_wp4_off_test PROPERTIES
  ENVIRONMENT "STARLIGHT_Q3_SWIGLU_SMALL_T_MMA=0"
  SKIP_RETURN_CODE 77)
add_executable(starlight_q3_swiglu_admission_cpu_test EXCLUDE_FROM_ALL
  ops/linear_swiglu/test_q3_admission_cpu.cpp)
target_include_directories(starlight_q3_swiglu_admission_cpu_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
target_link_libraries(starlight_q3_swiglu_admission_cpu_test PRIVATE starlight_ops)
add_executable(starlight_q3_gemv_t2_cpu_test EXCLUDE_FROM_ALL
  ops/linear/test_q3_gemv_t2_cpu.cpp)
target_include_directories(starlight_q3_gemv_t2_cpu_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_w8_a16_test
  ops/linear_swiglu/test_w8_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_nvfp4_test
  ops/linear_swiglu/test_nvfp4.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
starlight_add_fused_linear_test(
  starlight_linear_swiglu_fp8_test
  ops/linear_swiglu/test_fp8.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

starlight_add_test(starlight_qwen3_6_27b_visual_scatter_test
  SOURCES targets/qwen3_6_27b/test_visual_scatter.cpp
  LIBRARIES starlight_engine starlight_core)
set_tests_properties(starlight_qwen3_6_27b_visual_scatter_test PROPERTIES SKIP_RETURN_CODE 77)

set(starlight_qwen3_6_27b_internal_tests
  starlight_qwen3_6_27b_visual_scatter_test)
foreach(test_target IN LISTS starlight_qwen3_6_27b_internal_tests)
  target_include_directories(${test_target} PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
endforeach()

starlight_add_test(starlight_tp_group_test
  SOURCES multi_gpu/test_tp_group.cpp
  LIBRARIES starlight_core)
set_tests_properties(starlight_tp_group_test PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_bench_ar_test
  SOURCES multi_gpu/bench_ar.cpp
  LIBRARIES starlight_core)
set_tests_properties(starlight_bench_ar_test PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_bench_one_shot_ar
  SOURCES multi_gpu/bench_one_shot_ar.cu
  LIBRARIES starlight_core)
set_tests_properties(starlight_bench_one_shot_ar PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(starlight_bench_one_shot_ar PROPERTIES DISABLED TRUE)

starlight_add_test(starlight_test_one_shot_correctness
  SOURCES multi_gpu/test_one_shot_correctness.cu
  LIBRARIES starlight_core)
set_tests_properties(starlight_test_one_shot_correctness PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_test_one_shot_ar_async_launch
  SOURCES multi_gpu/test_one_shot_ar_async_launch.cu
  LIBRARIES starlight_core)
set_tests_properties(starlight_test_one_shot_ar_async_launch PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_async_launch_sync_falsifier
         COMMAND starlight_test_one_shot_ar_async_launch)
set_tests_properties(starlight_test_one_shot_ar_async_launch_sync_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_ELIDE_STATUS_SYNC=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)

starlight_add_test(starlight_test_one_shot_ar_shapes
  SOURCES multi_gpu/test_one_shot_ar_shapes.cu
  LIBRARIES starlight_core)
set_tests_properties(starlight_test_one_shot_ar_shapes PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_shapes_falsifier
         COMMAND starlight_test_one_shot_ar_shapes)
set_tests_properties(starlight_test_one_shot_ar_shapes_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_ONESHOT_WIDE=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_shapes_wide24_falsifier
         COMMAND starlight_test_one_shot_ar_shapes)
set_tests_properties(starlight_test_one_shot_ar_shapes_wide24_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_ONESHOT_WIDE24=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)

starlight_add_test(starlight_test_one_shot_ar_l2_prefetch
  SOURCES multi_gpu/test_one_shot_ar_l2_prefetch.cu
  LIBRARIES starlight_core)
set_tests_properties(starlight_test_one_shot_ar_l2_prefetch PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_l2_prefetch_falsifier
         COMMAND starlight_test_one_shot_ar_l2_prefetch)
set_tests_properties(starlight_test_one_shot_ar_l2_prefetch_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_L2_PREFETCH=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_l2_prefetch_nopin_falsifier
         COMMAND starlight_test_one_shot_ar_l2_prefetch)
set_tests_properties(starlight_test_one_shot_ar_l2_prefetch_nopin_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_L2_PREFETCH_PIN=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
add_test(NAME starlight_test_one_shot_ar_l2_prefetch_detuned_falsifier
         COMMAND starlight_test_one_shot_ar_l2_prefetch)
set_tests_properties(starlight_test_one_shot_ar_l2_prefetch_detuned_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_AR_L2_PREFETCH_BLOCKS=64"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)

starlight_add_test(starlight_weight_shard_test
  SOURCES multi_gpu/test_weight_shard.cpp
  LIBRARIES starlight_core)

starlight_add_test(starlight_tp_kernel_test
  SOURCES multi_gpu/test_tp_kernel.cpp
  LIBRARIES starlight_ops
)

starlight_add_linear_test(starlight_tp_gemv_column_invariance_test
  multi_gpu/test_tp_gemv_column_invariance.cpp)
add_test(NAME starlight_tp_gemv_column_invariance_prefix_routing_falsifier
         COMMAND starlight_tp_gemv_column_invariance_test)
set_tests_properties(starlight_tp_gemv_column_invariance_prefix_routing_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_Q4_MMA_T5_8=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
add_test(NAME starlight_tp_gemv_column_invariance_wide_routing_falsifier
         COMMAND starlight_tp_gemv_column_invariance_test)
set_tests_properties(starlight_tp_gemv_column_invariance_wide_routing_falsifier PROPERTIES
  ENVIRONMENT "STARLIGHT_SMALL_T_MMA_WIDE=0"
  WILL_FAIL TRUE
  SKIP_RETURN_CODE 77)
starlight_add_op_test(starlight_slice2_byteid_test
  SOURCES slice2_byteid_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice3_i8_test
  SOURCES slice3_i8_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice3_i8_bench
  SOURCES slice3_i8_bench.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice3_i8_dequant_test
  SOURCES slice3_i8_dequant_test.cu
  LIBRARIES starlight_ops)
starlight_add_test(starlight_slice4_kvarn_dequant_test SOURCES slice4_kvarn_dequant_test.cpp)
starlight_add_test(starlight_slice3_i8_s8qk_cpu_ref SOURCES slice3_i8_s8qk_cpu_ref.cpp)
starlight_add_test(starlight_nvfp4_kv_codec_ref SOURCES test_nvfp4_kv_codec_ref.cpp)
starlight_add_op_test(starlight_nvfp4_kv_append_test
  SOURCES test_nvfp4_kv_append.cu
  LIBRARIES starlight_engine CUDA::cudart)
starlight_add_op_test(starlight_nvfp4_attention_test
  SOURCES test_nvfp4_attention.cu
  LIBRARIES starlight_ops starlight_engine CUDA::cudart)
target_include_directories(starlight_nvfp4_attention_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
target_include_directories(starlight_nvfp4_kv_append_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
starlight_add_op_test(starlight_nvfp4_attention_determinism_test
  SOURCES test_nvfp4_attention_determinism.cu
  LIBRARIES starlight_ops starlight_engine CUDA::cudart)
target_include_directories(starlight_nvfp4_attention_determinism_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
get_filename_component(_starlight_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(STARLIGHT_COMPUTE_SANITIZER compute-sanitizer HINTS "${_starlight_cuda_bin}" /usr/local/cuda/bin)
if(STARLIGHT_COMPUTE_SANITIZER)
  add_test(NAME starlight_nvfp4_attention_racecheck
    COMMAND ${STARLIGHT_COMPUTE_SANITIZER} --tool racecheck --racecheck-report all
            $<TARGET_FILE:starlight_nvfp4_attention_determinism_test>)
  set_tests_properties(starlight_nvfp4_attention_racecheck PROPERTIES
    ENVIRONMENT "NVFP4_DET_TOKENS=256;NVFP4_DET_REPS=2"
    PASS_REGULAR_EXPRESSION "RACECHECK SUMMARY: 0 hazards displayed \\(0 errors, 0 warnings\\)"
    TIMEOUT 900)
endif()
starlight_add_op_test(starlight_slice4_kvarn_test
  SOURCES slice4_kvarn_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice4_kvarn_bench
  SOURCES slice4_kvarn_bench.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice7_kvarn_k4v4_test
  SOURCES slice7_kvarn_k4v4_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice8_kvarn_k3v3_test
  SOURCES slice8_kvarn_k3v3_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_slice9_kvarn_k5v4_verify_test
  SOURCES slice9_kvarn_k5v4_verify_test.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_slice8_kvarn_k3v3_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_slice5_i4_test
  SOURCES slice5_i4_test.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_slice5_i4_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_slice5_i4_tp2_test
  SOURCES slice5_i4_test.cu
  LIBRARIES starlight_ops)
target_compile_definitions(starlight_slice5_i4_tp2_test PRIVATE I4_ORACLE_GEOMETRY_TP2=1)
set_target_properties(starlight_slice5_i4_tp2_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_slice5_i4_pair_identity_test
  SOURCES slice5_i4_pair_identity_test.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_slice5_i4_pair_identity_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME starlight_slice5_i4_pair_identity_long_test COMMAND starlight_slice5_i4_pair_identity_test)
set_tests_properties(starlight_slice5_i4_pair_identity_long_test PROPERTIES ENVIRONMENT "I4_PAIR_LONG=1" TIMEOUT 1800 SKIP_RETURN_CODE 77)
add_test(NAME starlight_slice5_i4_pair_identity_mutation_test COMMAND starlight_slice5_i4_pair_identity_test)
set_tests_properties(starlight_slice5_i4_pair_identity_mutation_test PROPERTIES ENVIRONMENT "I4_PAIR_MUTATE=1;I4_PAIR_WINDOWS=0,129,4097;I4_PAIR_SPLITS=5" TIMEOUT 900 SKIP_RETURN_CODE 77)
starlight_add_op_test(starlight_slice6_k3v3_pair_identity_test
  SOURCES slice6_k3v3_pair_identity_test.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_slice6_k3v3_pair_identity_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME starlight_slice6_k3v3_pair_identity_long_test COMMAND starlight_slice6_k3v3_pair_identity_test)
set_tests_properties(starlight_slice6_k3v3_pair_identity_long_test PROPERTIES ENVIRONMENT "K3_PAIR_LONG=1" TIMEOUT 1800 SKIP_RETURN_CODE 77)
add_test(NAME starlight_slice6_k3v3_pair_identity_mutation_test COMMAND starlight_slice6_k3v3_pair_identity_test)
set_tests_properties(starlight_slice6_k3v3_pair_identity_mutation_test PROPERTIES ENVIRONMENT "K3_PAIR_MUTATE=1;K3_PAIR_WINDOWS=0,129,4097;K3_PAIR_SPLITS=5" TIMEOUT 900 SKIP_RETURN_CODE 77)
starlight_add_op_test(starlight_gqa_i4_smallt_longctx_test
  SOURCES test_gqa_i4_smallt_longctx.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_gqa_i4_smallt_longctx_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME starlight_gqa_i4_smallt_longctx_masked_test COMMAND starlight_gqa_i4_smallt_longctx_test)
set_tests_properties(starlight_gqa_i4_smallt_longctx_masked_test PROPERTIES ENVIRONMENT "I4_LC_MASKED=1" TIMEOUT 300)
if(STARLIGHT_COMPUTE_SANITIZER)
  add_test(NAME starlight_gqa_i4_smallt_longctx_memcheck
    COMMAND ${STARLIGHT_COMPUTE_SANITIZER} --tool memcheck --error-exitcode 9
            $<TARGET_FILE:starlight_gqa_i4_smallt_longctx_test>)
  set_tests_properties(starlight_gqa_i4_smallt_longctx_memcheck PROPERTIES
    ENVIRONMENT "I4_LC_WINDOWS=109568,159232;I4_LC_TOKENS=1,4,8,25"
    PASS_REGULAR_EXPRESSION "ERROR SUMMARY: 0 errors"
    TIMEOUT 900)
endif()
starlight_add_op_test(starlight_gqa_k3v3_smallt_longctx_test
  SOURCES test_gqa_k3v3_smallt_longctx.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_gqa_k3v3_smallt_longctx_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_gqa_k3v3_wide_verify_test
  SOURCES test_gqa_k3v3_wide_verify.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_gqa_k3v3_wide_verify_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_bench_gqa_i4_decode
  SOURCES bench_gqa_i4_decode.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_bench_gqa_i4_decode PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_bench_gqa_k3v3_decode
  SOURCES bench_gqa_k3v3_decode.cu
  LIBRARIES starlight_ops)
set_target_properties(starlight_bench_gqa_k3v3_decode PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
starlight_add_op_test(starlight_kvarn_batched_ops_test
  SOURCES kvarn_batched_ops_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_kvarn_append_width_test
  SOURCES kvarn_append_width_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_kvarn_materialize_oracle_test
  SOURCES kvarn_materialize_oracle_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_prefill_attention_oracle_test
  SOURCES prefill_attention_oracle_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_kvarn_chunked_prefill_straddle_test
  SOURCES kvarn_chunked_prefill_straddle_test.cu
  LIBRARIES starlight_ops)
starlight_add_op_test(starlight_batched_sampling_test
  SOURCES test_batched_sampling.cu
  LIBRARIES starlight_ops starlight_core CUDA::cudart)

starlight_add_op_test(starlight_phase_gate_i8b
  SOURCES phase_gate_i8b.cu
  LIBRARIES starlight_ops starlight_artifact crypto)

set_tests_properties(starlight_tp_kernel_test PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_dump_artifact
  SOURCES multi_gpu/dump_artifact.cpp
  LIBRARIES starlight_artifact
)
set_tests_properties(starlight_dump_artifact PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_tp2_shard_plan
  SOURCES multi_gpu/tp2_shard_plan.cpp
  LIBRARIES starlight_artifact starlight_core
)

starlight_add_test(starlight_tp2_load
  SOURCES multi_gpu/tp2_load.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact
)
target_include_directories(starlight_tp2_load PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
)
set_tests_properties(starlight_tp2_load PROPERTIES SKIP_RETURN_CODE 77)

starlight_add_test(starlight_bf16_requant_host_test
  SOURCES multi_gpu/bf16_requant_host.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact
)
target_include_directories(starlight_bf16_requant_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${CMAKE_CURRENT_SOURCE_DIR}/multi_gpu
)

starlight_add_test(starlight_tp_placement_capacity_host_test
  SOURCES multi_gpu/tp_placement_capacity_host.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact
)
target_include_directories(starlight_tp_placement_capacity_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${CMAKE_CURRENT_SOURCE_DIR}/multi_gpu
)

starlight_add_test(starlight_tp4_geometry_host_test
  SOURCES multi_gpu/tp4_geometry_host.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact
)
target_include_directories(starlight_tp4_geometry_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${CMAKE_CURRENT_SOURCE_DIR}/multi_gpu
)

if(NOT CMAKE_CUDA_COMPILER MATCHES "nvcc")
  starlight_add_test(starlight_status_transport_cell
    SOURCES multi_gpu/status_transport_cell.cu
    LIBRARIES starlight_core
  )
endif()

starlight_add_test(starlight_parity_tag_falsifier
  SOURCES test_parity_tag_falsifier.cpp
  LIBRARIES starlight_core
)

starlight_add_test(starlight_ring_pairing_props
  SOURCES test_ring_pairing_props.cpp
  LIBRARIES starlight_core
)

starlight_add_test(starlight_tp_argmax_routing_host
  SOURCES multi_gpu/tp_argmax_routing_host.cpp
  LIBRARIES
)

starlight_add_test(starlight_tp_engine_route_host
  SOURCES multi_gpu/tp_engine_route_host.cpp
  LIBRARIES
)

starlight_add_test(starlight_tp2_draft_slicing_host_test
  SOURCES multi_gpu/test_tp2_draft_slicing_host.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES starlight_ops starlight_core
)
target_include_directories(starlight_tp2_draft_slicing_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
)

starlight_add_test(starlight_tp_argmax_reduce_host
  SOURCES multi_gpu/tp_argmax_reduce_host.cpp
  LIBRARIES
)

starlight_add_test(starlight_tp_argmax_r1_host
  SOURCES multi_gpu/tp_argmax_r1_host.cpp
  LIBRARIES
)

starlight_add_test(starlight_tp2_kv_telemetry_test
  SOURCES test_tp2_kv_telemetry.cpp
  LIBRARIES starlight_core
)

starlight_add_test(starlight_nvfp4_shard_host_test
  SOURCES multi_gpu/nvfp4_shard_host.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact
)
target_include_directories(starlight_nvfp4_shard_host_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${CMAKE_CURRENT_SOURCE_DIR}/multi_gpu
)

starlight_add_test(starlight_ggml_shard_host_test
  SOURCES multi_gpu/ggml_shard_host.cpp
  LIBRARIES starlight_core
)

starlight_add_test(starlight_nvfp4_dispatch_table_test
  SOURCES nvfp4_dispatch_table_test.cpp
  LIBRARIES starlight_core
)
target_include_directories(starlight_nvfp4_dispatch_table_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)

starlight_add_test(starlight_mxfp4_plane_ws_test
  SOURCES mxfp4_plane_ws_test.cpp
  LIBRARIES starlight_core starlight_artifact
)
target_include_directories(starlight_mxfp4_plane_ws_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)

starlight_add_test(starlight_pp2_decode_test
  SOURCES multi_gpu/pp2_decode.cpp
  LIBRARIES starlight_engine starlight_core)
target_include_directories(starlight_pp2_decode_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)

starlight_add_test(starlight_tp2_decode_test
  SOURCES multi_gpu/tp2_decode.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact)
starlight_add_test(starlight_tp2_batched_decode_test
  SOURCES multi_gpu/tp2_batched_decode.cpp
  LIBRARIES starlight_engine starlight_core starlight_artifact)
target_include_directories(starlight_tp2_batched_decode_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl)
target_include_directories(starlight_tp2_decode_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl)

add_executable(debug_kvarn_decode_ab EXCLUDE_FROM_ALL debug_kvarn_decode_ab.cu)
target_include_directories(debug_kvarn_decode_ab PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
target_link_libraries(debug_kvarn_decode_ab PRIVATE starlight_ops CUDA::cudart)

starlight_add_test(starlight_t0_stride_audit_test
  SOURCES mtp/t0_stride_audit_test.cpp
  LIBRARIES starlight_core starlight_ops)

starlight_add_test(starlight_t0_prepare_inputs_test
  SOURCES mtp/t0_prepare_inputs_test.cpp
  LIBRARIES starlight_core starlight_ops CUDA::cudart)

starlight_add_op_test(starlight_t0_accept_kernel_test
  SOURCES mtp/t0_accept_kernel_test.cu
  LIBRARIES starlight_core starlight_ops CUDA::cudart)

starlight_add_op_test(starlight_t0_gdn_verify_test
  SOURCES mtp/t0_gdn_verify_test.cu
  LIBRARIES starlight_core starlight_ops CUDA::cudart)

starlight_add_op_test(starlight_t0_tile_roundtrip_test
  SOURCES mtp/t0_tile_roundtrip_test.cu
  LIBRARIES starlight_core starlight_ops CUDA::cudart)

starlight_add_op_test(starlight_t0_attend_geometry_test
  SOURCES mtp/t0_attend_geometry_test.cu
  LIBRARIES starlight_core starlight_ops CUDA::cudart)

starlight_add_test(starlight_dflash2_2biv_v4_test SOURCES test_dflash2_2biv_v4.cpp)
starlight_add_test(starlight_dflash2_block_test
  SOURCES test_dflash2_block_cuda.cu
  LIBRARIES starlight_ops CUDA::cudart)
starlight_add_test(starlight_dflash2_block_attn_warps_test
  SOURCES test_dflash2_block_attn_warps.cu
  LIBRARIES starlight_ops CUDA::cudart)

starlight_add_test(starlight_dflash2_context_append_test
  SOURCES test_dflash2_context_append.cpp
  LIBRARIES starlight_ops CUDA::cudart)
target_include_directories(starlight_dflash2_context_append_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)

starlight_add_test(starlight_dflash2_walk_sampled_test
  SOURCES dflash2_walk_sampled_test.cpp)

starlight_add_test(starlight_dflash2_stack_extend_test
  SOURCES dflash2_stack_extend_test.cpp)

starlight_add_test(starlight_dflash2_host_lookup_test
  SOURCES dflash2_host_lookup_test.cpp)
starlight_add_test(starlight_dflash2_next_extent_test
  SOURCES test_dflash2_next_extent.cpp)
starlight_add_test(starlight_mtp_next_extent_test
  NEEDS_SOURCE_DIR
  SOURCES test_mtp_next_extent.cpp)

find_program(NM_TOOL NAMES nm llvm-nm)
if(NM_TOOL)
else()
  add_test(NAME starlight_dflash2_symbols_check
    COMMAND ${CMAKE_COMMAND} -E true)
  message(WARNING "nm not found: starlight_dflash2_symbols_check is a no-op")
endif()

starlight_add_test(starlight_conv_split3_equiv_test
  SOURCES ops/test_conv_split3_equiv.cpp
  LIBRARIES starlight_ops)

add_executable(starlight_mb_prefix_cache_helpers_test test_mb_prefix_cache_helpers.cpp)
target_include_directories(starlight_mb_prefix_cache_helpers_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_mb_prefix_cache_helpers_test PRIVATE starlight_core)
add_test(NAME starlight_mb_prefix_cache_helpers_test COMMAND starlight_mb_prefix_cache_helpers_test)

add_executable(starlight_dflash2_window_carry_test test_dflash2_window_carry.cpp)
target_include_directories(starlight_dflash2_window_carry_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_dflash2_window_carry_test PRIVATE starlight_core)
add_test(NAME starlight_dflash2_window_carry_test COMMAND starlight_dflash2_window_carry_test)
add_executable(starlight_host_kv_step_test test_host_kv_step.cpp)
target_include_directories(starlight_host_kv_step_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_host_kv_step_test PRIVATE starlight_core)
add_test(NAME starlight_host_kv_step_test COMMAND starlight_host_kv_step_test)
add_executable(starlight_cache_cut_test test_cache_cut.cpp)
target_include_directories(starlight_cache_cut_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_cache_cut_test PRIVATE starlight_core)
add_test(NAME starlight_cache_cut_test COMMAND starlight_cache_cut_test)
add_executable(starlight_join_policy_test test_join_policy.cpp)
target_include_directories(starlight_join_policy_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_join_policy_test PRIVATE starlight_core)
add_test(NAME starlight_join_policy_test COMMAND starlight_join_policy_test)
add_executable(starlight_serve_stop_request_test test_serve_stop_request.cpp)
target_include_directories(starlight_serve_stop_request_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(starlight_serve_stop_request_test PRIVATE STARLIGHT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(starlight_serve_stop_request_test PRIVATE starlight_core)
add_test(NAME starlight_serve_stop_request_test COMMAND starlight_serve_stop_request_test)
add_executable(starlight_host_prefix_checkpoints_test test_host_prefix_checkpoints.cpp)
target_include_directories(starlight_host_prefix_checkpoints_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_host_prefix_checkpoints_test COMMAND starlight_host_prefix_checkpoints_test)
add_executable(starlight_lane_choice_test test_lane_choice.cpp)
target_include_directories(starlight_lane_choice_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_lane_choice_test COMMAND starlight_lane_choice_test)
add_executable(starlight_round_span_test test_round_span.cpp)
target_include_directories(starlight_round_span_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_round_span_test COMMAND starlight_round_span_test)
starlight_add_test(starlight_kv_pool_admission_test
  SOURCES test_kv_pool_admission.cpp
  LIBRARIES starlight_core)
add_executable(starlight_lane_pool_plan_test test_lane_pool_plan.cpp)
target_include_directories(starlight_lane_pool_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_lane_pool_plan_test COMMAND starlight_lane_pool_plan_test)
add_executable(starlight_pool_geometry_test test_pool_geometry.cpp)
target_include_directories(starlight_pool_geometry_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_pool_geometry_test COMMAND starlight_pool_geometry_test)
add_executable(starlight_ckpt_arena_test test_ckpt_arena.cpp)
target_include_directories(starlight_ckpt_arena_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_ckpt_arena_test COMMAND starlight_ckpt_arena_test)
add_executable(starlight_prepared_prompt_handle_test test_prepared_prompt_handle.cpp)
target_include_directories(starlight_prepared_prompt_handle_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
add_test(NAME starlight_prepared_prompt_handle_test COMMAND starlight_prepared_prompt_handle_test)
add_executable(starlight_console_log_atomic_test test_console_log_atomic.cpp ${PROJECT_SOURCE_DIR}/src/serve/console_log.cpp)
target_include_directories(starlight_console_log_atomic_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(starlight_console_log_atomic_test PRIVATE Threads::Threads)
add_test(NAME starlight_console_log_atomic_test COMMAND starlight_console_log_atomic_test)
starlight_add_test(starlight_lane_drafter_image_test SOURCES test_lane_drafter_image.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_executor_conformance_test SOURCES test_executor_conformance.cpp)
starlight_add_test(starlight_tp_unit_port_test SOURCES test_tp_unit_port.cpp)
starlight_add_test(starlight_tp_lane_mirror_test SOURCES test_tp_lane_mirror.cpp)
starlight_add_test(starlight_request_limits_test SOURCES test_request_limits.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_tp_qwen_plan_test SOURCES test_tp_qwen_plan.cpp)
target_include_directories(starlight_tp_qwen_plan_test PRIVATE ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
target_include_directories(starlight_tp_qwen_plan_test PRIVATE ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
starlight_add_test(starlight_tp_request_build_test SOURCES test_tp_request_build.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_tp_lane_reports_test SOURCES test_tp_lane_reports.cpp)

starlight_add_test(starlight_session_progress_test SOURCES test_session_progress.cpp)
starlight_add_test(starlight_read_poll_test SOURCES test_read_poll.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_tp_qwen_model_test SOURCES test_tp_qwen_model.cpp)
target_include_directories(starlight_tp_qwen_model_test PRIVATE ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
starlight_add_test(starlight_host_kv_entitlement_test SOURCES test_host_kv_entitlement.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_lane_token_counts_test SOURCES test_lane_token_counts.cpp NEEDS_SOURCE_DIR)
starlight_add_test(starlight_limit_words_test SOURCES test_limit_words.cpp NEEDS_SOURCE_DIR)
add_executable(starlight_q3_decode_golden_test ops/test_q3_decode_golden.cpp)
target_include_directories(starlight_q3_decode_golden_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_q3_decode_golden_test COMMAND starlight_q3_decode_golden_test)
add_executable(starlight_q3_embed_gather_golden_test ops/test_q3_embed_gather_golden.cpp)
target_include_directories(starlight_q3_embed_gather_golden_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_q3_embed_gather_golden_test COMMAND starlight_q3_embed_gather_golden_test)

add_executable(starlight_tp2_deque_contract_test test_tp2_deque_contract.cpp)
target_include_directories(starlight_tp2_deque_contract_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_tp2_deque_contract_test COMMAND starlight_tp2_deque_contract_test)

starlight_add_test(starlight_paged_kv_view_guard_test
  SOURCES ops/test_paged_kv_view_guard.cpp
  LIBRARIES starlight_engine starlight_core CUDA::cudart)
target_include_directories(starlight_paged_kv_view_guard_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)

starlight_add_test(starlight_batched_kvarn_validator_test
  SOURCES ops/test_batched_kvarn_validator.cpp
  LIBRARIES starlight_ops starlight_engine starlight_core CUDA::cudart)
target_include_directories(starlight_batched_kvarn_validator_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)

starlight_add_test(starlight_tp2_b_shrink_invariant_test
  SOURCES multi_gpu/test_tp2_b_shrink_invariant.cpp
  LIBRARIES starlight_core)

add_executable(starlight_tp2_gdn_guard_lockstep_test test_tp2_gdn_guard_lockstep.cpp)
target_include_directories(starlight_tp2_gdn_guard_lockstep_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_tp2_gdn_guard_lockstep_test COMMAND starlight_tp2_gdn_guard_lockstep_test)

add_executable(starlight_d2_fuse_finite_contract_test ops/test_d2_fuse_finite_contract.cpp)
target_include_directories(starlight_d2_fuse_finite_contract_test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
add_test(NAME starlight_d2_fuse_finite_contract_test COMMAND starlight_d2_fuse_finite_contract_test)

