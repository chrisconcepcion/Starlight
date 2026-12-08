cmake_minimum_required(VERSION 3.22)
set(FLASH_HIP_ARCH gfx1201 CACHE STRING "device architecture: gfx1201 (RX 9070 XT, default), gfx1100 (RX 7900 XTX)")
if(FLASH_HIP_ARCH MATCHES "^gfx12" OR FLASH_HIP_ARCH STREQUAL "gfx1100")
  set(FLASH_GFX12 ON)
else()
  set(FLASH_GFX12 OFF)
endif()
if(NOT DEFINED CMAKE_HIP_COMPILER)
  if(FLASH_HIP_ARCH STREQUAL "gfx1100")
    set(CMAKE_HIP_COMPILER /opt/rocm-7.2.0/lib/llvm/bin/clang++ CACHE FILEPATH "ROCm 7.2.0 clang (AMD clang 22): the M4 gfx1100 lane's toolchain")
  else()
    set(CMAKE_HIP_COMPILER /opt/rocm-6.3.3/lib/llvm/bin/clang++ CACHE FILEPATH "ROCm 6.3.3 clang (AMD clang 18)")
  endif()
endif()
set(CMAKE_HIP_ARCHITECTURES ${FLASH_HIP_ARCH} CACHE STRING "device architecture of the build (FLASH_HIP_ARCH)")
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
project(flash_next_hip LANGUAGES C CXX HIP)

if(FLASH_HIP_ARCH STREQUAL "gfx1100")
  add_compile_definitions(STARLIGHT_FN_GFX1100=1)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(SHIM1201 ${REPO}/src/common/hip_shim_gfx1201)
set(TGT ${REPO}/src/targets/qwen3_8_flash_next)
set(GGUF_K ${REPO}/src/kernels/gguf)
set(DONOR ${GGUF_K})
set(GEN ${CMAKE_BINARY_DIR}/gen)

file(GLOB DONOR_SRC CONFIGURE_DEPENDS ${GGUF_K}/cuda/*)
file(GLOB SHIM_FILES CONFIGURE_DEPENDS ${SHIM1201}/*.h ${SHIM1201}/slgguf/kernels/*.hpp)
  set(HIPIFY_PROFILE "")
add_custom_command(
  OUTPUT ${GEN}/cuda/iq_kernels.cu ${GEN}/cuda/native_mmvq.cu ${GEN}/cuda/trellis_kernels.cu ${GEN}/impl/kernels.cu ${GEN}/HIPIFY_MANIFEST.json
  COMMAND python3 ${REPO}/tools/port/flash_hipify.py ${HIPIFY_PROFILE} --out ${GEN}
  DEPENDS ${REPO}/tools/port/flash_hipify.py ${DONOR_SRC} ${TGT}/impl/kernels.cu ${SHIM_FILES}
          ${GGUF_K}/include/slgguf/kernels/dp4a.hpp ${GGUF_K}/include/slgguf/kernels/pdl.hpp
  COMMENT "flash_hipify.py: patched donor tree -> ${GEN}"
  VERBATIM)
add_custom_target(flash_hipify DEPENDS ${GEN}/HIPIFY_MANIFEST.json)

set(FLASH_HIP_FLAGS -ffp-contract=off -include ggml_hip_compat.h -Wno-unused-result)
set(FLASH_INC
  ${SHIM1201} ${REPO}/src/common/hip_shim ${REPO}/include ${REPO}/src ${REPO}/third_party
  ${TGT}/impl ${GGUF_K}/include)

add_library(flash_hip_kernels STATIC
  ${GEN}/cuda/iq_kernels.cu ${GEN}/cuda/native_mmvq.cu ${GEN}/cuda/trellis_kernels.cu ${GEN}/impl/kernels.cu)
set_source_files_properties(${GEN}/cuda/iq_kernels.cu ${GEN}/cuda/native_mmvq.cu ${GEN}/cuda/trellis_kernels.cu ${GEN}/impl/kernels.cu PROPERTIES LANGUAGE HIP GENERATED TRUE)
add_dependencies(flash_hip_kernels flash_hipify)
target_include_directories(flash_hip_kernels PUBLIC ${FLASH_INC})
target_compile_options(flash_hip_kernels PRIVATE ${FLASH_HIP_FLAGS})
set_target_properties(flash_hip_kernels PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_library(flash_hip_artifact STATIC ${REPO}/src/artifact/gguf_reader.cpp)
target_include_directories(flash_hip_artifact PUBLIC ${REPO}/include ${REPO}/src ${REPO}/third_party)

add_library(flash_hip_text STATIC ${REPO}/src/text/unicode.cpp ${REPO}/third_party/utf8proc/utf8proc.c)
target_include_directories(flash_hip_text PUBLIC ${REPO}/include ${REPO}/src ${REPO}/third_party ${REPO}/third_party/utf8proc)

add_library(flash_hip_tokenizer STATIC ${TGT}/impl/tokenizer.cpp ${REPO}/src/targets/qwen3_6/impl/frontend/tokenizer.cpp)
target_include_directories(flash_hip_tokenizer PUBLIC ${TGT}/impl ${REPO}/include ${REPO}/src ${REPO}/third_party)
target_link_libraries(flash_hip_tokenizer PUBLIC flash_hip_text flash_hip_artifact)

add_executable(flash_tok ${REPO}/tools/port/flash_tok.cpp)
target_link_libraries(flash_tok PRIVATE flash_hip_tokenizer)


add_library(flash_hip_engine STATIC
  ${TGT}/impl/engine.cpp ${TGT}/impl/trellis_engine.cpp
  ${TGT}/impl/cpu_trellis.cpp ${TGT}/impl/cpu_trellis_decode_core.cpp
  ${TGT}/impl/cpu_trellis_decode_avx2.cpp ${TGT}/impl/cpu_trellis_decode_avx512.cpp
  ${TGT}/impl/cpu_trellis_isa.cpp ${TGT}/impl/cpu_trellis_hadamard.cpp
  ${TGT}/impl/model.cpp ${TGT}/impl/generator.cpp ${TGT}/impl/ple_quant.cpp ${TGT}/impl/ple_trellis.cpp)
set_source_files_properties(
  ${TGT}/impl/engine.cpp ${TGT}/impl/trellis_engine.cpp
  ${TGT}/impl/cpu_trellis.cpp ${TGT}/impl/cpu_trellis_decode_core.cpp
  ${TGT}/impl/cpu_trellis_decode_avx2.cpp ${TGT}/impl/cpu_trellis_decode_avx512.cpp
  ${TGT}/impl/cpu_trellis_isa.cpp ${TGT}/impl/cpu_trellis_hadamard.cpp
  ${TGT}/impl/model.cpp ${TGT}/impl/generator.cpp ${TGT}/impl/ple_quant.cpp ${TGT}/impl/ple_trellis.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(${TGT}/impl/cpu_trellis_decode_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(${TGT}/impl/cpu_trellis_decode_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mfma")
target_include_directories(flash_hip_engine PUBLIC ${FLASH_INC})
target_compile_options(flash_hip_engine PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_hip_engine PUBLIC flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_hip_engine PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_library(flash_hip_tier STATIC ${REPO}/src/core/host_tier_backing.cpp)
set_source_files_properties(${REPO}/src/core/host_tier_backing.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hip_tier PUBLIC ${FLASH_INC})
target_compile_options(flash_hip_tier PRIVATE ${FLASH_HIP_FLAGS})
target_compile_definitions(flash_hip_tier PRIVATE STARLIGHT_USE_HIP=1)
set_target_properties(flash_hip_tier PROPERTIES HIP_ARCHITECTURES gfx1201)
target_link_libraries(flash_hip_engine PUBLIC flash_hip_tier)

list(APPEND CMAKE_PREFIX_PATH /opt/rocm-6.3.3 /opt/rocm)
find_package(rocblas REQUIRED)
add_library(flash_hip_rocblas STATIC ${CMAKE_CURRENT_SOURCE_DIR}/rocblas_gemm.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/rocblas_gemm.cpp PROPERTIES LANGUAGE HIP)
target_compile_options(flash_hip_rocblas PRIVATE -Wno-unused-result)
target_link_libraries(flash_hip_rocblas PUBLIC roc::rocblas)
option(FLASH_HIPBLASLT "prefill GEMMs through hipBLASLt directly (ROCm 7.x)" OFF)
if(FLASH_HIPBLASLT)
  find_package(hipblaslt REQUIRED)
  target_link_libraries(flash_hip_rocblas PUBLIC roc::hipblaslt)
  target_compile_definitions(flash_hip_rocblas PRIVATE STARLIGHT_FN_HIPBLASLT=1)
endif()
set_target_properties(flash_hip_rocblas PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
target_link_libraries(flash_hip_engine PUBLIC flash_hip_rocblas)
target_compile_definitions(flash_hip_engine PUBLIC STARLIGHT_FN_PREFILL_GEMM=1)

add_custom_target(flash_hip_stamp ALL
  COMMAND ${CMAKE_COMMAND} -DREPO=${REPO} -DOUT=${CMAKE_BINARY_DIR}/stamp/build_stamp.h -P ${CMAKE_CURRENT_SOURCE_DIR}/stamp.cmake
  BYPRODUCTS ${CMAKE_BINARY_DIR}/stamp/build_stamp.h
  COMMENT "build_stamp.h (commit / dirty)" VERBATIM)
find_package(Threads REQUIRED)
add_library(flash_hip_serve STATIC ${TGT}/gen/serve_http.cpp ${REPO}/src/targets/qwen3_6/impl/frontend/tool_call_parser.cpp ${REPO}/src/serve/api_keys.cpp)
target_include_directories(flash_hip_serve PRIVATE ${REPO}/third_party ${REPO}/third_party/cpp-httplib ${TGT}/gen ${REPO}/include ${REPO}/src)
target_compile_features(flash_hip_serve PRIVATE cxx_std_20)
target_link_libraries(flash_hip_serve PUBLIC Threads::Threads)
add_executable(flash_next_gen_hip ${CMAKE_CURRENT_SOURCE_DIR}/hip_main.cpp ${TGT}/gen/main.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hip_main.cpp ${TGT}/gen/main.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(${TGT}/gen/main.cpp PROPERTIES COMPILE_DEFINITIONS "main=flash_next_gen_main;STARLIGHT_FN_SERVE=1")
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hip_main.cpp PROPERTIES COMPILE_DEFINITIONS "FLASH_HIP_ARCH_NAME=\"${FLASH_HIP_ARCH}\"")
add_dependencies(flash_next_gen_hip flash_hip_stamp)
target_include_directories(flash_next_gen_hip PRIVATE ${FLASH_INC} ${CMAKE_BINARY_DIR}/stamp)
target_compile_options(flash_next_gen_hip PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_next_gen_hip PRIVATE flash_hip_engine flash_hip_tokenizer flash_hip_serve Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(flash_next_gen_hip PRIVATE -Wl,--export-dynamic-symbol=ioctl)
set_target_properties(flash_next_gen_hip PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

foreach(T layers consistency)
  set(TSRC ${REPO}/tests/flash_next/test_flash_next_${T}.cpp)
  add_executable(starlight_flash_next_${T}_test ${TSRC})
  set_source_files_properties(${TSRC} PROPERTIES LANGUAGE HIP)
  target_include_directories(starlight_flash_next_${T}_test PRIVATE ${FLASH_INC} ${REPO}/tests)
  target_compile_options(starlight_flash_next_${T}_test PRIVATE ${FLASH_HIP_FLAGS})
  target_link_libraries(starlight_flash_next_${T}_test PRIVATE flash_hip_engine Threads::Threads)
  set_target_properties(starlight_flash_next_${T}_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
endforeach()

add_executable(hip_probe_cell ${REPO}/tools/port/hip_probe_cell.cpp)
set_source_files_properties(${REPO}/tools/port/hip_probe_cell.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(hip_probe_cell PRIVATE ${FLASH_INC})
target_compile_options(hip_probe_cell PRIVATE ${FLASH_HIP_FLAGS})
set_target_properties(hip_probe_cell PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
if(NOT FLASH_HIP_ARCH STREQUAL "gfx1201")
  target_compile_definitions(hip_probe_cell PRIVATE FLASH_HIP_ARCH_NAME=\"${FLASH_HIP_ARCH}\")
endif()

add_executable(flash_trellis_expert_cell ${REPO}/tools/gyro/cells/trellis_expert_cell.cu)
set_source_files_properties(${REPO}/tools/gyro/cells/trellis_expert_cell.cu PROPERTIES LANGUAGE HIP)
target_include_directories(flash_trellis_expert_cell PRIVATE ${FLASH_INC})
target_compile_options(flash_trellis_expert_cell PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_trellis_expert_cell PRIVATE flash_hip_kernels)
set_target_properties(flash_trellis_expert_cell PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_trellis_mma_expert_cell ${REPO}/tools/gyro/cells/trellis_mma_expert_cell.cu)
set_source_files_properties(${REPO}/tools/gyro/cells/trellis_mma_expert_cell.cu PROPERTIES LANGUAGE HIP)
target_include_directories(flash_trellis_mma_expert_cell PRIVATE ${FLASH_INC})
target_compile_options(flash_trellis_mma_expert_cell PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_trellis_mma_expert_cell PRIVATE flash_hip_moe_wmma flash_hip_kernels)
set_target_properties(flash_trellis_mma_expert_cell PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_attn_split_test ${REPO}/tools/port/flash_attn_split_test.cpp)
set_source_files_properties(${REPO}/tools/port/flash_attn_split_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_attn_split_test PRIVATE ${FLASH_INC})
target_compile_options(flash_attn_split_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_attn_split_test PRIVATE flash_hip_kernels)
set_target_properties(flash_attn_split_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_ple_rows_test ${REPO}/tools/port/flash_ple_rows_test.cpp)
set_source_files_properties(${REPO}/tools/port/flash_ple_rows_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_ple_rows_test PRIVATE ${FLASH_INC})
target_compile_options(flash_ple_rows_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_ple_rows_test PRIVATE flash_hip_kernels)
set_target_properties(flash_ple_rows_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_library(flash_hip_moe_wmma STATIC ${CMAKE_CURRENT_SOURCE_DIR}/moe_wmma.cpp ${CMAKE_CURRENT_SOURCE_DIR}/qsa_wmma.cpp ${CMAKE_CURRENT_SOURCE_DIR}/router_wave.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/moe_wmma.cpp ${CMAKE_CURRENT_SOURCE_DIR}/qsa_wmma.cpp ${CMAKE_CURRENT_SOURCE_DIR}/router_wave.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hip_moe_wmma PUBLIC ${FLASH_INC})
target_compile_options(flash_hip_moe_wmma PRIVATE ${FLASH_HIP_FLAGS})
set_target_properties(flash_hip_moe_wmma PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
if(CMAKE_HIP_COMPILER_VERSION VERSION_GREATER_EQUAL 20)
  target_compile_options(flash_hip_moe_wmma PRIVATE -O2)
endif()

add_executable(flash_moe_wmma_test ${CMAKE_CURRENT_SOURCE_DIR}/moe_wmma_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/moe_wmma_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_moe_wmma_test PRIVATE ${FLASH_INC})
target_compile_options(flash_moe_wmma_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_moe_wmma_test PRIVATE flash_hip_moe_wmma flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_moe_wmma_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_qsa_wmma_test ${CMAKE_CURRENT_SOURCE_DIR}/qsa_wmma_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/qsa_wmma_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_qsa_wmma_test PRIVATE ${FLASH_INC})
target_compile_options(flash_qsa_wmma_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_qsa_wmma_test PRIVATE flash_hip_moe_wmma flash_hip_kernels)
set_target_properties(flash_qsa_wmma_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_router_wave_test ${CMAKE_CURRENT_SOURCE_DIR}/router_wave_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/router_wave_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_router_wave_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_router_wave_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_router_wave_test PRIVATE flash_hip_moe_wmma flash_hip_decode flash_hip_kernels)
set_target_properties(flash_router_wave_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_k15_pack ${CMAKE_CURRENT_SOURCE_DIR}/k15_pack.cpp)
target_include_directories(flash_k15_pack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flash_k15_pack PRIVATE flash_hip_artifact)

  target_link_libraries(flash_hip_engine PUBLIC flash_hip_moe_wmma flash_hip_decode)
  target_compile_definitions(flash_hip_engine PUBLIC STARLIGHT_FN_MOE_WMMA=1)

set(HC_UPC_SRC "")
  set(HC_UPC_SRC ${CMAKE_CURRENT_SOURCE_DIR}/hc_upc.hip)
set(HB_SRC "")
add_library(flash_hip_decode STATIC ${CMAKE_CURRENT_SOURCE_DIR}/dense_decode.hip ${CMAKE_CURRENT_SOURCE_DIR}/moe_decode.hip ${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8.hip ${CMAKE_CURRENT_SOURCE_DIR}/k8_head.hip ${HC_UPC_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/launch_order.cpp ${HB_SRC})
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/dense_decode.hip ${CMAKE_CURRENT_SOURCE_DIR}/moe_decode.hip ${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8.hip ${CMAKE_CURRENT_SOURCE_DIR}/k8_head.hip ${HC_UPC_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/launch_order.cpp ${HB_SRC} PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hip_decode PUBLIC ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_hip_decode PRIVATE ${FLASH_HIP_FLAGS})
set_target_properties(flash_hip_decode PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_decode_kernels_test ${CMAKE_CURRENT_SOURCE_DIR}/decode_kernels_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/decode_kernels_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_decode_kernels_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_decode_kernels_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_decode_kernels_test PRIVATE flash_hip_decode flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_decode_kernels_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
target_compile_definitions(flash_hip_engine PUBLIC STARLIGHT_FN_DENSE_DECODE=1)

add_executable(flash_moe_decode_test ${CMAKE_CURRENT_SOURCE_DIR}/moe_decode_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/moe_decode_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_moe_decode_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_moe_decode_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_moe_decode_test PRIVATE flash_hip_decode flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_moe_decode_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


add_executable(flash_gdn_spec_test ${CMAKE_CURRENT_SOURCE_DIR}/gdn_spec_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gdn_spec_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_gdn_spec_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_gdn_spec_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_gdn_spec_test PRIVATE flash_hip_decode flash_hip_kernels)
set_target_properties(flash_gdn_spec_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


add_executable(flash_eh_gemv_test ${CMAKE_CURRENT_SOURCE_DIR}/eh_gemv_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/eh_gemv_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_eh_gemv_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_eh_gemv_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_eh_gemv_test PRIVATE flash_hip_decode flash_hip_kernels)
set_target_properties(flash_eh_gemv_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_kq_mmvq_test ${CMAKE_CURRENT_SOURCE_DIR}/kq_mmvq_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kq_mmvq_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_kq_mmvq_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_kq_mmvq_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_kq_mmvq_test PRIVATE flash_hip_decode flash_hip_kernels)
set_target_properties(flash_kq_mmvq_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_k8_head_test ${CMAKE_CURRENT_SOURCE_DIR}/k8_head_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/k8_head_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_k8_head_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_k8_head_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_k8_head_test PRIVATE flash_hip_decode flash_hip_kernels)
set_target_properties(flash_k8_head_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_hc_upc_test ${CMAKE_CURRENT_SOURCE_DIR}/hc_upc_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hc_upc_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hc_upc_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_hc_upc_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_hc_upc_test PRIVATE flash_hip_decode flash_hip_kernels flash_hip_rocblas)
set_target_properties(flash_hc_upc_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


add_executable(flash_hc_fp8_bench ${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8_bench.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hc_fp8_bench PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_hc_fp8_bench PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_hc_fp8_bench PRIVATE flash_hip_decode flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_hc_fp8_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_hc_fp8_test ${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hc_fp8_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hc_fp8_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_hc_fp8_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_hc_fp8_test PRIVATE flash_hip_decode flash_hip_kernels flash_hip_artifact)
set_target_properties(flash_hc_fp8_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_shfl_dpp_test ${CMAKE_CURRENT_SOURCE_DIR}/shfl_dpp_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/shfl_dpp_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_shfl_dpp_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_shfl_dpp_test PRIVATE ${FLASH_HIP_FLAGS})
set_target_properties(flash_shfl_dpp_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_fuse_test ${CMAKE_CURRENT_SOURCE_DIR}/fuse_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/fuse_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_fuse_test PRIVATE ${FLASH_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(flash_fuse_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_fuse_test PRIVATE flash_hip_decode flash_hip_kernels)
set_target_properties(flash_fuse_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

set(R4D ${REPO}/third_party/radiance)
set(R4D_UNITS
  ${R4D}/libr4d/r4d_qsa_block_key_bf16.hip
  ${R4D}/libr4d/r4d_qsa_score_bf16.hip
  ${R4D}/libr4d/r4d_qsa_select_bf16.hip
  ${R4D}/libr4d/r4d_qsa_tail_store_bf16.hip
  ${R4D}/libr4d/r4d_qsa_work_bf16.hip
  ${R4D}/libr4d/r4d_gdn_kkt_solve_k128_c64_bf16.hip
  ${R4D}/libr4d/r4d_gdn_conv_w4_h128_bf16.hip
  ${R4D}/libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip)
add_library(flash_hip_r4d STATIC ${R4D_UNITS})
set_source_files_properties(${R4D_UNITS} PROPERTIES LANGUAGE HIP)
set_source_files_properties(${R4D}/libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip PROPERTIES COMPILE_OPTIONS "-mcumode;-DNW=16")
target_include_directories(flash_hip_r4d PUBLIC ${R4D}/libr4d ${R4D}/abi ${R4D}/arch/common)
target_compile_options(flash_hip_r4d PRIVATE -ffp-contract=off)
if(FLASH_HIP_ARCH STREQUAL "gfx1100")
  target_include_directories(flash_hip_r4d PUBLIC ${SHIM1201})
  target_compile_options(flash_hip_r4d PRIVATE -include ggml_hip_compat.h)
endif()
set_target_properties(flash_hip_r4d PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH} HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

add_executable(r4d_smoke ${CMAKE_CURRENT_SOURCE_DIR}/r4d_smoke.cpp ${R4D}/libref/ref_gdn.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/r4d_smoke.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(${R4D}/libref/ref_gdn.cpp PROPERTIES COMPILE_OPTIONS "-Wno-unknown-pragmas")
target_include_directories(r4d_smoke PRIVATE ${R4D}/libr4d ${R4D}/abi ${R4D}/arch/common ${R4D}/libref)
target_compile_options(r4d_smoke PRIVATE -ffp-contract=off -Wno-unknown-pragmas)
target_link_libraries(r4d_smoke PRIVATE flash_hip_r4d)
set_target_properties(r4d_smoke PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(gdn_chunk_bench ${CMAKE_CURRENT_SOURCE_DIR}/gdn_chunk_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gdn_chunk_bench.cpp PROPERTIES LANGUAGE HIP)
target_compile_options(gdn_chunk_bench PRIVATE -ffp-contract=off)
target_link_libraries(gdn_chunk_bench PRIVATE flash_hip_r4d)
set_target_properties(gdn_chunk_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_library(flash_hip_qsa_index STATIC ${CMAKE_CURRENT_SOURCE_DIR}/qsa_index.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/qsa_index.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_hip_qsa_index PUBLIC ${FLASH_INC})
target_compile_options(flash_hip_qsa_index PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_hip_qsa_index PUBLIC flash_hip_r4d)
set_target_properties(flash_hip_qsa_index PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
target_link_libraries(flash_hip_engine PUBLIC flash_hip_qsa_index)
target_compile_definitions(flash_hip_engine PUBLIC STARLIGHT_FN_QSA_INDEX=1)
target_link_libraries(flash_hip_engine PUBLIC flash_hip_r4d)
target_compile_definitions(flash_hip_engine PUBLIC STARLIGHT_FN_GDN_CHUNK=1)

add_executable(flash_qsa_index_test ${CMAKE_CURRENT_SOURCE_DIR}/qsa_index_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/qsa_index_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_qsa_index_test PRIVATE ${FLASH_INC})
target_compile_options(flash_qsa_index_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_qsa_index_test PRIVATE flash_hip_qsa_index)
set_target_properties(flash_qsa_index_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

add_executable(flash_qsa_sel_test ${CMAKE_CURRENT_SOURCE_DIR}/qsa_sel_test.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/qsa_sel_test.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(flash_qsa_sel_test PRIVATE ${FLASH_INC})
target_compile_options(flash_qsa_sel_test PRIVATE ${FLASH_HIP_FLAGS})
target_link_libraries(flash_qsa_sel_test PRIVATE flash_hip_qsa_index flash_hip_moe_wmma flash_hip_kernels)
set_target_properties(flash_qsa_sel_test PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


add_executable(hostreg_bench ${CMAKE_CURRENT_SOURCE_DIR}/hostreg_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hostreg_bench.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(hostreg_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})

option(FLASH_ZC_PIECES_BENCH "build zc_pieces_bench (needs hipMemcpyBatchAsync, ROCm >= 6.3)" ${FLASH_GFX12})
if(FLASH_ZC_PIECES_BENCH)
add_executable(zc_pieces_bench ${CMAKE_CURRENT_SOURCE_DIR}/zc_pieces_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/zc_pieces_bench.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(zc_pieces_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})
endif()

add_executable(dma_gap_bench ${CMAKE_CURRENT_SOURCE_DIR}/dma_gap_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/dma_gap_bench.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(dma_gap_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


add_executable(anyorder_bench ${CMAKE_CURRENT_SOURCE_DIR}/anyorder_bench.cpp)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/anyorder_bench.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(anyorder_bench PROPERTIES HIP_ARCHITECTURES ${FLASH_HIP_ARCH})


option(FLASH_VIT "build the picture reader's chip code (card V-041; the server's --vision-chip switch is OFF at run time unless named)" ON)
