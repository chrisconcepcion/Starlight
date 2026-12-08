set(_bk ${PROJECT_SOURCE_DIR}/src/kernels/gguf)
add_library(starlight_ggml_kernels STATIC
  ${_bk}/cuda/iq_kernels.cu
  ${_bk}/cuda/trellis_kernels.cu
  ${_bk}/cuda/native_mmvq.cu)
target_include_directories(starlight_ggml_kernels
  PUBLIC  ${_bk}/include
  PRIVATE ${_bk}/cuda)
set_source_files_properties(${_bk}/cuda/native_mmvq.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
target_compile_options(starlight_ggml_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(starlight_ggml_kernels PUBLIC CUDA::cudart)

add_executable(trellis_expert_cell ${PROJECT_SOURCE_DIR}/tools/gyro/cells/trellis_expert_cell.cu)
target_include_directories(trellis_expert_cell PRIVATE
  ${PROJECT_SOURCE_DIR}/src/kernels/gguf/include)
target_link_libraries(trellis_expert_cell PRIVATE starlight_ggml_kernels CUDA::cudart)
