add_executable(starlight
  cli/main.cpp
  cli/options.cpp)
target_include_directories(starlight PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(starlight PRIVATE
  starlight_engine
  starlight_product_load_progress
  starlight_product_prompt_input)

add_executable(starlight-serve serve/main.cpp)
target_include_directories(starlight-serve PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(starlight-serve PRIVATE starlight_serve starlight_product_load_progress)

set(STARLIGHT_FLASH_STAMP_DIR ${PROJECT_BINARY_DIR}/src/targets/qwen3_8_flash_next/stamp)
add_library(starlight_serve_main_obj OBJECT EXCLUDE_FROM_ALL serve/main.cpp)
target_include_directories(starlight_serve_main_obj PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_compile_definitions(starlight_serve_main_obj PRIVATE main=starlight_serve_main CPPHTTPLIB_USE_POLL=1)
target_link_libraries(starlight_serve_main_obj PRIVATE starlight_serve starlight_product_load_progress)

add_library(starlight_serve_poll_obj OBJECT EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/src/serve/http_server.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/responses_http.cpp
  ${PROJECT_SOURCE_DIR}/src/serve/api_keys.cpp)
starlight_internal_includes(starlight_serve_poll_obj)
target_include_directories(starlight_serve_poll_obj PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_compile_definitions(starlight_serve_poll_obj PRIVATE CPPHTTPLIB_USE_POLL=1)
target_link_libraries(starlight_serve_poll_obj PRIVATE starlight_serve starlight_media_acquire CUDA::cudart)

add_executable(starlight-engine EXCLUDE_FROM_ALL one/main.cpp
  $<TARGET_OBJECTS:starlight_serve_main_obj>
  $<TARGET_OBJECTS:starlight_serve_poll_obj>
  $<TARGET_OBJECTS:flash_next_cuda_entry_obj>
  $<TARGET_OBJECTS:flash_next_gen_main_obj>
  $<TARGET_OBJECTS:flash_next_generator_obj>)
add_dependencies(starlight-engine flash_nv_stamp)
target_include_directories(starlight-engine PRIVATE ${PROJECT_SOURCE_DIR}/src ${STARLIGHT_FLASH_STAMP_DIR})
target_link_libraries(starlight-engine PRIVATE
  starlight_engine_family
  starlight_serve starlight_product_load_progress
  starlight_flash_next starlight_flash_next_tokenizer starlight_flash_next_serve CUDA::cudart)
