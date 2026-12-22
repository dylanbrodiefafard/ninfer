add_library(ninfer_deepseek_v4_1_flash_checkpoint STATIC impl/load/checkpoint.cpp)
ninfer_internal_includes(ninfer_deepseek_v4_1_flash_checkpoint)
target_include_directories(ninfer_deepseek_v4_1_flash_checkpoint PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_deepseek_v4_1_flash_checkpoint PRIVATE ninfer_artifact)

# The DeepSeek-V4.1-Flash frontend: tokenizer, chat encoding, reasoning effort, output semantics
# and the constrained-output grammars. CPU only. The Engine's prompt and output-session vocabulary over it (export/,
# impl/frontend/frontend.cpp) compiles into ninfer_engine, which owns the published-output type.
add_library(ninfer_deepseek_v4_1_flash_frontend STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/chat_encoding.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/output_parser.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/python_json.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/token_grammar.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/tokenizer.cpp)
ninfer_internal_includes(ninfer_deepseek_v4_1_flash_frontend)
target_include_directories(ninfer_deepseek_v4_1_flash_frontend PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_deepseek_v4_1_flash_frontend PUBLIC ninfer_runtime_grammar ninfer_text)

# The Engram n-gram hash (host): the table rows each token position reads. CPU only; the Engram
# row feeder of the target's Program links it when it lands.
add_library(ninfer_deepseek_v4_1_flash_engram STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engram/hash.cpp)
ninfer_internal_includes(ninfer_deepseek_v4_1_flash_engram)

# The target's own Program: binder and LoadedModel, request state, the Engram feeder, the expert
# placement and its residency (with the optional expert helper), the Forward with its decode and
# verify graphs and the DSpark drafter. The parity drivers link it.
add_library(ninfer_deepseek_v4_1_flash STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/model.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/dspark.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/engram_feeder.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_placement.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/flex_mirrors.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/mask_exchange.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/pair_balance.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/state.cpp)
ninfer_internal_includes(ninfer_deepseek_v4_1_flash)
target_link_libraries(ninfer_deepseek_v4_1_flash
  PUBLIC ninfer_artifact ninfer_core ninfer_ops ninfer_deepseek_v4_1_flash_engram
         ninfer_expert_offload ninfer_speculation_log ninfer_deepseek_v4_1_flash_checkpoint
  PRIVATE ninfer_target_startup OpenSSL::Crypto)
# R9700 expert helpers and legacy adaptive residency use the shared expert-offload runtime.
if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  target_compile_definitions(ninfer_deepseek_v4_1_flash PUBLIC NINFER_ENABLE_HIP_EXPERT_HELPER)
  target_sources(ninfer_deepseek_v4_1_flash PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/decode_round_timing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/pair_expert_copy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/pair_residency.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/primary_flex_copy.cpp)
endif()

# The package and its Engine adapter compile into ninfer_engine like every registered target.
target_sources(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/frontend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/package.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engine/continuation_image.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engine/engine_program.cpp)
target_link_libraries(ninfer_engine
  PRIVATE ninfer_deepseek_v4_1_flash ninfer_deepseek_v4_1_flash_frontend)

if(BUILD_TESTING)
  # Teacher-forced parity, route-profile and chunking driver; tools/parity/deepseek_v4_1_flash.
  add_executable(ninfer_deepseek_v4_1_flash_parity
    ${PROJECT_SOURCE_DIR}/tools/parity/deepseek_v4_1_flash/parity.cpp
    ${PROJECT_SOURCE_DIR}/tools/parity/npy.cpp)
  target_link_libraries(ninfer_deepseek_v4_1_flash_parity
    PRIVATE ninfer_deepseek_v4_1_flash ninfer_target_startup)
  target_include_directories(ninfer_deepseek_v4_1_flash_parity PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/parity)
  ninfer_internal_includes(ninfer_deepseek_v4_1_flash_parity)

  # DSpark: greedy verify against decode, Program-level acceptance and the fixed-arm speed table.
  add_executable(ninfer_deepseek_v4_1_flash_dspark
    ${PROJECT_SOURCE_DIR}/tools/parity/deepseek_v4_1_flash/dspark.cpp)
  target_link_libraries(ninfer_deepseek_v4_1_flash_dspark
    PRIVATE ninfer_deepseek_v4_1_flash ninfer_target_startup)
  ninfer_internal_includes(ninfer_deepseek_v4_1_flash_dspark)

  # P5 route invariants (batched, graph, verify) and Program decode speed.
  add_executable(ninfer_deepseek_v4_1_flash_p5
    ${PROJECT_SOURCE_DIR}/tools/parity/deepseek_v4_1_flash/p5.cpp)
  target_link_libraries(ninfer_deepseek_v4_1_flash_p5
    PRIVATE ninfer_deepseek_v4_1_flash ninfer_target_startup)
  ninfer_internal_includes(ninfer_deepseek_v4_1_flash_p5)
  if(NINFER_ENABLE_HIP_EXPERT_HELPER)
    target_sources(ninfer_deepseek_v4_1_flash_p5 PRIVATE
      ${PROJECT_SOURCE_DIR}/tools/parity/deepseek_v4_1_flash/resident_records.cpp
      ${PROJECT_SOURCE_DIR}/tools/parity/deepseek_v4_1_flash/stocked_copy_replay.cpp)
    target_link_libraries(ninfer_deepseek_v4_1_flash_p5 PRIVATE ninfer_hip_ops hip::host)
  endif()
endif()
