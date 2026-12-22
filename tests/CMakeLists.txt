find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME ninfer_deepseek_v4_1_flash_route_counts_test
  COMMAND ${Python3_EXECUTABLE} -I
    ${CMAKE_CURRENT_SOURCE_DIR}/targets/deepseek_v4_1_flash/test_route_counts.py)
set_tests_properties(ninfer_deepseek_v4_1_flash_route_counts_test PROPERTIES LABELS cpu TIMEOUT 30)

# Optional command prefix for every test, e.g. "compute-sanitizer;--tool;memcheck;--error-exitcode;1".
# Only test registration depends on it, so changing it re-generates CTest files without
# recompiling. ./scripts/run-unit-tests.sh --compute-sanitizer sets it.
set(NINFER_TEST_LAUNCHER "" CACHE STRING "Command prefix for every registered test")

# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the installed product headers stand alone.
add_executable(ninfer_public_api_test test_public_api.cpp)
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME ninfer_public_api_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_public_api_test>)

function(ninfer_add_test name)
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
    target_link_libraries(${name} PRIVATE ninfer_core)
  endif()
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      NINFER_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:${name}>)
endfunction()

# Op tests carry the `kernel` label: they are the tests compute-sanitizer runs over.
function(ninfer_add_op_test name)
  ninfer_add_test(${name} ${ARGN})
  set_property(TEST ${name} APPEND PROPERTY LABELS kernel)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

# Registers `<name>_sanitizer`: the test's `--sanitizer` cases (tests/ops/sanitizer_scope.h),
# labelled `sanitizer` and `racecheck`, the sets the compute-sanitizer gates run.
function(ninfer_add_sanitizer_cases name)
  add_test(NAME ${name}_sanitizer
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:${name}> --sanitizer)
  set_property(TEST ${name}_sanitizer PROPERTY LABELS sanitizer racecheck)
endfunction()

ninfer_add_op_test(ninfer_dual_rmsnorm_test
  SOURCES ops/test_dual_rmsnorm.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_kv_projection_test
  SOURCES ops/linear/test_context_kv.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_normalized_rope_kv_append_test
  SOURCES ops/test_normalized_rope_kv_append.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_grouped_dynamic_conv_composite_test
  SOURCES ops/test_grouped_dynamic_conv_composite.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_grouped_dynamic_conv_composite_test)

function(ninfer_add_linear_test name source)
  ninfer_add_op_test(${name}
    SOURCES ${source}
            ops/linear/linear_test_common.cpp
    LIBRARIES ninfer_ops)
endfunction()

function(ninfer_add_fused_linear_test name source common)
  ninfer_add_op_test(${name}
    SOURCES ${source} ${common}
    LIBRARIES ninfer_ops)
endfunction()

# Artifact framing and model-independent runtime contracts.
# Experimental Qwen3.8-Flash-Next runtime pieces (CPU and direct I/O; no GPU).
# Helper startup's fixed-cache budget: header-only arithmetic, no GPU runtime linked.
add_executable(ninfer_flash_next_graph_memory_test targets/qwen3_8_flash_next/test_graph_memory.cpp)
target_include_directories(ninfer_flash_next_graph_memory_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/impl)
add_test(NAME ninfer_flash_next_graph_memory_test COMMAND ${NINFER_TEST_LAUNCHER}
  $<TARGET_FILE:ninfer_flash_next_graph_memory_test>)
set_tests_properties(ninfer_flash_next_graph_memory_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_route_profile_test
  SOURCES targets/qwen3_8_flash_next/test_expert_route_profile.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_round_timing_test
  SOURCES targets/qwen3_8_flash_next/test_round_timing.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_round_timing_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_side_table_test
  SOURCES targets/qwen3_8_flash_next/test_expert_side_table.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_expert_side_table_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_directory_test
  SOURCES targets/qwen3_8_flash_next/test_expert_directory.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_expert_directory_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_movement_policy_test
  SOURCES targets/qwen3_8_flash_next/test_expert_movement_policy.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_expert_movement_policy_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_ngram_table_test
  SOURCES targets/qwen3_8_flash_next/test_ngram_table.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_ple_feeder_test
  SOURCES targets/qwen3_8_flash_next/test_ple_feeder.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_speculative_policy_test
  SOURCES targets/qwen3_8_flash_next/test_speculative_policy.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_flex_demand_test
  SOURCES targets/qwen3_8_flash_next/test_flex_demand.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_state_test
  SOURCES targets/qwen3_8_flash_next/test_state.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_kv_tiers_test
  SOURCES targets/qwen3_8_flash_next/test_kv_tiers.cpp
  LIBRARIES ninfer_engine ninfer_qwen3_8_flash_next)
target_include_directories(ninfer_flash_next_kv_tiers_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
# Pins about 1 GB of host memory and reads it from the GPU.
# Streams synthetic records from a temporary artifact through caller-owned buffers; needs no GPU.
ninfer_add_test(ninfer_flash_next_expert_record_source_test
  SOURCES targets/qwen3_8_flash_next/test_expert_record_source.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_expert_residency_test
  SOURCES targets/qwen3_8_flash_next/test_expert_residency.cpp
  LIBRARIES ninfer_qwen3_8_flash_next ninfer_ops)
ninfer_add_test(ninfer_flash_next_kv_extents_test
  SOURCES targets/qwen3_8_flash_next/test_kv_extents.cpp
  LIBRARIES ninfer_qwen3_8_flash_next ninfer_ops)
# Engine integration on the real artifact and n-gram table: each mode loads about 50 GB of routed
# experts into pinned host memory.
ninfer_add_test(ninfer_qwen3_8_flash_next_engine_real_test
  SOURCES targets/qwen3_8_flash_next/test_engine_real.cpp
  LIBRARIES ninfer_engine ninfer_qwen3_8_flash_next)
target_include_directories(ninfer_qwen3_8_flash_next_engine_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/export)
set_tests_properties(ninfer_qwen3_8_flash_next_engine_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME ninfer_qwen3_8_flash_next_program_parity_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_qwen3_8_flash_next_engine_real_test> --program-parity)
set_tests_properties(ninfer_qwen3_8_flash_next_program_parity_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
foreach(mode IN ITEMS retained reuse-parity gdn-deferral gdn-deferral-engine ram-tiers disk-tiers live-tiers oversize-tiers dflash-masks
                     dflash-mask-program idle-timeout idle-headroom flex-refill)
  string(REPLACE "-" "_" test_mode "${mode}")
  add_test(NAME ninfer_qwen3_8_flash_next_${test_mode}_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_qwen3_8_flash_next_engine_real_test> --${mode})
  set_tests_properties(ninfer_qwen3_8_flash_next_${test_mode}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1800)
endforeach()
# Engine integration of deepseek-v4.1-flash/gsq-rco-coder on the real artifact and Engram tier
# file: two Engine starts, each loading about 41 GB of routed experts into pinned host memory.
ninfer_add_test(ninfer_deepseek_v4_1_flash_engine_real_test
  SOURCES targets/deepseek_v4_1_flash/test_engine_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
set_tests_properties(ninfer_deepseek_v4_1_flash_engine_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# The host KV tier cases: four Engine starts (RAM and SSD, the SSD reopened, DSpark with RAM,
# system-prompt entries).
add_test(NAME ninfer_deepseek_v4_1_flash_kv_tiers_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_deepseek_v4_1_flash_engine_real_test> --kv-tiers)
set_tests_properties(ninfer_deepseek_v4_1_flash_kv_tiers_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# The prefill-boundary cases: a short request interrupting a 100,000-token prefill, and cancelled
# prefills of continued lanes returning them to retention (three Engine starts).
add_test(NAME ninfer_deepseek_v4_1_flash_prefill_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_deepseek_v4_1_flash_engine_real_test> --prefill)
set_tests_properties(ninfer_deepseek_v4_1_flash_prefill_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# Log probabilities under DSpark against plain decode: two Engine starts.
add_test(NAME ninfer_deepseek_v4_1_flash_dspark_logprobs_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_deepseek_v4_1_flash_engine_real_test> --dspark-logprobs)
set_tests_properties(ninfer_deepseek_v4_1_flash_dspark_logprobs_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# Engine cases under --prefill-mode replay (decoder bounded replay): three Engine starts (the
# common, turn-checkpoint and retention cases; the cancelled-prefill revert; system-prompt entries).
add_test(NAME ninfer_deepseek_v4_1_flash_engine_replay_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_deepseek_v4_1_flash_engine_real_test> --prefill-mode replay)
set_tests_properties(ninfer_deepseek_v4_1_flash_engine_replay_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# Bounded-replay prefill at the Program level: equality with the full forward where the mode
# promises it, refusal of every reader of a lane mid-replay, and continuation semantics.
ninfer_add_test(ninfer_deepseek_v4_1_flash_prefill_replay_real_test
  SOURCES targets/deepseek_v4_1_flash/test_prefill_replay_real.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash ninfer_engine ninfer_artifact)
set_tests_properties(ninfer_deepseek_v4_1_flash_prefill_replay_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
ninfer_add_test(ninfer_artifact_reader_test
  SOURCES test_ninfer_artifact_reader.cpp
  LIBRARIES ninfer_artifact)
# Streams every routed record of the real Flash-Next artifact (about 50 GB) through
# ExpertRecordSource and compares each record's SHA-256 with a sequential direct read of the same
# tensor (about 100 GB read in all); needs no GPU.
ninfer_add_test(ninfer_artifact_direct_stream_real_test
  SOURCES test_artifact_direct_stream_real.cpp
  LIBRARIES ninfer_qwen3_8_flash_next OpenSSL::Crypto)
set_tests_properties(ninfer_artifact_direct_stream_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
ninfer_add_test(ninfer_cache_tensor_identity_test
  SOURCES test_cache_tensor_identity.cpp
  LIBRARIES ninfer_engine ninfer_artifact)
target_include_directories(ninfer_cache_tensor_identity_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
ninfer_add_test(ninfer_artifact_materialization_test
  SOURCES test_artifact_materialization.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_media_decode_test
  SOURCES test_media_decode.cpp
  LIBRARIES ninfer_media_decode)
ninfer_add_test(ninfer_device_test       SOURCES test_device.cpp)
ninfer_add_test(ninfer_device_stack_limit_test SOURCES test_device_stack_limit.cpp)
add_dependencies(ninfer_device_stack_limit_test ninfer_core ninfer_nvfp4_tma ninfer_ops)
target_compile_definitions(ninfer_device_stack_limit_test PRIVATE
  NINFER_CUOBJDUMP="${CUDAToolkit_BIN_DIR}/cuobjdump"
  NINFER_KERNEL_LIBRARIES="$<TARGET_FILE:ninfer_core>|$<TARGET_FILE:ninfer_nvfp4_tma>|$<TARGET_FILE:ninfer_ops>")
ninfer_add_test(ninfer_decode_graph_test SOURCES test_decode_graph.cpp)
ninfer_add_test(ninfer_qwen3_6_panel_copy_test SOURCES targets/qwen3_6/test_panel_copy.cpp)
set_property(TEST ninfer_qwen3_6_panel_copy_test APPEND PROPERTY LABELS sanitizer)
ninfer_add_test(ninfer_tensor_test       SOURCES test_tensor.cpp)
ninfer_add_test(ninfer_arena_test        SOURCES test_arena.cpp)
ninfer_add_test(ninfer_request_memory_test SOURCES test_request_memory.cpp)
ninfer_add_test(ninfer_idle_lane_policy_test SOURCES test_idle_lane_policy.cpp)
ninfer_add_test(ninfer_admission_policy_test SOURCES test_admission_policy.cpp)
ninfer_add_test(ninfer_kv_capacity_test SOURCES test_kv_capacity.cpp)
ninfer_add_test(ninfer_typical_cycle_test SOURCES test_typical_cycle.cpp)
ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES test_sampling_defaults.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_sampling_defaults_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
ninfer_add_test(ninfer_host_memory_test
  SOURCES test_host_memory.cpp
  LIBRARIES ninfer_core)
set_tests_properties(ninfer_host_memory_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_paged_row_store_test
  SOURCES test_paged_row_store.cpp
  LIBRARIES ninfer_core)
set_tests_properties(ninfer_paged_row_store_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_p_less_calibration_test
  SOURCES test_p_less_calibration.cpp)
set_tests_properties(ninfer_p_less_calibration_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_speculation_log_test
  SOURCES test_speculation_log.cpp
  LIBRARIES ninfer_speculation_log)
set_tests_properties(ninfer_speculation_log_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_kv_ram_cache_test
  SOURCES test_kv_ram_cache.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_ram_cache_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_kv_disk_cache_test
  SOURCES test_kv_disk_cache.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_disk_cache_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_kv_ram_cache_perf_test
  SOURCES test_kv_ram_cache_perf.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_ram_cache_perf_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_kv_disk_cache_perf_test
  SOURCES test_kv_disk_cache_perf.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_disk_cache_perf_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_kv_ram_cache_opt_test
  SOURCES test_kv_ram_cache_opt.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_ram_cache_opt_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_kv_ram_cache_large_test
  SOURCES test_kv_ram_cache_large.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_kv_ram_cache_large_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_state_store_test
  SOURCES test_state_store.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_gdn_replay_records_test
  SOURCES test_gdn_replay_records.cpp
  LIBRARIES ninfer_core)
# Family frontend and one opt-in real-artifact prefix/MTP integration test.
ninfer_add_test(ninfer_qwen3_6_generation_recovery_test
  SOURCES targets/qwen3_6/test_generation_recovery.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_generation_recovery_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_recovery_executor_test
  SOURCES targets/qwen3_6/test_recovery_executor.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_recovery_executor_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
set_tests_properties(ninfer_qwen3_6_recovery_executor_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_qwen3_6_schema_grammar_test
  SOURCES targets/qwen3_6/test_schema_grammar.cpp
  LIBRARIES ninfer_token_grammar)
ninfer_add_test(ninfer_qwen3_6_grammar_tokenizer_test
  SOURCES targets/qwen3_6/test_grammar_tokenizer.cpp
  LIBRARIES ninfer_token_grammar)
ninfer_add_test(ninfer_qwen3_6_tool_grammar_test
  SOURCES targets/qwen3_6/test_tool_grammar.cpp
  LIBRARIES ninfer_engine ninfer_token_grammar)
target_include_directories(ninfer_qwen3_6_tool_grammar_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_frontend_test
  SOURCES targets/qwen3_6/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer_token_grammar)
target_include_directories(ninfer_qwen3_6_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
# DeepSeek-V4.1-Flash frontend: the tokenizer, chat encoding and output parser exact against the
# S0 fixtures, and token masks over its vocabulary against an independent oracle. Both bind the
# vocabulary resource of the artifact named by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and skip without
# it.
ninfer_add_test(ninfer_deepseek_v4_1_flash_frontend_test
  SOURCES targets/deepseek_v4_1_flash/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_deepseek_v4_1_flash_frontend ninfer_artifact)
# The Engine's output session over the same vocabulary resource; skips without it.
ninfer_add_test(ninfer_deepseek_v4_1_flash_output_session_test
  SOURCES targets/deepseek_v4_1_flash/test_output_session.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_deepseek_v4_1_flash_frontend ninfer_artifact ninfer_serve
    ninfer_product_prompt_input)
ninfer_add_test(ninfer_deepseek_v4_1_flash_grammar_test
  SOURCES targets/deepseek_v4_1_flash/test_grammar.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash_frontend ninfer_artifact)
# DeepSeek-V4.1-Flash placement on the compiled counts, optionally checked against the real
# artifact's record descriptors (NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS). Host only.
ninfer_add_test(ninfer_deepseek_v4_1_flash_expert_placement_test
  SOURCES targets/deepseek_v4_1_flash/test_expert_placement.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash ninfer_artifact OpenSSL::Crypto)
set_tests_properties(ninfer_deepseek_v4_1_flash_expert_placement_test PROPERTIES LABELS cpu)
# The decomp load and placement path on a real artifact
# (NINFER_DEEPSEEK_V4_1_FLASH_DECOMP_WEIGHTS), without a GPU.
ninfer_add_test(ninfer_deepseek_v4_1_flash_expert_load_real_test
  SOURCES targets/deepseek_v4_1_flash/test_expert_load_real.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash ninfer_artifact OpenSSL::Crypto)
set_tests_properties(ninfer_deepseek_v4_1_flash_expert_load_real_test PROPERTIES
  LABELS cpu SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_deepseek_v4_1_flash_flex_mirrors_test
  SOURCES targets/deepseek_v4_1_flash/test_flex_mirrors.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash)
set_tests_properties(ninfer_deepseek_v4_1_flash_flex_mirrors_test PROPERTIES LABELS cpu)
if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  ninfer_add_test(ninfer_deepseek_v4_1_flash_pair_residency_test
    SOURCES targets/deepseek_v4_1_flash/test_pair_residency.cpp
    LIBRARIES ninfer_deepseek_v4_1_flash)
  set_tests_properties(ninfer_deepseek_v4_1_flash_pair_residency_test PROPERTIES LABELS cpu)
endif()

ninfer_add_test(ninfer_adaptive_draft_test SOURCES test_adaptive_draft.cpp)
set_tests_properties(ninfer_adaptive_draft_test PROPERTIES LABELS cpu)

# DSpark online selection, ragged observations and the host-tier continuation codec.
ninfer_add_test(ninfer_deepseek_v4_1_flash_dspark_policy_test
  SOURCES targets/deepseek_v4_1_flash/test_dspark_policy.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash)
set_tests_properties(ninfer_deepseek_v4_1_flash_dspark_policy_test PROPERTIES LABELS cpu)

# Which lazily captured graph shapes stay resident at the free-memory floor.
ninfer_add_test(ninfer_deepseek_v4_1_flash_graph_residency_test
  SOURCES targets/deepseek_v4_1_flash/test_graph_residency.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash)
set_tests_properties(ninfer_deepseek_v4_1_flash_graph_residency_test PROPERTIES LABELS cpu)

# The DeepSeek-V4.1-Flash Engram hash exact against the S0 engram.py fixture.
ninfer_add_test(ninfer_deepseek_v4_1_flash_engram_hash_test
  SOURCES targets/deepseek_v4_1_flash/test_engram_hash.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_deepseek_v4_1_flash)
# The Engram row feeder's prefill and decode gathers, byte-exact against a synthetic sparse table.
ninfer_add_test(ninfer_deepseek_v4_1_flash_engram_feeder_test
  SOURCES targets/deepseek_v4_1_flash/test_engram_feeder.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash)
set_tests_properties(ninfer_deepseek_v4_1_flash_engram_feeder_test PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(ninfer_deepseek_v4_1_flash_frontend_test ninfer_deepseek_v4_1_flash_grammar_test
  ninfer_deepseek_v4_1_flash_output_session_test
  PROPERTIES LABELS cpu SKIP_RETURN_CODE 77)
set_property(TEST ninfer_deepseek_v4_1_flash_grammar_test APPEND PROPERTY LABELS slow)
# Generation recovery through the ConcurrentExecutor with the real DeepSeek frontend and a scripted
# Program (forced token sequences): duplicate DSML call, repeated reasoning and reasoning-limit
# retries and revocable completing steps. The scripted Program runs on the CPU; skips without
# the vocabulary's artifact.
ninfer_add_test(ninfer_deepseek_v4_1_flash_recovery_executor_test
  SOURCES targets/deepseek_v4_1_flash/test_recovery_executor.cpp
  LIBRARIES ninfer_engine ninfer_deepseek_v4_1_flash_frontend ninfer_artifact ninfer_serve CUDA::cudart)
set_tests_properties(ninfer_deepseek_v4_1_flash_recovery_executor_test PROPERTIES
  LABELS cpu SKIP_RETURN_CODE 77)
# The decode-round mask exchange on the GPU (no artifact): eager and graph rounds, row errors and
# overlap with a stand-in forward.
ninfer_add_test(ninfer_deepseek_v4_1_flash_mask_exchange_test
  SOURCES targets/deepseek_v4_1_flash/test_mask_exchange.cpp
  LIBRARIES ninfer_deepseek_v4_1_flash)
ninfer_add_test(ninfer_qwen3_6_tool_mask_exchange_test
  SOURCES targets/qwen3_6/test_tool_mask_exchange.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_6_tool_mask_exchange_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
ninfer_add_test(ninfer_qwen3_6_incremental_encode_test
  SOURCES targets/qwen3_6/test_incremental_host_encode.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_6_incremental_encode_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
find_package(Threads REQUIRED)
target_link_libraries(ninfer_qwen3_6_incremental_encode_test PRIVATE Threads::Threads)
ninfer_add_test(ninfer_qwen3_6_runtime_mechanisms_test
  SOURCES targets/qwen3_6/test_runtime_mechanisms.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_6_runtime_mechanisms_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_dflash_vision_capability_test
  SOURCES targets/qwen3_6/test_dflash_vision_capability.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_dflash_vision_capability_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
ninfer_add_test(ninfer_qwen3_6_adaptive_draft_test
  SOURCES targets/qwen3_6/test_adaptive_draft.cpp)
target_include_directories(ninfer_qwen3_6_adaptive_draft_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_score_index_test
  SOURCES targets/qwen3_6/test_score_index.cpp)
ninfer_add_test(ninfer_qwen3_6_27b_prefix_real_test
  SOURCES targets/qwen3_6_27b/test_engine_prefix_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_27b_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_27b_recovery_kv_real_test
  SOURCES targets/qwen3_6_27b/test_recovery_kv_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_27b_recovery_kv_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
set_tests_properties(ninfer_qwen3_6_27b_recovery_kv_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME ninfer_qwen3_8_27b_fork_state_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_qwen3_6_27b_recovery_kv_real_test> --fork-state)
set_tests_properties(ninfer_qwen3_8_27b_fork_state_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900 LABELS "sanitizer")
ninfer_add_test(ninfer_qwen3_6_27b_ram_real_test
  SOURCES targets/qwen3_6_27b/test_engine_ram_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_27b_ram_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_qwen3_6_27b_ram_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_27b_cache_admission_real_test
  SOURCES targets/qwen3_6_27b/test_engine_cache_admission_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_27b_cache_admission_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 300)
ninfer_add_test(ninfer_qwen3_6_27b_cache_interleavings_real_test
  SOURCES targets/qwen3_6_27b/test_engine_cache_interleavings_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_27b_cache_interleavings_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
foreach(backend dflash)
  add_test(NAME ninfer_qwen3_6_27b_${backend}_cache_interleavings_real_test
    COMMAND ninfer_qwen3_6_27b_cache_interleavings_real_test --backend ${backend})
  set_tests_properties(ninfer_qwen3_6_27b_${backend}_cache_interleavings_real_test PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 900)
endforeach()
ninfer_add_test(ninfer_qwen3_8_27b_system_prompt_cache_real_test
  SOURCES targets/qwen3_6_27b/test_engine_system_prompt_cache_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_system_prompt_cache_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME ninfer_qwen3_8_27b_dflash_system_prompt_cache_real_test
  COMMAND ninfer_qwen3_8_27b_system_prompt_cache_real_test dflash)
set_tests_properties(ninfer_qwen3_8_27b_dflash_system_prompt_cache_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME ninfer_qwen3_8_27b_dflash_system_prompt_cache_c8_real_test
  COMMAND ninfer_qwen3_8_27b_system_prompt_cache_real_test dflash --c8)
set_tests_properties(ninfer_qwen3_8_27b_dflash_system_prompt_cache_c8_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
ninfer_add_test(ninfer_qwen3_6_27b_dflash_cache_cancel_real_test
  SOURCES targets/qwen3_6_27b/test_engine_dflash_cache_cancel_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_27b_dflash_cache_cancel_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
ninfer_add_test(ninfer_qwen3_8_27b_mixed_forward_real_test
  SOURCES targets/qwen3_6_27b/test_engine_mixed_forward_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_mixed_forward_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
ninfer_add_test(ninfer_qwen3_6_27b_disk_real_test
  SOURCES targets/qwen3_6_27b/test_engine_disk_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_27b_disk_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_qwen3_6_27b_disk_real_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_qwen3_6_27b_disk_metadata_real_test
  COMMAND ninfer_qwen3_6_27b_disk_real_test --case metadata)
set_tests_properties(ninfer_qwen3_6_27b_disk_metadata_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
ninfer_add_test(ninfer_qwen3_8_27b_cache_write_real_test
  SOURCES targets/qwen3_6_27b/test_engine_cache_write_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_cache_write_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
ninfer_add_test(ninfer_qwen3_6_27b_context_checkpoint_real_test
  SOURCES targets/qwen3_6_27b/test_engine_context_checkpoint_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_6_27b_context_checkpoint_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_qwen3_6_27b_context_checkpoint_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_output_constraint_real_test
  SOURCES targets/qwen3_6_27b/test_output_constraint_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_output_constraint_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_dflash_real_test
  SOURCES targets/qwen3_6_27b/test_engine_dflash_real.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_dflash_graph_update_real_test
  SOURCES targets/qwen3_6_27b/test_dflash_graph_update_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_dflash_graph_update_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_logprobs_real_test
  SOURCES targets/qwen3_6_27b/test_engine_logprobs_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_dflash_capacity_real_test
  SOURCES targets/qwen3_6_27b/test_dflash_capacity_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_8_27b_dflash_capacity_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
set_tests_properties(ninfer_qwen3_8_27b_dflash_capacity_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_verify_score_real_test
  SOURCES targets/qwen3_6_27b/test_verify_score_real.cpp
  LIBRARIES ninfer_engine CUDA::cudart)
target_include_directories(ninfer_qwen3_8_27b_verify_score_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
set_tests_properties(ninfer_qwen3_8_27b_verify_score_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_27b_load_plan_test
  SOURCES targets/qwen3_6_27b/test_load_plan.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_27b_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
target_link_libraries(ninfer_qwen3_6_27b_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_6_27b_load_plan_test PROPERTIES SKIP_RETURN_CODE 77)

# Opt-in target diagnostic used by tools/parity/qwen3_6_27b/vision.py. It observes the exact
# production Vision schedule at every material numerical boundary and therefore is built with the
# tests, but it is not a standalone CTest (the Python driver supplies an artifact, prompt, and
# output directory).
add_executable(ninfer_qwen3_8_27b_vision_trace
  targets/qwen3_6_27b/vision_trace_real.cpp)
target_include_directories(ninfer_qwen3_8_27b_vision_trace PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
target_link_libraries(ninfer_qwen3_8_27b_vision_trace PRIVATE
  ninfer_engine ninfer_product_prompt_input ninfer_artifact ninfer_core CUDA::cudart)

# Product protocol contracts.
ninfer_add_test(ninfer_json_input_test
  SOURCES test_json_input.cpp
  LIBRARIES ninfer_serve ninfer_text ninfer_product_prompt_input)
ninfer_add_test(ninfer_openai_schema_test
  SOURCES test_openai_schema.cpp
  LIBRARIES ninfer_serve ninfer_deepseek_v4_1_flash_frontend)
ninfer_add_test(ninfer_serve_stream_http_test
  SOURCES test_serve_stream_http.cpp
  LIBRARIES ninfer_serve CUDA::cudart)
target_include_directories(ninfer_serve_stream_http_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
set_tests_properties(ninfer_serve_stream_http_test PROPERTIES LABELS cpu TIMEOUT 20)
ninfer_add_test(ninfer_responses_schema_test
  SOURCES test_responses_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_response_store_test
  SOURCES test_response_store.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES test_anthropic_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_serve_options_test
  SOURCES test_serve_options.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_cli_options_test
  SOURCES test_cli_options.cpp
          ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp)
target_include_directories(ninfer_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps)
ninfer_add_test(ninfer_product_startup_test
  SOURCES test_product_startup.cpp
  LIBRARIES ninfer_product_startup ninfer_engine CUDA::cudart)
target_include_directories(ninfer_product_startup_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/deepseek_v4_1_flash/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/export)
# Artifact and option preflight; negative Engine startup cases fail before device creation.
set_tests_properties(ninfer_product_startup_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_serve_system_prepend_real_test
  SOURCES test_serve_system_prepend_real.cpp
  LIBRARIES ninfer_serve ninfer_engine)
set_tests_properties(ninfer_serve_system_prepend_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES ninfer_serve)
target_include_directories(ninfer_request_log_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
ninfer_add_test(ninfer_http_error_handler_test
  SOURCES test_http_error_handler.cpp
  LIBRARIES ninfer_serve)
target_include_directories(ninfer_http_error_handler_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
ninfer_add_test(ninfer_http_worker_pool_test
  SOURCES test_http_worker_pool.cpp
  LIBRARIES ninfer_serve)
target_include_directories(ninfer_http_worker_pool_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
ninfer_add_test(ninfer_serve_metrics_test
  SOURCES test_serve_metrics.cpp
  LIBRARIES ninfer_serve)
target_include_directories(ninfer_serve_metrics_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
ninfer_add_test(ninfer_bench_support_test
  SOURCES test_ninfer_bench_support.cpp
          ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b/ninfer_bench_support.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_bench_support_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b)

# Shared Op numerical tests. Target-composed schedule tests are registered separately below.
set(ninfer_op_tests
  a4_activation
  a8_activation
  add_bias
  gelu
  silu_mul
  residual_add
  residual_rmsnorm
  sigmoid_mul
  rmsnorm
  gated_rmsnorm
  l2norm
  gated_delta_net
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  nll_from_logits
  token_logprobs
  gdn_gating
  gdn_gating_proj
  rope
  vision_pos_embed
  vision_attention
  sampling
  grouped_dynamic_conv
  dflash2_path_select
  scalar
  cast
  scatter
  position
  hyper_connection
  stream_mean
  qsa
  bf16_projection
  moe_route
  moe_expert_cache
  moe_expert_cache_fill
  moe_expert_cache_stage
  moe_expert_cache_window
  moe_expert_residency_commit
  moe_experts
  moe_activation_quantize
  moe_expert_partition
  ple)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES ops/test_${op}.cpp
    LIBRARIES ninfer_ops)
endforeach()

# Stateful, fused, and exact-shape Ops remain central even when the current implementation domain
# is one checkpoint/device.
ninfer_add_op_test(ninfer_gqa_attention_test
  SOURCES ops/test_gqa_attention.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_a4_activation_test)
add_test(NAME ninfer_moe_expert_cache_refill_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_moe_expert_cache_test> --refill)
set_tests_properties(ninfer_moe_expert_cache_refill_test PROPERTIES LABELS "kernel;sanitizer;racecheck")
add_test(NAME ninfer_moe_expert_cache_pinned_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_moe_expert_cache_test> --pinned)
set_tests_properties(ninfer_moe_expert_cache_pinned_test PROPERTIES LABELS "kernel;sanitizer;racecheck")
add_test(NAME ninfer_moe_expert_cache_mirrors_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_moe_expert_cache_test> --mirrors)
set_tests_properties(ninfer_moe_expert_cache_mirrors_test PROPERTIES LABELS "kernel;sanitizer;racecheck")
ninfer_add_sanitizer_cases(ninfer_moe_expert_cache_fill_test)
ninfer_add_sanitizer_cases(ninfer_moe_expert_cache_stage_test)
ninfer_add_sanitizer_cases(ninfer_moe_expert_cache_window_test)
ninfer_add_sanitizer_cases(ninfer_moe_expert_residency_commit_test)
ninfer_add_sanitizer_cases(ninfer_moe_expert_partition_test)
ninfer_add_sanitizer_cases(ninfer_moe_experts_test)
ninfer_add_sanitizer_cases(ninfer_moe_activation_quantize_test)
ninfer_add_op_test(ninfer_gqa_xattn_sort_test
  SOURCES ops/test_gqa_xattn_sort.cu
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_swa_test
  SOURCES ops/test_swa.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_history_test
  SOURCES ops/test_gdn_history.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_gdn_history_test)
# The all-layer commit/count cadence belongs to memcheck. Racecheck exercises the
# record's shared-memory chain/tree paths once, keeping instrumentation bounded.
set_property(TEST ninfer_gdn_history_test_sanitizer PROPERTY LABELS sanitizer)
add_test(NAME ninfer_gdn_history_record_racecheck
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_gdn_history_test> --racecheck)
set_property(TEST ninfer_gdn_history_record_racecheck PROPERTY LABELS sanitizer racecheck)
ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES ops/test_prepare_masked_block.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_prepare_ragged_prefix_test
  SOURCES ops/test_prepare_ragged_prefix.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES ops/test_mtp_pack.cpp
  LIBRARIES ninfer_ops)
ninfer_add_linear_test(ninfer_mtp_fc_test ops/test_mtp_fc.cpp)
ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES ops/test_mtp_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES ops/test_speculative_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_speculative_rollback_token_counts_test
  SOURCES ops/test_speculative_rollback_token_counts.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_s8_a8_test
  SOURCES ops/linear/test_s8_a8.cpp ops/linear/s8_a8_test_common.cpp
  LIBRARIES ninfer_ops)
set_property(TEST ninfer_linear_s8_a8_test APPEND PROPERTY LABELS slow)
ninfer_add_op_test(ninfer_linear_pair_s8_a8_test
  SOURCES ops/linear_pair/test_s8_a8.cpp ops/linear/s8_a8_test_common.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_linear_pair_s8_a8_test)
ninfer_add_op_test(ninfer_grouped_linear_test
  SOURCES ops/test_grouped_linear.cpp ops/linear/s8_a8_test_common.cpp
  LIBRARIES ninfer_ops)
# iq_clamped_experts: the DeepSeek-V4.1-Flash routed experts on the RTX 5090 against an FP64
# oracle for every layer codec pair; the --real case binds eight records per codec pair of the
# artifact named by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and skips without it.
ninfer_add_op_test(ninfer_iq_clamped_experts_test
  SOURCES ops/test_iq_clamped_experts.cpp
  LIBRARIES ninfer_ops ninfer_artifact)
set_property(TEST ninfer_iq_clamped_experts_test APPEND PROPERTY LABELS slow)
ninfer_add_sanitizer_cases(ninfer_iq_clamped_experts_test)
add_test(NAME ninfer_iq_clamped_experts_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_iq_clamped_experts_test> --real)
set_tests_properties(ninfer_iq_clamped_experts_real_test PROPERTIES
  LABELS "kernel;slow" SKIP_RETURN_CODE 77)
# Record tables with fewer experts than the cal1 core.
add_test(NAME ninfer_iq_clamped_experts_narrow_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_iq_clamped_experts_test> --narrow)
set_tests_properties(ninfer_iq_clamped_experts_narrow_test PROPERTIES
  LABELS kernel SKIP_RETURN_CODE 77)
ninfer_add_op_test(ninfer_iq_lane_decode_test SOURCES ops/test_iq_lane_decode.cu)
ninfer_add_test(ninfer_mxb3_record_reference_test SOURCES ops/test_mxb3_record_reference.cpp)
set_property(TEST ninfer_mxb3_record_reference_test APPEND PROPERTY LABELS cpu)
ninfer_add_test(ninfer_vq4b6_record_reference_test SOURCES ops/test_vq4b6_record_reference.cpp)
set_property(TEST ninfer_vq4b6_record_reference_test APPEND PROPERTY LABELS cpu)
ninfer_add_test(ninfer_vq4b7_record_reference_test SOURCES ops/test_vq4b7_record_reference.cpp)
set_property(TEST ninfer_vq4b7_record_reference_test APPEND PROPERTY LABELS cpu)
ninfer_add_test(ninfer_mxfp4_lane_test SOURCES ops/test_mxfp4_lane.cpp)
set_property(TEST ninfer_mxfp4_lane_test APPEND PROPERTY LABELS cpu)
ninfer_add_test(ninfer_mxb3_lane_test SOURCES ops/test_mxb3_lane.cpp)
set_property(TEST ninfer_mxb3_lane_test APPEND PROPERTY LABELS cpu)
ninfer_add_test(ninfer_vq4_lane_test SOURCES ops/test_vq4_lane.cpp)
set_property(TEST ninfer_vq4_lane_test APPEND PROPERTY LABELS cpu)
ninfer_add_op_test(ninfer_iq_expert_partition_test
  SOURCES ops/test_iq_expert_partition.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_iq_pair_round_partition_test
  SOURCES ops/test_iq_pair_round_partition.cpp
  LIBRARIES ninfer_ops)
add_test(NAME ninfer_iq_pair_round_partition_cpu_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_iq_pair_round_partition_test> --cpu)
set_tests_properties(ninfer_iq_pair_round_partition_cpu_test PROPERTIES LABELS cpu)
ninfer_add_sanitizer_cases(ninfer_iq_pair_round_partition_test)
# About sixty small launches of every partition, prefill-route and route-count kernel: the sweep
# joins the sanitizer and racecheck sets unchanged. The lane decode test's kernel is a test harness
# around device functions that iq_clamped_experts' sanitizer cases run in production kernels.
set_property(TEST ninfer_iq_expert_partition_test APPEND PROPERTY LABELS sanitizer racecheck)
ninfer_add_op_test(ninfer_i8g32_quantize_test
  SOURCES ops/test_i8g32_quantize.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_rmsnorm_i8g32_test
  SOURCES ops/test_rmsnorm_i8g32.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_rmsnorm_i8g32_test)
ninfer_add_op_test(ninfer_kv_row_encode_test
  SOURCES ops/test_kv_row_encode.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_kv_row_encode_test)
ninfer_add_op_test(ninfer_dspark_draft_sample_test
  SOURCES ops/test_dspark_draft_sample.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_dspark_draft_sample_test)
ninfer_add_op_test(ninfer_sparse_mqa_state_test
  SOURCES ops/test_sparse_mqa_state.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_sparse_mqa_state_test)
ninfer_add_op_test(ninfer_sparse_mqa_attention_test
  SOURCES ops/test_sparse_mqa_attention.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_sparse_mqa_attention_test)
ninfer_add_op_test(ninfer_index_select_test
  SOURCES ops/test_index_select.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_index_select_test)
ninfer_add_op_test(ninfer_mhc_test
  SOURCES ops/test_mhc.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_mhc_test)
ninfer_add_op_test(ninfer_engram_activation_test
  SOURCES ops/test_engram_activation.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_engram_activation_test)
ninfer_add_op_test(ninfer_sqrt_softplus_route_test
  SOURCES ops/test_sqrt_softplus_route.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_sqrt_softplus_route_test)
ninfer_add_linear_test(ninfer_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
ninfer_add_linear_test(ninfer_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_fp8_a16_test ops/linear/test_fp8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
ninfer_add_op_test(ninfer_nvfp4_codec_test SOURCES ops/test_nvfp4_codec.cu LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_attn_input_proj_test
  SOURCES ops/test_attn_input_proj.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_test
  SOURCES ops/test_gdn_input_proj.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES ops/test_gdn_input_proj_conv_snapshot.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES ops/test_gdn_input_proj_conv_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES ops/test_gated_delta_net_replay_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES ops/test_gdn_replay_fold.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_replay_record_pending_test
  SOURCES ops/test_gdn_replay_record_pending.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_add_bf16_a16_test
  ops/linear_add/test_bf16_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_op_test(ninfer_linear_add_nvfp4_test
  SOURCES ops/linear_add/test_nvfp4.cpp
  LIBRARIES ninfer_ops)
ninfer_add_sanitizer_cases(ninfer_linear_add_nvfp4_test)
ninfer_add_op_test(ninfer_linear_add_fp8_test
  SOURCES ops/linear_add/test_fp8.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_fp8_test
  ops/linear_swiglu/test_fp8.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_pair_w8_a16_test
  ops/linear_pair/test_w8_a16.cpp
  ops/linear_pair/linear_pair_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_nvfp4_test
  ops/linear_swiglu/test_nvfp4.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

ninfer_add_test(ninfer_qwen3_6_27b_visual_scatter_test
  SOURCES targets/qwen3_6_27b/test_visual_scatter.cpp
  LIBRARIES ninfer_engine ninfer_core)

# These tests deliberately compile against the exact target's internal contracts; the target does
# not export impl/ to ordinary consumers.
set(ninfer_qwen3_6_27b_internal_tests
  ninfer_qwen3_6_27b_visual_scatter_test)
foreach(test_target IN LISTS ninfer_qwen3_6_27b_internal_tests)
  target_include_directories(${test_target} PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
endforeach()

# Sanitizer set: the tests the compute-sanitizer gates run. It covers the Ops the qwen3.8-27b
# NVFP4 DFlash2 flow dispatches, text-only with NVFP4 KV, and, labelled where their tests are
# defined above, RTX 5090 Ops of the other targets (Flash-Next's routed-expert Ops; DeepSeek-
# V4.1-Flash's attention, mHC, Engram, routing, DSpark and IQ routed-expert Ops). A test whose full
# sweep is too slow or too large under compute-sanitizer contributes its `--sanitizer` cases
# instead; the rest run unchanged. An Op added to the 27B flow adds its test here.
#
# `sanitizer` (memcheck and initcheck) is the whole set. `racecheck` is the part that is also
# quick under racecheck, which tracks every shared-memory access; the GEMM-heavy linear and
# projection sweeps take 5 to 50 minutes each under it and stay outside that label.
ninfer_add_sanitizer_cases(ninfer_sampling_test)
ninfer_add_sanitizer_cases(ninfer_argmax_test)
ninfer_add_sanitizer_cases(ninfer_token_logprobs_test)
ninfer_add_sanitizer_cases(ninfer_speculative_round_test)
ninfer_add_sanitizer_cases(ninfer_gqa_attention_test)
ninfer_add_sanitizer_cases(ninfer_attn_input_proj_test)
ninfer_add_sanitizer_cases(ninfer_a8_activation_test)
ninfer_add_sanitizer_cases(ninfer_normalized_rope_kv_append_test)
ninfer_add_sanitizer_cases(ninfer_linear_kv_projection_test)
set_property(TEST ninfer_linear_kv_projection_test_sanitizer PROPERTY LABELS sanitizer)
set(ninfer_sanitizer_racecheck_tests
  ninfer_layer_norm_test
  ninfer_kv_cache_test
  ninfer_kv_ram_cache_test
  ninfer_embedding_test
  ninfer_rmsnorm_test
  ninfer_dual_rmsnorm_test
  ninfer_gated_rmsnorm_test
  ninfer_rope_test
  ninfer_position_test
  ninfer_scalar_test
  ninfer_scatter_test
  ninfer_sigmoid_mul_test
  ninfer_silu_mul_test
  ninfer_residual_add_test
  ninfer_causal_conv1d_silu_test
  ninfer_gated_delta_net_test
  ninfer_gated_delta_net_replay_record_test
  ninfer_gdn_replay_fold_test
  ninfer_gdn_replay_record_pending_test
  ninfer_gdn_gating_proj_test
  ninfer_prepare_masked_block_test
  ninfer_prepare_ragged_prefix_test
  ninfer_grouped_dynamic_conv_test
  ninfer_swa_test
  ninfer_dflash2_path_select_test)
set(ninfer_sanitizer_memcheck_only_tests
  ninfer_gdn_input_proj_test
  ninfer_gdn_input_proj_conv_record_test
  ninfer_linear_nvfp4_a16_test
  ninfer_linear_nvfp4_a4_test
  ninfer_linear_w8_a16_test
  ninfer_linear_q4_a16_test
  ninfer_linear_add_nvfp4_test
  ninfer_linear_add_bf16_a16_test
  ninfer_linear_swiglu_nvfp4_test)
set_property(TEST ${ninfer_sanitizer_racecheck_tests}
  APPEND PROPERTY LABELS sanitizer racecheck)
set_property(TEST ${ninfer_sanitizer_memcheck_only_tests}
  APPEND PROPERTY LABELS sanitizer)

# Tests that run for minutes. `./scripts/run-unit-tests.sh --fast` skips them. The attention
# sanitizer cases stay slow because their host oracle dominates.
set_property(TEST
    ninfer_gqa_attention_test
    ninfer_gqa_attention_test_sanitizer
    ninfer_speculative_round_test
    ninfer_attn_input_proj_test
  APPEND PROPERTY LABELS slow)

add_test(NAME ninfer_qwen3_8_27b_live_continuation_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_qwen3_6_27b_recovery_kv_real_test>
    --live-continuation)
set_tests_properties(ninfer_qwen3_8_27b_live_continuation_real_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_qwen3_8_27b_live_allocation_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_qwen3_6_27b_recovery_kv_real_test>
    --live-allocation all)
set_tests_properties(ninfer_qwen3_8_27b_live_allocation_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME ninfer_qwen3_8_27b_capture_allocation_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_qwen3_6_27b_ram_real_test>
    --case capture-allocation)
set_tests_properties(ninfer_qwen3_8_27b_capture_allocation_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 300)


ninfer_add_test(ninfer_kv_pressure_policy_test SOURCES test_kv_pressure_policy.cpp)

add_test(NAME ninfer_qwen3_8_27b_eight_windows_real_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_qwen3_6_27b_cache_admission_real_test>
    --eight-windows)
set_tests_properties(ninfer_qwen3_8_27b_eight_windows_real_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# All 2^32 FP32 patterns, about 13 CPU seconds on eight threads.
add_executable(ninfer_bf16_round_test ops/test_bf16_round.cpp)
target_include_directories(ninfer_bf16_round_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ninfer_bf16_round_test PRIVATE Threads::Threads)
add_test(NAME ninfer_bf16_round_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_bf16_round_test>)
set_tests_properties(ninfer_bf16_round_test PROPERTIES LABELS cpu)

# The decode mailbox's wire codec is host/device-neutral C++, so its exact oracle runs in every
# build, with or without the HIP expert helper.
add_executable(ninfer_expert_mailbox_word_test test_expert_mailbox_word.cpp)
target_include_directories(ninfer_expert_mailbox_word_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME ninfer_expert_mailbox_word_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_word_test>)
set_tests_properties(ninfer_expert_mailbox_word_test PROPERTIES LABELS cpu)

ninfer_add_test(ninfer_expert_partial_fault_test
  SOURCES test_expert_partial_fault.cpp
  LIBRARIES ninfer_expert_offload)
set_tests_properties(ninfer_expert_partial_fault_test PROPERTIES LABELS cpu)

# The helper set's host-side ordering, against mock mailboxes with no device runtimes.
add_executable(ninfer_expert_helper_round_coordination_test test_expert_helper_round_coordination.cpp)
target_include_directories(ninfer_expert_helper_round_coordination_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME ninfer_expert_helper_round_coordination_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_helper_round_coordination_test>)
set_tests_properties(ninfer_expert_helper_round_coordination_test PROPERTIES LABELS cpu)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  # The separate mailbox transfer control is in the HIP-enabled build; the mock needs only CUDA.
  ninfer_add_op_test(ninfer_iq_pair_mailbox_test
    SOURCES ops/test_iq_pair_mailbox.cpp
    LIBRARIES ninfer_ops)
  add_test(NAME ninfer_iq_pair_mailbox_cpu_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_iq_pair_mailbox_test> --cpu)
  set_tests_properties(ninfer_iq_pair_mailbox_cpu_test PROPERTIES LABELS cpu)
  ninfer_add_sanitizer_cases(ninfer_iq_pair_mailbox_test)

  ninfer_add_test(ninfer_expert_helper_custom_banks_test
    SOURCES test_expert_helper_custom_banks.cpp
    LIBRARIES ninfer_expert_offload)
  set_tests_properties(ninfer_expert_helper_custom_banks_test PROPERTIES LABELS cpu)

  # Adaptive residency's executor against a simulated device: host code only, no GPU.
  ninfer_add_test(ninfer_flash_next_expert_movement_test
    SOURCES targets/qwen3_8_flash_next/test_expert_movement.cpp
    LIBRARIES ninfer_qwen3_8_flash_next)
  set_tests_properties(ninfer_flash_next_expert_movement_test PROPERTIES LABELS cpu)

  add_test(NAME ninfer_qwen3_8_flash_next_helper_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_qwen3_8_flash_next_engine_real_test> --helper-smoke)
  set_tests_properties(ninfer_qwen3_8_flash_next_helper_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 480)

  # deepseek-v4.1-flash with its R9700 expert helper (NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI) on the
  # real artifact and Engram tier: injected helper faults at Engine and Program level, and adaptive
  # residency under a stress schedule. One process per mode: the residency fault retains the
  # helper's memory until exit, and a failed mode cannot leave state behind for the next.
  add_executable(ninfer_deepseek_v4_1_flash_helper_real_test
    targets/deepseek_v4_1_flash/test_helper_real.cpp)
  ninfer_internal_includes(ninfer_deepseek_v4_1_flash_helper_real_test)
  target_include_directories(ninfer_deepseek_v4_1_flash_helper_real_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src/targets/deepseek_v4_1_flash/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/export)
  target_link_libraries(ninfer_deepseek_v4_1_flash_helper_real_test PRIVATE
    ninfer_engine ninfer_deepseek_v4_1_flash)
  foreach(mode IN ITEMS engine-fault pair-replay-fault program-fault program-partial-fault
      failed-round-fault engine-partial-fault record-recheck residency-fault residency-schedule)
    string(REPLACE "-" "_" test_mode "${mode}")
    add_test(NAME ninfer_deepseek_v4_1_flash_helper_${test_mode}_real_test
      COMMAND ${NINFER_TEST_LAUNCHER}
        $<TARGET_FILE:ninfer_deepseek_v4_1_flash_helper_real_test> --${mode})
    set_tests_properties(ninfer_deepseek_v4_1_flash_helper_${test_mode}_real_test PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "cuda;hip" TIMEOUT 1200)
  endforeach()

  add_library(ninfer_expert_mailbox_test_hip OBJECT test_expert_mailbox_hip.hip)
  ninfer_hip_target(ninfer_expert_mailbox_test_hip)
  ninfer_add_test(ninfer_expert_mailbox_test
    SOURCES test_expert_mailbox.cpp test_expert_mailbox_cuda.cu
      $<TARGET_OBJECTS:ninfer_expert_mailbox_test_hip>
    LIBRARIES ninfer_qwen3_8_flash_next Threads::Threads)
  target_include_directories(ninfer_expert_mailbox_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/impl)
  set_target_properties(ninfer_expert_mailbox_test PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME ninfer_expert_mailbox_prefill_sparse_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-sparse)
  set_tests_properties(ninfer_expert_mailbox_prefill_sparse_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_prefill_blocked_acquire_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-blocked-acquire)
  set_tests_properties(ninfer_expert_mailbox_prefill_blocked_acquire_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 45)
  add_test(NAME ninfer_expert_mailbox_prefill_cancel_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-cancel)
  set_tests_properties(ninfer_expert_mailbox_prefill_cancel_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  set_tests_properties(ninfer_expert_mailbox_test PROPERTIES LABELS "cuda;hip;slow" TIMEOUT 240)
  add_test(NAME ninfer_expert_mailbox_host_exception_reuse_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> host-exception-reuse)
  set_tests_properties(ninfer_expert_mailbox_host_exception_reuse_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_split_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> split)
  set_tests_properties(ninfer_expert_mailbox_split_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_shared_host_alias_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> shared-host-alias)
  set_tests_properties(ninfer_expert_mailbox_shared_host_alias_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60)
  add_test(NAME ninfer_expert_mailbox_host_abort_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> host-abort)
  set_tests_properties(ninfer_expert_mailbox_host_abort_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60)
  # The DeepSeek-V4.1-Flash geometry: scale planes, six routes, 10,240-byte responses, 40 layers.
  add_test(NAME ninfer_expert_mailbox_iq_geometry_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> iq-geometry)
  set_tests_properties(ninfer_expert_mailbox_iq_geometry_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 120)
  add_test(NAME ninfer_expert_mailbox_iq_mapped_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> iq-mapped)
  set_tests_properties(ninfer_expert_mailbox_iq_mapped_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 120)
  add_test(NAME ninfer_expert_mailbox_iq_mapped_failures_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> iq-mapped-failures)
  set_tests_properties(ninfer_expert_mailbox_iq_mapped_failures_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 60)
  # The decode publication word's 8-byte racing-read atomicity across both links, under copies.
  add_test(NAME ninfer_expert_mailbox_word_atomicity_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> word-atomicity)
  set_tests_properties(ninfer_expert_mailbox_word_atomicity_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 300)
  # A request 70 s late, past the 5 s response wait and the 60 s until Linux resets a stuck drive.
  add_test(NAME ninfer_expert_mailbox_slow_request_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> slow-request)
  set_tests_properties(ninfer_expert_mailbox_slow_request_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 120)
  # Poisons its CUDA context, so it needs its own process.
  add_test(NAME ninfer_expert_mailbox_late_cuda_fault_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> late-cuda-fault)
  set_tests_properties(ninfer_expert_mailbox_late_cuda_fault_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 120)
  # Preloaded into a server by out/tmp-prod/deepseek_disk_stall_check.py.
  add_library(ninfer_slow_pread SHARED slow_pread.cpp)
  add_test(NAME ninfer_expert_mailbox_late_finish_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> late-finish)
  set_tests_properties(ninfer_expert_mailbox_late_finish_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 90)
  # Deliberate context poisoning belongs in its own process, never the sanitizer replay suite.
  add_test(NAME ninfer_expert_mailbox_async_error_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> async-error)
  set_tests_properties(ninfer_expert_mailbox_async_error_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 30)
  add_test(NAME ninfer_expert_mailbox_prefill_cuda_fault_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-cuda-fault)
  set_tests_properties(ninfer_expert_mailbox_prefill_cuda_fault_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 30)
  # One 30 s prefill wait deadline, then prompt exits of the queued acquires.
  add_test(NAME ninfer_expert_mailbox_prefill_stall_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-stall)
  set_tests_properties(ninfer_expert_mailbox_prefill_stall_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 75)
  # The same bound from the helper side: one HIP import deadline, then prompt exits.
  add_test(NAME ninfer_expert_mailbox_prefill_hip_stall_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-hip-stall)
  set_tests_properties(ninfer_expert_mailbox_prefill_hip_stall_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 75)

  # Keep the placement oracle independent of both GPU runtimes.
  set(helper_runtime_dir ${PROJECT_SOURCE_DIR}/src/runtime/expert_offload)
  add_executable(ninfer_flash_next_helper_placement_test
    targets/test_flash_next_helper_placement.cpp
    ${helper_runtime_dir}/expert_helper_placement.cpp)
  # The compiled routing counts the placement is checked on are Flash-Next's.
  target_include_directories(ninfer_flash_next_helper_placement_test PRIVATE
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/impl)
  add_test(NAME ninfer_flash_next_helper_placement_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_flash_next_helper_placement_test>)
  set_tests_properties(ninfer_flash_next_helper_placement_test PROPERTIES LABELS cpu)

  # The two-helper role rule over fake sysfs trees; no device runtime.
  add_executable(ninfer_flash_next_helper_roles_test targets/test_flash_next_helper_roles.cpp)
  target_link_libraries(ninfer_flash_next_helper_roles_test PRIVATE ninfer_target_startup ninfer_engine)
  target_include_directories(ninfer_flash_next_helper_roles_test PRIVATE
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/targets/deepseek_v4_1_flash/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
  add_test(NAME ninfer_flash_next_helper_roles_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_flash_next_helper_roles_test>)
  set_tests_properties(ninfer_flash_next_helper_roles_test PROPERTIES LABELS cpu)

  # This executable must remain runnable with the NVIDIA device unavailable: no CUDA archive or
  # runtime dependency, including transitively through the complete Flash-Next runtime.
  ninfer_add_test(ninfer_flash_next_helper_upload_test
    SOURCES targets/test_flash_next_helper_upload.cpp
      ${helper_runtime_dir}/expert_helper_upload.cpp
      ${helper_runtime_dir}/expert_helper_placement.cpp
    LIBRARIES ninfer_hip_core)
  set_target_properties(ninfer_flash_next_helper_upload_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_flash_next_helper_upload_test PROPERTIES LABELS hip TIMEOUT 90)
  add_test(NAME ninfer_expert_helper_upload_cpu_test
    COMMAND ninfer_flash_next_helper_upload_test --cpu)
  set_tests_properties(ninfer_expert_helper_upload_cpu_test PROPERTIES LABELS cpu TIMEOUT 10)

  ninfer_add_test(ninfer_flash_next_helper_graph_test
    SOURCES targets/test_flash_next_helper_graph.cpp
    LIBRARIES ninfer_qwen3_8_flash_next)
  set_target_properties(ninfer_flash_next_helper_graph_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_flash_next_helper_graph_test PROPERTIES LABELS "cuda;hip" TIMEOUT 120)

  # Runs on the R9700 (the first gfx1201 device); labelled `hip` so CUDA-only runs can exclude it.
  add_executable(ninfer_iq_clamped_experts_helper_test ops/r9700/test_iq_clamped_experts_helper.hip)
  ninfer_hip_target(ninfer_iq_clamped_experts_helper_test)
  target_include_directories(ninfer_iq_clamped_experts_helper_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ninfer_iq_clamped_experts_helper_test PRIVATE -ffp-contract=off)
  target_link_libraries(ninfer_iq_clamped_experts_helper_test PRIVATE ninfer_hip_ops ninfer_artifact Threads::Threads)
  add_test(NAME ninfer_iq_clamped_experts_helper_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test>)
  set_tests_properties(ninfer_iq_clamped_experts_helper_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_mxfp4_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --mxfp4)
  set_tests_properties(ninfer_iq_clamped_experts_helper_mxfp4_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_mxb3_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --mxb3)
  set_tests_properties(ninfer_iq_clamped_experts_helper_mxb3_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_damaged_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --damaged)
  set_tests_properties(ninfer_iq_clamped_experts_helper_damaged_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_narrow_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --narrow)
  set_tests_properties(ninfer_iq_clamped_experts_helper_narrow_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_vq4b6_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --vq4b6)
  set_tests_properties(ninfer_iq_clamped_experts_helper_vq4b6_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  add_test(NAME ninfer_iq_clamped_experts_helper_vq4b7_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --vq4b7)
  set_tests_properties(ninfer_iq_clamped_experts_helper_vq4b7_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
  # The same criteria over eight records of one layer per codec pair of the real artifact
  # (NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS), which must repack to their stored bytes.
  add_test(NAME ninfer_iq_clamped_experts_helper_real_test
    COMMAND $<TARGET_FILE:ninfer_iq_clamped_experts_helper_test> --real)
  set_tests_properties(ninfer_iq_clamped_experts_helper_real_test PROPERTIES
    LABELS "kernel;hip" TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # Runs on the R9700 (the first gfx1201 device); labelled `hip` so CUDA-only runs can exclude it.
  add_executable(ninfer_moe_helper_experts_test ops/r9700/test_moe_helper_experts.hip)
  ninfer_hip_target(ninfer_moe_helper_experts_test)
  target_include_directories(ninfer_moe_helper_experts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ninfer_moe_helper_experts_test PRIVATE -ffp-contract=off)
  target_link_libraries(ninfer_moe_helper_experts_test PRIVATE ninfer_hip_ops Threads::Threads)
  add_test(NAME ninfer_moe_helper_experts_test
    COMMAND $<TARGET_FILE:ninfer_moe_helper_experts_test>)
  set_tests_properties(ninfer_moe_helper_experts_test PROPERTIES LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
endif()
