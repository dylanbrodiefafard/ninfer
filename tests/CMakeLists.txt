find_package(Python3 REQUIRED COMPONENTS Interpreter)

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

# NO_DEFAULT_TEST builds the executable without registering its argument-free run; the caller
# registers its modes.
function(ninfer_add_test name)
  cmake_parse_arguments(arg "NEEDS_SOURCE_DIR;NO_DEFAULT_TEST" "" "SOURCES;LIBRARIES" ${ARGN})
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
  if(NOT arg_NO_DEFAULT_TEST)
    add_test(NAME ${name} COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:${name}>)
  endif()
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
# The Mistral 5 family's expert cache policy: host only, no GPU runtime linked.
add_executable(ninfer_mistral5_expert_cache_policy_test
  targets/mistral5/test_expert_cache_policy.cpp)
target_link_libraries(ninfer_mistral5_expert_cache_policy_test PRIVATE
  ninfer_mistral5_expert_cache_policy)
add_test(NAME ninfer_mistral5_expert_cache_policy_test COMMAND ${NINFER_TEST_LAUNCHER}
  $<TARGET_FILE:ninfer_mistral5_expert_cache_policy_test>)
set_tests_properties(ninfer_mistral5_expert_cache_policy_test PROPERTIES LABELS cpu)
# The expert helper's placement planner and split masks: host code only, no GPU.
ninfer_add_test(ninfer_mistral5_nano_expert_placement_test
  SOURCES targets/mistral5_nano/test_expert_placement_planner.cpp
  LIBRARIES ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_expert_placement_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_expert_placement_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_mistral5_nano_expert_counts_file_test
  SOURCES targets/mistral5_nano/test_expert_counts_file.cpp
  LIBRARIES ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_expert_counts_file_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_expert_counts_file_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_mistral5_nano_expert_counts_history_test
  SOURCES targets/mistral5_nano/test_expert_counts_history.cpp
  LIBRARIES ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_expert_counts_history_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_expert_counts_history_test PROPERTIES LABELS cpu)
# Experimental Qwen3.8-Flash-Next runtime pieces (CPU and direct I/O; no GPU).
# Helper startup's fixed-cache budget: header-only arithmetic, no GPU runtime linked.
add_executable(ninfer_flash_next_graph_memory_test targets/qwen3_8_flash_next/test_graph_memory.cpp)
target_include_directories(ninfer_flash_next_graph_memory_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME ninfer_flash_next_graph_memory_test COMMAND ${NINFER_TEST_LAUNCHER}
  $<TARGET_FILE:ninfer_flash_next_graph_memory_test>)
set_tests_properties(ninfer_flash_next_graph_memory_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_route_profile_test
  SOURCES targets/qwen3_8_flash_next/test_expert_route_profile.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
ninfer_add_test(ninfer_flash_next_speculation_log_test
  SOURCES targets/qwen3_8_flash_next/test_speculation_log.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_speculation_log_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_round_timing_test
  SOURCES targets/qwen3_8_flash_next/test_round_timing.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_round_timing_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_flash_next_expert_side_table_test
  SOURCES targets/qwen3_8_flash_next/test_expert_side_table.cpp
  LIBRARIES ninfer_qwen3_8_flash_next)
set_tests_properties(ninfer_flash_next_expert_side_table_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_moe_mxfp4_decode_test
  SOURCES ops/test_moe_mxfp4_decode.cpp)
set_tests_properties(ninfer_moe_mxfp4_decode_test PROPERTIES LABELS cpu)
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
target_compile_definitions(ninfer_qwen3_8_flash_next_engine_real_test PRIVATE
  NINFER_REAL_TEST_ENV="NINFER_QWEN3_8_FLASH_NEXT")
# The Flash-Next tests include the Qwen4 family runtime as that leaf
# (src/targets/qwen4/impl/leaf.h).
foreach(flash_next_test IN ITEMS
    ninfer_flash_next_graph_memory_test ninfer_flash_next_expert_route_profile_test
    ninfer_flash_next_speculation_log_test ninfer_flash_next_round_timing_test
    ninfer_flash_next_expert_side_table_test ninfer_flash_next_expert_directory_test
    ninfer_flash_next_expert_movement_policy_test ninfer_flash_next_ngram_table_test
    ninfer_flash_next_ple_feeder_test
    ninfer_flash_next_flex_demand_test ninfer_flash_next_state_test ninfer_flash_next_kv_tiers_test
    ninfer_flash_next_expert_record_source_test ninfer_flash_next_expert_residency_test
    ninfer_flash_next_kv_extents_test ninfer_qwen3_8_flash_next_engine_real_test)
  ninfer_qwen4_leaf(${flash_next_test} qwen3_8_flash_next MODEL PACKAGE)
endforeach()
# Binds the real Qwen4-35B-A3B artifact (about 19 GiB of device weights) and checks every view.
ninfer_add_test(ninfer_qwen4_35b_a3b_bind_real_test
  SOURCES targets/qwen4_35b_a3b/test_bind_real.cpp
  LIBRARIES ninfer_qwen4_35b_a3b ninfer_engine)
ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b_bind_real_test qwen4_35b_a3b MODEL)
target_include_directories(ninfer_qwen4_35b_a3b_bind_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_qwen4_35b_a3b_bind_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The Mistral 5 Nano Program's lane lifecycle on the real artifact: batched against solo decode,
# forks and continuation-image reuse (tests/targets/mistral5_nano/test_program_real.cpp).
ninfer_add_test(ninfer_mistral5_nano_program_real_test
  SOURCES targets/mistral5_nano/test_program_real.cpp
  LIBRARIES ninfer_mistral5_nano ninfer_engine)
ninfer_mistral5_leaf(ninfer_mistral5_nano_program_real_test mistral5_nano)
target_include_directories(ninfer_mistral5_nano_program_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_mistral5_nano_program_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The expert helpers' split of the forward pass, with a stand-in for the helpers on the primary.
ninfer_add_test(ninfer_mistral5_nano_forward_split_real_test NEEDS_SOURCE_DIR
  SOURCES targets/mistral5_nano/test_forward_split_real.cpp
  LIBRARIES ninfer_mistral5_nano ninfer_engine)
ninfer_mistral5_leaf(ninfer_mistral5_nano_forward_split_real_test mistral5_nano)
target_include_directories(ninfer_mistral5_nano_forward_split_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
set_tests_properties(ninfer_mistral5_nano_forward_split_real_test PROPERTIES SKIP_RETURN_CODE 77)
# How much a prefill and decode rounds gain by running at the same time on the RTX 5090: a
# measurement, run by hand (tests/targets/mistral5_nano/bench_overlap.cpp).
ninfer_add_test(ninfer_mistral5_nano_overlap_bench NO_DEFAULT_TEST
  SOURCES targets/mistral5_nano/bench_overlap.cpp targets/mistral5_nano/bench_overlap_hold.cu
  LIBRARIES ninfer_mistral5_nano ninfer_engine)
ninfer_mistral5_leaf(ninfer_mistral5_nano_overlap_bench mistral5_nano)
target_include_directories(ninfer_mistral5_nano_overlap_bench PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
# The helper mode's expert memory on the primary alone, with a sparse stand-in for the artifact.
ninfer_add_test(ninfer_mistral5_nano_expert_cache_residency_test
  SOURCES targets/mistral5_nano/test_expert_cache_residency.cpp
    targets/mistral5_nano/test_expert_cache_residency_read.cu
  LIBRARIES ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_expert_cache_residency_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_expert_cache_residency_test PROPERTIES
  SKIP_RETURN_CODE 77 LABELS cuda TIMEOUT 300)
# The lanes' state while a round's fold is still queued on another stream; no artifact.
ninfer_add_test(ninfer_mistral5_nano_state_fold_test
  SOURCES targets/mistral5_nano/test_state_fold.cpp
  LIBRARIES ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_state_fold_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_state_fold_test PROPERTIES
  SKIP_RETURN_CODE 77 LABELS cuda)
# The draft limit of wide mistral5-nano rounds: host arithmetic and the chain controller.
ninfer_add_test(ninfer_mistral5_nano_round_columns_test
  SOURCES targets/mistral5_nano/test_round_columns.cpp)
ninfer_mistral5_leaf(ninfer_mistral5_nano_round_columns_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_round_columns_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_mistral5_nano_routed_prepare_test
  SOURCES targets/mistral5_nano/test_routed_prepare.cpp)
ninfer_mistral5_leaf(ninfer_mistral5_nano_routed_prepare_test mistral5_nano)
set_tests_properties(ninfer_mistral5_nano_routed_prepare_test PROPERTIES LABELS cpu)
# mistral5-nano through the public Engine on the real artifact: concurrency, retention, RAM/SSD
# tiers and live suspension, one Engine per mode, each without and with the MTP drafter
# (tests/targets/mistral5_nano/test_engine_real.cpp).
ninfer_add_test(ninfer_mistral5_nano_engine_real_test NO_DEFAULT_TEST NEEDS_SOURCE_DIR
  SOURCES targets/mistral5_nano/test_engine_real.cpp
  LIBRARIES ninfer_engine ninfer_mistral5_nano)
ninfer_mistral5_leaf(ninfer_mistral5_nano_engine_real_test mistral5_nano PACKAGE)
target_include_directories(ninfer_mistral5_nano_engine_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/mistral5_nano/export)
foreach(mode IN ITEMS engine live-tiers)
  string(REPLACE "-" "_" test_mode "${mode}")
  add_test(NAME ninfer_mistral5_nano_${test_mode}_rescored_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --${mode} --mtp --rescored)
  set_tests_properties(ninfer_mistral5_nano_${test_mode}_rescored_real_test
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endforeach()
add_test(NAME ninfer_mistral5_nano_masked_rescored_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --masked-mtp --rescored)
set_tests_properties(ninfer_mistral5_nano_masked_rescored_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
foreach(mode IN ITEMS engine retained ram-tiers disk-tiers live-tiers loops)
  string(REPLACE "-" "_" test_mode "${mode}")
  add_test(NAME ninfer_mistral5_nano_${test_mode}_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --${mode})
  add_test(NAME ninfer_mistral5_nano_${test_mode}_mtp_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --${mode} --mtp)
  set_tests_properties(ninfer_mistral5_nano_${test_mode}_real_test
    ninfer_mistral5_nano_${test_mode}_mtp_real_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endforeach()
add_test(NAME ninfer_mistral5_nano_masked_mtp_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --masked-mtp)
set_tests_properties(ninfer_mistral5_nano_masked_mtp_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME ninfer_mistral5_nano_tool_calls_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --tool-calls)
set_tests_properties(ninfer_mistral5_nano_tool_calls_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 300)
# The real-artifact Engine and Program suite again as the Qwen4-35B-A3B leaf (its helper, mirror
# and F3 modes compile only for Flash-Next, its resident-tail and automatic-pool modes only for
# this leaf). Only the
# exact-parity, verification-floor and DFlash2 modes below are registered: the default suite's B1/B4 teacher-forcing bounds are Flash-Next
# measurements. The DFlash2 modes need the companion artifact
# (docs/maintainer/qwen4-35b-a3b-artifact.md, Section 11); dflash-acceptance's threshold is this
# leaf's drafter, so Flash-Next does not register it.
ninfer_add_test(ninfer_qwen4_35b_a3b_engine_real_test NO_DEFAULT_TEST
  SOURCES targets/qwen3_8_flash_next/test_engine_real.cpp
  LIBRARIES ninfer_engine ninfer_qwen4_35b_a3b)
ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b_engine_real_test qwen4_35b_a3b MODEL PACKAGE)
target_include_directories(ninfer_qwen4_35b_a3b_engine_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
target_compile_definitions(ninfer_qwen4_35b_a3b_engine_real_test PRIVATE
  NINFER_REAL_TEST_ENV="NINFER_QWEN4_35B_A3B")
foreach(mode IN ITEMS program-parity reuse-parity verify-parity resident-tail automatic-pool
                     dflash-program
                     dflash-engine dflash-acceptance dflash-retained dflash-ram-tiers dflash-disk-tiers
                     dflash-live-tiers)
  string(REPLACE "-" "_" test_mode "${mode}")
  add_test(NAME ninfer_qwen4_35b_a3b_${test_mode}_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_qwen4_35b_a3b_engine_real_test> --${mode})
  set_tests_properties(ninfer_qwen4_35b_a3b_${test_mode}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1800)
endforeach()
# The n-gram reader test again as the Qwen4-35B-A3B leaf: 130-byte records, 31 per page.
ninfer_add_test(ninfer_qwen4_ngram_table_test
  SOURCES targets/qwen3_8_flash_next/test_ngram_table.cpp
  LIBRARIES ninfer_qwen4_35b_a3b)
ninfer_qwen4_leaf(ninfer_qwen4_ngram_table_test qwen4_35b_a3b)
set_tests_properties(ninfer_qwen4_ngram_table_test PROPERTIES LABELS cpu)
# The resident placement's planner at the Qwen4-35B-A3B geometry (host only).
ninfer_add_test(ninfer_qwen4_35b_a3b_resident_plan_test
  SOURCES targets/qwen4_35b_a3b/test_resident_plan.cpp
  LIBRARIES ninfer_qwen4_35b_a3b)
ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b_resident_plan_test qwen4_35b_a3b)
set_tests_properties(ninfer_qwen4_35b_a3b_resident_plan_test PROPERTIES LABELS cpu)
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
add_test(NAME ninfer_qwen3_8_flash_next_dflash_reuse_calibration_real_test
  COMMAND ${NINFER_TEST_LAUNCHER}
    $<TARGET_FILE:ninfer_qwen3_8_flash_next_engine_real_test> --dflash-reuse-calibration)
set_tests_properties(ninfer_qwen3_8_flash_next_dflash_reuse_calibration_real_test PROPERTIES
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
ninfer_qwen4_leaf(ninfer_artifact_direct_stream_real_test qwen3_8_flash_next)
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
ninfer_add_test(ninfer_idle_log_policy_test SOURCES test_idle_log_policy.cpp NEEDS_SOURCE_DIR)
ninfer_add_test(ninfer_kv_idle_log_test SOURCES test_kv_idle_log.cpp NEEDS_SOURCE_DIR)
ninfer_add_test(ninfer_admission_policy_test SOURCES test_admission_policy.cpp)
ninfer_add_test(ninfer_serving_schedule_test SOURCES test_serving_schedule.cpp)
set_tests_properties(ninfer_serving_schedule_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_kv_capacity_test SOURCES test_kv_capacity.cpp)
ninfer_add_test(ninfer_typical_cycle_test SOURCES test_typical_cycle.cpp)
ninfer_add_test(ninfer_adaptive_draft_test SOURCES test_adaptive_draft.cpp)
ninfer_add_test(ninfer_adaptive_chain_test SOURCES test_adaptive_chain.cpp)
set_tests_properties(ninfer_adaptive_chain_test PROPERTIES LABELS cpu)
ninfer_add_test(ninfer_chain_log_test SOURCES test_chain_log.cpp)
set_tests_properties(ninfer_chain_log_test PROPERTIES LABELS cpu)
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
ninfer_add_test(ninfer_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES ninfer_core)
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
# Its stand-in Programs have no device work: no GPU.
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
ninfer_add_test(ninfer_qwen3_6_tool_grammar_cost_test
  SOURCES targets/qwen3_6/test_tool_grammar_cost.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_token_grammar)
target_include_directories(ninfer_qwen3_6_tool_grammar_cost_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_frontend_test
  SOURCES targets/qwen3_6/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer_token_grammar)
target_include_directories(ninfer_qwen3_6_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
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
ninfer_add_test(ninfer_qwen3_6_adaptive_arms_test
  SOURCES targets/qwen3_6/test_adaptive_arms.cpp)
target_include_directories(ninfer_qwen3_6_adaptive_arms_test PRIVATE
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
  LIBRARIES ninfer_serve)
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
# The target libraries use the frontend that ninfer_engine holds, and ninfer_engine uses them: the
# linker must search the archives again.
ninfer_add_test(ninfer_product_startup_test
  SOURCES test_product_startup.cpp
  LIBRARIES ninfer_product_startup
    "$<LINK_GROUP:RESCAN,ninfer_engine,ninfer_qwen3_8_flash_next,ninfer_qwen4_35b_a3b,ninfer_mistral5_nano>")
target_include_directories(ninfer_product_startup_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_flash_next/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export
  ${PROJECT_SOURCE_DIR}/src/targets/mistral5_nano/export)
ninfer_add_test(ninfer_serve_system_prepend_real_test
  SOURCES test_serve_system_prepend_real.cpp
  LIBRARIES ninfer_serve ninfer_engine)
set_tests_properties(ninfer_serve_system_prepend_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES ninfer_serve)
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
  gated_delta_product
  wide_residual
  gdp_control
  clamped_relu2
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  rescore_logits
  mxfp8_encode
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
  dsa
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
ninfer_add_sanitizer_cases(ninfer_rescore_logits_test)
ninfer_add_sanitizer_cases(ninfer_mxfp8_encode_test)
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
ninfer_add_linear_test(ninfer_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
ninfer_add_linear_test(ninfer_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_fp8_a16_test ops/linear/test_fp8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_mxfp8_a16_test ops/linear/test_mxfp8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_mxfp8_a8_test ops/linear/test_mxfp8_a8.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
ninfer_add_op_test(ninfer_nvfp4_codec_test SOURCES ops/test_nvfp4_codec.cu LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_dsa_dot_error_test SOURCES ops/test_dsa_dot_error.cu LIBRARIES ninfer_ops)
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
# NVFP4 DFlash2 flow dispatches, text-only with NVFP4 KV. A test whose full sweep is too slow or
# too large under compute-sanitizer contributes its `--sanitizer` cases instead; the rest run
# unchanged. An Op added to that flow adds its test here.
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

# The decode mailbox's wire codec is host/device-neutral C++, so its exact oracle runs in every
# build, with or without the HIP expert helper.
add_executable(ninfer_expert_mailbox_word_test test_expert_mailbox_word.cpp)
target_include_directories(ninfer_expert_mailbox_word_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME ninfer_expert_mailbox_word_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_word_test>)
set_tests_properties(ninfer_expert_mailbox_word_test PROPERTIES LABELS cpu)

add_executable(ninfer_expert_stall_watch_test test_expert_stall_watch.cpp
  ${PROJECT_SOURCE_DIR}/src/core/expert_stall_watch.cpp
  ${PROJECT_SOURCE_DIR}/src/core/unrecoverable_failure.cpp)
target_include_directories(ninfer_expert_stall_watch_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ninfer_expert_stall_watch_test PRIVATE Threads::Threads)
add_test(NAME ninfer_expert_stall_watch_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_stall_watch_test>)
set_tests_properties(ninfer_expert_stall_watch_test PROPERTIES LABELS cpu)
add_test(NAME ninfer_expert_stall_mask_cleanup_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_stall_watch_test> mask-cleanup)
set_tests_properties(ninfer_expert_stall_mask_cleanup_test PROPERTIES LABELS "cpu;slow" TIMEOUT 30)
add_test(NAME ninfer_expert_stall_progressing_mask_cleanup_test
  COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_stall_watch_test> progressing-mask-cleanup)
set_tests_properties(ninfer_expert_stall_progressing_mask_cleanup_test
  PROPERTIES LABELS "cpu;slow" TIMEOUT 30)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  # The helper's queue events are read from text and the process's end is host code: neither needs
  # a card. The sources need the AMD driver's header, so the test exists in HIP builds only.
  add_executable(ninfer_kfd_queue_events_test test_kfd_queue_events.cpp
    ${PROJECT_SOURCE_DIR}/src/core/kfd_queue_evictions.cpp
    ${PROJECT_SOURCE_DIR}/src/core/unrecoverable_failure.cpp)
  target_include_directories(ninfer_kfd_queue_events_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
  add_test(NAME ninfer_kfd_queue_events_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_kfd_queue_events_test>)
  set_tests_properties(ninfer_kfd_queue_events_test PROPERTIES LABELS cpu)

  # The helper refuses to start without the driver settings, before any CUDA or HIP call: no GPU.
  ninfer_add_test(ninfer_mistral5_nano_helper_start_test
    SOURCES targets/mistral5_nano/test_expert_helper_start.cpp
    LIBRARIES ninfer_mistral5_nano)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_helper_start_test mistral5_nano)
  set_target_properties(ninfer_mistral5_nano_helper_start_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_mistral5_nano_helper_start_test PROPERTIES LABELS cpu)
  # Every record of the helper's bank against the artifact's, computed on both cards.
  ninfer_add_test(ninfer_mistral5_nano_expert_bank_real_test
    SOURCES targets/mistral5_nano/test_expert_bank_real.cpp
    LIBRARIES ninfer_mistral5_nano ninfer_engine)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_expert_bank_real_test mistral5_nano)
  target_include_directories(ninfer_mistral5_nano_expert_bank_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
  set_target_properties(ninfer_mistral5_nano_expert_bank_real_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_mistral5_nano_expert_bank_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 900
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  # A prefill step beside rounds on both cards: exact results, and the time it saves.
  ninfer_add_test(ninfer_mistral5_nano_overlap_real_test NEEDS_SOURCE_DIR
    SOURCES targets/mistral5_nano/test_overlap_real.cpp
    LIBRARIES ninfer_mistral5_nano ninfer_engine)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_overlap_real_test mistral5_nano)
  target_include_directories(ninfer_mistral5_nano_overlap_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
  set_target_properties(ninfer_mistral5_nano_overlap_real_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_mistral5_nano_overlap_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 1800
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  # The same with the most lanes a Program serves, 23 of them decoding beside the prefill.
  ninfer_add_test(ninfer_mistral5_nano_overlap_wide_real_test NEEDS_SOURCE_DIR
    SOURCES targets/mistral5_nano/test_overlap_real.cpp
    LIBRARIES ninfer_mistral5_nano ninfer_engine)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_overlap_wide_real_test mistral5_nano)
  target_compile_definitions(ninfer_mistral5_nano_overlap_wide_real_test PRIVATE
    NINFER_OVERLAP_LANES=24)
  target_include_directories(ninfer_mistral5_nano_overlap_wide_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
  set_target_properties(ninfer_mistral5_nano_overlap_wide_real_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_mistral5_nano_overlap_wide_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 1800
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_mistral5_nano_concurrent_return_overlap_real_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_mistral5_nano_overlap_wide_real_test>
      --widths-check --expert-helper-return concurrent)
  add_test(NAME ninfer_mistral5_nano_return_identity_real_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test>
      --return-identity --mtp --expert-helper-return concurrent:1)
  set_tests_properties(ninfer_mistral5_nano_concurrent_return_overlap_real_test
    ninfer_mistral5_nano_return_identity_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 1800
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  # The Program and the Engine with the helper, both cards. Each Engine fills the bank anew, so
  # these share their starts: --helper-replay runs both drafting variants in one process.
  add_test(NAME ninfer_mistral5_nano_helper_replay_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --helper-replay)
  # The same with one hardware queue on the RTX 5090, where a wait blocks the work that was queued
  # behind it: a wait queued before what ends it hangs here. The compute, link and answer streams
  # share it; CUDA may keep streams of another priority (side, latent) apart.
  add_test(NAME ninfer_mistral5_nano_helper_replay_one_queue_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --helper-replay)
  set_tests_properties(ninfer_mistral5_nano_helper_replay_one_queue_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 1800
    ENVIRONMENT "CUDA_DEVICE_MAX_CONNECTIONS=1;HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_mistral5_nano_helper_engine_mtp_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --engine --mtp --with-helper)
  add_test(NAME ninfer_mistral5_nano_helper_live_tiers_mtp_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --live-tiers --mtp --with-helper)
  add_test(NAME ninfer_mistral5_nano_helper_loops_mtp_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_mistral5_nano_engine_real_test> --loops --mtp --with-helper)
  set_tests_properties(ninfer_mistral5_nano_helper_replay_real_test
    ninfer_mistral5_nano_helper_engine_mtp_real_test
    ninfer_mistral5_nano_helper_live_tiers_mtp_real_test
    ninfer_mistral5_nano_helper_loops_mtp_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 1800
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  set_target_properties(ninfer_mistral5_nano_engine_real_test PROPERTIES LINKER_LANGUAGE CXX)
  # Adaptive residency's executor against a simulated device: host code only, no GPU.
  ninfer_add_test(ninfer_flash_next_expert_movement_test
    SOURCES targets/qwen3_8_flash_next/test_expert_movement.cpp
    LIBRARIES ninfer_qwen3_8_flash_next)
  ninfer_qwen4_leaf(ninfer_flash_next_expert_movement_test qwen3_8_flash_next MODEL)
  set_tests_properties(ninfer_flash_next_expert_movement_test PROPERTIES LABELS cpu)

  add_test(NAME ninfer_qwen3_8_flash_next_helper_real_test
    COMMAND ${NINFER_TEST_LAUNCHER}
      $<TARGET_FILE:ninfer_qwen3_8_flash_next_engine_real_test> --helper-smoke)
  set_tests_properties(ninfer_qwen3_8_flash_next_helper_real_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 480)

  add_library(ninfer_expert_mailbox_test_hip OBJECT test_expert_mailbox_hip.hip)
  ninfer_hip_target(ninfer_expert_mailbox_test_hip)
  ninfer_add_test(ninfer_expert_mailbox_test
    SOURCES test_expert_mailbox.cpp test_expert_mailbox_cuda.cu
      $<TARGET_OBJECTS:ninfer_expert_mailbox_test_hip>
    LIBRARIES ninfer_qwen3_8_flash_next Threads::Threads)
  ninfer_qwen4_leaf(ninfer_expert_mailbox_test qwen3_8_flash_next)
  set_target_properties(ninfer_expert_mailbox_test PROPERTIES LINKER_LANGUAGE CXX)
  # The start condition of the driver-memory settings; no device.
  add_test(NAME ninfer_expert_mailbox_driver_memory_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> driver-memory)
  set_tests_properties(ninfer_expert_mailbox_driver_memory_test PROPERTIES
    LABELS "cpu" TIMEOUT 10)
  add_test(NAME ninfer_expert_mailbox_prefill_sparse_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-sparse)
  set_tests_properties(ninfer_expert_mailbox_prefill_sparse_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_prefill_blocked_acquire_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-blocked-acquire)
  set_tests_properties(ninfer_expert_mailbox_prefill_blocked_acquire_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 45)
  # Forced reclaim of the mailbox's pages under the settings a Nano helper needs.
  add_test(NAME ninfer_expert_mailbox_reclaim_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> reclaim)
  set_tests_properties(ninfer_expert_mailbox_reclaim_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_expert_mailbox_host_abort_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> host-abort)
  set_tests_properties(ninfer_expert_mailbox_host_abort_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60)
  # The widest geometry, with scale planes, on both import routes.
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
    LABELS "cuda;hip;slow" TIMEOUT 90)
  # Mistral 5 Nano's geometry: Mapped at every width, publishes on a stream of their own, a prefill
  # block of up to four sub-chunks, a captured decode round with a publish branch. The one-queue
  # cases ask both runtimes for one hardware queue.
  add_test(NAME ninfer_expert_mailbox_nano_geometry_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-geometry)
  set_tests_properties(ninfer_expert_mailbox_nano_geometry_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 120)
  add_test(NAME ninfer_expert_mailbox_nano_mapped_failures_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-mapped-failures)
  set_tests_properties(ninfer_expert_mailbox_nano_mapped_failures_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_nano_paired_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-paired)
  set_tests_properties(ninfer_expert_mailbox_nano_paired_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip" TIMEOUT 120
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_expert_mailbox_nano_return_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-return)
  set_tests_properties(ninfer_expert_mailbox_nano_return_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip" TIMEOUT 120
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0;CUDA_DEVICE_MAX_CONNECTIONS=1;GPU_MAX_HW_QUEUES=1")
  add_test(NAME ninfer_expert_mailbox_nano_return_deadlines_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-return-deadlines)
  set_tests_properties(ninfer_expert_mailbox_nano_return_deadlines_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip;slow" TIMEOUT 240
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_expert_mailbox_nano_routed_prepare_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-routed-prepare)
  set_tests_properties(ninfer_expert_mailbox_nano_routed_prepare_test PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "cuda;hip" TIMEOUT 120
    ENVIRONMENT "HSA_USE_SVM=0;HSA_USERPTR_FOR_PAGED_MEM=0")
  add_test(NAME ninfer_expert_mailbox_nano_prefill_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-prefill)
  set_tests_properties(ninfer_expert_mailbox_nano_prefill_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60)
  add_test(NAME ninfer_expert_mailbox_nano_prefill_one_queue_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-prefill)
  set_tests_properties(ninfer_expert_mailbox_nano_prefill_one_queue_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60
    ENVIRONMENT "CUDA_DEVICE_MAX_CONNECTIONS=1;GPU_MAX_HW_QUEUES=1")
  add_test(NAME ninfer_expert_mailbox_nano_graph_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-graph)
  set_tests_properties(ninfer_expert_mailbox_nano_graph_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60)
  add_test(NAME ninfer_expert_mailbox_nano_graph_one_queue_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> nano-graph)
  set_tests_properties(ninfer_expert_mailbox_nano_graph_one_queue_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 60
    ENVIRONMENT "CUDA_DEVICE_MAX_CONNECTIONS=1;GPU_MAX_HW_QUEUES=1")
  add_test(NAME ninfer_expert_mailbox_prefill_cancel_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-cancel)
  set_tests_properties(ninfer_expert_mailbox_prefill_cancel_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  set_tests_properties(ninfer_expert_mailbox_test PROPERTIES LABELS "cuda;hip;slow" TIMEOUT 330)
  add_test(NAME ninfer_expert_mailbox_host_exception_reuse_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> host-exception-reuse)
  set_tests_properties(ninfer_expert_mailbox_host_exception_reuse_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_split_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> split)
  set_tests_properties(ninfer_expert_mailbox_split_test PROPERTIES
    LABELS "cuda;hip" TIMEOUT 90)
  # The decode publication word's 8-byte racing-read atomicity across both links, under copies.
  add_test(NAME ninfer_expert_mailbox_word_atomicity_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> word-atomicity)
  set_tests_properties(ninfer_expert_mailbox_word_atomicity_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 300)
  # A request 70 s late, past the 20 s response wait and the 60 s until Linux resets a stuck drive.
  add_test(NAME ninfer_expert_mailbox_slow_request_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> slow-request)
  set_tests_properties(ninfer_expert_mailbox_slow_request_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 120)
  # Poisons its CUDA context, so it needs its own process.
  add_test(NAME ninfer_expert_mailbox_late_cuda_fault_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> late-cuda-fault)
  set_tests_properties(ninfer_expert_mailbox_late_cuda_fault_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 120)
  add_test(NAME ninfer_expert_mailbox_late_finish_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> late-finish)
  set_tests_properties(ninfer_expert_mailbox_late_finish_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 90)
  add_test(NAME ninfer_expert_mailbox_group_prefill_progress_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> group-prefill-progress)
  set_tests_properties(ninfer_expert_mailbox_group_prefill_progress_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 75)
  # The watchdog, not the round deadline or test timeout, must end each process.
  foreach(point IN ITEMS before-publish after-publish route-ids group-peer group-final)
    if(point STREQUAL "route-ids")
      set(phase "CUDA route-ID event")
      set(helpers "none [(]host wait[)]")
    elseif(point MATCHES "^group-")
      set(phase "prefill response publication")
      if(point STREQUAL "group-peer")
        set(helpers "1")
      else()
        set(helpers "0, 1")
      endif()
    else()
      set(phase "HIP compute stream join")
      set(helpers "0")
    endif()
    add_test(NAME ninfer_expert_mailbox_stall-${point}_test
      COMMAND ${CMAKE_COMMAND} "-DTEST_LAUNCHER=${NINFER_TEST_LAUNCHER}"
        -DTEST_BINARY=$<TARGET_FILE:ninfer_expert_mailbox_test> -DSTALL_MODE=stall-${point}
        "-DSTALL_PHASE=${phase}" "-DSTALL_HELPERS=${helpers}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_expert_stall_exit.cmake)
    set_tests_properties(ninfer_expert_mailbox_stall-${point}_test PROPERTIES
      LABELS "cuda;hip;slow" TIMEOUT 75)
  endforeach()
  # Deliberate context poisoning belongs in its own process, never the sanitizer replay suite.
  add_test(NAME ninfer_expert_mailbox_async_error_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> async-error)
  set_tests_properties(ninfer_expert_mailbox_async_error_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 30)
  add_test(NAME ninfer_expert_mailbox_prefill_cuda_fault_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> prefill-cuda-fault)
  set_tests_properties(ninfer_expert_mailbox_prefill_cuda_fault_test PROPERTIES
    LABELS "cuda;hip;slow" TIMEOUT 30)
  add_test(NAME ninfer_expert_mailbox_publish_cuda_fault_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_expert_mailbox_test> publish-cuda-fault)
  set_tests_properties(ninfer_expert_mailbox_publish_cuda_fault_test PROPERTIES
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
  set(helper_runtime_dir ${PROJECT_SOURCE_DIR}/src/targets/qwen4/impl/runtime)
  add_executable(ninfer_flash_next_helper_placement_test
    targets/test_flash_next_helper_placement.cpp
    ${helper_runtime_dir}/expert_helper_placement.cpp)
  target_include_directories(ninfer_flash_next_helper_placement_test PRIVATE
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
  # The helper headers name no geometry (src/targets/qwen4/impl/leaf_namespace.h).
  target_compile_definitions(ninfer_flash_next_helper_placement_test PRIVATE
    NINFER_QWEN4_LEAF_NS=qwen3_8_flash_next)
  add_test(NAME ninfer_flash_next_helper_placement_test
    COMMAND ${NINFER_TEST_LAUNCHER} $<TARGET_FILE:ninfer_flash_next_helper_placement_test>)
  set_tests_properties(ninfer_flash_next_helper_placement_test PROPERTIES LABELS cpu)

  # This executable must remain runnable with the NVIDIA device unavailable: no CUDA archive or
  # runtime dependency, including transitively through the complete Flash-Next runtime.
  ninfer_add_test(ninfer_flash_next_helper_upload_test
    SOURCES targets/test_flash_next_helper_upload.cpp
      ${helper_runtime_dir}/expert_helper_upload.cpp
      ${helper_runtime_dir}/expert_helper_placement.cpp
    LIBRARIES ninfer_hip_core)
  target_include_directories(ninfer_flash_next_helper_upload_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(ninfer_flash_next_helper_upload_test PRIVATE
    NINFER_QWEN4_LEAF_NS=qwen3_8_flash_next)
  set_target_properties(ninfer_flash_next_helper_upload_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_flash_next_helper_upload_test PROPERTIES LABELS hip TIMEOUT 90)

  ninfer_add_test(ninfer_flash_next_helper_graph_test
    SOURCES targets/test_flash_next_helper_graph.cpp
    LIBRARIES ninfer_qwen3_8_flash_next)
  ninfer_qwen4_leaf(ninfer_flash_next_helper_graph_test qwen3_8_flash_next MODEL)
  set_target_properties(ninfer_flash_next_helper_graph_test PROPERTIES LINKER_LANGUAGE CXX)
  set_tests_properties(ninfer_flash_next_helper_graph_test PROPERTIES LABELS "cuda;hip" TIMEOUT 120)

  # Runs on the R9700 (the first gfx1201 device); labelled `hip` so CUDA-only runs can exclude it.
  add_executable(ninfer_moe_helper_experts_test ops/r9700/test_moe_helper_experts.hip)
  ninfer_hip_target(ninfer_moe_helper_experts_test)
  target_include_directories(ninfer_moe_helper_experts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ninfer_moe_helper_experts_test PRIVATE -ffp-contract=off)
  target_link_libraries(ninfer_moe_helper_experts_test PRIVATE ninfer_hip_ops Threads::Threads)
  add_test(NAME ninfer_moe_helper_experts_test
    COMMAND $<TARGET_FILE:ninfer_moe_helper_experts_test>)
  set_tests_properties(ninfer_moe_helper_experts_test PROPERTIES LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)

  add_executable(ninfer_moe_helper_nano_test ops/r9700/test_moe_helper_nano.hip)
  ninfer_hip_target(ninfer_moe_helper_nano_test)
  target_include_directories(ninfer_moe_helper_nano_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ninfer_moe_helper_nano_test PRIVATE -ffp-contract=off)
  target_link_libraries(ninfer_moe_helper_nano_test PRIVATE ninfer_hip_ops ninfer_hip_core Threads::Threads)
  add_test(NAME ninfer_moe_helper_nano_test COMMAND $<TARGET_FILE:ninfer_moe_helper_nano_test>)
  set_tests_properties(ninfer_moe_helper_nano_test PROPERTIES LABELS "kernel;hip" TIMEOUT 900 SKIP_RETURN_CODE 77)
endif()
