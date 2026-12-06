# Qwen4-family runtime (impl/leaf.h, plans/qwen4-35b-a3b.md section 4): the Program, Forward, State,
# expert residency, DFlash2 drafter, n-gram reader and the EngineProgram adapter, compiled once per
# leaf target into that leaf's namespace (impl/leaf.h). A leaf lives in src/targets/<leaf> with
# impl/geometry.h and, when it has a binder, impl/load/binder.h and
# export/ninfer/targets/<leaf>/package.h.

set(NINFER_QWEN4_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE INTERNAL "")

# Family sources that need only the leaf geometry.
set(NINFER_QWEN4_CORE_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/ngram_table.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/dflash_companion.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/expert_record_source.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/dflash.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_directory.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_movement_policy.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_residency.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_route_profile.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_side_table.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/kv_extents.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/ple_feeder.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/round_timing.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/speculation_log.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/state.cpp
  CACHE INTERNAL "")
# Family sources that also read the leaf's LoadedModel.
set(NINFER_QWEN4_PROGRAM_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/program.cpp
  CACHE INTERNAL "")
# The resident expert placement, for a leaf whose trait enables it (impl/leaf.h).
set(NINFER_QWEN4_RESIDENT_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/resident_experts.cpp
  CACHE INTERNAL "")
# The gfx1201 expert helper, for a leaf whose trait enables it in a HIP-enabled build.
set(NINFER_QWEN4_HELPER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_helper.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_helper_placement.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_helper_upload.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_movement.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_movement_cuda_hip.cpp
  CACHE INTERNAL "")

# The leaf-selection macros of impl/leaf.h for `leaf`, as a list of compile definitions.
# MODEL and PACKAGE name the leaf's binder and package headers; a leaf without them yet passes
# neither and compiles no Program.
function(ninfer_qwen4_leaf_definitions out leaf)
  cmake_parse_arguments(PARSE_ARGV 2 ARG "MODEL;PACKAGE" "" "")
  set(definitions
    NINFER_QWEN4_LEAF_NS=${leaf}
    NINFER_QWEN4_LEAF_GEOMETRY="targets/${leaf}/impl/geometry.h")
  if(ARG_MODEL)
    list(APPEND definitions NINFER_QWEN4_LEAF_MODEL="targets/${leaf}/impl/load/binder.h")
  endif()
  if(ARG_PACKAGE)
    list(APPEND definitions NINFER_QWEN4_LEAF_PACKAGE="ninfer/targets/${leaf}/package.h")
  endif()
  set(${out} ${definitions} PARENT_SCOPE)
endfunction()

# Compiles `target` (a leaf runtime library or one of its tests and tools) as leaf `leaf`.
function(ninfer_qwen4_leaf target leaf)
  ninfer_qwen4_leaf_definitions(definitions ${leaf} ${ARGN})
  target_compile_definitions(${target} PRIVATE ${definitions})
endfunction()
