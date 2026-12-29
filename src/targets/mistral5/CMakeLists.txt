# Mistral 5 family runtime (impl/leaf.h): the Program,
# its lane state, forward pass and routed-expert residency, compiled once per leaf target into that
# leaf's namespace. A leaf lives in
# src/targets/<leaf> with impl/geometry.h and impl/load/binder.h.

set(NINFER_MISTRAL5_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE INTERNAL "")

set(NINFER_MISTRAL5_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_cache_residency.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/prefill_worker.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_counts_file.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_counts_history.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_placement_planner.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_record_reader.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_residency.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/kv_extents.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/state.cpp
  CACHE INTERNAL "")

# The host side of the gfx1201 expert helpers, in a HIP-enabled build; the leaf compiles
# impl/runtime/expert_helper.hip into a library of its own.
set(NINFER_MISTRAL5_HELPER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_helper.cpp
  CACHE INTERNAL "")

# The expert cache's policy does not depend on the leaf, so it is compiled once. Host only: no GPU
# runtime, so its test and its replay tool run without one.
add_library(ninfer_mistral5_expert_cache_policy STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_cache_policy.cpp)
target_include_directories(ninfer_mistral5_expert_cache_policy PUBLIC ${PROJECT_SOURCE_DIR}/src)

if(BUILD_TESTING)
  # Recorded routes through the policy and its alternatives (tools/parity/mistral5_nano).
  add_executable(ninfer_mistral5_expert_cache_replay
    ${PROJECT_SOURCE_DIR}/tools/parity/mistral5_nano/expert_cache_replay.cpp)
  target_include_directories(ninfer_mistral5_expert_cache_replay SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party)
  target_link_libraries(ninfer_mistral5_expert_cache_replay PRIVATE
    ninfer_mistral5_expert_cache_policy)
endif()

# The leaf selection macros (impl/leaf.h) of leaf `leaf`, plus its package header with PACKAGE (the
# leaf's engine sources, which include the Engine adapter).
function(ninfer_mistral5_leaf_definitions out leaf)
  cmake_parse_arguments(PARSE_ARGV 2 ARG "PACKAGE" "" "")
  set(definitions
    NINFER_MISTRAL5_LEAF_NS=${leaf}
    NINFER_MISTRAL5_LEAF_GEOMETRY="targets/${leaf}/impl/geometry.h"
    NINFER_MISTRAL5_LEAF_MODEL="targets/${leaf}/impl/load/binder.h")
  if(ARG_PACKAGE)
    list(APPEND definitions NINFER_MISTRAL5_LEAF_PACKAGE="ninfer/targets/${leaf}/package.h")
  endif()
  set(${out} ${definitions} PARENT_SCOPE)
endfunction()

# Compiles `target` (a leaf runtime library or one of its tests and tools) as leaf `leaf`.
function(ninfer_mistral5_leaf target leaf)
  ninfer_mistral5_leaf_definitions(definitions ${leaf} ${ARGN})
  target_compile_definitions(${target} PRIVATE ${definitions})
endfunction()
