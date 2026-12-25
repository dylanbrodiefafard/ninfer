# Mistral 5 family runtime (impl/leaf.h): the Program,
# its lane state, forward pass and routed-expert residency, compiled once per leaf target into that
# leaf's namespace. A leaf lives in
# src/targets/<leaf> with impl/geometry.h and impl/load/binder.h.

set(NINFER_MISTRAL5_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/draft_head.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_residency.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/kv_extents.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/state.cpp
  CACHE INTERNAL "")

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
