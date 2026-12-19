# Mistral 5 family runtime (impl/leaf.h, plans/mistral5-nano.md Sections 3 and 7.1): the Program,
# its lane state, forward pass and routed-expert residency, compiled once per leaf target into that
# leaf's namespace. A leaf lives in
# src/targets/<leaf> with impl/geometry.h and impl/load/binder.h.

set(NINFER_MISTRAL5_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/expert_residency.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/state.cpp
  CACHE INTERNAL "")

# Compiles `target` (a leaf runtime library or one of its tools) as leaf `leaf`.
function(ninfer_mistral5_leaf target leaf)
  target_compile_definitions(${target} PRIVATE
    NINFER_MISTRAL5_LEAF_NS=${leaf}
    NINFER_MISTRAL5_LEAF_GEOMETRY="targets/${leaf}/impl/geometry.h"
    NINFER_MISTRAL5_LEAF_MODEL="targets/${leaf}/impl/load/binder.h")
endfunction()
