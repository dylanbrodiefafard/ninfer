# Qwen4-35B-A3B target (plans/qwen4-35b-a3b.md, docs/maintainer/qwen4-35b-a3b-artifact.md): a leaf
# of the Qwen4 family runtime (src/targets/qwen4) with resident experts and without the expert
# helper. The runtime library holds the leaf's instantiation of the family Program and its binder
# and is linked by ninfer_engine; the package and its instantiation of the family EngineProgram
# compile into ninfer_engine like every registered target.
add_library(ninfer_qwen4_35b_a3b STATIC
  ${NINFER_QWEN4_CORE_SOURCES}
  ${NINFER_QWEN4_PROGRAM_SOURCES}
  ${NINFER_QWEN4_RESIDENT_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/binder.cpp)
ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b qwen4_35b_a3b MODEL)
# LoadedModel retains the frontend resources in the shared Qwen3.6 frontend's resource type.
target_include_directories(ninfer_qwen4_35b_a3b PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
find_package(Threads REQUIRED)
target_link_libraries(ninfer_qwen4_35b_a3b
  PUBLIC ninfer_artifact ninfer_core ninfer_ops Threads::Threads)
ninfer_internal_includes(ninfer_qwen4_35b_a3b)

# The package, the leaf's EngineProgram and its registry entry compile into ninfer_engine, as this
# leaf.
set(qwen4_35b_a3b_engine_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/package.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engine_program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/registry_entry.cpp)
target_sources(ninfer_engine PRIVATE ${qwen4_35b_a3b_engine_sources})
ninfer_qwen4_leaf_definitions(qwen4_35b_a3b_definitions qwen4_35b_a3b MODEL PACKAGE)
set_source_files_properties(${qwen4_35b_a3b_engine_sources} TARGET_DIRECTORY ninfer_engine
  PROPERTIES COMPILE_DEFINITIONS "${qwen4_35b_a3b_definitions}")
target_include_directories(ninfer_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_engine PRIVATE ninfer_qwen4_35b_a3b)

if(BUILD_TESTING)
  # The Qwen4-family teacher-forced parity, chunking and retrieval driver (tools/parity/qwen4) as
  # this leaf.
  add_executable(ninfer_qwen4_35b_a3b_parity
    ${PROJECT_SOURCE_DIR}/tools/parity/qwen4/parity.cpp
    ${PROJECT_SOURCE_DIR}/tools/parity/qwen4/npy.cpp)
  ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b_parity qwen4_35b_a3b MODEL PACKAGE)
  target_link_libraries(ninfer_qwen4_35b_a3b_parity PRIVATE ninfer_qwen4_35b_a3b ninfer_engine)
  target_include_directories(ninfer_qwen4_35b_a3b_parity PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${CMAKE_CURRENT_SOURCE_DIR}/export)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_parity)
endif()
