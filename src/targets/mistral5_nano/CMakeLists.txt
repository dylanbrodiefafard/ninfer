# Mistral 5 Nano target (docs/maintainer/mistral5-nano-artifact.md): a leaf
# of the Mistral 5 family runtime (src/targets/mistral5). The runtime library holds the leaf's
# instantiation of the family Program and its binder and is linked by ninfer_engine; the package
# and its instantiation of the shared paged-Program EngineProgram compile into ninfer_engine like
# every registered target.
add_library(ninfer_mistral5_nano STATIC
  ${NINFER_MISTRAL5_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/binder.cpp)
ninfer_mistral5_leaf(ninfer_mistral5_nano mistral5_nano)
# LoadedModel retains the frontend resource in the shared frontend's resource type.
target_include_directories(ninfer_mistral5_nano PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
target_link_libraries(ninfer_mistral5_nano PUBLIC ninfer_mistral5_expert_cache_policy
  ninfer_artifact ninfer_core ninfer_ops)
ninfer_internal_includes(ninfer_mistral5_nano)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  add_library(ninfer_mistral5_nano_helper_hip STATIC
    ${NINFER_MISTRAL5_DIR}/impl/runtime/expert_helper.hip)
  ninfer_hip_target(ninfer_mistral5_nano_helper_hip)
  target_include_directories(ninfer_mistral5_nano_helper_hip PRIVATE ${PROJECT_SOURCE_DIR}/src)
  # The HIP translation unit needs only the leaf namespace (impl/leaf_namespace.h).
  target_compile_definitions(ninfer_mistral5_nano_helper_hip PRIVATE
    NINFER_MISTRAL5_LEAF_NS=mistral5_nano)
  target_link_libraries(ninfer_mistral5_nano_helper_hip PRIVATE ninfer_hip_core ninfer_hip_ops)
  target_sources(ninfer_mistral5_nano PRIVATE ${NINFER_MISTRAL5_HELPER_SOURCES})
  # Every includer of Program and Forward must see the same members.
  target_compile_definitions(ninfer_mistral5_nano PUBLIC NINFER_ENABLE_HIP_EXPERT_HELPER)
  target_link_libraries(ninfer_mistral5_nano PRIVATE ninfer_mistral5_nano_helper_hip)
endif()

# The package, the leaf's EngineProgram and its registry entry compile into ninfer_engine, as this
# leaf.
set(mistral5_nano_engine_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/package.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engine_program.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/registry_entry.cpp)
target_sources(ninfer_engine PRIVATE ${mistral5_nano_engine_sources})
ninfer_mistral5_leaf_definitions(mistral5_nano_definitions mistral5_nano PACKAGE)
set_source_files_properties(${mistral5_nano_engine_sources} TARGET_DIRECTORY ninfer_engine
  PROPERTIES COMPILE_DEFINITIONS "${mistral5_nano_definitions}")
target_include_directories(ninfer_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_engine PRIVATE ninfer_mistral5_nano)

if(BUILD_TESTING)
  # Teacher-forced parity and greedy generation over the Program (tools/parity/mistral5_nano).
  add_executable(ninfer_mistral5_nano_parity
    ${PROJECT_SOURCE_DIR}/tools/parity/mistral5_nano/parity.cpp)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_parity mistral5_nano)
  target_link_libraries(ninfer_mistral5_nano_parity PRIVATE ninfer_mistral5_nano ninfer_engine)
  target_include_directories(ninfer_mistral5_nano_parity PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
  ninfer_internal_includes(ninfer_mistral5_nano_parity)
endif()
