# Qwen3.8-Flash-Next target (docs/maintainer/qwen3.8-flash-next-plan.md): a leaf of the Qwen4
# family runtime (src/targets/qwen4) with the expert-helper trait. The runtime library holds the
# leaf's instantiation of the family Program and its binder and is linked by ninfer_engine and by
# the parity driver; the package and its instantiation of the family EngineProgram compile into
# ninfer_engine like every registered target.
add_library(ninfer_qwen3_8_flash_next STATIC
  ${NINFER_QWEN4_CORE_SOURCES}
  ${NINFER_QWEN4_PROGRAM_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/binder.cpp)
ninfer_qwen4_leaf(ninfer_qwen3_8_flash_next qwen3_8_flash_next MODEL)
# LoadedModel retains the frontend resources in the shared Qwen3.6 frontend's resource type.
target_include_directories(ninfer_qwen3_8_flash_next PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
find_package(Threads REQUIRED)
target_link_libraries(ninfer_qwen3_8_flash_next
  PUBLIC ninfer_artifact ninfer_core ninfer_ops Threads::Threads)
ninfer_internal_includes(ninfer_qwen3_8_flash_next)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  add_library(ninfer_flash_next_helper_hip STATIC ${NINFER_QWEN4_DIR}/impl/runtime/expert_helper.hip)
  ninfer_hip_target(ninfer_flash_next_helper_hip)
  target_include_directories(ninfer_flash_next_helper_hip PRIVATE ${PROJECT_SOURCE_DIR}/src)
  # The HIP translation unit needs only the leaf namespace (impl/runtime/expert_helper_device.h).
  target_compile_definitions(ninfer_flash_next_helper_hip PRIVATE
    NINFER_QWEN4_LEAF_NS=qwen3_8_flash_next)
  target_link_libraries(ninfer_flash_next_helper_hip PRIVATE ninfer_hip_core ninfer_hip_ops)
  target_sources(ninfer_qwen3_8_flash_next PRIVATE ${NINFER_QWEN4_HELPER_SOURCES})
  # Every includer of Program/Forward must see the same optional member layout (impl/leaf.h).
  target_compile_definitions(ninfer_qwen3_8_flash_next PUBLIC NINFER_ENABLE_HIP_EXPERT_HELPER)
  target_link_libraries(ninfer_qwen3_8_flash_next PRIVATE ninfer_flash_next_helper_hip)
endif()

# The package and the leaf's EngineProgram compile into ninfer_engine, as this leaf. The target
# registry destroys the leaf's LoadedModel, so it also compiles as this leaf while Flash-Next is
# the only registered Qwen4-family leaf.
set(flash_next_engine_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/package.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/engine_program.cpp)
target_sources(ninfer_engine PRIVATE ${flash_next_engine_sources})
ninfer_qwen4_leaf_definitions(flash_next_definitions qwen3_8_flash_next MODEL PACKAGE)
set_source_files_properties(${flash_next_engine_sources} ${PROJECT_SOURCE_DIR}/src/targets/registry.cpp
  TARGET_DIRECTORY ninfer_engine PROPERTIES COMPILE_DEFINITIONS "${flash_next_definitions}")
target_include_directories(ninfer_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_engine PRIVATE ninfer_qwen3_8_flash_next)

if(BUILD_TESTING)
  # Teacher-forced parity and chunking self-consistency driver; tools/parity/qwen3_8_flash_next.
  add_executable(ninfer_qwen3_8_flash_next_parity
    ${PROJECT_SOURCE_DIR}/tools/parity/qwen3_8_flash_next/parity.cpp
    ${PROJECT_SOURCE_DIR}/tools/parity/qwen3_8_flash_next/npy.cpp)
  ninfer_qwen4_leaf(ninfer_qwen3_8_flash_next_parity qwen3_8_flash_next MODEL PACKAGE)
  target_link_libraries(ninfer_qwen3_8_flash_next_parity PRIVATE ninfer_qwen3_8_flash_next ninfer_engine)
  target_include_directories(ninfer_qwen3_8_flash_next_parity PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
    ${CMAKE_CURRENT_SOURCE_DIR}/export)
  ninfer_internal_includes(ninfer_qwen3_8_flash_next_parity)
endif()
