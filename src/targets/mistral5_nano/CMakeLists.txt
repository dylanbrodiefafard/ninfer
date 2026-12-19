# Mistral 5 Nano target (plans/mistral5-nano.md, docs/maintainer/mistral5-nano-artifact.md): a leaf
# of the Mistral 5 family runtime (src/targets/mistral5). The runtime library holds the leaf's
# instantiation of the family runtime and its binder; the identity is not registered with the
# Engine yet, so the parity driver and the Program real test are its only consumers.
add_library(ninfer_mistral5_nano STATIC
  ${NINFER_MISTRAL5_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/binder.cpp)
ninfer_mistral5_leaf(ninfer_mistral5_nano mistral5_nano)
target_link_libraries(ninfer_mistral5_nano PUBLIC ninfer_artifact ninfer_core ninfer_ops)
ninfer_internal_includes(ninfer_mistral5_nano)

if(BUILD_TESTING)
  # Teacher-forced parity and greedy generation over the Program (tools/parity/mistral5_nano).
  add_executable(ninfer_mistral5_nano_parity
    ${PROJECT_SOURCE_DIR}/tools/parity/mistral5_nano/parity.cpp)
  ninfer_mistral5_leaf(ninfer_mistral5_nano_parity mistral5_nano)
  target_link_libraries(ninfer_mistral5_nano_parity PRIVATE ninfer_mistral5_nano)
  ninfer_internal_includes(ninfer_mistral5_nano_parity)
endif()
