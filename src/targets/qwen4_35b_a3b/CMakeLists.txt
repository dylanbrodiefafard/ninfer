# Qwen4-35B-A3B target in development (plans/qwen4-35b-a3b.md): a leaf of the Qwen4 family runtime
# (src/targets/qwen4) without the expert helper. Its identity, binder, artifact and package are not
# yet defined, so this library instantiates only the family layers below the Program (Forward,
# State, the drafter, expert residency and the n-gram reader) at the leaf's geometry; it is built
# with every configuration and linked by nothing.
add_library(ninfer_qwen4_35b_a3b STATIC ${NINFER_QWEN4_CORE_SOURCES})
ninfer_qwen4_leaf(ninfer_qwen4_35b_a3b qwen4_35b_a3b)
find_package(Threads REQUIRED)
target_link_libraries(ninfer_qwen4_35b_a3b
  PUBLIC ninfer_artifact ninfer_core ninfer_ops Threads::Threads)
ninfer_internal_includes(ninfer_qwen4_35b_a3b)
target_include_directories(ninfer_qwen4_35b_a3b PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
