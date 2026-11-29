# The DeepSeek-V4.1-Flash frontend: tokenizer, chat encoding, reasoning effort and output
# semantics. CPU only; the target's Program and EngineProgram link it when they land.
add_library(ninfer_deepseek_v4_1_flash_frontend STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/chat_encoding.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/output_parser.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/python_json.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/tokenizer.cpp)
ninfer_internal_includes(ninfer_deepseek_v4_1_flash_frontend)
target_link_libraries(ninfer_deepseek_v4_1_flash_frontend PUBLIC ninfer_runtime_grammar ninfer_text)
