#pragma once

#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

// The vocabulary resource is a local maintainer prerequisite written by
// `python3 -m tools.reference.deepseek_v4_1_flash.export_vocabulary --gguf-dir GGUF --out DIR`, not
// a committed fixture. Tests that need it exit with CTest's skip code 77 when it is absent.
inline constexpr int kSkipExitCode = 77;

inline std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path); }
    std::ostringstream contents;
    contents << stream.rdbuf();
    return std::move(contents).str();
}

inline std::shared_ptr<const ninfer::targets::deepseek_v4_1_flash::frontend_internal::Tokenizer>
load_deepseek_tokenizer() {
    const char* dir = std::getenv("NINFER_DEEPSEEK_FRONTEND_DIR");
    if (dir == nullptr || dir[0] == '\0') {
        std::cout << "SKIP: NINFER_DEEPSEEK_FRONTEND_DIR is unset\n";
        return nullptr;
    }
    const std::string vocabulary = read_file(std::string(dir) + "/vocabulary.json");
    return std::make_shared<
        const ninfer::targets::deepseek_v4_1_flash::frontend_internal::Tokenizer>(
        ninfer::targets::deepseek_v4_1_flash::frontend_internal::TokenizerResources{vocabulary});
}
