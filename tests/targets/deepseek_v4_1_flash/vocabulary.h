#pragma once

#include "artifact/reader.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

// The tokenizer binds the `frontend/bpe_vocabulary.json` resource of the converted artifact named
// by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS, a local maintainer prerequisite rather than a committed
// fixture. Tests that need it exit with CTest's skip code 77 when it is unset.
inline constexpr int kSkipExitCode = 77;

inline std::shared_ptr<const ninfer::targets::deepseek_v4_1_flash::frontend_internal::Tokenizer>
load_deepseek_tokenizer() {
    const char* path = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
    if (path == nullptr || path[0] == '\0') {
        std::cout << "SKIP: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS is unset\n";
        return nullptr;
    }
    const ninfer::artifact::Reader reader(path);
    const auto bytes = reader.payload("frontend/bpe_vocabulary.json").data;
    return std::make_shared<
        const ninfer::targets::deepseek_v4_1_flash::frontend_internal::Tokenizer>(
        ninfer::targets::deepseek_v4_1_flash::frontend_internal::TokenizerResources{
            std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size())});
}
