#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ninfer::runtime::grammar {

// The vocabulary as the grammar compiler sees it. token_bytes.size() is the token domain: ids in
// [0, domain) are sampled and every mask row has mask_words(domain) words. An empty entry is a
// token no grammar admits (an unused id, or a control token the target keeps out of constrained
// output). Stop ids are admitted only where the grammar is complete.
struct GrammarVocabulary {
    std::vector<std::string> token_bytes;
    std::vector<TokenId> stop_token_ids;
};

[[nodiscard]] constexpr std::size_t mask_words(std::size_t token_domain) noexcept {
    return (token_domain + 31) / 32;
}

} // namespace ninfer::runtime::grammar
