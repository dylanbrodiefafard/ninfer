#pragma once

#include "ninfer/types.h"
#include "runtime/grammar/token_grammar.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"
#include <ninfer/targets/qwen3_6/frontend.h>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen3_6 {

using TokenGrammarData = runtime::grammar::TokenGrammarData;

// Parses one completed Qwen call envelope (`<tool_call>\n<function=NAME>` with `<parameter=KEY>`
// values) against the declared definitions and their argument validators. nullopt when the text
// is not exactly one schema-valid call of a declared tool.
[[nodiscard]] std::optional<ToolCall> decode_tool_call(const TokenGrammarData& grammar,
                                                       std::string_view text);

namespace frontend_internal {

using runtime::grammar::TokenGrammarState;

inline constexpr std::size_t kTokenMaskWords = runtime::grammar::mask_words(kTokenDomain);

// The Qwen tool envelope and reasoning framing over the shared token-grammar compiler. One per
// resident frontend/tokenizer.
class TokenGrammarCompiler {
public:
    explicit TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer);
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile(std::span<const std::string> tools, bool starts_in_reasoning,
            const std::optional<OutputConstraint>& constraint = std::nullopt);

    [[nodiscard]] std::shared_ptr<const TokenGrammarData> compile_tool_free();

private:
    runtime::grammar::TokenGrammarCompiler compiler_;
};

} // namespace frontend_internal
} // namespace ninfer::targets::qwen3_6
