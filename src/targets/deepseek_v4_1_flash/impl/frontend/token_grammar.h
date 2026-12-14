#pragma once

#include "ninfer/types.h"
#include "runtime/grammar/token_grammar.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

// Constrained output of deepseek-v4.1-flash/gsq-rco-coder over the shared token-grammar owner:
// JSON-schema, JSON-object and EBNF response constraints, and the DSML tool-call grammar of the
// declared tools (plans/deepseek-v4.1-flash.md Section 4.7).
namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

using TokenGrammarData = runtime::grammar::TokenGrammarData;

// Line feeds a response document may begin with after the reasoning close. `encoding.py` renders
// content directly after `</think>`, and the model's unconstrained thinking-mode answers begin
// directly after it too (none of 7 news-story answers at C1-C12, p-less 1.5, began with a line
// feed), so the document starts at the close.
inline constexpr std::uint32_t kResponseFramingLineFeeds = 0;

// One compiler per resident frontend/tokenizer; compilation is serialized and the compiled
// grammars are cached across requests (runtime::grammar::TokenGrammarCompiler).
//
// Reasoning is a token-level phase: every token except EOS (and, under tools, the DSML token)
// up to the close token 128822, the event at which the output parser leaves reasoning. Text that
// spells `</think>` with other tokens stays reasoning in both.
//
// Tools: free content text, then at most one DSML block, then only EOS. The block opens with
// "\n\n<｜DSML｜ calls>\n" (the parser's block opener), holds one or more invokes of declared tools
// separated by "\n", and closes with "\n</｜DSML｜ calls>". An invoke is `<｜DSML｜ invoke
// name="NAME">\n`, its parameters in any order (each `<｜DSML｜ parameter name="KEY"
// string="FLAG">VALUE</｜DSML｜ parameter>\n`, the required ones present, no undeclared key) and
// `</｜DSML｜ invoke>`. An unconstrained string value is raw text after string="true"; every
// other value, a length- or pattern-constrained string included, is JSON after string="false".
// Content text outside the block excludes "<｜DSML｜", "</｜DSML｜" and "</think>", so no
// malformed call publishes as prose. DSML cannot carry a JSON value whose text contains
// "/｜DSML｜ parameter" (`encoding.py`'s parser ends the value there); such a call is grammar-valid
// but publishes as content.
class TokenGrammarCompiler {
public:
    explicit TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer);

    // nullptr without tools and constraint. Throws RequestError(InvalidOutputConstraint) for a
    // constraint with tools or an unsupported constraint, RequestError(InvalidToolSchema) for an
    // unsupported tool declaration or schema, or a duplicate tool name.
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile(std::span<const std::string> tools, bool starts_in_reasoning,
            const std::optional<OutputConstraint>& constraint);

    [[nodiscard]] std::shared_ptr<const TokenGrammarData> compile_tool_free();

private:
    runtime::grammar::TokenGrammarCompiler compiler_;
};

// Whether `arguments_json` (a JSON object) is a valid argument object of the declared tool
// `name` under the grammar's admitted parameter schema.
[[nodiscard]] bool valid_tool_arguments(const TokenGrammarData& grammar, std::string_view name,
                                        std::string_view arguments_json);

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
