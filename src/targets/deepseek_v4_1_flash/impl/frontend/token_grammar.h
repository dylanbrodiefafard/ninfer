#pragma once

#include "ninfer/types.h"
#include "runtime/grammar/token_grammar.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>

// Constrained output of deepseek-v4.1-flash/gsq-rco-coder over the shared token-grammar owner:
// JSON-schema, JSON-object and EBNF response constraints, and the DSML tool-call grammar of the
// declared tools (plans/deepseek-v4.1-flash.md Section 4.7).
namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

struct ToolCompletion;

struct TokenGrammarData {
    std::shared_ptr<const runtime::grammar::TokenGrammarData> mask;
    std::shared_ptr<const ToolCompletion> completion;
};

inline constexpr std::string_view kBlockTrigger = "\n\n<｜DSML｜";
inline constexpr std::string_view kBlockOpen    = "\n\n<｜DSML｜ calls";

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
// In content the output session admits the close ID as a turn terminator wherever the grammar
// admits EOS. This keeps it out of incomplete response documents and DSML blocks.
//
// Tools: free content text, then at most one DSML block, then only a turn terminator. It opens with
// "\n\n<｜DSML｜ calls>\n" (the parser's block opener), holds one or more invokes of declared tools
// separated by "\n", and closes with "\n</｜DSML｜ calls>". An invoke is `<｜DSML｜ invoke
// name="NAME">\n`, its parameters in any order (each `<｜DSML｜ parameter name="KEY"
// string="FLAG">VALUE</｜DSML｜ parameter>\n`, the required ones present) and `</｜DSML｜ invoke>`.
// Strings use stop-safe raw text; embedded JSON escapes the fullwidth DSML bar. Named
// parameters are unique online. Open schemas defer uniqueness of dynamic parameter names.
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
    std::mutex mutex_;
    // Keep the most recently used tool set's completion plan and both reasoning variants.
    std::vector<std::string> tools_;
    std::array<std::shared_ptr<const TokenGrammarData>, 2> tool_grammars_;
};

struct ArgumentError {
    std::string parameter;
    std::string detail;
    bool deferred = false;
};

// Checks structural rules on the JSON lexemes and deferred assertions on decoded values.
[[nodiscard]] std::optional<ArgumentError> check_tool_arguments(const TokenGrammarData& grammar,
                                                                std::string_view name,
                                                                std::string_view arguments_json);
[[nodiscard]] bool declared_parameter(const TokenGrammarData& grammar, std::string_view tool,
                                      std::string_view parameter);

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
