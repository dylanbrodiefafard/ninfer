#pragma once

#include "ninfer/types.h"
#include "runtime/grammar/vocabulary.h"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// Target-neutral token grammars: request admission of tool and output schemas, compilation
// against a tokenizer's vocabulary, and the per-request matcher state that builds packed token
// masks. A target supplies its vocabulary, its reasoning prologue and, for tools, the
// structural-tag syntax of its call envelope; it owns the parsing of completed calls.
namespace ninfer::runtime::grammar {

struct ToolDefinition {
    std::string name;
    // The admitted parameter schema (see parse_tool_declaration).
    nlohmann::ordered_json parameters;
    // Byte-level validator of the completed call's JSON arguments, set by compile_tools.
    std::optional<xgrammar::CompiledGrammar> arguments_validator;
};

enum class ToolJsonKeys : std::uint8_t { Canonical, Decoded };

enum class TokenGrammarKind : std::uint8_t { Response, Tools, ToolFree };

// Immutable compiled request grammar, shared by the prepared prompt and its output sessions.
struct TokenGrammarData {
    // Only call-admitting tool grammars have declarations and argument validators.
    std::vector<ToolDefinition> definitions;
    xgrammar::CompiledGrammar compiled;
    std::size_t token_domain = 0;
    bool starts_in_reasoning = false;
    TokenGrammarKind kind    = TokenGrammarKind::Response;
};

// A reasoning phase that ends at the first occurrence of the close's bytes, however the tokens
// spell them: the close of a target whose output parser reads reasoning as text.
struct TextReasoningClose {
    // The byte spelling of the reasoning close.
    std::string close;
    // Byte strings the reasoning text of a tool grammar excludes, so a call envelope is never
    // rehearsed inside reasoning, where it would not be published as a call.
    std::vector<std::string> tool_excludes;
};

// A reasoning phase of whole tokens that ends only at the close token: the close of a target
// whose output parser ends reasoning at that token, so text spelling the close's bytes stays
// reasoning in the grammar as in the parser. Tokens with no grammar bytes (control tokens) are
// never admitted.
struct TokenReasoningClose {
    TokenId close = -1;
    // Tokens reasoning never admits, such as the model's stop tokens.
    std::vector<TokenId> excluded;
    // Tokens the reasoning of a tool grammar also excludes, so a call envelope is never rehearsed
    // inside reasoning with them.
    std::vector<TokenId> tool_excluded;
};

// The free reasoning phase that precedes the constrained phase when a request starts in
// reasoning: any text up to the reasoning close.
struct ReasoningPrologue {
    std::variant<TextReasoningClose, TokenReasoningClose> close;
    // Line feeds a response document may follow the close with; they are preserved as content.
    std::uint32_t framing_line_feeds = 0;
};

enum class ToolFormatAssertions : std::uint8_t { Annotations, ValidateOnCompletion };

// Parses one OpenAI tool declaration ({"function":{"name","parameters"}}) and admits its
// parameter schema: annotations and narrowing-only assertions are relaxed to a superset of the
// client's instances, keywords that would grant instances the grammar cannot enforce are
// rejected, and required keys get explicit named properties. Tool-name rules are the caller's.
// Throws RequestError(InvalidToolSchema).
[[nodiscard]] ToolDefinition
parse_tool_declaration(std::string_view json,
                       ToolFormatAssertions formats = ToolFormatAssertions::Annotations);

// The OutputSession owns this state. One matcher holds the committed parse; draft-mask walks
// advance it and roll back, and a preview stays applied until commit keeps it or discard rolls
// it back, so per-round host work depends on the round's tokens, not on the committed length
// (a fork copies the whole Earley history). Only a committed publication keeps grammar advanced.
class TokenGrammarState {
public:
    explicit TokenGrammarState(std::shared_ptr<const TokenGrammarData> grammar,
                               std::vector<TokenId> ignored_model_stops = {});
    void preview(std::span<const TokenId> tokens,
                 std::span<const std::uint8_t> ignored_framing  = {},
                 std::span<const std::uint8_t> reasoning_closes = {});
    // Failure-path replay of a licensed prefix, leaving the committed matcher unchanged.
    [[nodiscard]] bool admits_prefix(std::span<const TokenId> tokens);
    void commit_preview() noexcept;
    void discard_preview() noexcept;

    [[nodiscard]] std::size_t mask_words() const noexcept {
        return grammar::mask_words(grammar_->token_domain);
    }

    // Node zero is the committed root; its token/parent are ignored. Each other node consumes its
    // draft token from an earlier parent. Output is node-major, mask_words() words per node,
    // including the final bonus column. Unreachable nodes have an unrestricted mask, not an empty
    // sampling domain: their parent forbids their acceptance.
    // The tree is walked depth-first on the committed matcher, which is restored on return
    // (also when it throws). It throws std::logic_error while a preview is pending, and must
    // not run concurrently with a preview, commit, discard or another fill.
    void fill_masks(std::span<const TokenId> tokens, std::span<const std::int32_t> parents,
                    std::span<std::uint32_t> words, TokenId replay_close = -1,
                    std::span<const std::uint8_t> replay_close_allowed    = {},
                    std::span<const std::uint8_t> reasoning_close_allowed = {});

private:
    // A pending preview has advanced committed_ by `applied_steps` matcher steps, which
    // discard rolls back. After a reasoning close, `replacement` is the restarted matcher that
    // commit moves in place of committed_.
    struct Preview {
        int applied_steps = 0;
        std::optional<xgrammar::GrammarMatcher> replacement;
    };

    // Accepts `token`, counting the matcher steps a rollback must undo in `history`. An
    // ignored model stop is validated and leaves the matcher unchanged.
    bool advance(xgrammar::GrammarMatcher& matcher, TokenId token, int& history) const;
    std::shared_ptr<const TokenGrammarData> grammar_;
    std::vector<TokenId> ignored_model_stops_;
    xgrammar::GrammarMatcher committed_;
    std::optional<Preview> preview_;
};

// One compiler per resident frontend/tokenizer. Request grammars are immutable; mutable
// matching/publication state belongs to the request's OutputSession. Compilation is serialized;
// the compiled-grammar caches persist across requests.
class TokenGrammarCompiler {
public:
    // The vocabulary is built on the first compilation, so a frontend that never compiles a
    // grammar pays neither its copy nor the cold vocabulary preprocessing. `vocabulary` must
    // return exactly `token_domain` entries.
    TokenGrammarCompiler(std::size_t token_domain, std::function<GrammarVocabulary()> vocabulary);

    [[nodiscard]] std::size_t token_domain() const noexcept { return token_domain_; }

    // A JSON-schema, JSON-object or EBNF output constraint. JSON documents start immediately,
    // with at most 65 whitespace characters per gap between syntax elements and four after the
    // root value. Throws RequestError(InvalidOutputConstraint).
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile_response(const OutputConstraint& constraint,
                     const std::optional<ReasoningPrologue>& prologue);

    // Tool calls in the target's envelope: `dispatch` is the structural-tag format of the
    // content phase (for example triggered tags whose contents reference the definitions'
    // schemas). The completed-call validator recognizes the envelope's JSON key spellings.
    // Throws RequestError(InvalidToolSchema).
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile_tools(std::vector<ToolDefinition> definitions, nlohmann::ordered_json dispatch,
                  const std::optional<ReasoningPrologue>& prologue,
                  ToolJsonKeys keys = ToolJsonKeys::Canonical);

    // A text-only tool-recovery attempt has no reasoning prologue or call alternatives.
    // Match protocol exclusions by bytes so no tokenization can open a tool block.
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile_tool_free(std::vector<std::string> excluded_markup);

private:
    xgrammar::GrammarCompiler& vocabulary_compiler();

    const std::size_t token_domain_;
    std::function<GrammarVocabulary()> vocabulary_;
    std::mutex mutex_;
    std::optional<xgrammar::GrammarCompiler> compiler_;
    // Completed-call validation consumes UTF-8 bytes and needs no vocabulary token masks.
    std::optional<xgrammar::GrammarCompiler> arguments_compiler_;
};

} // namespace ninfer::runtime::grammar
