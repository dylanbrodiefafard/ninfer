#pragma once

#include "ninfer/types.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen3_6 {

struct TokenGrammarData {
    struct Definition {
        std::string name;
        nlohmann::ordered_json parameters;
        std::optional<xgrammar::CompiledGrammar> arguments_validator;
    };

    // Tool grammars have declarations; response grammars have no tool-publication metadata.
    std::vector<Definition> definitions;
    xgrammar::CompiledGrammar compiled;
    bool starts_in_reasoning = false;
    [[nodiscard]] std::optional<ToolCall> decode_call(std::string_view text) const;
};

namespace frontend_internal {

// The OutputSession owns this state. One matcher holds the committed parse; draft-mask walks
// advance it and roll back, and a preview stays applied until commit keeps it or discard rolls
// it back, so per-round host work depends on the round's tokens, not on the committed length
// (a fork copies the whole Earley history). Only a committed publication keeps grammar advanced.
class TokenGrammarState {
public:
    static constexpr std::size_t mask_words = (248077 + 31) / 32;
    explicit TokenGrammarState(std::shared_ptr<const TokenGrammarData> grammar,
                               std::vector<TokenId> ignored_model_stops = {});
    void preview(std::span<const TokenId> tokens,
                 std::span<const std::uint8_t> ignored_framing  = {},
                 std::span<const std::uint8_t> reasoning_closes = {});
    void commit_preview() noexcept;
    void discard_preview() noexcept;

    // Node zero is the committed root; its token/parent are ignored. Each other
    // node consumes its draft token from an earlier parent. Output is node-major,
    // including the final bonus column. Unreachable nodes have an unrestricted
    // mask, not an empty sampling domain: their parent forbids their acceptance.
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

// The special tokens that open and close reasoning in a format that frames it by token ID
// (Mistral v15 `[THINK]` and `[/THINK]`).
struct ReasoningTokens {
    TokenId open;
    TokenId close;
};

// One compiler per resident frontend/tokenizer. Request grammars are immutable;
// mutable matching/publication state belongs to the request's OutputSession.
class TokenGrammarCompiler {
public:
    // A Qwen format: every token, special or not, is matched by its text over the registered
    // 248,077-token domain, and constrained content follows a textual reasoning close.
    explicit TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer);
    // A format that frames reasoning by special-token ID (Mistral v15), over the tokenizer's
    // whole domain. Special tokens are reachable only through explicit token transitions, never
    // through text. A response constraint admits one optional `open content close` block, then
    // up to eight whitespace characters, then the JSON value, as mistral-common's
    // `think_grammar` does. It takes no tools and no EBNF grammar.
    TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer, ReasoningTokens reasoning);

    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile(std::span<const std::string> tools, bool starts_in_reasoning,
            const std::optional<OutputConstraint>& constraint = std::nullopt);

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    // Set for an ID-framed format: the request-independent `think? SAFE_WS?` prefix of every
    // JSON response grammar.
    std::optional<xgrammar::Grammar> reasoning_prefix_;
    std::mutex mutex_;
    std::optional<xgrammar::GrammarCompiler> compiler_;
    // Completed-call validation consumes UTF-8 bytes and needs no vocabulary token masks.
    std::optional<xgrammar::GrammarCompiler> arguments_compiler_;
};

} // namespace frontend_internal
} // namespace ninfer::targets::qwen3_6
