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
    // A Qwen call: the complete `<tool_call>…</tool_call>` envelope text.
    [[nodiscard]] std::optional<ToolCall> decode_call(std::string_view text) const;
    // An ID-framed (Mistral v15) call: the bytes between `[TOOL_CALLS]` and `[ARGS]`, and those
    // after `[ARGS]` up to the next call or EOS. Returns nothing unless the name is declared and
    // the arguments are one JSON object, free of duplicate keys, that its validator accepts.
    [[nodiscard]] std::optional<ToolCall> decode_id_call(std::string_view name,
                                                         std::string_view arguments) const;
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

// The special tokens of a format that frames reasoning and tool calls by token ID (Mistral v15
// `[THINK]`, `[/THINK]`, `[TOOL_CALLS]` and `[ARGS]`).
struct IdFraming {
    TokenId reasoning_open;
    TokenId reasoning_close;
    TokenId tool_calls;
    TokenId arguments;
};

// One compiler per resident frontend/tokenizer. Request grammars are immutable;
// mutable matching/publication state belongs to the request's OutputSession.
class TokenGrammarCompiler {
public:
    // A Qwen format: every token, special or not, is matched by its text over the registered
    // 248,077-token domain, and constrained content follows a textual reasoning close.
    explicit TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer);
    // A format that frames reasoning and calls by special-token ID (Mistral v15), over the
    // tokenizer's whole domain. Special tokens are reachable only through explicit token
    // transitions, never through text. Grammars follow mistral-common's `think_grammar`: one
    // optional `[THINK]` block of at least one text token, then either a JSON response after up
    // to eight whitespace characters, or, with tools, text, or optional text followed by one or
    // more `[TOOL_CALLS]name[ARGS]{arguments}` calls. A strict tool's arguments follow its
    // schema; another tool's are any JSON object. It takes no EBNF grammar.
    TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer, IdFraming framing);

    // The output grammar of one request: nothing without tools or a constraint, else its tool
    // calls under `choice` or its constrained answer. Every declaration is validated; a Named
    // choice compiles only its tool. A forced choice (Required or Named) admits no answer
    // without a call: in a Qwen format the answer after the reasoning close is one or more
    // `<tool_call>` blocks, each after up to two whitespace characters, then up to four; in the
    // ID-framed format it is mistral-common's `think? content? fcall+`.
    // Throws RequestError (InvalidToolSchema or InvalidOutputConstraint) for a client error,
    // std::logic_error for a combination its frontend never requests.
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile(std::span<const std::string> tools, bool starts_in_reasoning,
            const std::optional<OutputConstraint>& constraint = std::nullopt,
            const ToolChoice& choice                          = {});

private:
    std::shared_ptr<const Tokenizer> tokenizer_;

    // An ID-framed format's tokens, the structural-tag formats every grammar of it shares
    // (`think?` and the text body), and the compiled `think? SAFE_WS?` prefix of a JSON response.
    struct IdGrammar {
        IdFraming framing;
        nlohmann::ordered_json thinking;
        nlohmann::ordered_json text;
        xgrammar::Grammar response_prefix;
    };

    std::optional<IdGrammar> id_grammar_;
    std::mutex mutex_;
    std::optional<xgrammar::GrammarCompiler> compiler_;
    // Completed-call validation consumes UTF-8 bytes and needs no vocabulary token masks.
    std::optional<xgrammar::GrammarCompiler> arguments_compiler_;
};

} // namespace frontend_internal
} // namespace ninfer::targets::qwen3_6
