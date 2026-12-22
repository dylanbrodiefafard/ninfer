#pragma once

#include "ninfer/types.h"
#include "runtime/contract/published_output.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/token_grammar.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

// The length of the longest prefix of `text` that does not end inside a UTF-8 sequence.
[[nodiscard]] std::size_t complete_utf8_prefix(std::string_view text) noexcept;

// Whether valid UTF-8 contains a character outside Python's str.isspace() set.
[[nodiscard]] bool has_non_whitespace(std::string_view text) noexcept;

// Appends `bytes` with each invalid UTF-8 sequence (a stray byte, or a lead byte with the
// continuation bytes it gathered) replaced by one U+FFFD, so published text is valid UTF-8 even
// when the model emits stray byte tokens.
void append_valid_utf8(std::string& out, std::string_view bytes);
[[nodiscard]] runtime::AttributedText valid_utf8_prefix(const runtime::AttributedText& text,
                                                        std::size_t count);

// One parser transaction: channel text and completed calls, or a rejected tool block.
struct OutputPublication {
    runtime::PublishedOutput deltas;
    std::vector<ToolCall> tool_calls;
    std::unique_ptr<ToolGrammarDiagnostic> tool_issue;
};

// Incremental output semantics of `encoding.py`'s parse_message_from_completion_text, over
// committed tokens. A thinking-mode turn starts in reasoning, which the dedicated close token
// (128822) ends. The session decides where a dedicated close can end the subsequent content.
// With declared tools, "\n\n<｜DSML｜ calls" opens a DSML block. The parser follows
// `parse_tool_calls`: complete, well-formed calls of declared tools with JSON-valid non-string
// arguments publish as ToolCall values. Text publishes as soon as it is unambiguous: the parser
// holds back incomplete UTF-8 sequences and possible block openers. Call names keep their
// "namespace::name" qualification and arguments are `decode_dsml_to_arguments`'s JSON object
// text. A malformed block or invalid argument fails the turn, and a truncated block is
// withheld. With a tool grammar, completed arguments must satisfy the declared schema.
class OutputParser {
public:
    // `tools` are the request's OpenAI tool declarations; without any, DSML text is content.
    // `grammar` is the request's tool grammar or nullptr.
    OutputParser(std::shared_ptr<const Tokenizer> tokenizer, ThinkingMode mode,
                 std::span<const std::string> tools,
                 std::shared_ptr<const TokenGrammarData> grammar = nullptr);

    // Consumes committed tokens. Tokens after a turn terminator are a logic error.
    void push(std::span<const TokenId> tokens, OutputPublication& out,
              std::uint32_t first_token = 0);
    // Ends the turn (a turn terminator, a caller stop or a limit): an unfinished block is
    // discarded, not converted to answer text. A caller stop may itself complete the reserved
    // trigger. A known forced prefix is reserved even if interrupted before reaching that trigger.
    enum class UnfinishedOpener : std::uint8_t { Native, Forced };
    void finish(OutputPublication& out, std::string_view stopped_bytes = {},
                UnfinishedOpener opener = UnfinishedOpener::Native);

    // The channel the next token's text enters: reasoning or content, or none inside a DSML
    // block and after the turn has ended.
    [[nodiscard]] std::optional<OutputChannel> channel() const noexcept;

    // The content ends with the reserved trigger of a DSML block whose opener is still incomplete.
    [[nodiscard]] bool opening_block() const noexcept {
        return phase_ == Phase::Content && !tool_names_.empty() &&
               pending_.bytes.starts_with(kBlockTrigger);
    }

private:
    enum class Phase : std::uint8_t { Reasoning, Content, Block, Terminal };
    // The DSML block grammar of parse_tool_calls: each state reads up to the next of its stop
    // strings and checks the text it read.
    enum class BlockState : std::uint8_t { ExpectInvoke, InName, InParameter, AfterParameter };
    enum class Scan : std::uint8_t { Incomplete, Complete, Malformed };

    // Publishes the unambiguous prefix, withholding text at the reserved block trigger.
    void drain(bool final, OutputPublication& out);
    [[nodiscard]] Scan scan_block(OutputPublication& out);
    Scan fail(OutputPublication& out, std::string_view detail, std::size_t offset,
              std::string_view name  = {},
              ToolGrammarIssue cause = ToolGrammarIssue::FramingMismatch) const;
    void close_block(Scan result, OutputPublication& out);

    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<const TokenGrammarData> grammar_;
    std::vector<std::string> tool_names_;
    Phase phase_;
    // Decoded bytes not yet published (reasoning or content) or the open block's text after its
    // opener.
    runtime::AttributedText pending_;

    BlockState block_state_ = BlockState::ExpectInvoke;
    // Start of the text the current block state reads, in pending_.
    std::size_t segment_ = 0;
    // pending_ size at the last scan: a stop starting before it is already ruled out unless it
    // could end after it.
    std::size_t scanned_ = 0;
    std::string call_name_;

    // One DSML parameter of the open call: a string="true" value is raw text, a string="false"
    // value JSON text.
    struct Argument {
        std::string name;
        std::string value;
        bool is_string;
    };

    std::vector<Argument> call_arguments_;
    std::vector<ToolCall> block_calls_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
