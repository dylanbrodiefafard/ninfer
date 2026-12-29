#pragma once

#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6::frontend_internal {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

// Rendered text plus the byte spans that encode as data (message text, tool calls, tool
// definitions, and data text the Qwen4 encoder itself inserts). Template markup outside those spans
// is structural and encodes with added tokens.
struct RenderedFragment {
    std::string text;
    std::vector<ByteSpan> literal_spans;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
    [[nodiscard]] RenderedFragment rendered_content(bool add_vision_id = false,
                                                    int* image_count   = nullptr,
                                                    int* video_count   = nullptr) const;
};

struct ChatRenderOptions {
    bool add_generation_prompt = true;
    bool mark_system_prompt    = false;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    std::optional<OutputConstraint> output_constraint;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::size_t offset         = 0;
    // The checkpoint is this request's own generation opener (not an earlier turn's).
    bool generation_opener = false;
};

struct RenderedChat {
    std::string text;
    std::vector<ByteSpan> literal_spans;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    // Byte offsets of each assistant turn's turn-closure frontier when thinking is not preserved:
    // immediately after `<|im_start|>assistant\n` for the Qwen3.6 templates, whose history omits
    // the empty think wrapper, and immediately after `<|im_start|>assistant\n<think>` for Qwen4,
    // whose history keeps `<think></think>` when it drops reasoning. A later cold prefill has to
    // stop there to match the checkpoint that turn captured.
    std::vector<std::size_t> turn_closure_offsets;
    std::optional<std::size_t> system_prompt_end;
};

enum class ChatTemplateSemantics : std::uint8_t {
    ThinkingToggle,
    ReasoningEffort,
    // Qwen4-35B-A3B's checkpoint encoder (`Qwen4ChatEncoder` in encoding_qwen4.py): a reasoning
    // effort system turn, tight think blocks, a native tool role, and per-segment tokenization.
    Qwen4,
    // Mistral 5 Nano's Tekken v15 instruct format (mistral_common's InstructTokenizerV15): control
    // tokens around system, user and assistant turns, a `[MODEL_SETTINGS]` reasoning effort before
    // the first user turn, and per-chunk tokenization. It has no Jinja source.
    MistralV15,
};

// A template's exact assistant generation prologues and the turn closures that complete each one
// with an empty answer, used to splice recovery feedback after an abandoned generation.
struct GenerationFraming {
    std::string_view thinking_prologue;
    std::string_view content_prologue;
    // Closes a turn opened by `thinking_prologue` without repeating it.
    std::string_view thinking_close;
    std::string_view content_close;
};

class CompiledChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate resolve(std::string_view source);
    [[nodiscard]] static CompiledChatTemplate mistral_v15() noexcept;

    [[nodiscard]] PromptCapabilities capabilities() const noexcept;
    // Null for MistralV15: its generation has no assistant prologue and follows only a user
    // message or a tool result, so a recovery notice cannot stand before it.
    [[nodiscard]] std::optional<GenerationFraming> generation_framing() const noexcept;
    // How the tokenizer must treat RenderedChat literal spans to reproduce the template's tokens.
    [[nodiscard]] LiteralSpanTokenization literal_span_tokenization() const noexcept;
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      const ChatRenderOptions& options = {}) const;
    // Per-message turns only: no tools preamble, no reasoning-instruction block,
    // and no generation prompt. Assistants are rendered as a suffix after the
    // conversation's last user query. MistralV15 has none (logic_error).
    [[nodiscard]] RenderedFragment render_fragment(const std::vector<ChatMessage>& messages,
                                                   const ChatRenderOptions& options = {}) const;

private:
    explicit CompiledChatTemplate(ChatTemplateSemantics semantics) noexcept
        : semantics_(semantics) {}

    ChatTemplateSemantics semantics_;
};

} // namespace ninfer::targets::qwen3_6::frontend_internal
