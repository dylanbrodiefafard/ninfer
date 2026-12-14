#pragma once

#include "ninfer/types.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

// The DeepSeek-V4.1 chat format: a native implementation of the base repository's
// `encoding/encoding.py` (revision 08c8657f), which is normative. Text only; images, internal
// classification tasks and incremental context encoding are not part of the product.
namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

enum class ThinkingMode : std::uint8_t {
    Chat,
    Thinking,
};

// The requested reasoning effort. The model's effort is a numeric budget in [1, 100].
enum class ReasoningEffortLevel : std::uint8_t {
    Low,
    Medium,
    High,
    Max,
};

// The identity's default budget, the effort of the published Coder figures. `encoding.py`'s own
// default is "high" (75); NInfer passes the budget explicitly.
inline constexpr std::uint32_t kDefaultReasoningBudget = 50;

// `encoding.py` maps "low" to 50, "high" to 75 and "max" to 100; "medium", the most common client
// default, maps to the identity's default 50.
[[nodiscard]] constexpr std::uint32_t reasoning_budget(ReasoningEffortLevel level) noexcept {
    switch (level) {
    case ReasoningEffortLevel::Low:
    case ReasoningEffortLevel::Medium:
        return 50;
    case ReasoningEffortLevel::High:
        return 75;
    case ReasoningEffortLevel::Max:
        return 100;
    }
    return kDefaultReasoningBudget;
}

enum class MessageRole : std::uint8_t {
    System,
    User,
    Assistant,
    Tool,
    LatestReminder,
};

struct EncoderMessage {
    MessageRole role = MessageRole::User;
    // Text content. Multi-part text joins its parts with "\n\n", as `encoding.py` joins blocks.
    std::string content;
    // Assistant reasoning.
    std::string reasoning_content;
    // Assistant calls: `name` is the tool name, optionally qualified as "namespace::name", and
    // `arguments_json` the call's JSON arguments text; `id` orders the tool results that follow.
    std::vector<ToolCall> tool_calls;
    // Tool results: the id of the call this result answers.
    std::string tool_call_id;
};

struct ChatEncodingOptions {
    ThinkingMode thinking_mode = ThinkingMode::Thinking;
    // Rendered at the start of a thinking-mode conversation; must be in [1, 100].
    std::uint32_t reasoning_budget = kDefaultReasoningBudget;
    // Drop reasoning before the latest user turn; `encoding.py` keeps it whenever tools are
    // declared.
    bool drop_thinking = true;
    // OpenAI tool declarations as JSON text, rendered into the first system message.
    std::vector<std::string> tools;
    // A response schema as JSON text, rendered into the first system message.
    std::optional<std::string> response_format;
};

// A rendered prompt: its text and the spans of client-supplied text, for Tokenizer::encode.
// Message content, reasoning, tool results, call names, argument keys and values, tool schemas
// and the response format are literal; added tokens come only from the encoder's own framing.
// `encoding.py` renders the same text, but its prompts are tokenized with added-token matching
// everywhere, so client text such as "<think>" or "<｜end▁of▁sentence｜>" becomes a control
// token there and ordinary byte-level BPE here: coding agents routinely pass source and documents
// that contain those spellings, and they must not change the conversation's structure.
struct RenderedPrompt {
    std::string text;
    std::vector<ByteSpan> literal_spans;
    // The conversation opens with a system turn (with the tools and response format it carries)
    // followed by a user turn: the prompt's system prefix ends before its first user token.
    bool system_prefix = false;
};

// The prompt of a conversation, from BOS through the generation header when the
// conversation ends in a user, tool or mid-conversation system turn. Tools and a response format
// belong to the first message; when it is not a system message, an empty system message is
// inserted first to carry them. Call arguments that are not a JSON object render as one string
// argument "arguments", as `encoding.py` tolerates them. Throws std::invalid_argument for an
// effort outside [1, 100], a malformed tool declaration or response format, and conflicting or
// doubly qualified tool names.
[[nodiscard]] RenderedPrompt render_chat_prompt(std::span<const EncoderMessage> messages,
                                                const ChatEncodingOptions& options);

// The text a generation-recovery retry appends to a rendered prompt whose generation header is
// still open (`reasoning_open`: the header opened reasoning, else it closed it): the failed turn,
// closed as an assistant turn with empty reasoning and content and with `closing_calls` (a
// rejected call batch, possibly empty); then `following`, the system, user and tool turns of the
// feedback, merged as render_chat_prompt merges them; then the generation header, which opens
// reasoning in Thinking mode. After a prompt render_chat_prompt rendered with drop_thinking false,
// it is exactly the text render_chat_prompt renders for the conversation that adds those turns.
// Tool results keep their order. Throws std::invalid_argument for an empty `following` and for an
// assistant or latest-reminder turn in it.
[[nodiscard]] RenderedPrompt render_recovery_suffix(bool reasoning_open,
                                                    std::span<const ToolCall> closing_calls,
                                                    std::span<const EncoderMessage> following,
                                                    ThinkingMode thinking);

// The name a tool declaration is rendered and called under: its function name, qualified as
// "namespace::name" by the declaration's namespace. Throws std::invalid_argument like
// render_chat_prompt.
[[nodiscard]] std::string declared_tool_name(const std::string& declaration);

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
