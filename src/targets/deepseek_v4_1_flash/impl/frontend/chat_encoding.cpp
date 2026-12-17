#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"

#include "targets/deepseek_v4_1_flash/impl/frontend/python_json.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {
namespace {

constexpr std::string_view kBos            = "<｜begin▁of▁sentence｜>";
constexpr std::string_view kEos            = "<｜end▁of▁sentence｜>";
constexpr std::string_view kThinkOpen      = "<think>";
constexpr std::string_view kThinkClose     = "</think>";
constexpr std::string_view kSystem         = "<｜System｜>";
constexpr std::string_view kUser           = "<｜User｜>";
constexpr std::string_view kAssistant      = "<｜Assistant｜>";
constexpr std::string_view kLatestReminder = "<｜latest_reminder｜>";
constexpr std::string_view kDsml           = "｜DSML｜";

constexpr std::string_view kToolsTemplateHead =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can "
    "invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE"
    "</｜DSML｜ parameter>\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types "
    "(numbers, booleans, arrays, objects), pass the value in JSON format and set "
    "`string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning "
    "inside <think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n";
constexpr std::string_view kToolsTemplateTail =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool "
    "calls.\n";
constexpr std::string_view kResponseFormatHead =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

// Prompt text with its client-supplied spans. Framing is the encoder's own text (special tokens,
// turn markers, the tools and response-format templates, DSML tags); literal text comes from the
// request and never encodes as an added token, except for native assistant grounding markers.
class PromptBuilder {
public:
    explicit PromptBuilder(Checkpoint checkpoint) : checkpoint_(checkpoint) {}

    PromptBuilder& framing(std::string_view text) {
        prompt_.text.append(text);
        return *this;
    }

    PromptBuilder& literal(std::string_view text) {
        if (text.empty()) { return *this; }
        const std::size_t begin = prompt_.text.size();
        prompt_.text.append(text);
        if (!prompt_.literal_spans.empty() && prompt_.literal_spans.back().end == begin) {
            prompt_.literal_spans.back().end = prompt_.text.size();
        } else {
            prompt_.literal_spans.push_back({begin, prompt_.text.size()});
        }
        return *this;
    }

    // Only these markers can be passed back as added tokens in historical assistant text
    // and DSML arguments. Other spellings, including turn and DSML controls, stay literal.
    PromptBuilder& assistant_text(std::string_view text) {
        if (checkpoint_ == Checkpoint::V1017) { return literal(text); }
        constexpr std::array<std::string_view, 8> grounding{
            "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜/point｜>",
            "<｜box｜>",     "<｜/box｜>",     "<｜ref｜>",   "<｜/ref｜>",
        };
        std::size_t begin = 0;
        for (std::size_t at = text.find("<｜"); at != std::string_view::npos;
             at             = text.find("<｜", at + 1)) {
            const auto marker = std::ranges::find_if(grounding, [&](std::string_view token) {
                return text.substr(at).starts_with(token);
            });
            if (marker == grounding.end()) { continue; }
            literal(text.substr(begin, at - begin));
            framing(*marker);
            begin = at + marker->size();
        }
        return literal(text.substr(begin));
    }

    PromptBuilder& literal_json(const PythonJson& value) {
        return literal(dump_python_json(value));
    }

    [[nodiscard]] RenderedPrompt take() { return std::move(prompt_); }

private:
    Checkpoint checkpoint_;
    RenderedPrompt prompt_;
};

// A tool name split at its "::" namespace qualifier, as `_split_tool_name` validates it.
struct ToolName {
    std::optional<std::string> name_space;
    std::string name;

    [[nodiscard]] std::string qualified() const {
        return name_space ? *name_space + "::" + name : name;
    }
};

ToolName split_tool_name(std::string_view name, std::optional<std::string> name_space) {
    if (const auto separator = name.find("::"); separator != std::string_view::npos) {
        const std::string prefix(name.substr(0, separator));
        if (name_space && *name_space != prefix) {
            throw std::invalid_argument("conflicting tool namespaces: " + *name_space +
                                        " != " + prefix);
        }
        name_space = prefix;
        name       = name.substr(separator + 2);
    }
    if (name.find("::") != std::string_view::npos ||
        (name_space && name_space->find("::") != std::string::npos)) {
        throw std::invalid_argument("tool name and namespace must not contain '::': " +
                                    std::string(name));
    }
    return {std::move(name_space), std::string(name)};
}

const std::string& require_string(const PythonJson& value, std::string_view what) {
    if (value.kind() != PythonJson::Kind::String) {
        throw std::invalid_argument(std::string(what) + " must be a string");
    }
    return value.string_value();
}

// `tools_from_openai_format` for one declaration: the function object with its name qualified
// by the declaration's (or the function's) namespace and the namespace description prepended to
// the function description.
PythonJson tool_schema(const std::string& declaration) {
    const PythonJson tool = parse_python_json(declaration);
    const PythonJson* functor =
        tool.kind() == PythonJson::Kind::Object ? tool.find("function") : nullptr;
    if (functor == nullptr || functor->kind() != PythonJson::Kind::Object) {
        throw std::invalid_argument("tool declaration must have a function object");
    }
    PythonJson function = *functor;
    if (const PythonJson* name_space = tool.find("namespace");
        name_space != nullptr && name_space->kind() != PythonJson::Kind::Null) {
        function.set("namespace", *name_space);
    }
    const PythonJson* name = function.find("name");
    if (name == nullptr) { throw std::invalid_argument("tool function must have a name"); }
    std::optional<std::string> qualifier;
    const PythonJson* name_space = function.find("namespace");
    if (name_space != nullptr && name_space->kind() == PythonJson::Kind::Object) {
        const PythonJson* inner = name_space->find("name");
        if (inner == nullptr) { throw std::invalid_argument("tool namespace must have a name"); }
        qualifier = require_string(*inner, "tool namespace name");
    } else if (name_space != nullptr && name_space->kind() != PythonJson::Kind::Null) {
        qualifier = require_string(*name_space, "tool namespace");
    }
    function.set("name",
                 PythonJson::string(
                     split_tool_name(require_string(*name, "tool name"), qualifier).qualified()));
    const PythonJson removed = function.erase("namespace");
    if (removed.kind() == PythonJson::Kind::Object) {
        const PythonJson* description = removed.find("description");
        if (description != nullptr && description->kind() != PythonJson::Kind::Null &&
            !require_string(*description, "tool namespace description").empty()) {
            std::string text = description->string_value() + "\n";
            if (const PythonJson* own = function.find("description");
                own != nullptr && own->kind() != PythonJson::Kind::Null) {
                text += require_string(*own, "tool description");
            }
            function.set("description", PythonJson::string(std::move(text)));
        }
    }
    return function;
}

void render_tools(PromptBuilder& out, const std::vector<std::string>& tools) {
    out.framing(kToolsTemplateHead);
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (i != 0) { out.framing("\n"); }
        out.literal_json(tool_schema(tools[i]));
    }
    out.framing(kToolsTemplateTail);
}

// `encode_arguments_to_dsml`: one DSML parameter line per argument. Arguments that are not a
// JSON object, after decoding up to two levels of JSON-string encoding, become the single
// string argument "arguments" holding the original text.
void render_arguments(PromptBuilder& out, const std::string& arguments_json) {
    std::optional<PythonJson> arguments;
    std::optional<PythonJson> current = PythonJson::string(arguments_json);
    for (int depth = 0; depth < 2 && current && current->kind() == PythonJson::Kind::String;
         ++depth) {
        try {
            current = parse_python_json(current->string_value());
        } catch (const std::invalid_argument&) { break; }
    }
    if (current && current->kind() == PythonJson::Kind::Object) {
        arguments = std::move(current);
    } else {
        arguments = PythonJson::object();
        arguments->set("arguments", PythonJson::string(arguments_json));
    }
    bool first = true;
    for (const auto& [key, value] : arguments->members()) {
        if (!first) { out.framing("\n"); }
        first                = false;
        const bool is_string = value.kind() == PythonJson::Kind::String;
        out.framing("<").framing(kDsml).framing(" parameter name=\"").assistant_text(key);
        out.framing("\" string=\"").framing(is_string ? "true" : "false").framing("\">");
        if (is_string) {
            out.assistant_text(value.string_value());
        } else {
            // Re-render the same JSON value without reintroducing a DSML delimiter into
            // historical calls or native recovery prompts.
            constexpr std::string_view bar     = "｜";
            constexpr std::string_view escaped = "\\uff5c";
            std::string json                   = dump_python_json(value);
            for (std::size_t at = 0; (at = json.find(bar, at)) != std::string::npos;
                 at += escaped.size()) {
                json.replace(at, bar.size(), escaped);
            }
            out.literal(json);
        }
        out.framing("</").framing(kDsml).framing(" parameter>");
    }
}

void render_tool_calls(PromptBuilder& out, std::span<const ToolCall> calls) {
    out.framing("\n\n<").framing(kDsml).framing(" calls>\n");
    for (std::size_t i = 0; i < calls.size(); ++i) {
        if (i != 0) { out.framing("\n"); }
        out.framing("<").framing(kDsml).framing(" invoke name=\"");
        out.literal(split_tool_name(calls[i].name, std::nullopt).qualified()).framing("\">\n");
        render_arguments(out, calls[i].arguments_json);
        out.framing("\n</").framing(kDsml).framing(" invoke>");
    }
    out.framing("\n</").framing(kDsml).framing(" calls>");
}

// A message after `merge_tool_messages`: tool results become blocks of user messages, and
// consecutive user turns merge into one.
struct Block {
    bool tool_result = false;
    std::string text;
    std::string tool_use_id;
};

struct Merged {
    MessageRole role = MessageRole::User;
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::vector<Block> blocks;
    bool carries_tools = false;
};

std::vector<Merged> merge_messages(std::span<const EncoderMessage> messages) {
    std::vector<Merged> merged;
    for (const EncoderMessage& message : messages) {
        if (message.role == MessageRole::Tool || message.role == MessageRole::User) {
            if (merged.empty() || merged.back().role != MessageRole::User) {
                // Only the first message can supply the fallback for an empty merged list.
                merged.push_back(
                    Merged{.role    = MessageRole::User,
                           .content = message.empty_user_blocks ? message.content : ""});
            }
            if (!message.empty_user_blocks) {
                merged.back().blocks.push_back(Block{message.role == MessageRole::Tool,
                                                     message.content, message.tool_call_id});
            }
            continue;
        }
        merged.push_back(Merged{.role              = message.role,
                                .content           = message.content,
                                .reasoning_content = message.reasoning_content,
                                .tool_calls        = message.tool_calls});
    }
    return merged;
}

// `sort_tool_results_by_call_order`: a user turn's tool results follow the call order of the
// latest assistant turn with calls; results naming no such call sort first, stably.
void sort_tool_results(std::vector<Merged>& messages) {
    std::unordered_map<std::string, std::size_t> order;
    for (Merged& message : messages) {
        if (message.role == MessageRole::Assistant && !message.tool_calls.empty()) {
            order.clear();
            for (std::size_t i = 0; i < message.tool_calls.size(); ++i) {
                if (!message.tool_calls[i].id.empty()) {
                    order.insert_or_assign(message.tool_calls[i].id, i);
                }
            }
            continue;
        }
        if (message.role != MessageRole::User || order.empty()) { continue; }
        std::vector<Block> results;
        for (const Block& block : message.blocks) {
            if (block.tool_result) { results.push_back(block); }
        }
        if (results.size() < 2) { continue; }
        std::stable_sort(results.begin(), results.end(), [&](const Block& a, const Block& b) {
            const auto rank = [&](const Block& block) {
                const auto found = order.find(block.tool_use_id);
                return found == order.end() ? 0 : found->second;
            };
            return rank(a) < rank(b);
        });
        std::size_t next = 0;
        for (Block& block : message.blocks) {
            if (block.tool_result) { block = std::move(results[next++]); }
        }
    }
}

// A merged user turn: its text and tool-result blocks, "\n\n" apart, or the first message's
// fallback string if no blocks survived the merge.
void render_user_turn(PromptBuilder& out, const Merged& message) {
    out.framing(kUser);
    if (message.blocks.empty()) { out.literal(message.content); }
    for (std::size_t block = 0; block < message.blocks.size(); ++block) {
        if (block != 0) { out.framing("\n\n"); }
        if (message.blocks[block].tool_result) {
            out.framing("<tool_result>")
                .literal(message.blocks[block].text)
                .framing("</tool_result>");
        } else {
            out.literal(message.blocks[block].text);
        }
    }
}

// The generation header after the conversation's last turn.
void render_generation_header(PromptBuilder& out, bool open_reasoning) {
    out.framing(kAssistant).framing(open_reasoning ? kThinkOpen : kThinkClose);
}

// `find_last_user_index`: the latest user turn with text, or mid-conversation system turn.
std::ptrdiff_t last_user_index(const std::vector<Merged>& messages) {
    for (auto index = static_cast<std::ptrdiff_t>(messages.size()) - 1; index >= 0; --index) {
        const Merged& message = messages[static_cast<std::size_t>(index)];
        if (message.role == MessageRole::User && !message.blocks.empty() &&
            std::none_of(message.blocks.begin(), message.blocks.end(),
                         [](const Block& block) { return !block.tool_result; })) {
            continue;
        }
        if (message.role == MessageRole::User ||
            (message.role == MessageRole::System && index > 0)) {
            return index;
        }
    }
    return -1;
}

} // namespace

std::string declared_tool_name(const std::string& declaration) {
    return tool_schema(declaration).find("name")->string_value();
}

RenderedPrompt render_chat_prompt(std::span<const EncoderMessage> messages,
                                  const ChatEncodingOptions& options) {
    const bool thinking = options.thinking_mode == ThinkingMode::Thinking;
    if (options.reasoning_budget < 1 || options.reasoning_budget > 100) {
        throw std::invalid_argument("DeepSeek reasoning effort must be in [1, 100]");
    }
    std::vector<Merged> full = merge_messages(messages);
    const bool system_extras = !options.tools.empty() || options.response_format.has_value();
    if (system_extras && (full.empty() || full.front().role != MessageRole::System)) {
        full.insert(full.begin(), Merged{.role = MessageRole::System});
    }
    if (system_extras) { full.front().carries_tools = true; }
    sort_tool_results(full);

    // Declared tools keep every turn's reasoning. Otherwise `_drop_thinking_messages` drops the
    // reasoning of assistant turns before the latest user turn, which the assistant rendering
    // below omits.
    const bool drop_thinking       = options.drop_thinking && options.tools.empty();
    const std::ptrdiff_t last_user = last_user_index(full);

    PromptBuilder prompt(options.checkpoint);
    prompt.framing(kBos);
    for (std::size_t index = 0; index < full.size(); ++index) {
        const Merged& message = full[index];
        const auto position   = static_cast<std::ptrdiff_t>(index);
        if (index == 0 && (thinking || message.role == MessageRole::System)) {
            prompt.framing(kSystem);
        }
        if (index == 0 && thinking) {
            prompt.framing("Reasoning Effort: ")
                .framing(std::to_string(options.reasoning_budget))
                .framing(
                    " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        switch (message.role) {
        case MessageRole::System:
            if (index > 0) { prompt.framing(kSystem); }
            prompt.literal(message.content);
            if (message.carries_tools && !options.tools.empty()) {
                prompt.framing("\n\n");
                render_tools(prompt, options.tools);
            }
            if (message.carries_tools && options.response_format) {
                prompt.framing("\n\n").framing(kResponseFormatHead);
                prompt.literal_json(parse_python_json(*options.response_format));
            }
            break;
        case MessageRole::User:
            render_user_turn(prompt, message);
            break;
        case MessageRole::LatestReminder:
            prompt.framing(kLatestReminder).literal(message.content);
            break;
        case MessageRole::Assistant:
            if (thinking && (!drop_thinking || position > last_user)) {
                prompt.assistant_text(message.reasoning_content).framing(kThinkClose);
            }
            prompt.assistant_text(message.content);
            if (!message.tool_calls.empty()) { render_tool_calls(prompt, message.tool_calls); }
            prompt.framing(kEos);
            break;
        case MessageRole::Tool:
            throw std::logic_error("tool messages are merged into user turns");
        }
        const bool next_turn_follows = index + 1 < full.size() &&
                                       full[index + 1].role != MessageRole::Assistant &&
                                       full[index + 1].role != MessageRole::LatestReminder;
        if (next_turn_follows) { continue; }
        if (message.role == MessageRole::User ||
            (message.role == MessageRole::System && index > 0)) {
            render_generation_header(prompt, thinking && (!drop_thinking || position >= last_user));
        }
    }
    return prompt.take();
}

RenderedPrompt render_recovery_suffix(bool reasoning_open, std::span<const ToolCall> closing_calls,
                                      std::span<const EncoderMessage> following,
                                      ThinkingMode thinking, Checkpoint checkpoint) {
    if (following.empty()) {
        throw std::invalid_argument("a recovery suffix needs a turn after the closed one");
    }
    PromptBuilder suffix(checkpoint);
    // The open turn closes as an assistant turn with empty reasoning and content.
    if (reasoning_open) { suffix.framing(kThinkClose); }
    if (!closing_calls.empty()) { render_tool_calls(suffix, closing_calls); }
    suffix.framing(kEos);
    for (const Merged& message : merge_messages(following)) {
        switch (message.role) {
        case MessageRole::System:
            suffix.framing(kSystem).literal(message.content);
            break;
        case MessageRole::User:
            render_user_turn(suffix, message);
            break;
        case MessageRole::Assistant:
        case MessageRole::LatestReminder:
        case MessageRole::Tool:
            throw std::invalid_argument(
                "a recovery suffix renders only system, user and tool turns after the closed one");
        }
    }
    render_generation_header(suffix, thinking == ThinkingMode::Thinking);
    return suffix.take();
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
