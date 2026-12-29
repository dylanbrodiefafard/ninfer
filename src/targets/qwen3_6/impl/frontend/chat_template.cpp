#include "targets/qwen3_6/impl/frontend/chat_template.h"

#include "targets/qwen3_6/impl/frontend/digest.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen3_6::frontend_internal {
namespace {

using OrderedJson = nlohmann::ordered_json;
namespace uni     = ninfer::text::unicode_internal;

constexpr Sha256Digest kThinkingToggleTemplateDigest{
    0xe8, 0x4f, 0x32, 0xa2, 0x3f, 0xdd, 0xa2, 0x76, 0x89, 0xf8, 0x68, 0xaa, 0x4a, 0x1a, 0x56, 0x21,
    0xf4, 0x11, 0x33, 0xe5, 0x1a, 0x48, 0xd7, 0xf3, 0xef, 0xcb, 0xea, 0x28, 0x39, 0x57, 0x42, 0x59,
};

constexpr Sha256Digest kReasoningEffortTemplateDigest{
    0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3, 0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
    0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a, 0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
};

// Qwen3.8-Flash-Next ships the ReasoningEffort template with one change: each assistant body,
// from the text after `<|im_start|>assistant\n` through its `<|im_end|>`, is wrapped in a
// Hugging Face `{%- generation %}...{%- endgeneration %}` block, and the header and trailing
// newline move into separate output statements around it. The block only marks assistant spans
// for training masks and emits its body unchanged, and the whitespace control on the new tags
// and their neighbours strips all template whitespace between them, so both templates render
// byte-identical prompts and share one semantics.
constexpr Sha256Digest kFlashNextReasoningEffortTemplateDigest{
    0xaf, 0x16, 0xf6, 0x54, 0x96, 0x8d, 0x47, 0xd0, 0x9a, 0x6c, 0x60, 0x4e, 0x00, 0x37, 0x0b, 0x12,
    0xdb, 0xc2, 0x1f, 0x76, 0x45, 0x6f, 0x59, 0xc9, 0xe9, 0x8b, 0x82, 0xe8, 0x4d, 0x9f, 0x63, 0x75,
};

// Qwen4-35B-A3B tokenizer-compat/chat_template.jinja. Rendering follows the checkpoint's
// authoritative encoder (`Qwen4ChatEncoder` in encoding_qwen4.py), not the Jinja approximation.
constexpr Sha256Digest kQwen4TemplateDigest{
    0x33, 0xd8, 0xfe, 0x1c, 0xbc, 0x49, 0xb3, 0x32, 0x0a, 0xf4, 0xaf, 0xe5, 0x4b, 0x00, 0xb9, 0xcb,
    0x14, 0xdb, 0xf2, 0x67, 0x45, 0xe2, 0x28, 0x4f, 0xa6, 0x01, 0xbb, 0xf4, 0x6e, 0xb9, 0x58, 0xe0,
};

constexpr std::string_view kLowReasoningInstructions =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
    "the conclusion without unnecessary elaboration.";

constexpr std::string_view kXHighReasoningInstructions =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
    "clarity in the final answer.";

// Appends template markup and client text while recording which bytes are literal.
class RenderBuffer {
public:
    void markup(std::string_view text) { text_ += text; }

    void literal(std::string_view text) {
        if (text.empty()) { return; }
        const std::size_t begin = text_.size();
        text_ += text;
        if (!spans_.empty() && spans_.back().end == begin) {
            spans_.back().end = text_.size();
        } else {
            spans_.push_back(ByteSpan{.begin = begin, .end = text_.size()});
        }
    }

    void append(const RenderedFragment& fragment) {
        const std::size_t base = text_.size();
        text_ += fragment.text;
        for (const ByteSpan span : fragment.literal_spans) {
            if (!spans_.empty() && spans_.back().end == base + span.begin) {
                spans_.back().end = base + span.end;
            } else {
                spans_.push_back(ByteSpan{.begin = base + span.begin, .end = base + span.end});
            }
        }
    }

    // Data text that starts its own literal span even when it abuts the previous one, so a
    // segmented tokenizer begins a new BPE run at its first byte.
    void segment(std::string_view text) {
        if (text.empty()) { return; }
        const std::size_t begin = text_.size();
        text_ += text;
        spans_.push_back(ByteSpan{.begin = begin, .end = text_.size()});
    }

    [[nodiscard]] std::size_t size() const noexcept { return text_.size(); }

    [[nodiscard]] RenderedFragment take() && {
        return RenderedFragment{.text = std::move(text_), .literal_spans = std::move(spans_)};
    }

private:
    std::string text_;
    std::vector<ByteSpan> spans_;
};

bool is_instruction_role(ChatRole role) noexcept {
    return role == ChatRole::System || role == ChatRole::Developer;
}

void validate_instruction_message(const ChatMessage& message) {
    if (message.has_media()) {
        throw std::invalid_argument(
            "system and developer messages cannot contain images or videos");
    }
    if (!message.reasoning_content.empty() || !message.tool_calls.empty() ||
        !message.tool_call_id.empty()) {
        throw std::invalid_argument("system and developer messages may contain only text content");
    }
}

std::string trim_ascii_whitespace(const std::string& text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }

    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return text.substr(begin, end - begin);
}

RenderedFragment trim_ascii_whitespace(const RenderedFragment& fragment) {
    const std::string& text = fragment.text;
    std::size_t begin       = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    RenderedFragment trimmed{.text = text.substr(begin, end - begin), .literal_spans = {}};
    for (const ByteSpan span : fragment.literal_spans) {
        const std::size_t clipped_begin = std::max(span.begin, begin);
        const std::size_t clipped_end   = std::min(span.end, end);
        if (clipped_begin < clipped_end) {
            trimmed.literal_spans.push_back(
                ByteSpan{.begin = clipped_begin - begin, .end = clipped_end - begin});
        }
    }
    return trimmed;
}

bool starts_with(const std::string& text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

long last_real_user_query(const std::vector<ChatMessage>& messages) {
    for (long i = static_cast<long>(messages.size()) - 1; i >= 0; --i) {
        const ChatMessage& message = messages[static_cast<std::size_t>(i)];
        if (message.role != ChatRole::User) { continue; }
        const std::string content = trim_ascii_whitespace(message.rendered_content().text);
        if (!(starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>"))) {
            return i;
        }
    }
    throw std::invalid_argument("no user query found in chat messages");
}

// Split an assistant turn into (reasoning, content) exactly as the Qwen3.6 jinja
// does when reasoning_content is not provided: reasoning is the text between the
// last <think> and the first </think>; content is everything after the last
// </think>. When there is no </think> the whole thing is content and reasoning is
// empty. The parts are byte ranges of the input so its literal spans (and any
// media markup) carry over to each part.
struct ThinkSplit {
    std::size_t reasoning_begin = 0;
    std::size_t reasoning_end   = 0;
    std::size_t content_begin   = 0;
};

ThinkSplit derive_think_split(const std::string& content) {
    constexpr std::string_view kOpen  = "<think>";
    constexpr std::string_view kClose = "</think>";
    const std::size_t first_close     = content.find(kClose);
    if (first_close == std::string::npos) { return {}; }
    // reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
    std::size_t reasoning_end = first_close;
    while (reasoning_end > 0 && content[reasoning_end - 1] == '\n') { --reasoning_end; }
    const std::size_t last_open = std::string_view(content).substr(0, reasoning_end).rfind(kOpen);
    std::size_t reasoning_begin = last_open == std::string::npos ? 0 : last_open + kOpen.size();
    while (reasoning_begin < reasoning_end && content[reasoning_begin] == '\n') {
        ++reasoning_begin;
    }
    // content = content.split('</think>')[-1].lstrip('\n')
    std::size_t content_begin = content.rfind(kClose) + kClose.size();
    while (content_begin < content.size() && content[content_begin] == '\n') { ++content_begin; }
    return {reasoning_begin, reasoning_end, content_begin};
}

RenderedFragment slice_fragment(const RenderedFragment& fragment, std::size_t begin,
                                std::size_t end) {
    RenderedFragment out{.text = fragment.text.substr(begin, end - begin), .literal_spans = {}};
    for (const ByteSpan span : fragment.literal_spans) {
        const std::size_t clipped_begin = std::max(span.begin, begin);
        const std::size_t clipped_end   = std::min(span.end, end);
        if (clipped_begin < clipped_end) {
            out.literal_spans.push_back(
                ByteSpan{.begin = clipped_begin - begin, .end = clipped_end - begin});
        }
    }
    return out;
}

constexpr std::string_view kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

struct JsonWalkError {};

void skip_json_ws(std::string_view text, std::size_t& index) {
    while (index < text.size()) {
        const char byte = text[index];
        if (byte != ' ' && byte != '\t' && byte != '\n' && byte != '\r') { return; }
        ++index;
    }
}

bool json_ident_continue(char byte) noexcept {
    return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'z') ||
           (byte >= 'A' && byte <= 'Z') || byte == '_';
}

std::uint32_t json_hex4(std::string_view text, std::size_t index) {
    if (index + 4 > text.size()) { throw JsonWalkError{}; }
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const char byte = text[index + i];
        value <<= 4U;
        if (byte >= '0' && byte <= '9') {
            value |= static_cast<std::uint32_t>(byte - '0');
        } else if (byte >= 'a' && byte <= 'f') {
            value |= static_cast<std::uint32_t>(byte - 'a' + 10);
        } else if (byte >= 'A' && byte <= 'F') {
            value |= static_cast<std::uint32_t>(byte - 'A' + 10);
        } else {
            throw JsonWalkError{};
        }
    }
    return value;
}

void append_utf8(std::string& out, std::uint32_t codepoint) {
    if (codepoint < 0x80U) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        throw JsonWalkError{};
    }
}

void append_json_escaped(std::string& out, std::string_view text) {
    out.push_back('"');
    for (const unsigned char byte : text) {
        switch (byte) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20U) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", byte);
                out += buf;
            } else {
                out.push_back(static_cast<char>(byte));
            }
            break;
        }
    }
    out.push_back('"');
}

std::string decode_json_string(std::string_view text, std::size_t& index) {
    skip_json_ws(text, index);
    if (index >= text.size() || text[index] != '"') { throw JsonWalkError{}; }
    ++index;
    std::string out;
    while (index < text.size()) {
        const unsigned char byte = static_cast<unsigned char>(text[index++]);
        if (byte == '"') { return out; }
        if (byte == '\\') {
            if (index >= text.size()) { throw JsonWalkError{}; }
            const char escape = text[index++];
            switch (escape) {
            case '"':
            case '\\':
            case '/':
                out.push_back(escape);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                std::uint32_t codepoint = json_hex4(text, index);
                index += 4;
                if (codepoint >= 0xD800U && codepoint <= 0xDBFFU) {
                    if (index + 6 > text.size() || text[index] != '\\' || text[index + 1] != 'u') {
                        throw JsonWalkError{};
                    }
                    index += 2;
                    const std::uint32_t low = json_hex4(text, index);
                    index += 4;
                    if (low < 0xDC00U || low > 0xDFFFU) { throw JsonWalkError{}; }
                    codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) + (low - 0xDC00U);
                } else if (codepoint >= 0xDC00U && codepoint <= 0xDFFFU) {
                    throw JsonWalkError{};
                }
                append_utf8(out, codepoint);
                break;
            }
            default:
                throw JsonWalkError{};
            }
        } else if (byte < 0x20U) {
            throw JsonWalkError{};
        } else {
            out.push_back(static_cast<char>(byte));
        }
    }
    throw JsonWalkError{};
}

void append_tojson_value(std::string& out, std::string_view text, std::size_t& index);

void append_tojson_value(std::string& out, std::string_view text, std::size_t& index) {
    skip_json_ws(text, index);
    if (index >= text.size()) { throw JsonWalkError{}; }
    const char byte = text[index];
    if (byte == '"') {
        const std::string decoded = decode_json_string(text, index);
        append_json_escaped(out, decoded);
        return;
    }
    if (byte == '{') {
        ++index;
        out.push_back('{');
        skip_json_ws(text, index);
        bool first = true;
        while (index < text.size() && text[index] != '}') {
            if (!first) {
                if (text[index] != ',') { throw JsonWalkError{}; }
                ++index;
                skip_json_ws(text, index);
                if (index < text.size() && text[index] == '}') { throw JsonWalkError{}; }
                out += ", ";
            }
            first                 = false;
            const std::string key = decode_json_string(text, index);
            append_json_escaped(out, key);
            skip_json_ws(text, index);
            if (index >= text.size() || text[index] != ':') { throw JsonWalkError{}; }
            ++index;
            out += ": ";
            append_tojson_value(out, text, index);
            skip_json_ws(text, index);
        }
        if (index >= text.size() || text[index] != '}') { throw JsonWalkError{}; }
        ++index;
        out.push_back('}');
        return;
    }
    if (byte == '[') {
        ++index;
        out.push_back('[');
        skip_json_ws(text, index);
        bool first = true;
        while (index < text.size() && text[index] != ']') {
            if (!first) {
                if (text[index] != ',') { throw JsonWalkError{}; }
                ++index;
                skip_json_ws(text, index);
                if (index < text.size() && text[index] == ']') { throw JsonWalkError{}; }
                out += ", ";
            }
            first = false;
            append_tojson_value(out, text, index);
            skip_json_ws(text, index);
        }
        if (index >= text.size() || text[index] != ']') { throw JsonWalkError{}; }
        ++index;
        out.push_back(']');
        return;
    }
    if (text.compare(index, 4, "true") == 0 &&
        (index + 4 == text.size() || !json_ident_continue(text[index + 4]))) {
        out += "true";
        index += 4;
        return;
    }
    if (text.compare(index, 5, "false") == 0 &&
        (index + 5 == text.size() || !json_ident_continue(text[index + 5]))) {
        out += "false";
        index += 5;
        return;
    }
    if (text.compare(index, 4, "null") == 0 &&
        (index + 4 == text.size() || !json_ident_continue(text[index + 4]))) {
        out += "null";
        index += 4;
        return;
    }
    const std::size_t start = index;
    if (text[index] == '-') { ++index; }
    if (index >= text.size() || text[index] < '0' || text[index] > '9') { throw JsonWalkError{}; }
    if (text[index] == '0') {
        ++index;
        if (index < text.size() && text[index] >= '0' && text[index] <= '9') {
            throw JsonWalkError{};
        }
    } else {
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    if (index < text.size() && text[index] == '.') {
        ++index;
        if (index >= text.size() || text[index] < '0' || text[index] > '9') {
            throw JsonWalkError{};
        }
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
        ++index;
        if (index < text.size() && (text[index] == '+' || text[index] == '-')) { ++index; }
        if (index >= text.size() || text[index] < '0' || text[index] > '9') {
            throw JsonWalkError{};
        }
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    out.append(text.data() + start, index - start);
}

std::string tojson_text(const OrderedJson& value) {
    if (value.is_array()) {
        std::string rendered = "[";
        for (std::size_t index = 0; index < value.size(); ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += tojson_text(value[index]);
        }
        rendered += "]";
        return rendered;
    }
    if (value.is_object()) {
        std::string rendered = "{";
        std::size_t index    = 0;
        for (auto it = value.begin(); it != value.end(); ++it, ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += OrderedJson(it.key()).dump();
            rendered += ": ";
            rendered += tojson_text(it.value());
        }
        rendered += "}";
        return rendered;
    }
    return value.dump();
}

std::string tojson_text_from_json(std::string_view json) {
    try {
        std::size_t index = 0;
        std::string out;
        out.reserve(json.size() + json.size() / 8);
        append_tojson_value(out, json, index);
        skip_json_ws(json, index);
        if (index != json.size()) { throw JsonWalkError{}; }
        return out;
    } catch (const JsonWalkError&) { return tojson_text(OrderedJson::parse(json)); }
}

std::string parameter_text(const OrderedJson& value) {
    if (value.is_string()) { return value.get<std::string>(); }
    return tojson_text(value);
}

// Tool-call markup is structural; the function name, parameter keys and values came from the
// client and stay literal.
void render_tool_call_from_json(RenderBuffer& out, const ToolCall& call) {
    std::size_t index = 0;
    skip_json_ws(call.arguments_json, index);
    if (index >= call.arguments_json.size() || call.arguments_json[index] != '{') {
        throw JsonWalkError{};
    }
    ++index;
    RenderBuffer rendered;
    rendered.markup("<tool_call>\n<function=");
    rendered.literal(call.name);
    rendered.markup(">\n");
    skip_json_ws(call.arguments_json, index);
    bool first = true;
    while (index < call.arguments_json.size() && call.arguments_json[index] != '}') {
        if (!first) {
            if (call.arguments_json[index] != ',') { throw JsonWalkError{}; }
            ++index;
            skip_json_ws(call.arguments_json, index);
            if (index < call.arguments_json.size() && call.arguments_json[index] == '}') {
                throw JsonWalkError{};
            }
        }
        first                 = false;
        const std::string key = decode_json_string(call.arguments_json, index);
        skip_json_ws(call.arguments_json, index);
        if (index >= call.arguments_json.size() || call.arguments_json[index] != ':') {
            throw JsonWalkError{};
        }
        ++index;
        skip_json_ws(call.arguments_json, index);
        std::string value;
        if (index < call.arguments_json.size() && call.arguments_json[index] == '"') {
            value = decode_json_string(call.arguments_json, index);
        } else {
            append_tojson_value(value, call.arguments_json, index);
        }
        rendered.markup("<parameter=");
        rendered.literal(key);
        rendered.markup(">\n");
        rendered.literal(value);
        rendered.markup("\n</parameter>\n");
        skip_json_ws(call.arguments_json, index);
    }
    if (index >= call.arguments_json.size() || call.arguments_json[index] != '}') {
        throw JsonWalkError{};
    }
    ++index;
    skip_json_ws(call.arguments_json, index);
    if (index != call.arguments_json.size()) { throw JsonWalkError{}; }
    rendered.markup("</function>\n</tool_call>");
    out.append(std::move(rendered).take());
}

void render_tool_call(RenderBuffer& out, const ToolCall& call, bool allow_empty_arguments) {
    if (allow_empty_arguments && call.arguments_json.empty()) {
        out.markup("<tool_call>\n<function=");
        out.literal(call.name);
        out.markup(">\n</function>\n</tool_call>");
        return;
    }
    try {
        render_tool_call_from_json(out, call);
    } catch (const JsonWalkError&) {
        OrderedJson args = OrderedJson::parse(call.arguments_json);
        if (!args.is_object()) {
            throw std::invalid_argument("tool call arguments must be a JSON object");
        }
        out.markup("<tool_call>\n<function=");
        out.literal(call.name);
        out.markup(">\n");
        for (auto it = args.begin(); it != args.end(); ++it) {
            out.markup("<parameter=");
            out.literal(it.key());
            out.markup(">\n");
            out.literal(parameter_text(it.value()));
            out.markup("\n</parameter>\n");
        }
        out.markup("</function>\n</tool_call>");
    }
}

void render_tools_system_block(RenderBuffer& out, const std::vector<std::string>& tool_jsons,
                               const RenderedFragment& leading_instruction,
                               std::string_view reasoning_instructions) {
    out.markup("<|im_start|>system\n");
    if (!reasoning_instructions.empty()) {
        out.markup(reasoning_instructions);
        out.markup("\n\n");
    }
    out.markup("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (const std::string& tool : tool_jsons) {
        out.markup("\n");
        out.literal(tojson_text_from_json(tool));
    }
    out.markup("\n</tools>");
    out.markup(kToolInstructions);
    if (!leading_instruction.text.empty()) {
        out.markup("\n\n");
        out.append(leading_instruction);
    }
    out.markup("<|im_end|>\n");
}

std::string_view resolve_reasoning_instructions(ChatTemplateSemantics semantics,
                                                const ChatRenderOptions& options) {
    if (semantics == ChatTemplateSemantics::ThinkingToggle) {
        if (options.reasoning_effort) {
            throw std::invalid_argument("loaded chat template does not support reasoning effort");
        }
        return {};
    }
    if (!options.enable_thinking) {
        if (options.reasoning_effort) {
            throw std::invalid_argument(
                "reasoning effort cannot be combined with disabled thinking");
        }
        return {};
    }

    switch (options.reasoning_effort.value_or(ReasoningEffort::XHigh)) {
    case ReasoningEffort::Low:
        return kLowReasoningInstructions;
    case ReasoningEffort::Medium:
        return {};
    case ReasoningEffort::XHigh:
        return kXHighReasoningInstructions;
    case ReasoningEffort::High:
    case ReasoningEffort::Max:
        break;
    }
    throw std::invalid_argument(
        "loaded chat template supports reasoning effort low, medium or xhigh (the default)");
}

void append_rendered_messages(RenderBuffer& rendered, const std::vector<ChatMessage>& messages,
                              std::size_t begin, const ChatRenderOptions& options,
                              bool effort_template, bool preserve_thinking, long last_query_index,
                              int& image_count, int& video_count,
                              std::optional<RewriteCheckpointByteSpec>* rewrite_checkpoint,
                              std::vector<std::size_t>* turn_closure_offsets,
                              std::optional<bool>* latest_assistant_has_reasoning = nullptr,
                              std::optional<std::size_t>* system_prompt_end       = nullptr) {
    bool leading_instructions = true;
    for (std::size_t i = begin; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        if (is_instruction_role(message.role)) { validate_instruction_message(message); }
        const RenderedFragment content = trim_ascii_whitespace(
            message.rendered_content(options.add_vision_id, &image_count, &video_count));
        if (is_instruction_role(message.role)) {
            rendered.markup("<|im_start|>system\n");
            rendered.append(content);
            rendered.markup("<|im_end|>\n");
            if (leading_instructions && system_prompt_end) { *system_prompt_end = rendered.size(); }
            continue;
        }
        leading_instructions = false;
        if (message.role == ChatRole::User) {
            rendered.markup("<|im_start|>user\n");
            rendered.append(content);
            rendered.markup("<|im_end|>\n");
            continue;
        }
        if (message.role == ChatRole::Tool) {
            const bool opens_group = i > 0 && messages[i - 1].role != ChatRole::Tool;
            const bool closes_group =
                i + 1 == messages.size() || messages[i + 1].role != ChatRole::Tool;
            if (opens_group) { rendered.markup("<|im_start|>user"); }
            rendered.markup("\n<tool_response>\n");
            rendered.append(content);
            rendered.markup("\n</tool_response>");
            if (closes_group) { rendered.markup("<|im_end|>\n"); }
            continue;
        }

        if (message.role != ChatRole::Assistant) {
            throw std::invalid_argument("unsupported chat role value");
        }

        // assistant
        RenderedFragment reasoning;
        RenderedFragment body = content;
        if (!message.reasoning_content.empty()) {
            reasoning.text = message.reasoning_content;
            reasoning.literal_spans.push_back(
                ByteSpan{.begin = 0, .end = message.reasoning_content.size()});
        } else if (!effort_template) {
            const ThinkSplit split = derive_think_split(content.text);
            reasoning = slice_fragment(content, split.reasoning_begin, split.reasoning_end);
            body      = slice_fragment(content, split.content_begin, content.text.size());
        }
        reasoning = trim_ascii_whitespace(reasoning);
        if (latest_assistant_has_reasoning != nullptr) {
            *latest_assistant_has_reasoning = !reasoning.text.empty();
        }

        const bool keep_thinking = preserve_thinking || (static_cast<long>(i) > last_query_index);
        rendered.markup("<|im_start|>assistant\n");
        if (!preserve_thinking && turn_closure_offsets != nullptr) {
            turn_closure_offsets->push_back(rendered.size());
        }
        if (rewrite_checkpoint != nullptr && !preserve_thinking &&
            !rewrite_checkpoint->has_value() && static_cast<long>(i) > last_query_index) {
            *rewrite_checkpoint = RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::TurnClosure, .offset = rendered.size()};
        }
        // Official Qwen3.8 Jinja still wraps whenever keep_thinking. The C++ clone
        // omits an empty reasoning wrapper so history does not inject the
        // no-thinking cue `<think>\n\n</think>\n\n`.
        if (keep_thinking && !(effort_template && reasoning.text.empty())) {
            rendered.markup("<think>\n");
            rendered.append(reasoning);
            rendered.markup("\n</think>\n\n");
        }
        rendered.append(body);
        if (!message.tool_calls.empty()) {
            const bool body_has_text = !trim_ascii_whitespace(body.text).empty();
            for (std::size_t call_index = 0; call_index < message.tool_calls.size(); ++call_index) {
                if (call_index == 0) {
                    if (body_has_text) { rendered.markup("\n\n"); }
                } else {
                    rendered.markup("\n");
                }
                render_tool_call(rendered, message.tool_calls[call_index], effort_template);
            }
        }
        rendered.markup("<|im_end|>\n");
    }
}

// ---- Qwen4 ---------------------------------------------------------------------------------
//
// The Qwen4 encoder emits control segments, whose special-token strings encode as added tokens,
// and data segments, which encode as ordinary BPE text, and tokenizes every segment separately.
// RenderBuffer::markup holds control text; RenderBuffer::segment holds each data segment, and the
// frontend's tokenizer runs in LiteralSpanTokenization::Segmented mode, so BPE restarts at every
// data segment boundary. Adjacent control segments need no boundary where the first ends in an
// added token or the second begins with one, or where the Qwen pretokenizer splits their join
// anyway (a newline before `#` or `<`). The one exception is the tool turn, whose closing `\n`
// would merge with the header's `\n` around empty content; it is emitted as its own segment.

constexpr std::string_view kQwen4XHighInstructions = "Reasoning effort is set to xhigh.";
constexpr std::string_view kQwen4HighInstructions  = "Reasoning effort is set to high.";
constexpr std::string_view kQwen4LowInstructions   = "Reasoning effort is set to low.";
constexpr std::string_view kQwen4OffInstructions   = "Reasoning effort is set to off.";

constexpr std::string_view kQwen4ToolsPreamble =
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n";
constexpr std::string_view kQwen4ToolsFormat =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
// The format example is a data segment in the encoder; only `<tool_call>` and `</tool_call>`
// around it are control tokens.
constexpr std::string_view kQwen4ToolCallExample = "<function={function-name}>\n"
                                                   "<parameter={parameter-name}>\n"
                                                   "{parameter-value}\n"
                                                   "</parameter>\n"
                                                   "</function>\n";

struct Qwen4Effort {
    std::string_view instructions;
    bool thinking_off = false;
};

// THINKING_MAPPING over the public controls: thinking enabled selects the requested effort,
// "high" by default; thinking disabled selects "off" and conflicts with any requested effort.
// The public Medium and Max efforts have no Qwen4 equivalent.
Qwen4Effort resolve_qwen4_effort(const ChatRenderOptions& options) {
    if (!options.enable_thinking) {
        if (options.reasoning_effort) {
            throw std::invalid_argument(
                "reasoning effort cannot be combined with disabled thinking");
        }
        return {.instructions = kQwen4OffInstructions, .thinking_off = true};
    }
    switch (options.reasoning_effort.value_or(ReasoningEffort::High)) {
    case ReasoningEffort::Low:
        return {.instructions = kQwen4LowInstructions};
    case ReasoningEffort::High:
        return {.instructions = kQwen4HighInstructions};
    case ReasoningEffort::XHigh:
        return {.instructions = kQwen4XHighInstructions};
    case ReasoningEffort::Medium:
    case ReasoningEffort::Max:
        break;
    }
    throw std::invalid_argument(
        "the Qwen4 chat template supports reasoning effort low, high (the default) or xhigh");
}

// Python str.isspace(): Unicode White_Space plus the separators U+001C..U+001F and U+0085, the
// set the encoder's str.strip() removes.
bool is_python_whitespace(std::int32_t codepoint) noexcept {
    return uni::is_whitespace(codepoint) || (codepoint >= 0x1C && codepoint <= 0x1F) ||
           codepoint == 0x85;
}

std::size_t python_lstrip_begin(std::string_view text) {
    for (const uni::CodepointSpan& codepoint : uni::utf8_codepoints(text, "Qwen4 chat text")) {
        if (!is_python_whitespace(codepoint.value)) { return codepoint.offset; }
    }
    return text.size();
}

std::size_t python_rstrip_end(std::string_view text) {
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(text, "Qwen4 chat text");
    for (auto it = codepoints.rbegin(); it != codepoints.rend(); ++it) {
        if (!is_python_whitespace(it->value)) { return it->offset + it->length; }
    }
    return 0;
}

std::string_view python_strip(std::string_view text) {
    const std::size_t begin = python_lstrip_begin(text);
    return text.substr(begin, python_rstrip_end(text.substr(begin)));
}

// Appends message content as the encoder renders it: each nonempty text part is one data segment
// and each media part is placeholder markup. Assistant content (trim_outer) strips leading
// whitespace part by part until a part keeps text or a media part intervenes, and trailing
// whitespace the same way from the end; interior whitespace is unchanged.
void append_qwen4_content(RenderBuffer& out, const ChatMessage& message, bool trim_outer,
                          int& image_count, int& video_count) {
    const std::size_t count = message.parts.size();
    std::vector<std::string_view> texts(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (message.parts[i].kind == ChatPartKind::Text) { texts[i] = message.parts[i].text; }
    }
    if (trim_outer) {
        for (std::size_t i = 0; i < count; ++i) {
            if (message.parts[i].kind != ChatPartKind::Text) { break; }
            if (texts[i].empty()) { continue; }
            texts[i].remove_prefix(python_lstrip_begin(texts[i]));
            if (!texts[i].empty()) { break; }
        }
        for (std::size_t i = count; i-- > 0;) {
            if (message.parts[i].kind != ChatPartKind::Text) { break; }
            if (texts[i].empty()) { continue; }
            texts[i] = texts[i].substr(0, python_rstrip_end(texts[i]));
            if (!texts[i].empty()) { break; }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        switch (message.parts[i].kind) {
        case ChatPartKind::Text:
            out.segment(texts[i]);
            break;
        case ChatPartKind::Image:
            ++image_count;
            out.markup("<|vision_start|><|image_pad|><|vision_end|>");
            break;
        case ChatPartKind::Video:
            ++video_count;
            out.markup("<|vision_start|><|video_pad|><|vision_end|>");
            break;
        }
    }
}

OrderedJson parse_chat_json(std::string_view text, const char* what) {
    try {
        return OrderedJson::parse(text);
    } catch (const OrderedJson::exception& error) {
        throw std::invalid_argument(std::string(what) + " is not valid JSON: " + error.what());
    }
}

// json.dumps(tool, ensure_ascii=False) of the encoder's normalized tool: a {"type": "function",
// "function": ...} declaration is kept whole, any other object with "function" keeps only that
// member, and a bare function schema is wrapped.
std::string qwen4_tool_schema(std::string_view tool_json) {
    OrderedJson tool = parse_chat_json(tool_json, "tool declaration");
    if (!tool.is_object()) {
        throw std::invalid_argument("tool declaration must be a JSON object");
    }
    const auto function = tool.find("function");
    if (function == tool.end()) {
        tool = OrderedJson{{"type", "function"}, {"function", std::move(tool)}};
    } else if (const auto type = tool.find("type");
               type == tool.end() || !type->is_string() ||
               type->get_ref<const std::string&>() != "function") {
        tool = OrderedJson{{"type", "function"}, {"function", *function}};
    }
    return tojson_text(tool);
}

// The encoder's single data segment between `<tool_call>\n` and `</tool_call>`. Arguments are a
// JSON object, an array of objects whose members are concatenated in order (duplicate keys
// included), or empty; string values render raw and other values as json.dumps text.
std::string qwen4_tool_call_body(const ToolCall& call) {
    std::string body        = "<function=" + call.name + ">\n";
    const auto append_pairs = [&](const OrderedJson& object) {
        for (auto it = object.begin(); it != object.end(); ++it) {
            body += "<parameter=";
            body += it.key();
            body += ">\n";
            body += parameter_text(it.value());
            body += "\n</parameter>\n";
        }
    };
    const std::string_view arguments = python_strip(call.arguments_json);
    if (!arguments.empty()) {
        const OrderedJson parsed = parse_chat_json(arguments, "tool call arguments");
        if (parsed.is_object()) {
            append_pairs(parsed);
        } else if (parsed.is_array()) {
            for (const OrderedJson& item : parsed) {
                if (!item.is_object()) {
                    throw std::invalid_argument(
                        "tool call argument array elements must be JSON objects");
                }
                append_pairs(item);
            }
        } else {
            throw std::invalid_argument(
                "tool call arguments must be a JSON object or an array of objects");
        }
    }
    body += "</function>\n";
    return body;
}

// The encoder's tool-result alignment: each run of consecutive tool messages is stably sorted by
// the position of the call its tool_call_id names among the latest preceding assistant's
// tool_calls (the first call with that id); a run with any unmatched id keeps its order. Empty
// ids are absent ids.
std::vector<std::size_t> qwen4_message_order(const std::vector<ChatMessage>& messages) {
    std::vector<std::size_t> order;
    order.reserve(messages.size());
    const std::vector<ToolCall>* calls = nullptr;
    const auto call_position           = [&](const std::string& id) -> std::optional<std::size_t> {
        if (calls == nullptr || id.empty()) { return std::nullopt; }
        for (std::size_t position = 0; position < calls->size(); ++position) {
            if ((*calls)[position].id == id) { return position; }
        }
        return std::nullopt;
    };
    for (std::size_t i = 0; i < messages.size();) {
        if (messages[i].role != ChatRole::Tool) {
            if (messages[i].role == ChatRole::Assistant) { calls = &messages[i].tool_calls; }
            order.push_back(i++);
            continue;
        }
        std::vector<std::pair<std::size_t, std::size_t>> run;
        bool resolved = true;
        for (; i < messages.size() && messages[i].role == ChatRole::Tool; ++i) {
            const std::optional<std::size_t> position = call_position(messages[i].tool_call_id);
            resolved                                  = resolved && position.has_value();
            run.emplace_back(position.value_or(0), i);
        }
        if (resolved) {
            std::stable_sort(run.begin(), run.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& entry : run) { order.push_back(entry.second); }
    }
    return order;
}

struct Qwen4Checkpoints {
    // RenderedChat outputs; null when the caller does not track them.
    std::optional<RewriteCheckpointByteSpec>* rewrite_checkpoint = nullptr;
    std::vector<std::size_t>* turn_closure_offsets               = nullptr;
    std::optional<std::size_t>* system_prompt_end                = nullptr;
};

// Appends every message turn. Assistants at an index below `drop_reasoning_before` render an empty
// think block. With checkpoints, each assistant's turn-closure offset is the byte after its
// `<think>`: when its reasoning is later dropped, history keeps `<think></think>`, so the
// generated and re-rendered turns agree through `<think>`.
void append_qwen4_messages(RenderBuffer& out, const std::vector<ChatMessage>& messages,
                           long drop_reasoning_before, const Qwen4Checkpoints& checkpoints) {
    int image_count           = 0;
    int video_count           = 0;
    bool leading_instructions = true;
    for (const std::size_t i : qwen4_message_order(messages)) {
        const ChatMessage& message = messages[i];
        switch (message.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            validate_instruction_message(message);
            out.markup("<|im_start|>system\n");
            append_qwen4_content(out, message, false, image_count, video_count);
            out.markup("<|im_end|>\n");
            if (leading_instructions && checkpoints.system_prompt_end != nullptr) {
                *checkpoints.system_prompt_end = out.size();
            }
            continue;
        case ChatRole::User:
            out.markup("<|im_start|>user\n");
            append_qwen4_content(out, message, false, image_count, video_count);
            out.markup("<|im_end|>\n");
            break;
        case ChatRole::Tool:
            out.markup("<|im_start|>tool\n");
            append_qwen4_content(out, message, false, image_count, video_count);
            out.segment("\n");
            out.markup("<|im_end|>\n");
            break;
        case ChatRole::Assistant: {
            out.markup("<|im_start|>assistant\n<think>");
            if (checkpoints.turn_closure_offsets != nullptr) {
                checkpoints.turn_closure_offsets->push_back(out.size());
            }
            if (checkpoints.rewrite_checkpoint != nullptr &&
                !checkpoints.rewrite_checkpoint->has_value() &&
                static_cast<long>(i) >= drop_reasoning_before) {
                *checkpoints.rewrite_checkpoint = RewriteCheckpointByteSpec{
                    .kind = RewriteCheckpointKind::TurnClosure, .offset = out.size()};
            }
            if (static_cast<long>(i) >= drop_reasoning_before) {
                out.segment(python_strip(message.reasoning_content));
            }
            out.markup("</think>");
            append_qwen4_content(out, message, true, image_count, video_count);
            for (const ToolCall& call : message.tool_calls) {
                out.markup("<tool_call>\n");
                out.segment(qwen4_tool_call_body(call));
                out.markup("</tool_call>");
            }
            out.markup("<|im_end|>\n");
            break;
        }
        default:
            throw std::invalid_argument("unsupported chat role value");
        }
        leading_instructions = false;
    }
}

RenderedChat render_qwen4(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& options) {
    if (options.add_vision_id) {
        throw std::invalid_argument("the Qwen4 chat template does not number media items");
    }
    const Qwen4Effort effort = resolve_qwen4_effort(options);

    RenderBuffer rendered;
    rendered.markup("<|im_start|>system\n");
    rendered.segment(effort.instructions);
    if (!options.tool_jsons.empty()) {
        rendered.markup("\n\n");
        rendered.markup(kQwen4ToolsPreamble);
        for (const std::string& tool : options.tool_jsons) {
            rendered.segment(qwen4_tool_schema(tool));
            rendered.markup("\n");
        }
        rendered.markup(kQwen4ToolsFormat);
        rendered.markup("<tool_call>\n");
        rendered.segment(kQwen4ToolCallExample);
        rendered.markup("</tool_call>");
    }
    rendered.markup("<|im_end|>\n");

    std::optional<std::size_t> system_prompt_end;
    if (options.mark_system_prompt) { system_prompt_end = rendered.size(); }
    // The encoder preserves thinking by default. Without it, reasoning is dropped from assistant
    // turns before the last user message; with no user message, all reasoning is kept.
    const bool preserve_thinking = options.preserve_thinking.value_or(true);
    long last_user               = -1;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == ChatRole::User) { last_user = static_cast<long>(i); }
    }
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> turn_closure_offsets;
    append_qwen4_messages(
        rendered, messages, preserve_thinking ? -1 : last_user,
        Qwen4Checkpoints{
            .rewrite_checkpoint   = preserve_thinking ? nullptr : &rewrite_checkpoint,
            .turn_closure_offsets = preserve_thinking ? nullptr : &turn_closure_offsets,
            .system_prompt_end    = options.mark_system_prompt ? &system_prompt_end : nullptr});

    if (options.add_generation_prompt) {
        // No newline follows `<think>`: the model either reasons or closes the block at once.
        // Thinking off prefills the empty block.
        rendered.markup("<|im_start|>assistant\n<think>");
        const std::size_t opener = rendered.size();
        if (effort.thinking_off) { rendered.markup("</think>"); }
        if (preserve_thinking) {
            // A replayed response renders `<think>{reasoning}</think>{answer}`, or
            // `<think></think>` when the client drops the reasoning, so it matches this prompt
            // through its last token either way; the prompt frontier is the replay checkpoint.
            rewrite_checkpoint = RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::ResponseReplay, .offset = rendered.size()};
        } else {
            turn_closure_offsets.push_back(opener);
            if (!rewrite_checkpoint) {
                rewrite_checkpoint =
                    RewriteCheckpointByteSpec{.kind   = RewriteCheckpointKind::TurnClosure,
                                              .offset = opener,
                                              .generation_opener = true};
            }
        }
    }
    RenderedFragment fragment = std::move(rendered).take();
    return RenderedChat{.text                 = std::move(fragment.text),
                        .literal_spans        = std::move(fragment.literal_spans),
                        .rewrite_checkpoint   = rewrite_checkpoint,
                        .turn_closure_offsets = std::move(turn_closure_offsets),
                        .system_prompt_end    = system_prompt_end};
}

// ---- Mistral v15 ---------------------------------------------------------------------------
//
// mistral_common 2.0.0rc1's InstructTokenizerV15 over InstructRequestNormalizerV15. Every control
// token is a Tekken special token (markup); every text chunk is tokenized separately (segment),
// so the frontend's tokenizer runs in LiteralSpanTokenization::Segmented mode.

// A text or closed thinking chunk of one aggregated message.
struct MistralChunk {
    bool thinking = false;
    std::string text;
};

// The normalizer's `_aggregate_content_chunks_impl` over a run of consecutive same-role messages:
// within a message, text chunks join with "" (v15's chunk separator); the first text of a later
// message joins with "\n\n" when earlier text is pending; a thinking chunk ends pending text.
// Empty texts are skipped.
std::vector<MistralChunk> aggregate_mistral_chunks(std::span<const ChatMessage* const> run) {
    std::vector<MistralChunk> chunks;
    std::string pending;
    const auto flush = [&] {
        if (!pending.empty()) { chunks.push_back(MistralChunk{.text = std::move(pending)}); }
        pending.clear();
    };
    for (const ChatMessage* message : run) {
        bool needs_separator = !pending.empty();
        if (!message->reasoning_content.empty()) {
            // An OpenAI `reasoning_content` field is one leading closed thinking chunk.
            flush();
            chunks.push_back(MistralChunk{.thinking = true, .text = message->reasoning_content});
        }
        for (const ChatPart& part : message->parts) {
            if (part.kind != ChatPartKind::Text) {
                throw std::invalid_argument("the Mistral v15 prompt format has no media input");
            }
            if (part.text.empty()) { continue; }
            if (!pending.empty() && needs_separator) { pending += "\n\n"; }
            pending += part.text;
            needs_separator = false;
        }
    }
    flush();
    return chunks;
}

std::string_view mistral_effort(const ChatRenderOptions& options) {
    if (!options.enable_thinking) {
        throw std::invalid_argument("the Mistral v15 prompt format cannot disable reasoning");
    }
    switch (options.reasoning_effort.value_or(ReasoningEffort::High)) {
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::Max:
        return "max";
    case ReasoningEffort::Medium:
    case ReasoningEffort::XHigh:
        break;
    }
    throw std::invalid_argument(
        "the Mistral v15 prompt format supports reasoning effort low, high (the default) or max");
}

std::string mistral_settings_json(const ChatRenderOptions& options) {
    // The reference sorts only top-level settings; schema property order stays intact.
    auto settings = OrderedJson::object();
    if (options.output_constraint &&
        options.output_constraint->kind != OutputConstraintKind::Grammar) {
        settings["json_schema"] =
            options.output_constraint->kind == OutputConstraintKind::JsonSchema
                ? parse_chat_json(options.output_constraint->source, "response schema")
                : OrderedJson{{"anyOf", {{{"type", "object"}}, {{"type", "array"}}}}};
    }
    settings["reasoning_effort"] = mistral_effort(options);
    return tojson_text(settings);
}

void render_mistral_tools(RenderBuffer& rendered, const std::vector<std::string>& declarations) {
    if (declarations.empty()) { return; }
    auto tools = OrderedJson::array();
    for (const auto& declaration : declarations) {
        auto tool = parse_chat_json(declaration, "tool declaration");
        if (tool.contains("function")) { tool = OrderedJson(tool.at("function")); }
        const auto description = tool.find("description");
        const auto parameters  = tool.find("parameters");
        // Match the model field order and defaults of mistral_common's Function.
        tools.push_back(
            {{"type", "function"},
             {"function",
              {{"name", tool.at("name")},
               {"description", description == tool.end() || description->is_null() ? OrderedJson("")
                                                                                   : *description},
               {"parameters", parameters == tool.end() || parameters->is_null()
                                  ? OrderedJson::object()
                                  : *parameters}}}});
    }
    rendered.markup("[AVAILABLE_TOOLS]");
    rendered.segment(tojson_text(tools));
    rendered.markup("[/AVAILABLE_TOOLS]");
}

void render_mistral_tool_call(RenderBuffer& rendered, const ToolCall& call) {
    rendered.markup("[TOOL_CALLS]");
    rendered.segment(call.name);
    rendered.markup("[ARGS]");
    rendered.segment(tojson_text(parse_chat_json(call.arguments_json, "tool call arguments")));
}

void render_mistral_tool_results(RenderBuffer& rendered, std::vector<const ChatMessage*>& run,
                                 const std::vector<std::string_view>& call_ids) {
    const auto position = [&](const ChatMessage* message) {
        return std::ranges::find(call_ids, message->tool_call_id) - call_ids.begin();
    };
    std::stable_sort(run.begin(), run.end(),
                     [&](const ChatMessage* left, const ChatMessage* right) {
                         return position(left) < position(right);
                     });
    for (const ChatMessage* message : run) {
        if (message->tool_call_id.empty() ||
            position(message) == static_cast<std::ptrdiff_t>(call_ids.size())) {
            throw std::invalid_argument(
                "a Mistral v15 tool result must name a preceding tool call");
        }
        rendered.markup("[TOOL_RESULTS]");
        for (const auto& chunk : aggregate_mistral_chunks({&message, 1})) {
            if (chunk.thinking) {
                throw std::invalid_argument("a tool result cannot contain reasoning");
            }
            rendered.segment(chunk.text);
        }
        rendered.markup("[/TOOL_RESULTS]");
    }
}

RenderedChat render_mistral_v15(const std::vector<ChatMessage>& messages,
                                const ChatRenderOptions& options) {
    if (options.add_vision_id) {
        throw std::invalid_argument("the Mistral v15 prompt format has no media input");
    }
    const std::string settings = mistral_settings_json(options);
    if (options.add_generation_prompt && messages.back().role != ChatRole::User &&
        messages.back().role != ChatRole::Tool) {
        throw std::invalid_argument("a Mistral v15 generation prompt must end with a user message "
                                    "or tool result");
    }

    RenderBuffer rendered;
    rendered.markup("<s>");
    std::optional<std::size_t> system_prompt_end;
    bool leading_instructions = true;
    bool settings_written     = false;
    std::vector<std::string_view> latest_call_ids;
    for (std::size_t begin = 0; begin < messages.size();) {
        const ChatRole role = messages[begin].role;
        if (is_instruction_role(role)) {
            // System messages stay in place, one turn each.
            validate_instruction_message(messages[begin]);
            const ChatMessage* message = &messages[begin];
            rendered.markup("[SYSTEM_PROMPT]");
            for (const MistralChunk& chunk : aggregate_mistral_chunks({&message, 1})) {
                rendered.segment(chunk.text);
            }
            rendered.markup("[/SYSTEM_PROMPT]");
            if (leading_instructions && options.mark_system_prompt) {
                system_prompt_end = rendered.size();
            }
            ++begin;
            continue;
        }
        leading_instructions = false;
        std::size_t end      = begin;
        std::vector<const ChatMessage*> run;
        while (end < messages.size() && messages[end].role == role) {
            run.push_back(&messages[end]);
            ++end;
        }
        if (role == ChatRole::Tool) {
            render_mistral_tool_results(rendered, run, latest_call_ids);
            begin = end;
            continue;
        }
        const std::vector<MistralChunk> chunks = aggregate_mistral_chunks(run);
        latest_call_ids.clear();
        if (role == ChatRole::User) {
            if (!settings_written) {
                const bool tools_follow_system = system_prompt_end == rendered.size();
                render_mistral_tools(rendered, options.tool_jsons);
                // Tools precede only the first user run, including in replayed histories.
                // Request-specific model settings are outside the shared prefix.
                if (tools_follow_system) { system_prompt_end = rendered.size(); }
                rendered.markup("[MODEL_SETTINGS]");
                rendered.segment(settings);
                rendered.markup("[/MODEL_SETTINGS]");
                settings_written = true;
            }
            rendered.markup("[INST]");
            for (const MistralChunk& chunk : chunks) { rendered.segment(chunk.text); }
            rendered.markup("[/INST]");
        } else {
            for (const MistralChunk& chunk : chunks) {
                if (chunk.thinking) { rendered.markup("[THINK]"); }
                rendered.segment(chunk.text);
                if (chunk.thinking) { rendered.markup("[/THINK]"); }
            }
            for (const ChatMessage* message : run) {
                for (const ToolCall& call : message->tool_calls) {
                    render_mistral_tool_call(rendered, call);
                    latest_call_ids.push_back(call.id);
                }
            }
            rendered.markup("</s>");
        }
        begin = end;
    }

    // History always carries its reasoning, so a replayed response, `[THINK]...[/THINK]answer`
    // or the bare answer when the client drops the reasoning, matches this prompt through its
    // last token: the prompt frontier is the replay checkpoint.
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    if (options.add_generation_prompt) {
        rewrite_checkpoint = RewriteCheckpointByteSpec{
            .kind = RewriteCheckpointKind::ResponseReplay, .offset = rendered.size()};
    }
    RenderedFragment fragment = std::move(rendered).take();
    return RenderedChat{.text               = std::move(fragment.text),
                        .literal_spans      = std::move(fragment.literal_spans),
                        .rewrite_checkpoint = rewrite_checkpoint,
                        .system_prompt_end  = system_prompt_end};
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    for (const ChatPart& part : parts) {
        if (part.kind != ChatPartKind::Text) { return true; }
    }
    return false;
}

RenderedFragment ChatMessage::rendered_content(bool add_vision_id, int* image_count,
                                               int* video_count) const {
    int local_images = 0;
    int local_videos = 0;
    int& images      = image_count == nullptr ? local_images : *image_count;
    int& videos      = video_count == nullptr ? local_videos : *video_count;
    RenderBuffer out;
    for (const ChatPart& part : parts) {
        switch (part.kind) {
        case ChatPartKind::Text:
            out.literal(part.text);
            break;
        case ChatPartKind::Image:
            ++images;
            if (add_vision_id) { out.markup("Picture " + std::to_string(images) + ": "); }
            out.markup("<|vision_start|><|image_pad|><|vision_end|>");
            break;
        case ChatPartKind::Video:
            ++videos;
            if (add_vision_id) { out.markup("Video " + std::to_string(videos) + ": "); }
            out.markup("<|vision_start|><|video_pad|><|vision_end|>");
            break;
        }
    }
    return std::move(out).take();
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source) {
    const Sha256Digest digest = sha256(source);
    if (digest == kThinkingToggleTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ThinkingToggle);
    }
    if (digest == kReasoningEffortTemplateDigest ||
        digest == kFlashNextReasoningEffortTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ReasoningEffort);
    }
    if (digest == kQwen4TemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::Qwen4);
    }
    throw std::invalid_argument("unsupported frontend/chat_template.jinja (sha256 " +
                                sha256_hex(digest) + ")");
}

CompiledChatTemplate CompiledChatTemplate::mistral_v15() noexcept {
    return CompiledChatTemplate(ChatTemplateSemantics::MistralV15);
}

PromptCapabilities CompiledChatTemplate::capabilities() const noexcept {
    PromptCapabilities result;
    result.enable_thinking = true;
    if (semantics_ == ChatTemplateSemantics::ReasoningEffort) {
        result.reasoning_effort.low            = true;
        result.reasoning_effort.medium         = true;
        result.reasoning_effort.xhigh          = true;
        result.reasoning_effort.default_effort = ReasoningEffort::XHigh;
    }
    if (semantics_ == ChatTemplateSemantics::MistralV15) {
        // Reasoning cannot be disabled.
        result.enable_thinking                 = false;
        result.reasoning_effort.low            = true;
        result.reasoning_effort.high           = true;
        result.reasoning_effort.max            = true;
        result.reasoning_effort.default_effort = ReasoningEffort::High;
        result.schema_enforcement_optional     = true;
        return result;
    }
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        result.reasoning_effort.low            = true;
        result.reasoning_effort.high           = true;
        result.reasoning_effort.xhigh          = true;
        result.reasoning_effort.default_effort = ReasoningEffort::High;
    }
    return result;
}

std::optional<GenerationFraming> CompiledChatTemplate::generation_framing() const noexcept {
    if (semantics_ == ChatTemplateSemantics::MistralV15) { return std::nullopt; }
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        return GenerationFraming{.thinking_prologue = "<|im_start|>assistant\n<think>",
                                 .content_prologue  = "<|im_start|>assistant\n<think></think>",
                                 .thinking_close    = "</think><|im_end|>\n",
                                 .content_close     = "<|im_end|>\n"};
    }
    return GenerationFraming{.thinking_prologue = "<|im_start|>assistant\n<think>\n",
                             .content_prologue  = "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             .thinking_close    = "\n</think>\n\n<|im_end|>\n",
                             .content_close     = "<|im_end|>\n"};
}

LiteralSpanTokenization CompiledChatTemplate::literal_span_tokenization() const noexcept {
    return semantics_ == ChatTemplateSemantics::Qwen4 ||
                   semantics_ == ChatTemplateSemantics::MistralV15
               ? LiteralSpanTokenization::Segmented
               : LiteralSpanTokenization::Contiguous;
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          const ChatRenderOptions& options) const {
    if (messages.empty()) { throw std::invalid_argument("chat messages must not be empty"); }
    if (semantics_ == ChatTemplateSemantics::Qwen4) { return render_qwen4(messages, options); }
    if (semantics_ == ChatTemplateSemantics::MistralV15) {
        return render_mistral_v15(messages, options);
    }

    const bool effort_template = semantics_ == ChatTemplateSemantics::ReasoningEffort;
    const std::string_view reasoning_instructions =
        resolve_reasoning_instructions(semantics_, options);

    std::size_t message_begin = 0;
    RenderedFragment leading_instruction;
    if (is_instruction_role(messages[0].role)) {
        validate_instruction_message(messages[0]);
        leading_instruction = trim_ascii_whitespace(messages[0].rendered_content());
        message_begin       = 1;
    }

    RenderBuffer rendered;
    const bool has_tools = !options.tool_jsons.empty();
    if (has_tools) {
        render_tools_system_block(rendered, options.tool_jsons, leading_instruction,
                                  reasoning_instructions);
    } else if (message_begin == 1) {
        if (!effort_template || !leading_instruction.text.empty() ||
            !reasoning_instructions.empty()) {
            rendered.markup("<|im_start|>system\n");
            if (!reasoning_instructions.empty()) {
                rendered.markup(reasoning_instructions);
                if (!leading_instruction.text.empty()) { rendered.markup("\n\n"); }
            }
            rendered.append(leading_instruction);
            rendered.markup("<|im_end|>\n");
        }
    } else if (!reasoning_instructions.empty()) {
        rendered.markup("<|im_start|>system\n");
        rendered.markup(reasoning_instructions);
        rendered.markup("<|im_end|>\n");
    }

    auto system_prompt_end       = options.mark_system_prompt && rendered.size() != 0
                                       ? std::optional<std::size_t>(rendered.size())
                                       : std::nullopt;
    const long last_query_index  = last_real_user_query(messages);
    const bool preserve_thinking = options.preserve_thinking.value_or(effort_template);
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> turn_closure_offsets;
    std::optional<bool> latest_assistant_has_reasoning;

    int image_count = 0;
    int video_count = 0;
    append_rendered_messages(
        rendered, messages, message_begin, options, effort_template, preserve_thinking,
        last_query_index, image_count, video_count, &rewrite_checkpoint,
        preserve_thinking ? nullptr : &turn_closure_offsets, &latest_assistant_has_reasoning,
        options.mark_system_prompt ? &system_prompt_end : nullptr);

    if (options.add_generation_prompt) {
        rendered.markup("<|im_start|>assistant\n");
        const std::size_t generation_opener = rendered.size();
        if (!preserve_thinking) { turn_closure_offsets.push_back(generation_opener); }
        if (!preserve_thinking && !rewrite_checkpoint) {
            rewrite_checkpoint =
                RewriteCheckpointByteSpec{.kind              = RewriteCheckpointKind::TurnClosure,
                                          .offset            = rendered.size(),
                                          .generation_opener = true};
        }
        if (options.enable_thinking) {
            rendered.markup("<think>\n");
        } else {
            rendered.markup("<think>\n\n</think>\n\n");
        }
        if (preserve_thinking) {
            // Response replay normally retains the deterministic generation prologue: that is
            // the prompt frontier, so capturing it does not split off a tiny final prefill unit.
            // When the latest assistant turn carries no reasoning, the client drops it, so this
            // response will re-render with empty reasoning: the effort template omits the
            // wrapper and the toggle template's `<think>\n\n` tokenizes differently, so both
            // diverge at most one token past the opener. Its checkpoint sits at the opener (one
            // extra short prefill unit). A first turn keeps the prompt frontier, which exact
            // replays and recovery retries resume from.
            // The complete rendered prefix is tokenized independently below.
            const bool replay_at_opener = options.enable_thinking &&
                                          latest_assistant_has_reasoning.has_value() &&
                                          !*latest_assistant_has_reasoning;
            rewrite_checkpoint          = RewriteCheckpointByteSpec{
                .kind   = RewriteCheckpointKind::ResponseReplay,
                .offset = replay_at_opener ? generation_opener : rendered.size()};
        }
    }
    RenderedFragment fragment = std::move(rendered).take();
    return RenderedChat{.text                 = std::move(fragment.text),
                        .literal_spans        = std::move(fragment.literal_spans),
                        .rewrite_checkpoint   = rewrite_checkpoint,
                        .turn_closure_offsets = std::move(turn_closure_offsets),
                        .system_prompt_end    = system_prompt_end};
}

RenderedFragment CompiledChatTemplate::render_fragment(const std::vector<ChatMessage>& messages,
                                                       const ChatRenderOptions& options) const {
    if (messages.empty()) { return {}; }
    if (semantics_ == ChatTemplateSemantics::MistralV15) {
        throw std::logic_error("the Mistral v15 prompt format renders no recovery fragments");
    }
    RenderBuffer rendered;
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        append_qwen4_messages(rendered, messages, -1, {});
        return std::move(rendered).take();
    }
    const bool effort_template   = semantics_ == ChatTemplateSemantics::ReasoningEffort;
    const bool preserve_thinking = options.preserve_thinking.value_or(effort_template);
    int image_count              = 0;
    int video_count              = 0;
    // A fragment is appended after the closed conversation, so each assistant
    // sits past the last user query. last_query_index -1 is that suffix.
    append_rendered_messages(rendered, messages, 0, options, effort_template, preserve_thinking, -1,
                             image_count, video_count, nullptr, nullptr);
    return std::move(rendered).take();
}

} // namespace ninfer::targets::qwen3_6::frontend_internal
