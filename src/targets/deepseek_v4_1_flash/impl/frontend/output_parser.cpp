#include "targets/deepseek_v4_1_flash/impl/frontend/output_parser.h"

#include "targets/deepseek_v4_1_flash/impl/frontend/python_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {
namespace {

constexpr std::string_view kInvokeOpen     = "<｜DSML｜ invoke";
constexpr std::string_view kBlockClose     = "</｜DSML｜ calls>";
constexpr std::string_view kParameterOpen  = "<｜DSML｜ parameter";
constexpr std::string_view kInvokeClose    = "</｜DSML｜ invoke";
constexpr std::string_view kParameterClose = "/｜DSML｜ parameter";
constexpr std::string_view kLineEnd        = ">\n";

// Python `re`'s \s on str: the characters str.isspace() accepts.
bool python_space(std::uint32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// The length of the leading run of Python whitespace in valid or truncated UTF-8 text.
std::size_t python_space_prefix(std::string_view text) noexcept {
    std::size_t i = 0;
    while (i < text.size()) {
        const auto lead    = static_cast<unsigned char>(text[i]);
        std::size_t length = lead < 0x80U              ? 1
                             : (lead & 0xE0U) == 0xC0U ? 2
                             : (lead & 0xF0U) == 0xE0U ? 3
                                                       : 4;
        if (i + length > text.size()) { break; }
        std::uint32_t cp = length == 1 ? lead : lead & (0x7FU >> length);
        for (std::size_t k = 1; k < length; ++k) {
            cp = (cp << 6U) | (static_cast<unsigned char>(text[i + k]) & 0x3FU);
        }
        if (!python_space(cp)) { break; }
        i += length;
    }
    return i;
}

// True when `text` and `prefix` agree on their common length.
bool compatible(std::string_view text, std::string_view prefix) noexcept {
    const std::size_t n = std::min(text.size(), prefix.size());
    return text.substr(0, n) == prefix.substr(0, n);
}

// `^\s*name="(.*?)">\n$` (DOTALL): Python's `$` also matches before one final line feed.
std::optional<std::string> invoke_name(std::string_view segment) {
    segment.remove_prefix(python_space_prefix(segment));
    constexpr std::string_view open = "name=\"";
    if (!segment.starts_with(open)) { return std::nullopt; }
    segment.remove_prefix(open.size());
    for (const std::string_view close : {std::string_view("\">\n\n"), std::string_view("\">\n")}) {
        if (segment.ends_with(close)) {
            return std::string(segment.substr(0, segment.size() - close.size()));
        }
    }
    return std::nullopt;
}

struct Parameter {
    std::string name;
    std::string value;
    std::size_t value_offset;
    bool is_string;
};

// `^ name="(.*?)" string="(true|false)">(.*?)<$` (DOTALL): the name ends at the first flag, and
// the value runs to the final "<" (or "<" plus one final line feed).
std::optional<Parameter> parameter(std::string_view segment) {
    constexpr std::string_view open = " name=\"";
    if (!segment.starts_with(open)) { return std::nullopt; }
    segment.remove_prefix(open.size());
    constexpr std::string_view as_string = "\" string=\"true\">";
    constexpr std::string_view as_json   = "\" string=\"false\">";
    const std::size_t string_at          = segment.find(as_string);
    const std::size_t json_at            = segment.find(as_json);
    const bool is_string                 = string_at <= json_at;
    const std::size_t flag_at            = std::min(string_at, json_at);
    if (flag_at == std::string_view::npos) { return std::nullopt; }
    const auto value_offset = open.size() + flag_at + (is_string ? as_string : as_json).size();
    std::string_view value  = segment.substr(value_offset - open.size());
    if (value.ends_with("<\n")) {
        value.remove_suffix(2);
    } else if (value.ends_with('<')) {
        value.remove_suffix(1);
    } else {
        return std::nullopt;
    }
    return Parameter{std::string(segment.substr(0, flag_at)), std::string(value), value_offset,
                     is_string};
}

struct JsonIssue {
    std::string_view reason;
    std::size_t offset;
    bool duplicate = false;
};

// Only syntax and decoded member uniqueness matter here. The delivered number is the original
// lexeme, not a conversion to the JSON library's integer or floating-point types. Validate each
// number and replace it with a zero padded with spaces to preserve all subsequent byte offsets.
std::optional<JsonIssue> mask_number_lexemes(std::string& syntax) {
    const auto digit   = [](char c) { return c >= '0' && c <= '9'; };
    std::size_t i      = 0;
    const auto consume = [&](char c) {
        if (i == syntax.size() || syntax[i] != c) { return false; }
        ++i;
        return true;
    };
    const auto digits = [&] {
        const auto start = i;
        while (i < syntax.size() && digit(syntax[i])) { ++i; }
        return i != start;
    };
    bool in_string = false;
    while (i < syntax.size()) {
        const char c = syntax[i];
        if (c == '"') {
            in_string = !in_string;
        } else if (in_string && c == '\\' && i + 1 < syntax.size()) {
            ++i;
        } else if (!in_string && (c == '-' || digit(c))) {
            const auto start   = i;
            const auto invalid = [&] { return JsonIssue{"invalid JSON number", i}; };
            (void)consume('-');
            if (consume('0')) {
                if (i < syntax.size() && digit(syntax[i])) { return invalid(); }
            } else if (!digits()) {
                return invalid();
            }
            if (consume('.') && !digits()) { return invalid(); }
            if (consume('e') || consume('E')) {
                if (!consume('+')) { (void)consume('-'); }
                if (!digits()) { return invalid(); }
            }
            if (i < syntax.size() &&
                std::string_view(",]} \t\r\n").find(syntax[i]) == std::string_view::npos) {
                return invalid();
            }
            syntax[start] = '0';
            syntax.replace(start + 1, i - start - 1, i - start - 1, ' ');
            continue;
        }
        ++i;
    }
    return {};
}

class ArgumentJsonSyntax {
public:
    using Json = nlohmann::json;

    bool null() { return true; }

    bool boolean(bool /*value*/) { return true; }

    bool number_integer(Json::number_integer_t /*value*/) { return true; }

    bool number_unsigned(Json::number_unsigned_t /*value*/) { return true; }

    bool number_float(Json::number_float_t /*value*/, const Json::string_t& /*literal*/) {
        return true;
    }

    bool string(Json::string_t& /*value*/) { return true; }

    bool binary(Json::binary_t& /*value*/) { return false; }

    bool start_array(std::size_t /*size*/) { return true; }

    bool end_array() { return true; }

    bool start_object(std::size_t /*size*/) {
        objects_.emplace_back();
        return true;
    }

    bool key(Json::string_t& key) {
        duplicate_ |= !objects_.back().insert(std::move(key)).second;
        return true;
    }

    bool end_object() {
        objects_.pop_back();
        return true;
    }

    bool parse_error(std::size_t position, const std::string& /*token*/,
                     const nlohmann::detail::exception& /*error*/) {
        error_offset_ = position - 1;
        return false;
    }

    [[nodiscard]] static std::optional<JsonIssue> check(std::string_view value) {
        std::string syntax(value);
        if (auto issue = mask_number_lexemes(syntax)) { return issue; }
        ArgumentJsonSyntax parser;
        if (!Json::sax_parse(syntax, &parser)) {
            return JsonIssue{"invalid embedded JSON syntax", parser.error_offset_};
        }
        if (parser.duplicate_) { return JsonIssue{"duplicate nested JSON member", 0, true}; }
        return {};
    }

private:
    std::vector<std::set<std::string>> objects_;
    std::size_t error_offset_ = 0;
    bool duplicate_           = false;
};

bool valid_utf8(std::string_view bytes) {
    std::string checked;
    append_valid_utf8(checked, bytes);
    return checked == bytes;
}

std::string json_string(std::string text) {
    return dump_python_json(PythonJson::string(std::move(text)));
}

} // namespace

std::size_t complete_utf8_prefix(std::string_view text) noexcept {
    const std::size_t size = text.size();
    for (std::size_t back = 1; back <= std::min<std::size_t>(4, size); ++back) {
        const auto byte = static_cast<unsigned char>(text[size - back]);
        if ((byte & 0xC0U) == 0x80U) { continue; }
        const std::size_t length = byte < 0x80U              ? 1
                                   : (byte & 0xE0U) == 0xC0U ? 2
                                   : (byte & 0xF0U) == 0xE0U ? 3
                                   : (byte & 0xF8U) == 0xF0U ? 4
                                                             : 1;
        return back < length ? size - back : size;
    }
    return size;
}

void append_valid_utf8(std::string& out, std::string_view bytes) {
    for (std::size_t i = 0; i < bytes.size();) {
        const auto lead         = static_cast<unsigned char>(bytes[i]);
        std::size_t length      = 0;
        std::uint32_t codepoint = 0;
        std::uint32_t minimum   = 0;
        if (lead < 0x80U) {
            out.push_back(bytes[i++]);
            continue;
        }
        if ((lead & 0xE0U) == 0xC0U) {
            length = 2, codepoint = lead & 0x1FU, minimum = 0x80;
        } else if ((lead & 0xF0U) == 0xE0U) {
            length = 3, codepoint = lead & 0x0FU, minimum = 0x800;
        } else if ((lead & 0xF8U) == 0xF0U) {
            length = 4, codepoint = lead & 0x07U, minimum = 0x10000;
        }
        std::size_t valid = length == 0 ? 0 : 1;
        while (valid != 0 && valid < length && i + valid < bytes.size() &&
               (static_cast<unsigned char>(bytes[i + valid]) & 0xC0U) == 0x80U) {
            codepoint = (codepoint << 6U) | (static_cast<unsigned char>(bytes[i + valid]) & 0x3FU);
            ++valid;
        }
        if (valid != 0 && valid == length && codepoint >= minimum && codepoint <= 0x10FFFF &&
            (codepoint < 0xD800 || codepoint > 0xDFFF)) {
            out.append(bytes.substr(i, length));
            i += length;
        } else {
            out.append("\xEF\xBF\xBD");
            i += std::max<std::size_t>(valid, 1);
        }
    }
}

OutputParser::OutputParser(std::shared_ptr<const Tokenizer> tokenizer, ThinkingMode mode,
                           std::span<const std::string> tools,
                           std::shared_ptr<const TokenGrammarData> grammar)
    : tokenizer_(std::move(tokenizer)), grammar_(std::move(grammar)),
      phase_(mode == ThinkingMode::Thinking ? Phase::Reasoning : Phase::Content) {
    tool_names_.reserve(tools.size());
    for (const std::string& tool : tools) { tool_names_.push_back(declared_tool_name(tool)); }
}

void OutputParser::append(OutputChannel channel, std::string text, OutputPublication& out) {
    if (text.empty()) { return; }
    if (!out.deltas.empty() && out.deltas.back().channel == channel) {
        out.deltas.back().text.append(text);
        return;
    }
    out.deltas.push_back(OutputDelta{.channel = channel, .text = std::move(text), .logprobs = {}});
}

void OutputParser::push(std::span<const TokenId> tokens, OutputPublication& out) {
    for (const TokenId token : tokens) {
        if (out.tool_issue) { return; }
        if (phase_ == Phase::Terminal) {
            throw std::logic_error("DeepSeek output continued after EOS");
        }
        if (token == kEosToken) {
            finish(out);
            continue;
        }
        if (phase_ == Phase::Reasoning && token == kThinkCloseToken) {
            drain(true, out);
            phase_ = Phase::Content;
            continue;
        }
        pending_.append(tokenizer_->token_bytes(token));
        if (phase_ == Phase::Block) {
            if (const Scan result = scan_block(out); result != Scan::Incomplete) {
                close_block(result, out);
            }
        } else {
            drain(false, out);
        }
    }
}

void OutputParser::finish(OutputPublication& out, std::string_view stopped_bytes) {
    if (phase_ == Phase::Terminal) { return; }
    if (phase_ == Phase::Content && !tool_names_.empty() && !stopped_bytes.empty() &&
        pending_.size() < kBlockTrigger.size() && kBlockTrigger.starts_with(pending_)) {
        const auto rest = kBlockTrigger.substr(pending_.size());
        if (stopped_bytes.starts_with(rest)) { pending_.append(rest); }
    }
    drain(true, out);
    // A caller limit or stop can cut a viable block before any call may publish.
    if (phase_ == Phase::Block && !out.tool_issue) {
        fail(out, "turn ended inside DSML block", pending_.size(), {}, ToolGrammarIssue::Truncated);
    }
    pending_.clear();
    block_calls_.clear();
    phase_ = Phase::Terminal;
}

std::optional<OutputChannel> OutputParser::channel() const noexcept {
    switch (phase_) {
    case Phase::Reasoning:
        return OutputChannel::Reasoning;
    case Phase::Content:
        return OutputChannel::Content;
    case Phase::Block:
    case Phase::Terminal:
        return std::nullopt;
    }
    return std::nullopt;
}

void OutputParser::drain(bool final, OutputPublication& out) {
    if (phase_ == Phase::Block || phase_ == Phase::Terminal) { return; }
    const OutputChannel channel =
        phase_ == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
    const bool tools = phase_ == Phase::Content && !tool_names_.empty();
    if (tools) {
        if (const std::size_t open = pending_.find(kBlockTrigger); open != std::string::npos) {
            std::string text;
            append_valid_utf8(text, std::string_view(pending_).substr(0, open));
            append(channel, std::move(text), out);
            pending_.erase(0, open);
            if (!pending_.starts_with(kBlockOpen)) {
                const bool viable = kBlockOpen.starts_with(pending_);
                if (final || !viable) {
                    fail(out, viable ? "turn ended inside DSML opener" : "invalid DSML opener",
                         pending_.size(), {},
                         viable ? ToolGrammarIssue::Truncated : ToolGrammarIssue::FramingMismatch);
                    pending_.clear();
                    phase_ = Phase::Terminal;
                }
                return;
            }
            pending_.erase(0, kBlockOpen.size());
            phase_       = Phase::Block;
            block_state_ = BlockState::ExpectInvoke;
            segment_     = 0;
            scanned_     = 0;
            call_arguments_.clear();
            block_calls_.clear();
            if (const Scan result = scan_block(out); result != Scan::Incomplete) {
                close_block(result, out);
            }
            return;
        }
    }
    std::size_t publish = pending_.size();
    if (!final) {
        if (tools) {
            // Hold back the longest suffix that could begin the block opener.
            for (std::size_t hold = std::min(pending_.size(), kBlockOpen.size() - 1); hold > 0;
                 --hold) {
                if (kBlockOpen.starts_with(std::string_view(pending_).substr(publish - hold))) {
                    publish -= hold;
                    break;
                }
            }
        }
        publish = complete_utf8_prefix(std::string_view(pending_).substr(0, publish));
    }
    std::string text;
    append_valid_utf8(text, std::string_view(pending_).substr(0, publish));
    append(channel, std::move(text), out);
    pending_.erase(0, publish);
}

OutputParser::Scan OutputParser::fail(OutputPublication& out, std::string_view detail,
                                      std::size_t offset, std::string_view name,
                                      ToolGrammarIssue cause) const {
    constexpr std::size_t excerpt_bytes = 2048;
    const auto bytes                    = std::string_view(pending_);
    const auto begin   = std::min(offset > excerpt_bytes / 2 ? offset - excerpt_bytes / 2 : 0,
                                  bytes.size() > excerpt_bytes ? bytes.size() - excerpt_bytes : 0);
    const auto prefix  = phase_ == Phase::Block ? kBlockOpen : std::string_view{};
    auto issue         = std::make_unique<ToolGrammarDiagnostic>();
    issue->cause       = cause;
    issue->detail      = detail;
    issue->byte_offset = prefix.size() + offset;
    issue->excerpt_offset = begin == 0 ? 0 : prefix.size() + begin;
    if (begin == 0) { issue->excerpt = prefix; }
    append_valid_utf8(issue->excerpt, bytes.substr(begin, excerpt_bytes - issue->excerpt.size()));
    if (issue->excerpt.size() > excerpt_bytes) {
        issue->excerpt.resize(
            complete_utf8_prefix(std::string_view(issue->excerpt).substr(0, excerpt_bytes)));
    }
    if (phase_ == Phase::Block) {
        if (block_state_ != BlockState::InName && block_state_ != BlockState::ExpectInvoke) {
            issue->tool = call_name_;
        } else if (const auto start = bytes.rfind(kInvokeOpen, segment_);
                   start != std::string_view::npos) {
            const auto header = bytes.substr(start + kInvokeOpen.size());
            const auto end    = header.find(kLineEnd);
            if (end != std::string_view::npos) {
                if (auto tool = invoke_name(header.substr(0, end + kLineEnd.size()))) {
                    issue->tool = std::move(*tool);
                }
            }
        }
        if (name.empty() && block_state_ == BlockState::InParameter) {
            constexpr std::string_view open = " name=\"";
            auto header                     = bytes.substr(segment_);
            if (header.starts_with(open)) {
                header.remove_prefix(open.size());
                name = header.substr(0, header.find('"'));
            }
        }
        constexpr std::size_t name_bytes = 256;
        const auto bounded               = [](std::string_view text) {
            text = text.substr(0, name_bytes);
            return text.substr(0, complete_utf8_prefix(text));
        };
        issue->tool.resize(bounded(issue->tool).size());
        issue->parameter = bounded(name);
    }
    out.tool_issue = std::move(issue);
    return Scan::Malformed;
}

OutputParser::Scan OutputParser::scan_block(OutputPublication& out) {
    for (;;) {
        std::array<std::string_view, 2> stops{};
        std::size_t stop_count = 0;
        switch (block_state_) {
        case BlockState::ExpectInvoke:
            stops      = {kInvokeOpen, kBlockClose};
            stop_count = 2;
            break;
        case BlockState::InName:
        case BlockState::AfterParameter:
            stops      = {kParameterOpen, kInvokeClose};
            stop_count = 2;
            break;
        case BlockState::InParameter:
            stops      = {kParameterClose, {}};
            stop_count = 1;
            break;
        }
        // `_read_until_stop`: the earliest occurrence of any stop. A stop starting before
        // scanned_ - (length - 1) would have been found by the previous scan.
        std::size_t found      = std::string::npos;
        std::size_t found_stop = 0;
        for (std::size_t k = 0; k < stop_count; ++k) {
            const std::size_t back = stops[k].size() - 1;
            const std::size_t from = std::max(segment_, scanned_ > back ? scanned_ - back : 0);
            const std::size_t at   = pending_.find(stops[k], from);
            if (at < found) {
                found      = at;
                found_stop = k;
            }
        }
        const std::string_view segment = std::string_view(pending_).substr(
            segment_, found == std::string::npos ? std::string::npos : found - segment_);
        if (found == std::string::npos) {
            // Reject text that can no longer become well formed without waiting for EOS.
            bool viable = true;
            switch (block_state_) {
            case BlockState::ExpectInvoke:
            case BlockState::AfterParameter:
                viable = compatible(segment, kLineEnd) &&
                         (segment.size() <= kLineEnd.size() ||
                          std::any_of(stops.begin(),
                                      stops.begin() + static_cast<std::ptrdiff_t>(stop_count),
                                      [&](std::string_view stop) {
                                          return stop.starts_with(segment.substr(kLineEnd.size()));
                                      }));
                break;
            case BlockState::InName: {
                // The space scan stops at a multi-byte character the next token may complete.
                const std::string_view rest = segment.substr(python_space_prefix(segment));
                viable                      = compatible(rest, "name=\"") ||
                                              (!rest.empty() && complete_utf8_prefix(rest) == 0);
                break;
            }
            case BlockState::InParameter:
                viable = compatible(segment, " name=\"");
                break;
            }
            if (!viable) { return fail(out, "unexpected text before DSML delimiter", segment_); }
            scanned_ = pending_.size();
            return Scan::Incomplete;
        }
        const std::size_t found_len = stops[found_stop].size();
        const bool second_stop      = found_stop == 1;
        switch (block_state_) {
        case BlockState::ExpectInvoke:
            if (segment != kLineEnd) { return fail(out, "expected DSML line end", segment_); }
            if (second_stop) {
                if (block_calls_.empty()) { return fail(out, "empty DSML calls block", found); }
                segment_ = found + found_len;
                return Scan::Complete;
            }
            block_state_ = BlockState::InName;
            break;
        case BlockState::InName:
        case BlockState::AfterParameter: {
            if (block_state_ == BlockState::InName) {
                auto name = invoke_name(segment);
                if (!name) { return fail(out, "invalid DSML invoke name", segment_); }
                call_name_ = std::move(*name);
                call_arguments_.clear();
            } else if (segment != kLineEnd) {
                return fail(out, "expected DSML parameter line end", segment_);
            }
            if (!second_stop) {
                block_state_ = BlockState::InParameter;
                break;
            }
            // Parameter completion has already checked the raw names and any embedded JSON.
            // Join the original lexemes into the argument object for structural validation.
            if (std::find(tool_names_.begin(), tool_names_.end(), call_name_) ==
                tool_names_.end()) {
                return fail(out, "undeclared DSML invoke name", segment_);
            }
            std::string arguments = "{";
            for (const Argument& argument : call_arguments_) {
                if (arguments.size() > 1) { arguments.append(", "); }
                arguments.append(json_string(argument.name)).append(": ");
                if (argument.is_string) {
                    arguments.append(json_string(argument.value));
                } else {
                    arguments.append(argument.value);
                }
            }
            arguments.push_back('}');
            if (grammar_) {
                if (const auto error = check_tool_arguments(*grammar_, call_name_, arguments)) {
                    return fail(out, error->detail, found, error->parameter,
                                error->deferred ? ToolGrammarIssue::SchemaInvalid
                                                : ToolGrammarIssue::FramingMismatch);
                }
            }
            block_calls_.push_back(
                ToolCall{.id = {}, .name = call_name_, .arguments_json = std::move(arguments)});
            block_state_ = BlockState::ExpectInvoke;
            break;
        }
        case BlockState::InParameter: {
            auto parsed = parameter(segment);
            if (!parsed) { return fail(out, "invalid DSML parameter header or close", segment_); }
            if (std::any_of(call_arguments_.begin(), call_arguments_.end(),
                            [&](const Argument& item) { return item.name == parsed->name; })) {
                const bool dynamic =
                    grammar_ && !declared_parameter(*grammar_, call_name_, parsed->name);
                return fail(out, "duplicate DSML parameter", segment_, parsed->name,
                            dynamic ? ToolGrammarIssue::SchemaInvalid
                                    : ToolGrammarIssue::FramingMismatch);
            }
            const auto value_at = segment_ + parsed->value_offset;
            if (!valid_utf8(parsed->name) || !valid_utf8(parsed->value)) {
                return fail(out, "invalid UTF-8 in DSML argument", segment_, parsed->name);
            }
            if (!parsed->is_string) {
                if (const auto issue = ArgumentJsonSyntax::check(parsed->value)) {
                    return fail(out, issue->reason, value_at + issue->offset, parsed->name,
                                issue->duplicate ? ToolGrammarIssue::SchemaInvalid
                                                 : ToolGrammarIssue::FramingMismatch);
                }
            }
            call_arguments_.push_back(
                {std::move(parsed->name), std::move(parsed->value), parsed->is_string});
            block_state_ = BlockState::AfterParameter;
            break;
        }
        }
        segment_ = found + found_len;
        scanned_ = segment_;
    }
}

void OutputParser::close_block(Scan result, OutputPublication& out) {
    if (result == Scan::Malformed) {
        // Sampling committed to a tool envelope; never reinterpret it as answer text.
        pending_.clear();
        block_calls_.clear();
        phase_ = Phase::Terminal;
        return;
    }
    out.tool_calls.insert(out.tool_calls.end(), std::make_move_iterator(block_calls_.begin()),
                          std::make_move_iterator(block_calls_.end()));
    block_calls_.clear();
    pending_.erase(0, segment_);
    phase_ = Phase::Content;
    drain(false, out);
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
