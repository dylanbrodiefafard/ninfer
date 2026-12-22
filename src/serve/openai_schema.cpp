#include "serve/openai_schema.h"

#include <array>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void bad_request(std::string message, std::string param = {}, std::string code = {}) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ChatRole parse_message_role(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    if (role == "function") {
        bad_request("role 'function' is not supported yet", "messages", "unsupported_role");
    }
    bad_request("unsupported role: " + role, "messages", "unsupported_role");
}

void require_object(const Json& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
}

bool get_bool(const Json& obj, const char* key, bool fallback) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return fallback; }
    if (!obj.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return obj.at(key).get<bool>();
}

std::optional<double> get_number(const Json& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number()) { bad_request(std::string(key) + " must be a number", key); }
    return obj.at(key).get<double>();
}

std::optional<int> get_int(const Json& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number_integer()) {
        bad_request(std::string(key) + " must be an integer", key);
    }
    if (obj.at(key).is_number_unsigned()) {
        const std::uint64_t value = obj.at(key).get<std::uint64_t>();
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            bad_request(std::string(key) + " is out of range", key);
        }
        return static_cast<int>(value);
    }
    const std::int64_t value = obj.at(key).get<std::int64_t>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        bad_request(std::string(key) + " is out of range", key);
    }
    return static_cast<int>(value);
}

std::optional<std::uint64_t> get_u64(const Json& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number_integer()) {
        bad_request(std::string(key) + " must be a nonnegative integer", key);
    }
    if (obj.at(key).is_number_unsigned()) { return obj.at(key).get<std::uint64_t>(); }
    const std::int64_t value = obj.at(key).get<std::int64_t>();
    if (value < 0) { bad_request(std::string(key) + " must be nonnegative", key); }
    return static_cast<std::uint64_t>(value);
}

bool is_valid_function_name(const std::string& name) {
    if (name.empty() || name.size() > 64) { return false; }
    for (const unsigned char c : name) {
        if (std::isalnum(c) == 0 && c != '_' && c != '-') { return false; }
    }
    return true;
}

std::string require_function_name(const Json& obj, const char* param) {
    if (!obj.contains("name") || !obj.at("name").is_string()) {
        bad_request("function name must be a string", param);
    }
    std::string name = obj.at("name").get<std::string>();
    if (!is_valid_function_name(name)) {
        bad_request("function name must match [A-Za-z0-9_-]{1,64}", param);
    }
    return name;
}

bool has_tool_named(const GenerationRequest& req, const std::string& name) {
    for (const ToolDefinition& tool : req.tools) {
        if (tool.name == name) { return true; }
    }
    return false;
}

ninfer::product::media_acquire::Source parse_media_url(const Json& part, const char* field) {
    if (!part.contains(field)) {
        bad_request(std::string(field) + " content part must contain " + field, "messages");
    }
    const Json& value = part.at(field);
    std::string url;
    if (value.is_string()) {
        url = value.get<std::string>();
    } else if (value.is_object() && value.contains("url") && value.at("url").is_string()) {
        url = value.at("url").get<std::string>();
    } else {
        bad_request(std::string(field) + " must be a URL string or object containing url",
                    "messages");
    }
    if (url.empty()) { bad_request(std::string(field) + " URL must not be empty", "messages"); }
    ninfer::product::media_acquire::Source source;
    source.value = std::move(url);
    if (source.value.starts_with("data:")) {
        source.kind = ninfer::product::media_acquire::SourceKind::Data;
    } else if (source.value.starts_with("http://") || source.value.starts_with("https://")) {
        source.kind = ninfer::product::media_acquire::SourceKind::Url;
    } else {
        bad_request(std::string(field) + " must use HTTP(S) or a data URI", "messages");
    }
    return source;
}

void parse_content_parts(const Json& content, ChatTurn& turn, std::size_t index) {
    if (content.is_string()) {
        turn.content.push_back(ContentPart{ContentKind::Text, content.get<std::string>(), "text"});
        return;
    }
    if (!content.is_array()) {
        bad_request("message " + std::to_string(index) + " content must be a string or array",
                    "messages");
    }
    for (const Json& part : content) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            bad_request("message " + std::to_string(index) +
                            " content parts must be objects with a string 'type'",
                        "messages");
        }
        const std::string type = part.at("type").get<std::string>();
        if (turn.role == ChatRole::Tool && type != "text") {
            bad_request("tool message " + std::to_string(index) +
                            " content parts must have type 'text'",
                        "messages");
        }
        ContentPart out;
        out.type_raw = type;
        if (type == "text") {
            if (!part.contains("text") || !part.at("text").is_string()) {
                bad_request("text content part must contain a string 'text'", "messages");
            }
            out.kind = ContentKind::Text;
            out.text = part.at("text").get<std::string>();
        } else if (type == "image_url") {
            out.kind   = ContentKind::Image;
            out.source = parse_media_url(part, "image_url");
        } else if (type == "video_url") {
            out.kind   = ContentKind::Video;
            out.source = parse_media_url(part, "video_url");
        } else if (type == "input_audio") {
            out.kind = ContentKind::InputAudio;
        } else {
            out.kind = ContentKind::Unsupported;
        }
        turn.content.push_back(std::move(out));
    }
    if (turn.content.empty()) {
        bad_request("message " + std::to_string(index) + " content must not be empty", "messages");
    }
}

std::vector<ToolCall> parse_assistant_tool_calls(const Json& item, std::size_t index) {
    std::vector<ToolCall> calls;
    if (!item.contains("tool_calls") || item.at("tool_calls").is_null()) { return calls; }
    const Json& tool_calls = item.at("tool_calls");
    if (!tool_calls.is_array() || tool_calls.empty()) {
        bad_request("assistant message " + std::to_string(index) +
                        " tool_calls must be a non-empty array",
                    "messages");
    }
    calls.reserve(tool_calls.size());
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
        const Json& call = tool_calls.at(i);
        if (!call.is_object()) { bad_request("tool_calls entries must be objects", "messages"); }
        if (!call.contains("id") || !call.at("id").is_string() ||
            call.at("id").get<std::string>().empty()) {
            bad_request("tool_calls entries must contain a string id", "messages");
        }
        if (!call.contains("type") || !call.at("type").is_string() ||
            call.at("type").get<std::string>() != "function") {
            bad_request("only function tool_calls are supported", "messages",
                        "tool_type_not_supported");
        }
        if (!call.contains("function") || !call.at("function").is_object()) {
            bad_request("tool_calls entries must contain a function object", "messages");
        }
        const Json& fn = call.at("function");
        ToolCall out;
        out.id   = call.at("id").get<std::string>();
        out.name = require_function_name(fn, "messages");
        if (!fn.contains("arguments") || !fn.at("arguments").is_string()) {
            bad_request("function tool_calls must contain string arguments", "messages");
        }
        out.arguments_json = fn.at("arguments").get<std::string>();
        const Json parsed  = Json::parse(out.arguments_json, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            bad_request("function tool_call arguments must be a JSON object string", "messages");
        }
        calls.push_back(std::move(out));
    }
    return calls;
}

std::string parse_reasoning_details(const Json& details, const std::string& location) {
    if (!details.is_array()) { bad_request(location + " must be an array", "messages"); }

    struct Chunk {
        std::uint64_t index;
        std::string_view text;
    };

    std::vector<Chunk> chunks;
    for (std::size_t i = 0; i < details.size(); ++i) {
        const Json& detail = details.at(i);
        if (!detail.is_object() || !detail.contains("type") || !detail.at("type").is_string()) {
            bad_request(location + " entries must be objects with a string 'type'", "messages");
        }
        if (detail.at("type") != "reasoning.text") { continue; }
        if (!detail.contains("text") || !detail.at("text").is_string()) {
            bad_request(location + " reasoning.text entries must contain a string 'text'",
                        "messages");
        }
        std::uint64_t index = i;
        if (detail.contains("index") && !detail.at("index").is_null()) {
            const Json& value = detail.at("index");
            if (!value.is_number_integer() ||
                (!value.is_number_unsigned() && value.get<std::int64_t>() < 0)) {
                bad_request(location + " reasoning.text index must be a nonnegative integer",
                            "messages");
            }
            index = value.get<std::uint64_t>();
        }
        chunks.push_back({index, detail.at("text").get_ref<const std::string&>()});
    }
    std::ranges::stable_sort(chunks, {}, &Chunk::index);
    std::string text;
    for (const Chunk& chunk : chunks) { text += chunk.text; }
    return text;
}

void parse_assistant_reasoning(const Json& item, std::size_t index, ChatTurn& turn,
                               GenerationRequest& out) {
    const std::string location                = "assistant message " + std::to_string(index) + ' ';
    constexpr std::size_t max_listed_messages = 8;
    bool conflict                             = false;
    ReasoningReplayFieldLength winner{};
    const auto accept = [&](std::string_view field, std::string_view text) {
        if (text.empty()) { return; }
        out.history_reasoning_fields.emplace(field);
        if (turn.reasoning_content.empty()) {
            turn.reasoning_content = text;
            winner                 = {field, text.size()};
            return;
        }
        if (turn.reasoning_content == text) { return; }
        conflict = true;
        if (text.size() <= winner.bytes) { return; }
        const std::size_t extra_bytes = text.size() - winner.bytes;
        // Round up the required 25% increase without multiplying the byte count.
        const std::size_t quarter_bytes = winner.bytes / 4 + (winner.bytes % 4 != 0 ? 1 : 0);
        if (extra_bytes < 256 || extra_bytes < quarter_bytes) { return; }

        ++out.history_reasoning_longer_loser_count;
        auto& listed = out.history_reasoning_longer_sources;
        if (listed.empty() || listed.back().message_index != index) {
            if (listed.size() >= max_listed_messages) { return; }
            listed.push_back({index, winner, {}});
        }
        listed.back().longer_sources.push_back({field, text.size()});
    };
    // Visit sources in precedence order, validating even those that cannot win.
    for (const char* field : {"reasoning_content", "reasoning", "reasoning_text"}) {
        const auto value = item.find(field);
        if (value == item.end() || value->is_null()) { continue; }
        if (!value->is_string()) {
            bad_request(location + field + " must be a string", "messages");
        }
        accept(field, value->get_ref<const std::string&>());
    }
    const auto details = item.find("reasoning_details");
    if (details != item.end() && !details->is_null()) {
        accept("reasoning_details",
               parse_reasoning_details(*details, location + "reasoning_details"));
    }
    if (conflict) { ++out.history_reasoning_conflict_count; }
}

void parse_messages(const Json& body, GenerationRequest& out) {
    if (!body.contains("messages")) { bad_request("missing required field: messages", "messages"); }
    const Json& messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        bad_request("messages must be a non-empty array", "messages");
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Json& item = messages.at(i);
        if (!item.is_object()) {
            bad_request("message " + std::to_string(i) + " must be an object", "messages");
        }
        if (!item.contains("role") || !item.at("role").is_string()) {
            bad_request("message " + std::to_string(i) + " must have a string role", "messages");
        }
        const std::string role     = item.at("role").get<std::string>();
        const ChatRole parsed_role = parse_message_role(role);
        if (item.contains("function_call") && !item.at("function_call").is_null()) {
            bad_request("message function_call is not supported", "messages",
                        "tools_not_supported");
        }
        ChatTurn turn;
        turn.role = parsed_role;
        if (parsed_role == ChatRole::Tool) {
            if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
                bad_request("tool messages must not contain tool_calls", "messages");
            }
            if (!item.contains("tool_call_id") || !item.at("tool_call_id").is_string() ||
                item.at("tool_call_id").get<std::string>().empty()) {
                bad_request("tool messages must contain a string tool_call_id", "messages");
            }
            if (!item.contains("content") || item.at("content").is_null()) {
                bad_request("tool messages must contain content", "messages");
            }
            turn.tool_call_id = item.at("tool_call_id").get<std::string>();
            parse_content_parts(item.at("content"), turn, i);
            out.messages.push_back(std::move(turn));
            continue;
        }
        if (item.contains("tool_call_id") && !item.at("tool_call_id").is_null()) {
            bad_request("tool_call_id is only valid on tool messages", "messages");
        }
        if (parsed_role == ChatRole::Assistant) {
            turn.tool_calls = parse_assistant_tool_calls(item, i);
            if (item.contains("content") && !item.at("content").is_null()) {
                parse_content_parts(item.at("content"), turn, i);
            } else if (turn.tool_calls.empty()) {
                bad_request("assistant message " + std::to_string(i) +
                                " must have content or tool_calls",
                            "messages");
            }
            parse_assistant_reasoning(item, i, turn, out);
            out.messages.push_back(std::move(turn));
            continue;
        }
        if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
            bad_request("tool_calls are only valid on assistant messages", "messages");
        }
        if (!item.contains("content") || item.at("content").is_null()) {
            bad_request("message " + std::to_string(i) + " must have content", "messages");
        }
        parse_content_parts(item.at("content"), turn, i);
        out.messages.push_back(std::move(turn));
    }
}

void parse_tools(const Json& body, GenerationRequest& out) {
    if (!body.contains("tools") || body.at("tools").is_null()) { return; }
    const Json& tools = body.at("tools");
    if (!tools.is_array()) { bad_request("tools must be an array", "tools"); }
    out.tools.reserve(tools.size());
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const Json& item = tools.at(i);
        if (!item.is_object()) { bad_request("tools entries must be objects", "tools"); }
        if (!item.contains("type") || !item.at("type").is_string()) {
            bad_request("tools entries must contain a string type", "tools");
        }
        if (item.at("type").get<std::string>() != "function") {
            bad_request("only function tools are supported", "tools", "tool_type_not_supported");
        }
        if (!item.contains("function") || !item.at("function").is_object()) {
            bad_request("function tools must contain a function object", "tools");
        }
        Json normalized = item;
        Json& fn        = normalized["function"];
        ToolDefinition tool;
        tool.name = require_function_name(fn, "tools");
        if (fn.contains("description") && !fn.at("description").is_null()) {
            if (!fn.at("description").is_string()) {
                bad_request("function description must be a string", "tools");
            }
            tool.description = fn.at("description").get<std::string>();
        }
        if (!fn.contains("parameters") || fn.at("parameters").is_null()) {
            fn["parameters"] = Json{{"type", "object"}, {"properties", Json::object()}};
        }
        if (!fn.at("parameters").is_object()) {
            bad_request("function parameters must be a JSON object", "tools");
        }
        tool.parameters_json = fn.at("parameters").dump();
        if (fn.contains("strict") && !fn.at("strict").is_null()) {
            if (!fn.at("strict").is_boolean()) {
                bad_request("function strict must be a boolean", "tools");
            }
            tool.strict = fn.at("strict").get<bool>();
        } else {
            // Prompts render the declaration verbatim, so only a value the client chose may remain.
            fn.erase("strict");
        }
        tool.definition_json = normalized.dump();
        out.tools.push_back(std::move(tool));
    }
}

void parse_tool_choice(const Json& body, GenerationRequest& out) {
    if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) { return; }
    const Json& choice = body.at("tool_choice");
    if (choice.is_string()) {
        const std::string value = choice.get<std::string>();
        if (value == "none") {
            out.tool_choice.mode = ToolChoiceMode::None;
        } else if (value == "auto") {
            out.tool_choice.mode = ToolChoiceMode::Auto;
        } else if (value == "required") {
            out.tool_choice.mode = ToolChoiceMode::Required;
        } else {
            bad_request("tool_choice must be 'none', 'auto', 'required', or a function choice",
                        "tool_choice");
        }
    } else if (choice.is_object()) {
        if (!choice.contains("type") || !choice.at("type").is_string() ||
            choice.at("type").get<std::string>() != "function") {
            bad_request("only function tool_choice objects are supported", "tool_choice",
                        "tool_type_not_supported");
        }
        if (!choice.contains("function") || !choice.at("function").is_object()) {
            bad_request("function tool_choice must contain a function object", "tool_choice");
        }
        out.tool_choice.mode = ToolChoiceMode::Named;
        out.tool_choice.name = require_function_name(choice.at("function"), "tool_choice");
    } else {
        bad_request("tool_choice must be a string or object", "tool_choice");
    }
    if (out.tool_choice.mode != ToolChoiceMode::None && out.tools.empty()) {
        bad_request("tool_choice requires tools", "tool_choice");
    }
    if (out.tool_choice.mode == ToolChoiceMode::Named &&
        !has_tool_named(out, out.tool_choice.name)) {
        bad_request("tool_choice references unknown function: " + out.tool_choice.name,
                    "tool_choice");
    }
}

void parse_stop(const Json& body, GenerationRequest& out) {
    if (!body.contains("stop") || body.at("stop").is_null()) { return; }
    const Json& stop = body.at("stop");
    if (stop.is_string()) {
        if (!stop.get<std::string>().empty()) {
            out.stop_strings.push_back(stop.get<std::string>());
        }
        return;
    }
    if (stop.is_array()) {
        for (const Json& s : stop) {
            if (!s.is_string()) { bad_request("stop entries must be strings", "stop"); }
            if (!s.get<std::string>().empty()) { out.stop_strings.push_back(s.get<std::string>()); }
        }
        return;
    }
    bad_request("stop must be a string or array of strings", "stop");
}

void parse_sampling(const Json& body, GenerationRequest& out) {
    SamplingParams& s   = out.sampling;
    s.temperature       = get_number(body, "temperature");
    s.top_p             = get_number(body, "top_p");
    s.top_k             = get_int(body, "top_k");
    s.presence_penalty  = get_number(body, "presence_penalty");
    s.frequency_penalty = get_number(body, "frequency_penalty");
    s.seed              = get_u64(body, "seed");
    if (body.contains("logit_bias") && !body.at("logit_bias").is_null()) {
        const Json& bias = body.at("logit_bias");
        if (!bias.is_object()) { bad_request("logit_bias must be an object", "logit_bias"); }
        for (auto it = bias.begin(); it != bias.end(); ++it) {
            if (!it.value().is_number()) {
                bad_request("logit_bias values must be numbers", "logit_bias");
            }
            try {
                s.logit_bias.emplace(std::stoi(it.key()), it.value().get<double>());
            } catch (const std::exception&) {
                bad_request("logit_bias keys must be integer token ids", "logit_bias");
            }
        }
    }
    if (const std::optional<int> n = get_int(body, "n")) {
        s.n = *n;
        if (s.n != 1) {
            ApiError error;
            error.message = "n>1 is not supported yet";
            error.param   = "n";
            error.code    = "n_not_supported";
            throw ApiException(std::move(error));
        }
    }
}

// OpenAI: `logprobs` enables the report and `top_logprobs` (0..20) requires it.
void parse_logprobs(const Json& body, GenerationRequest& out) {
    const bool enabled                    = get_bool(body, "logprobs", false);
    const std::optional<int> alternatives = get_int(body, "top_logprobs");
    if (alternatives && (*alternatives < 0 || *alternatives > 20)) {
        bad_request("top_logprobs must be between 0 and 20", "top_logprobs");
    }
    if (alternatives && !enabled) {
        bad_request("top_logprobs requires logprobs to be true", "top_logprobs");
    }
    if (enabled) {
        out.top_logprobs     = alternatives.value_or(0);
        out.logprob_channels = ninfer::LogprobChannels::ContentAndReasoning;
    }
}

// Valid UTF-8 for a JSON string: each maximal ill-formed subpart of `bytes` becomes U+FFFD
// (Unicode 3.9, Table 3-7 well-formed byte sequences).
std::string utf8_lossy(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    std::size_t at = 0;
    while (at < bytes.size()) {
        const auto lead = static_cast<unsigned char>(bytes[at]);
        if (lead < 0x80) {
            out.push_back(static_cast<char>(lead));
            ++at;
            continue;
        }
        std::size_t continuation = 0;
        unsigned char low        = 0x80;
        unsigned char high       = 0xBF;
        if (lead >= 0xC2 && lead <= 0xDF) {
            continuation = 1;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            continuation = 2;
            if (lead == 0xE0) { low = 0xA0; }
            if (lead == 0xED) { high = 0x9F; }
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            continuation = 3;
            if (lead == 0xF0) { low = 0x90; }
            if (lead == 0xF4) { high = 0x8F; }
        }
        std::size_t length = 1;
        bool well_formed   = continuation != 0;
        for (std::size_t k = 0; well_formed && k < continuation; ++k) {
            if (at + length >= bytes.size()) {
                well_formed = false;
                break;
            }
            const auto next = static_cast<unsigned char>(bytes[at + length]);
            if (next < low || next > high) {
                well_formed = false;
                break;
            }
            ++length;
            low  = 0x80;
            high = 0xBF;
        }
        if (well_formed) {
            out.append(bytes.substr(at, length));
        } else {
            out.append("\xEF\xBF\xBD");
        }
        at += length;
    }
    return out;
}

Json token_bytes_json(std::string_view bytes) {
    Json out = Json::array();
    for (const char byte : bytes) { out.push_back(static_cast<unsigned char>(byte)); }
    return out;
}

Json choice_logprobs_json(ChatLogprobs logprobs) {
    return Json{{"content", token_logprobs_json(logprobs.content)},
                {"reasoning_content", token_logprobs_json(logprobs.reasoning)},
                {"refusal", nullptr}};
}

void reject_unsupported_features(const Json& body) {
    for (const char* key : {"functions", "function_call"}) {
        if (body.contains(key) && !body.at(key).is_null()) {
            ApiError error;
            error.message = std::string(key) + " is not supported yet";
            error.param   = key;
            error.code    = "tools_not_supported";
            throw ApiException(std::move(error));
        }
    }
}

Json base_chunk(const std::string& id, const std::string& model, std::int64_t created) {
    return Json{
        {"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model}};
}

Json tool_calls_json(const std::vector<ToolCall>& tool_calls, bool include_index) {
    Json out = Json::array();
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
        const ToolCall& call = tool_calls[i];
        Json item = {{"id", call.id},
                     {"type", "function"},
                     {"function", Json{{"name", call.name}, {"arguments", call.arguments_json}}}};
        if (include_index) { item["index"] = static_cast<int>(i); }
        out.push_back(std::move(item));
    }
    return out;
}

std::string sse_event(const Json& payload) { return "data: " + payload.dump() + "\n\n"; }

void append_json_string(std::string& out, std::string_view text) {
    for (const unsigned char c : text) {
        switch (c) {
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
            if (c < 0x20U) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
}

std::string make_delta_chunk(const std::string& id, const std::string& model, std::int64_t created,
                             std::string_view delta_key, const std::string& delta_text,
                             bool include_usage,
                             std::optional<std::span<const TokenLogprobEntry>> logprobs) {
    if (logprobs) {
        Json reported       = {{"content", nullptr}, {"refusal", nullptr}};
        reported[delta_key] = token_logprobs_json(*logprobs);
        Json payload        = base_chunk(id, model, created);
        payload["choices"]  = Json::array({Json{{"index", 0},
                                                {"delta", Json{{delta_key, delta_text}}},
                                                {"logprobs", std::move(reported)},
                                                {"finish_reason", nullptr}}});
        if (include_usage) { payload["usage"] = nullptr; }
        return sse_event(payload);
    }
    std::string out;
    out.reserve(128 + id.size() + model.size() + delta_text.size() * 2);
    out += "data: {\"id\":\"";
    append_json_string(out, id);
    out += "\",\"object\":\"chat.completion.chunk\",\"created\":";
    out += std::to_string(created);
    out += ",\"model\":\"";
    append_json_string(out, model);
    out += "\",\"choices\":[{\"index\":0,\"delta\":{\"";
    out += delta_key;
    out += "\":\"";
    append_json_string(out, delta_text);
    out += "\"},\"finish_reason\":null}]";
    if (include_usage) { out += ",\"usage\":null"; }
    out += "}\n\n";
    return out;
}

double json_decimal3(double value) { return std::round(value * 1000.0) / 1000.0; }

const char* prefix_reuse_source_name(ninfer::PrefixReuseSource source) {
    switch (source) {
    case ninfer::PrefixReuseSource::None:
        return "none";
    case ninfer::PrefixReuseSource::VramResident:
        return "vram_resident";
    case ninfer::PrefixReuseSource::HostRam:
        return "host_ram";
    case ninfer::PrefixReuseSource::HostDisk:
        return "host_disk";
    }
    return "unknown";
}

const char* prefix_reuse_path_name(ninfer::PrefixReusePath path) {
    switch (path) {
    case ninfer::PrefixReusePath::FullReset:
        return "full_reset";
    case ninfer::PrefixReusePath::AppendAtFrontier:
        return "append_frontier";
    case ninfer::PrefixReusePath::RestoreTurnCheckpoint:
        return "restore_turn_checkpoint";
    case ninfer::PrefixReusePath::RestoreResponseCheckpoint:
        return "restore_response_checkpoint";
    case ninfer::PrefixReusePath::RestoreContextCheckpoint:
        return "restore_context_checkpoint";
    case ninfer::PrefixReusePath::RestoreTurnRollback:
        return "restore_turn_rollback";
    }
    return "unknown";
}

Json usage_to_json(const CompletionUsage& usage, const CompletionTimings* timings) {
    Json out = {{"prompt_tokens", usage.prompt_tokens},
                {"completion_tokens", usage.completion_tokens},
                {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};
    if (usage.reasoning_limit.budget_tokens != 0) {
        out["ninfer"]["reasoning_limit"] = reasoning_limit_json(usage.reasoning_limit);
    }
    if (timings == nullptr) { return out; }

    // Downstream proxies normalize OpenAI usage (e.g. LiteLLM drops unknown top-level
    // usage keys) but forward the standard details sub-objects, so every stat lives
    // exactly once, here:
    //  - prompt_tokens_details: the OpenAI-standard `cached_tokens` plus engine stats
    //    under the `ninfer` vendor namespace (ttft_ms, prefill/decode rates, reuse source,
    //    prefix_reuse_path, context_checkpoint restored/captured head frontiers, KV RAM tier).
    //  - completion_tokens_details: OpenAI-standard keys only, so they survive proxy
    //    normalization (reasoning + speculative-decoding token breakdowns).
    Json ptd    = {{"cached_tokens", timings->prompt_reused_n}};
    Json ninfer = {
        {"reuse_source", prefix_reuse_source_name(timings->prefix_reuse_source)},
        {"prefix_reuse_path", prefix_reuse_path_name(timings->prefix_reuse_path)},
        {"context_checkpoint",
         {{"restored_tokens", static_cast<int>(timings->restored_context_checkpoint_tokens)},
          {"captured_tokens", static_cast<int>(timings->captured_context_checkpoint_tokens)}}},
        {"ttft_ms", json_decimal3(timings->ttft_ms)},
        {"prefill",
         {{"tokens", prefill_eval_tokens(timings->prompt_n, timings->prompt_reused_n)},
          {"ms", json_decimal3(timings->prompt_ms)},
          {"tok_s", json_decimal3(timings->prompt_per_second)},
          {"ms_per_token", json_decimal3(timings->prompt_per_token_ms)},
          {"tail_tok_s", json_decimal3(timings->prefill_tail_tok_s)},
          {"tail_window_s", json_decimal3(timings->prefill_tail_window_s)}}},
        {"decode",
         {{"tokens", timings->predicted_n},
          {"ms", json_decimal3(timings->predicted_ms)},
          {"tok_s", json_decimal3(timings->predicted_per_second)},
          {"ms_per_token", json_decimal3(timings->predicted_per_token_ms)}}}};
    const auto& recovery = timings->recovery;
    auto recovery_json   = recovery_outcome_json(recovery);
    if (!recovery_json.is_null() || recovery.discarded_tool_calls != 0 ||
        recovery.discarded_reasoning_tokens != 0 || recovery.discarded_content_tokens != 0 ||
        recovery.framing_repairs != 0) {
        recovery_json.update(
            Json{{"attempts", recovery.attempts},
                 {"discarded_tool_calls", recovery.discarded_tool_calls},
                 {"discarded_reasoning_tokens", recovery.discarded_reasoning_tokens},
                 {"framing_repairs", recovery.framing_repairs},
                 {"discarded_content_tokens", recovery.discarded_content_tokens},
                 {"tool_free_retry", recovery.tool_free_retry},
                 {"prefill_tokens", recovery.prefill_tokens},
                 {"prefill_samples", recovery.prefill_samples},
                 {"prepare_ms", json_decimal3(recovery.prepare_seconds * 1000.0)},
                 {"prefill_ms", json_decimal3(recovery.prefill_seconds * 1000.0)}});
        ninfer["recovery"] = std::move(recovery_json);
    }
    if (timings->kv_ram_save_ms != 0.0 || timings->kv_ram_load_ms != 0.0) {
        ninfer["kv_ram"] = {{"save_ms", json_decimal3(timings->kv_ram_save_ms)},
                            {"load_ms", json_decimal3(timings->kv_ram_load_ms)}};
    }
    if (timings->kv_disk_save_ms != 0.0 || timings->kv_disk_load_ms != 0.0 ||
        timings->kv_disk_h2d_ms != 0.0) {
        ninfer["kv_disk"] = {{"save_ms", json_decimal3(timings->kv_disk_save_ms)},
                             {"load_ms", json_decimal3(timings->kv_disk_load_ms)},
                             {"h2d_ms", json_decimal3(timings->kv_disk_h2d_ms)}};
    }
    ptd["ninfer"]                = std::move(ninfer);
    out["prompt_tokens_details"] = std::move(ptd);

    Json ctd = {{"reasoning_tokens", timings->reasoning_tokens}};
    if (timings->draft_n > 0) {
        ctd["accepted_prediction_tokens"] = timings->draft_n_accepted;
        ctd["rejected_prediction_tokens"] =
            std::max(0, timings->draft_n - timings->draft_n_accepted);
    }
    out["completion_tokens_details"] = std::move(ctd);
    return out;
}

} // namespace

std::optional<ninfer::OutputConstraint> parse_output_format(const Json& format, bool nested_schema,
                                                            std::string_view param) {
    const auto invalid = [&](const std::string& message) {
        bad_request(message, std::string(param), "invalid_output_constraint");
    };
    if (!format.is_object() || !format.contains("type") || !format.at("type").is_string()) {
        invalid("output format requires a string type");
    }
    const auto type = format.at("type").get<std::string>();
    if (type == "text" || type == "json_object") {
        if (format.size() != 1) { invalid("output format only accepts type for " + type); }
        if (type == "text") { return std::nullopt; }
        return ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonObject, {}};
    }
    if (type != "json_schema") { invalid("unsupported output format type: " + type); }
    if (nested_schema && (!format.contains("json_schema") ||
                          !format.at("json_schema").is_object() || format.size() != 2)) {
        invalid("json_schema output format requires a json_schema object");
    }
    const Json& schema = nested_schema ? format.at("json_schema") : format;
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        if (it.key() != "name" && it.key() != "schema" && it.key() != "strict" &&
            it.key() != "description" && !(it.key() == "type" && !nested_schema)) {
            invalid("unsupported json_schema option: " + it.key());
        }
    }
    if (!schema.contains("name") || !schema.at("name").is_string()) {
        invalid("json_schema requires a name");
    }
    const auto name = schema.at("name").get<std::string>();
    if (name.empty() || name.size() > 64 ||
        !std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                   c == '_' || c == '-';
        })) {
        invalid("json_schema name must contain 1 to 64 letters, digits, underscores or hyphens");
    }
    if (schema.contains("strict") && !schema.at("strict").is_null() &&
        !schema.at("strict").is_boolean()) {
        invalid("json_schema strict must be a boolean or null");
    }
    if (schema.contains("description") && !schema.at("description").is_string()) {
        invalid("json_schema description must be a string");
    }
    if (!schema.contains("schema") ||
        (!schema.at("schema").is_object() && !schema.at("schema").is_boolean())) {
        invalid("json_schema requires an object or boolean schema");
    }
    return ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema,
                                    schema.at("schema").dump()};
}

CompletionTimings make_completion_timings(int prompt_tokens, int completion_tokens,
                                          double prefill_seconds, double decode_seconds,
                                          int draft_n, int draft_n_accepted,
                                          double prefill_tail_tok_s, double prefill_tail_window_s,
                                          int prompt_reused,
                                          const ninfer::GenerationRecoveryStats& recovery) {
    CompletionTimings out;
    out.recovery        = recovery;
    out.prompt_n        = prompt_tokens;
    out.prompt_reused_n = std::max(0, std::min(prompt_reused, prompt_tokens));
    out.prompt_ms       = prefill_seconds * 1000.0;
    // Prefill rates cover the computed (non-reused) suffix only: a cached prefix is
    // not re-prefilled, so counting it would inflate the rate by the reuse ratio.
    const int computed_prompt_tokens = prefill_eval_tokens(prompt_tokens, out.prompt_reused_n);
    out.prompt_per_token_ms =
        computed_prompt_tokens > 0 ? out.prompt_ms / computed_prompt_tokens : 0.0;
    out.prompt_per_second     = prefill_seconds > 0.0 && computed_prompt_tokens > 0
                                    ? static_cast<double>(computed_prompt_tokens) / prefill_seconds
                                    : 0.0;
    out.prefill_tail_tok_s    = prefill_tail_tok_s;
    out.prefill_tail_window_s = prefill_tail_window_s;
    // First completion token is sampled during prefill; decode.ms is later rounds only.
    const int decode_tokens = decode_eval_tokens(completion_tokens, recovery.prefill_samples);
    out.predicted_n         = decode_tokens;
    out.predicted_ms        = decode_seconds * 1000.0;
    out.predicted_per_token_ms =
        decode_tokens > 0 ? out.predicted_ms / static_cast<double>(decode_tokens) : 0.0;
    out.predicted_per_second = decode_seconds > 0.0 && decode_tokens > 0
                                   ? static_cast<double>(decode_tokens) / decode_seconds
                                   : 0.0;
    out.draft_n              = draft_n;
    out.draft_n_accepted     = draft_n_accepted;
    return out;
}

std::optional<bool> parse_openai_preserve_thinking(const Json& body) {
    std::optional<bool> top_level;
    if (body.contains("preserve_thinking") && !body.at("preserve_thinking").is_null()) {
        if (!body.at("preserve_thinking").is_boolean()) {
            bad_request("preserve_thinking must be a boolean or null", "preserve_thinking");
        }
        top_level = body.at("preserve_thinking").get<bool>();
    }

    std::optional<bool> template_value;
    if (body.contains("chat_template_kwargs")) {
        const Json& kwargs = body.at("chat_template_kwargs");
        if (!kwargs.is_object()) {
            bad_request("chat_template_kwargs must be an object", "chat_template_kwargs");
        }
        for (auto it = kwargs.begin(); it != kwargs.end(); ++it) {
            // LiteLLM / Open WebUI commonly nest enable_thinking here (llama.cpp style).
            // NInfer's native field is top-level enable_thinking; both are accepted.
            if (it.key() != "preserve_thinking" && it.key() != "enable_thinking" &&
                !it.value().is_null()) {
                bad_request("chat_template_kwargs." + it.key() + " is not supported",
                            "chat_template_kwargs", "chat_template_option_not_supported");
            }
        }
        if (kwargs.contains("preserve_thinking") && !kwargs.at("preserve_thinking").is_null()) {
            if (!kwargs.at("preserve_thinking").is_boolean()) {
                bad_request("chat_template_kwargs.preserve_thinking must be a boolean or null",
                            "chat_template_kwargs");
            }
            template_value = kwargs.at("preserve_thinking").get<bool>();
        }
    }

    if (top_level && template_value && *top_level != *template_value) {
        bad_request("conflicting preserve_thinking values", "preserve_thinking",
                    "conflicting_template_option");
    }
    return template_value ? template_value : top_level;
}

std::optional<bool> parse_openai_enable_thinking(const Json& body) {
    std::optional<bool> top_level;
    if (body.contains("enable_thinking") && !body.at("enable_thinking").is_null()) {
        if (!body.at("enable_thinking").is_boolean()) {
            bad_request("enable_thinking must be a boolean or null", "enable_thinking");
        }
        top_level = body.at("enable_thinking").get<bool>();
    }

    std::optional<bool> template_value;
    if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
        const Json& kwargs = body.at("chat_template_kwargs");
        if (kwargs.contains("enable_thinking") && !kwargs.at("enable_thinking").is_null()) {
            if (!kwargs.at("enable_thinking").is_boolean()) {
                bad_request("chat_template_kwargs.enable_thinking must be a boolean or null",
                            "chat_template_kwargs");
            }
            template_value = kwargs.at("enable_thinking").get<bool>();
        }
    }

    if (top_level && template_value && *top_level != *template_value) {
        bad_request("conflicting enable_thinking values", "enable_thinking",
                    "conflicting_template_option");
    }
    return template_value ? template_value : top_level;
}

void parse_openai_reasoning_effort(const Json& body, GenerationRequest& out) {
    if (!body.contains("reasoning_effort") || body.at("reasoning_effort").is_null()) { return; }
    if (!body.at("reasoning_effort").is_string()) {
        bad_request("reasoning_effort must be a string or null", "reasoning_effort");
    }
    const std::string value = body.at("reasoning_effort").get<std::string>();
    const std::optional<RequestedReasoningEffort> effort = parse_requested_reasoning_effort(value);
    if (!effort) {
        bad_request("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or "
                    "max",
                    "reasoning_effort");
    }
    out.reasoning_effort       = effort;
    out.reasoning_effort_param = "reasoning_effort";
}

void apply_openai_thinking(const Json& body, GenerationRequest& out) {
    if (!body.contains("thinking")) { return; }
    const Json& thinking = body.at("thinking");
    if (!thinking.is_object()) {
        bad_request("thinking must be an object", "thinking", "invalid_thinking");
    }
    if (!thinking.contains("type") || !thinking.at("type").is_string()) {
        bad_request("thinking.type must be a string", "thinking.type", "invalid_thinking");
    }
    const auto& type = thinking.at("type").get_ref<const std::string&>();
    if (type != "enabled" && type != "disabled") {
        bad_request("thinking.type must be 'enabled' or 'disabled'", "thinking.type",
                    "invalid_thinking");
    }

    // SDK passthroughs can include other keys; only type controls OpenAI thinking.
    // Explicit effort supersedes the DeepSeek toggle, not the native enable_thinking option.
    if (out.reasoning_effort) { return; }
    const bool enabled = type == "enabled";
    if (out.enable_thinking && *out.enable_thinking != enabled) {
        bad_request("thinking.type conflicts with enable_thinking", "thinking.type",
                    "conflicting_template_option");
    }
    if (enabled) {
        out.enable_thinking = true;
    } else {
        out.reasoning_effort       = RequestedReasoningEffort::None;
        out.reasoning_effort_param = "thinking.type";
    }
}

std::optional<std::uint32_t> parse_thinking_token_budget(const Json& value,
                                                         std::string_view param) {
    if (value.is_null()) { return std::nullopt; }
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() ? value.get<std::uint64_t>() == 0
                                    : value.get<std::int64_t>() <= 0)) {
        bad_request("thinking token budget must be a positive integer or null", std::string(param));
    }
    const auto budget = value.get<std::uint64_t>();
    if (budget > std::numeric_limits<std::uint32_t>::max()) {
        bad_request("thinking token budget exceeds uint32 range", std::string(param));
    }
    return static_cast<std::uint32_t>(budget);
}

Json recovery_outcome_json(const ninfer::GenerationRecoveryStats& recovery) {
    const auto outcome = [&]() -> std::string_view {
        switch (recovery.outcome) {
        case RecoveryOutcome::None:
            return {};
        case RecoveryOutcome::Nudged:
            return "nudged";
        case RecoveryOutcome::AffirmedRepeat:
            return "affirmed_repeat";
        case RecoveryOutcome::ToolFreeAnswer:
            return "tool_free_answer";
        case RecoveryOutcome::ForcedToolCall:
            return "forced_tool_call";
        case RecoveryOutcome::Retried:
            return "retried";
        case RecoveryOutcome::Exhausted:
            return "exhausted";
        }
        throw std::logic_error("invalid recovery outcome");
    }();
    if (outcome.empty() && !recovery.forced_tool_call && recovery.loop_cuts() == 0) {
        return nullptr;
    }
    auto result = Json::object();
    if (!outcome.empty()) {
        result = Json{{"outcome", outcome},
                      {"cause", recovery.cause},
                      {"period", recovery.period},
                      {"count", recovery.count},
                      {"attempts", recovery.attempts},
                      {"discarded_output_tokens", recovery.discarded_output_tokens}};
    }
    if (recovery.forced_tool_call) { result["forced_tool_call"] = true; }
    if (recovery.loop_cuts() != 0) {
        result["discarded_output_tokens"] = recovery.discarded_output_tokens;
        result["loops"] = Json{{"reasoning_cuts", recovery.reasoning_loop_cuts},
                               {"reasoning_closes", recovery.reasoning_loop_closes},
                               {"tool_redraws", recovery.tool_loop_redraws}};
    }
    return result;
}

Json reasoning_limit_json(const ninfer::ReasoningLimitStats& stats) {
    Json forced = Json::array();
    for (const auto& token : stats.forced_tokens) {
        forced.push_back({{"generated_token_index", token.generated_token_index},
                          {"token", token.token},
                          {"policy_forced", true},
                          {"target_logprob",
                           token.target_logprob ? Json(*token.target_logprob) : Json(nullptr)}});
    }
    return Json{
        {"budget_tokens", stats.budget_tokens == 0 ? Json(nullptr) : Json(stats.budget_tokens)},
        {"used_tokens", stats.used_tokens},
        {"total_used_tokens", stats.total_used_tokens()},
        {"forced_closes", stats.forced_closes},
        {"budget_retries", stats.retries},
        {"limit_reached", stats.limit_reached},
        {"forced_tokens", std::move(forced)}};
}

void apply_ninfer_object(const Json& ninfer, GenerationRequest& out) {
    if (!ninfer.is_object()) { bad_request("ninfer must be an object", "ninfer"); }
    for (auto it = ninfer.begin(); it != ninfer.end(); ++it) {
        if (it.key() != "capture_context_checkpoint" && it.key() != "cache_write" &&
            it.key() != "thinking_token_budget") {
            bad_request("ninfer." + it.key() + " is not supported", "ninfer",
                        "ninfer_option_not_supported");
        }
    }
    for (const char* key : {"cache_write", "capture_context_checkpoint"}) {
        if (ninfer.contains(key) && !ninfer.at(key).is_boolean()) {
            bad_request(std::string("ninfer.") + key + " must be a boolean", "ninfer");
        }
    }
    if (ninfer.contains("thinking_token_budget")) {
        out.thinking_token_budget_specified = true;
        out.thinking_token_budget_param     = "ninfer.thinking_token_budget";
        out.thinking_token_budget = parse_thinking_token_budget(ninfer.at("thinking_token_budget"),
                                                                out.thinking_token_budget_param);
    }
    out.cache_write                = ninfer.value("cache_write", true);
    out.capture_context_checkpoint = ninfer.value("capture_context_checkpoint", false);
    if (!out.cache_write && out.capture_context_checkpoint) {
        bad_request("capture_context_checkpoint=true requires cache_write=true because it creates "
                    "a retained context checkpoint.",
                    "ninfer.capture_context_checkpoint", "cache_write_conflict");
    }
}

GenerationRequest parse_chat_completion_request(const Json& body, const RequestLimits& limits) {
    require_object(body);
    reject_unsupported_features(body);

    GenerationRequest out;
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    out.model = body.at("model").get<std::string>();

    parse_tools(body, out);
    parse_tool_choice(body, out);
    if (body.contains("response_format") && !body.at("response_format").is_null()) {
        out.output_constraint =
            parse_output_format(body.at("response_format"), true, "response_format");
    }
    if (body.contains("structured_outputs") && !body.at("structured_outputs").is_null()) {
        const auto& structured = body.at("structured_outputs");
        if (out.output_constraint) {
            bad_request("structured_outputs conflicts with response_format", "structured_outputs",
                        "invalid_output_constraint");
        }
        if (!structured.is_object() || structured.size() != 1 || !structured.contains("grammar") ||
            !structured.at("grammar").is_string() ||
            structured.at("grammar").get<std::string>().empty()) {
            bad_request("structured_outputs requires one nonempty EBNF grammar string",
                        "structured_outputs", "invalid_output_constraint");
        }
        out.output_constraint = ninfer::OutputConstraint{
            ninfer::OutputConstraintKind::Grammar, structured.at("grammar").get<std::string>()};
        out.output_constraint_param = "structured_outputs";
    }
    if (out.output_constraint && !out.tools.empty()) {
        bad_request("output constraints cannot be combined with tools", out.output_constraint_param,
                    "invalid_output_constraint");
    }
    parse_messages(body, out);
    parse_stop(body, out);
    parse_sampling(body, out);
    parse_logprobs(body, out);

    out.stream = get_bool(body, "stream", false);
    if (body.contains("stream_options") && body.at("stream_options").is_object()) {
        out.include_usage = get_bool(body.at("stream_options"), "include_usage", false);
    }
    if (const std::optional<bool> enable_thinking = parse_openai_enable_thinking(body)) {
        out.enable_thinking = enable_thinking;
    }
    if (body.contains("thinking_token_budget")) {
        out.thinking_token_budget_specified = true;
        out.thinking_token_budget =
            parse_thinking_token_budget(body.at("thinking_token_budget"), "thinking_token_budget");
    }
    parse_openai_reasoning_effort(body, out);
    apply_openai_thinking(body, out);
    out.preserve_thinking = parse_openai_preserve_thinking(body);
    if (body.contains("ninfer")) {
        if (body.at("ninfer").is_object() && body.at("ninfer").contains("thinking_token_budget")) {
            bad_request("Chat uses top-level thinking_token_budget",
                        "ninfer.thinking_token_budget");
        }
        apply_ninfer_object(body.at("ninfer"), out);
    }

    std::optional<int> max_tokens = get_int(body, "max_completion_tokens");
    if (!max_tokens) { max_tokens = get_int(body, "max_tokens"); }
    if (max_tokens) {
        if (*max_tokens <= 0) { bad_request("max_tokens must be positive", "max_tokens"); }
        out.max_tokens     = *max_tokens;
        out.max_tokens_set = true;
    } else {
        out.max_tokens     = limits.default_max_tokens;
        out.max_tokens_set = false;
    }
    return out;
}

Json token_logprobs_json(std::span<const TokenLogprobEntry> entries) {
    Json out = Json::array();
    for (const TokenLogprobEntry& entry : entries) {
        Json alternatives = Json::array();
        for (const TokenLogprobAlternative& alternative : entry.top) {
            alternatives.push_back(Json{{"token", utf8_lossy(alternative.bytes)},
                                        {"logprob", alternative.logprob},
                                        {"bytes", token_bytes_json(alternative.bytes)}});
        }
        out.push_back(Json{{"token", utf8_lossy(entry.bytes)},
                           {"logprob", entry.logprob},
                           {"bytes", token_bytes_json(entry.bytes)},
                           {"top_logprobs", std::move(alternatives)}});
    }
    return out;
}

std::string make_chat_completion_response(const std::string& id, const std::string& model,
                                          std::int64_t created, const std::string& content,
                                          const std::string& reasoning, const char* finish_reason,
                                          const CompletionUsage& usage,
                                          const CompletionTimings* timings,
                                          std::optional<ChatLogprobs> logprobs) {
    Json message = {{"role", "assistant"}, {"content", content}};
    if (!reasoning.empty()) { message["reasoning_content"] = reasoning; }
    Json choice = {{"index", 0}, {"message", std::move(message)}, {"finish_reason", finish_reason}};
    if (logprobs) { choice["logprobs"] = choice_logprobs_json(*logprobs); }
    Json payload = {{"id", id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", model},
                    {"choices", Json::array({std::move(choice)})},
                    {"usage", usage_to_json(usage, timings)}};
    return payload.dump();
}

std::string make_chat_completion_tool_response(const std::string& id, const std::string& model,
                                               std::int64_t created, const std::string& content,
                                               const std::string& reasoning,
                                               const std::vector<ToolCall>& tool_calls,
                                               const CompletionUsage& usage,
                                               const CompletionTimings* timings,
                                               std::optional<ChatLogprobs> logprobs) {
    Json message = {{"role", "assistant"},
                    {"content", content.empty() ? Json(nullptr) : Json(content)},
                    {"tool_calls", tool_calls_json(tool_calls, false)}};
    if (!reasoning.empty()) { message["reasoning_content"] = reasoning; }
    Json choice = {{"index", 0}, {"message", std::move(message)}, {"finish_reason", "tool_calls"}};
    if (logprobs) { choice["logprobs"] = choice_logprobs_json(*logprobs); }
    Json payload = {{"id", id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", model},
                    {"choices", Json::array({std::move(choice)})},
                    {"usage", usage_to_json(usage, timings)}};
    return payload.dump();
}

std::string make_chat_chunk_role(const std::string& id, const std::string& model,
                                 std::int64_t created, bool include_usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"delta", Json{{"role", "assistant"}, {"content", ""}}},
                                           {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_reasoning(const std::string& id, const std::string& model,
                                      std::int64_t created, const std::string& delta_text,
                                      bool include_usage,
                                      std::optional<std::span<const TokenLogprobEntry>> logprobs) {
    return make_delta_chunk(id, model, created, "reasoning_content", delta_text, include_usage,
                            logprobs);
}

std::string make_chat_chunk_content(const std::string& id, const std::string& model,
                                    std::int64_t created, const std::string& delta_text,
                                    bool include_usage,
                                    std::optional<std::span<const TokenLogprobEntry>> logprobs) {
    return make_delta_chunk(id, model, created, "content", delta_text, include_usage, logprobs);
}

std::string make_chat_chunk_tool_calls(const std::string& id, const std::string& model,
                                       std::int64_t created,
                                       const std::vector<ToolCall>& tool_calls,
                                       bool include_usage) {
    Json payload = base_chunk(id, model, created);
    payload["choices"] =
        Json::array({Json{{"index", 0},
                          {"delta", Json{{"tool_calls", tool_calls_json(tool_calls, true)}}},
                          {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_final(const std::string& id, const std::string& model,
                                  std::int64_t created, const char* finish_reason,
                                  bool include_usage, const CompletionTimings* timings,
                                  const CompletionUsage* usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array(
        {Json{{"index", 0}, {"delta", Json::object()}, {"finish_reason", finish_reason}}});
    // Prefer attaching real usage on the finish chunk. LiteLLM strips mid-stream
    // usage from the wire but keeps it on the in-memory chunk list, then rebuilds
    // the final usage object from those stored chunks.
    if (usage != nullptr) {
        payload["usage"] = usage_to_json(*usage, timings);
    } else if (include_usage) {
        payload["usage"] = nullptr;
    }
    return sse_event(payload);
}

std::string make_chat_chunk_usage(const std::string& id, const std::string& model,
                                  std::int64_t created, const CompletionUsage& usage,
                                  const CompletionTimings* timings) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array();
    payload["usage"]   = usage_to_json(usage, timings);
    return sse_event(payload);
}

std::string sse_keepalive() { return ": keepalive\n\n"; }

std::string sse_done() { return "data: [DONE]\n\n"; }

std::string make_models_list(const std::string& model_id, std::int64_t created) {
    const Json payload = {{"object", "list"},
                          {"data", Json::array({Json{{"id", model_id},
                                                     {"object", "model"},
                                                     {"created", created},
                                                     {"owned_by", "ninfer"}}})}};
    return payload.dump();
}

std::string make_model_object(const std::string& model_id, std::int64_t created) {
    const Json payload = {
        {"id", model_id}, {"object", "model"}, {"created", created}, {"owned_by", "ninfer"}};
    return payload.dump();
}

std::string make_error_body(const ApiError& error) {
    Json err     = {{"message", error.message}, {"type", error.type}};
    err["param"] = error.param.empty() ? Json(nullptr) : Json(error.param);
    err["code"]  = error.code.empty() ? Json(nullptr) : Json(error.code);
    if (error.reasoning_limit.budget_tokens != 0) {
        err["ninfer"]["reasoning_limit"] = reasoning_limit_json(error.reasoning_limit);
    }
    if (auto recovery = recovery_outcome_json(error.recovery); !recovery.is_null()) {
        err["ninfer"]["recovery"] = std::move(recovery);
    }
    return Json{{"error", err}}.dump();
}

std::string new_chat_completion_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "%016llx", static_cast<unsigned long long>(dist(rng)));
    return "chatcmpl-" + std::string(buf.data());
}

std::int64_t unix_time_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace ninfer::serve
