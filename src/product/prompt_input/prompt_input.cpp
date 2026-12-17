#include "product/prompt_input/prompt_input.h"

#include "artifact/reader.h"
#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"
#include "product/media_acquire/acquire.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::product {
namespace {

using Json = nlohmann::ordered_json;

ChatRole parse_chat_role(std::string_view role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    throw std::invalid_argument("unsupported chat role: " + std::string(role));
}

std::string media_value(const Json& part, MediaKind kind) {
    const char* direct = kind == MediaKind::Image ? "image" : "video";
    const char* url    = kind == MediaKind::Image ? "image_url" : "video_url";
    if (part.contains(direct) && part.at(direct).is_string()) {
        return part.at(direct).get<std::string>();
    }
    if (part.contains(url)) {
        const Json& value = part.at(url);
        if (value.is_string()) { return value.get<std::string>(); }
        if (value.is_object() && value.contains("url") && value.at("url").is_string()) {
            return value.at("url").get<std::string>();
        }
    }
    return {};
}

std::string data_media_type(std::string_view value) {
    if (!value.starts_with("data:")) { return {}; }
    const std::size_t separator = value.find(';', 5);
    const std::size_t comma     = value.find(',', 5);
    const std::size_t end       = separator == std::string_view::npos ? comma : separator;
    if (end == std::string_view::npos || end == 5) { return {}; }
    return std::string(value.substr(5, end - 5));
}

OwnedMedia acquire_media(const Json& part, MediaKind kind, std::size_t message_index,
                         std::size_t part_index) {
    std::string value = media_value(part, kind);
    std::string media_type;
    if (part.contains("media_type") && part.at("media_type").is_string()) {
        media_type = part.at("media_type").get<std::string>();
    }
    if (value.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) + " content part " +
                                    std::to_string(part_index) + " has no media source");
    }

    media_acquire::Source source;
    source.media_type = media_type;
    if (value.starts_with("http://") || value.starts_with("https://")) {
        source.kind = media_acquire::SourceKind::Url;
    } else if (value.starts_with("data:")) {
        source.kind = media_acquire::SourceKind::Data;
        if (media_type.empty()) { media_type = data_media_type(value); }
    } else {
        source.kind = media_acquire::SourceKind::Path;
        if (value.starts_with("file://")) { value.erase(0, 7); }
    }
    source.value = value;

    media_acquire::Policy policy;
    // Local product inputs include loopback URLs just as naturally as filesystem paths.
    policy.allow_private_network    = true;
    std::vector<std::uint8_t> bytes = media_acquire::acquire_bytes(source, policy);

    OwnedMedia result;
    result.kind       = kind;
    result.media_type = std::move(media_type);
    result.source_name =
        source.kind == media_acquire::SourceKind::Data ? "inline data URI" : source.value;
    result.bytes = std::move(bytes);
    return result;
}

std::vector<MessagePart> parse_content(const Json& content, std::size_t message_index,
                                       bool vision_enabled, MessageJsonProfile profile) {
    if (content.is_null()) { return {}; }
    if (content.is_string()) {
        MessagePart part;
        part.text = content.get<std::string>();
        return {std::move(part)};
    }
    if (!content.is_array() || content.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) +
                                    " content must be a string or non-empty array");
    }

    std::vector<MessagePart> result;
    result.reserve(content.size());
    for (std::size_t i = 0; i < content.size(); ++i) {
        const Json& item = content.at(i);
        if (!item.is_object()) {
            throw std::invalid_argument("message " + std::to_string(message_index) +
                                        " content parts must be objects");
        }
        const std::string type = item.value("type", "");
        MessagePart part;
        if (type == "text" || item.contains("text")) {
            const auto text = item.find("text");
            if (text != item.end() && text->is_string()) {
                part.text = text->get<std::string>();
            } else if (profile != MessageJsonProfile::DeepSeek1214 || text != item.end()) {
                throw std::invalid_argument("text content part must contain string text");
            }
        } else if (type == "image" || type == "image_url" || item.contains("image") ||
                   item.contains("image_url")) {
            if (!vision_enabled) {
                throw std::invalid_argument("Vision is disabled for this Engine");
            }
            part.kind  = MessagePartKind::Media;
            part.media = acquire_media(item, MediaKind::Image, message_index, i);
        } else if (type == "video" || type == "video_url" || item.contains("video") ||
                   item.contains("video_url")) {
            if (!vision_enabled) {
                throw std::invalid_argument("Vision is disabled for this Engine");
            }
            part.kind  = MessagePartKind::Media;
            part.media = acquire_media(item, MediaKind::Video, message_index, i);
        } else {
            throw std::invalid_argument("message " + std::to_string(message_index) +
                                        " has unsupported content part type: " + type);
        }
        result.push_back(std::move(part));
    }
    return result;
}

std::vector<ToolCall> parse_tool_calls(const Json& value, std::size_t message_index) {
    if (!value.is_array() || value.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) +
                                    " tool_calls must be a non-empty array");
    }
    std::vector<ToolCall> result;
    result.reserve(value.size());
    for (const Json& item : value) {
        if (!item.is_object()) { throw std::invalid_argument("tool call must be an object"); }
        const Json& function = item.contains("function") ? item.at("function") : item;
        if (!function.is_object() || !function.contains("name") ||
            !function.at("name").is_string() || !function.contains("arguments")) {
            throw std::invalid_argument("tool call must contain name and arguments");
        }
        ToolCall call;
        if (item.contains("id") && item.at("id").is_string()) {
            call.id = item.at("id").get<std::string>();
        }
        call.name             = function.at("name").get<std::string>();
        const Json& arguments = function.at("arguments");
        if (arguments.is_object()) {
            call.arguments_json = arguments.dump();
        } else if (arguments.is_string()) {
            call.arguments_json = arguments.get<std::string>();
            const Json parsed   = Json::parse(call.arguments_json, nullptr, false);
            if (parsed.is_discarded() || !parsed.is_object()) {
                throw std::invalid_argument("tool call arguments string must contain an object");
            }
        } else {
            throw std::invalid_argument("tool call arguments must be an object or JSON string");
        }
        result.push_back(std::move(call));
    }
    return result;
}

ChatMessage parse_message(const Json& item, std::size_t index, bool vision_enabled,
                          MessageJsonProfile profile) {
    const bool native_blocks = profile == MessageJsonProfile::DeepSeek1214;
    if (!item.is_object() || !item.contains("role") ||
        (!item.contains("content") && !(native_blocks && item.contains("content_blocks")))) {
        throw std::invalid_argument("message " + std::to_string(index) +
                                    (native_blocks
                                         ? " must contain role and content or content_blocks"
                                         : " must be an object containing role and content"));
    }
    for (auto field = item.begin(); field != item.end(); ++field) {
        if (field.key() != "role" && field.key() != "content" &&
            !(native_blocks && field.key() == "content_blocks") &&
            field.key() != "reasoning_content" && field.key() != "tool_calls" &&
            field.key() != "tool_call_id") {
            throw std::invalid_argument("message " + std::to_string(index) +
                                        " contains unsupported field: " + field.key());
        }
    }
    if (!item.at("role").is_string()) {
        throw std::invalid_argument("message " + std::to_string(index) + " role must be a string");
    }

    ChatMessage message;
    message.role         = parse_chat_role(item.at("role").get_ref<const std::string&>());
    const auto content   = item.find("content");
    const Json* selected = content == item.end() ? nullptr : &*content;
    if (native_blocks) {
        // The native encoder checks both sources for image placeholders before rendering.
        const auto reject_image_placeholder = [](const Json& text) {
            if (text.is_string() && text.get_ref<const std::string&>().find(
                                        "<｜deepseek_image｜>") != std::string::npos) {
                throw std::invalid_argument(
                    "DeepSeek chat text cannot contain an image placeholder");
            }
        };
        if (selected != nullptr) { reject_image_placeholder(*selected); }
        const auto blocks = item.find("content_blocks");
        if (blocks != item.end() && !blocks->is_null()) {
            if (!blocks->is_array()) {
                throw std::invalid_argument("content_blocks must be an array");
            }
            for (const auto& block : *blocks) {
                if (!block.is_object()) { continue; }
                const auto text = block.find("text");
                if (text != block.end()) { reject_image_placeholder(*text); }
            }
            const bool has_string = selected != nullptr && selected->is_string();
            if (message.role == ChatRole::User && blocks->empty()) {
                message.empty_user_blocks_fallback = has_string ? selected->get<std::string>() : "";
                selected                           = nullptr;
            } else if (!blocks->empty() && (message.role == ChatRole::User || !has_string)) {
                selected = &*blocks;
            }
        }
    }
    if (selected != nullptr) {
        message.parts = parse_content(*selected, index, vision_enabled && !native_blocks, profile);
    }

    if (item.contains("reasoning_content")) {
        if (!item.at("reasoning_content").is_string()) {
            throw std::invalid_argument("reasoning_content must be a string");
        }
        message.reasoning_content = item.at("reasoning_content").get<std::string>();
    }
    if (item.contains("tool_calls")) {
        if (message.role != ChatRole::Assistant) {
            throw std::invalid_argument("only assistant messages may contain tool_calls");
        }
        message.tool_calls = parse_tool_calls(item.at("tool_calls"), index);
    }
    if (item.contains("tool_call_id")) {
        if (message.role != ChatRole::Tool || !item.at("tool_call_id").is_string()) {
            throw std::invalid_argument("tool_call_id must be a string on a tool message");
        }
        message.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    if (message.parts.empty() && message.tool_calls.empty() &&
        !message.empty_user_blocks_fallback) {
        throw std::invalid_argument("message " + std::to_string(index) + " has empty content");
    }
    return message;
}

} // namespace

PromptInput prompt_from_text(std::string text, bool enable_thinking) {
    if (text.empty()) { throw std::invalid_argument("--prompt text is empty"); }
    MessagePart part;
    part.text = std::move(text);
    ChatMessage message;
    message.role = ChatRole::User;
    message.parts.push_back(std::move(part));
    PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = enable_thinking;
    return input;
}

MessageJsonProfile message_json_profile(const std::filesystem::path& artifact_path) {
    namespace ds = targets::deepseek_v4_1_flash;
    const artifact::Reader reader(artifact_path);
    const auto& identity = reader.identity();
    if (identity.model_id == "deepseek-v4.1-flash" && identity.weights_id == "gsq-rco-coder" &&
        ds::artifact_checkpoint(reader) == ds::Checkpoint::V1214) {
        return MessageJsonProfile::DeepSeek1214;
    }
    return MessageJsonProfile::Standard;
}

PromptInput prompt_from_messages(const std::filesystem::path& path, bool enable_thinking,
                                 bool vision_enabled, MessageJsonProfile profile) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error("failed to open messages JSON: " + path.string()); }
    return prompt_from_messages_json(std::string(std::istreambuf_iterator<char>(stream), {}),
                                     enable_thinking, vision_enabled, profile);
}

PromptInput prompt_from_messages_json(std::string_view json, bool enable_thinking,
                                      bool vision_enabled, MessageJsonProfile profile) {
    Json root;
    try {
        const auto parsed = text::parse_json_numbers(json);
        if (parsed.value.is_object() && parsed.value.contains("tools") &&
            parsed.value["tools"].is_array()) {
            for (std::size_t i = 0; i < parsed.value["tools"].size(); ++i) {
                const auto schema_path = "/tools/" + std::to_string(i) + "/function/parameters";
                if (const auto location = text::inexact_schema_number(parsed, schema_path)) {
                    throw std::invalid_argument(
                        "tool schema numeric value cannot be preserved at " + *location);
                }
            }
        }
        root = parsed.value;
    } catch (const nlohmann::ordered_json::exception& error) {
        throw std::invalid_argument(std::string("failed to parse messages JSON: ") + error.what());
    }

    PromptInput input;
    input.options.enable_thinking = enable_thinking;
    if (root.is_object()) {
        if (root.contains("tools")) {
            if (!root.at("tools").is_array()) {
                throw std::invalid_argument("messages JSON tools must be an array");
            }
            for (const Json& tool : root.at("tools")) {
                input.options.tool_jsons.push_back(tool.dump());
            }
        }
        if (!root.contains("messages")) {
            throw std::invalid_argument("messages JSON object must contain messages");
        }
        root = root.at("messages");
    }
    if (!root.is_array() || root.empty()) {
        throw std::invalid_argument("messages JSON must be a non-empty array");
    }
    input.messages.reserve(root.size());
    for (std::size_t i = 0; i < root.size(); ++i) {
        input.messages.push_back(parse_message(root.at(i), i, vision_enabled, profile));
    }
    return input;
}

} // namespace ninfer::product
