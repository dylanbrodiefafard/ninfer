#pragma once

#include "ninfer/types.h"

#include <filesystem>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] PromptInput prompt_from_text(std::string text, bool enable_thinking);
enum class MessageJsonProfile { Standard, DeepSeek1214 };

[[nodiscard]] MessageJsonProfile message_json_profile(const std::filesystem::path& artifact_path);
[[nodiscard]] PromptInput
prompt_from_messages(const std::filesystem::path& path, bool enable_thinking, bool vision_enabled,
                     MessageJsonProfile profile = MessageJsonProfile::Standard);
[[nodiscard]] PromptInput prompt_from_messages_json(std::string_view json, bool enable_thinking,
                                                    bool vision_enabled,
                                                    MessageJsonProfile profile);

} // namespace ninfer::product
