#pragma once

#include "ninfer/types.h"

#include <span>
#include <string_view>

namespace ninfer::targets::qwen3_6 {

// Exact native generation prologues and their corresponding turn closures.
// The thinking close does not repeat its prologue.
inline constexpr std::string_view kRecoveryThinkingPrologue = "<|im_start|>assistant\n<think>\n";
inline constexpr std::string_view kRecoveryNonThinkingPrologue =
    "<|im_start|>assistant\n<think>\n\n</think>\n\n";
inline constexpr std::string_view kRecoveryContentTurnClose = "<|im_end|>\n";
inline constexpr std::string_view kRecoveryTurnClose        = "\n</think>\n\n<|im_end|>\n";

// False when any piece is empty, the prefix does not end with the prologue ids,
// or a piece's decoded text differs from the text that was encoded.
[[nodiscard]] bool
recovery_suffix_tokens_ok(std::span<const TokenId> prefix, std::span<const TokenId> prologue,
                          std::span<const TokenId> turn_close, std::span<const TokenId> insert,
                          std::string_view prologue_text, std::string_view prologue_decoded,
                          std::string_view turn_close_text, std::string_view turn_close_decoded,
                          std::string_view insert_text, std::string_view insert_decoded) noexcept;

} // namespace ninfer::targets::qwen3_6
