#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

bool is_letter(std::int32_t codepoint) noexcept;
bool is_mark(std::int32_t codepoint) noexcept;
bool is_number(std::int32_t codepoint) noexcept;
bool is_whitespace(std::int32_t codepoint) noexcept;

// The case class of a codepoint's general category: Lu and Lt are Upper, Ll is Lower, and Lm and
// Lo are Uncased letters. Every category outside L is None.
enum class LetterCase : std::uint8_t { None, Upper, Lower, Uncased };
[[nodiscard]] LetterCase letter_case(std::int32_t codepoint) noexcept;

} // namespace ninfer::text::unicode_internal
