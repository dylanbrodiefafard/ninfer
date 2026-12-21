#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

// Byte ranges retain the attempt-local, one-based token positions that produced them. A
// replacement character can represent several input tokens; any surviving part charges them all.
struct TextOrigin {
    std::size_t begin;
    std::size_t end;
    std::uint32_t position;
};

struct AttributedText {
    std::string bytes;
    std::vector<TextOrigin> origins;

    void append(std::string_view text, std::uint32_t token) {
        if (token != 0 && !text.empty()) {
            origins.push_back({bytes.size(), bytes.size() + text.size(), token});
        }
        bytes.append(text);
    }

    void append(const AttributedText& text) {
        const auto offset = bytes.size();
        bytes += text.bytes;
        for (auto origin : text.origins) {
            origin.begin += offset;
            origin.end += offset;
            origins.push_back(origin);
        }
    }

    // The caller selects an in-bounds range of a distinct source.
    void append_slice(const AttributedText& source, std::size_t begin, std::size_t count) {
        if (count == 0) { return; }
        const auto end    = begin + count;
        const auto offset = bytes.size();
        bytes.append(source.bytes, begin, count);
        for (const auto& origin : source.origins) {
            if (origin.end <= begin) { continue; }
            if (origin.begin >= end) { break; }
            const auto start  = offset + (std::max(origin.begin, begin) - begin);
            const auto finish = offset + (std::min(origin.end, end) - begin);
            if (!origins.empty() && origins.back().end == start &&
                origins.back().position == origin.position) {
                origins.back().end = finish;
            } else {
                origins.push_back({start, finish, origin.position});
            }
        }
    }

    [[nodiscard]] AttributedText substr(std::size_t begin,
                                        std::size_t count = std::string::npos) const {
        AttributedText result{.bytes = bytes.substr(begin, count), .origins = {}};
        if (result.bytes.empty()) { return result; }
        const auto end = begin + result.bytes.size();
        for (const auto& origin : origins) {
            if (origin.end <= begin) { continue; }
            if (origin.begin >= end) { break; }
            result.origins.push_back({std::max(origin.begin, begin) - begin,
                                      std::min(origin.end, end) - begin, origin.position});
        }
        return result;
    }

    void erase_prefix(std::size_t count) {
        bytes.erase(0, count);
        const auto first = std::find_if(origins.begin(), origins.end(),
                                        [count](const TextOrigin& o) { return o.end > count; });
        origins.erase(origins.begin(), first);
        for (auto& origin : origins) {
            origin.begin = std::max(origin.begin, count) - count;
            origin.end -= count;
        }
    }

    void append_replacement(std::string_view replacement, const AttributedText& source,
                            std::size_t begin, std::size_t count) {
        const auto end = begin + count;
        for (const auto& origin : source.origins) {
            if (origin.end <= begin) { continue; }
            if (origin.begin >= end) { break; }
            origins.push_back({bytes.size(), bytes.size() + replacement.size(), origin.position});
        }
        bytes += replacement;
    }
};

} // namespace ninfer::runtime
