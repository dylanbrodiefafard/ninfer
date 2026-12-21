#pragma once

#include "ninfer/types.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime {

// Leave the recorded incident's reasoning escapes (at most 17 per request) alone while
// catching the reviewer's sustained near-periodic attempts (27 or more exclusions).
inline constexpr std::uint32_t kReasoningCycleRetryExclusions = 20;

// The caller's unmerged stop policy distinguishes an explicit token stop from
// a natural model EOS. A caller stop ends the request even if completed calls
// also establish repetition; recovery must never turn it into another attempt.
[[nodiscard]] inline bool generation_recovery_allowed_at_finish(FinishReason reason,
                                                                std::span<const TokenId> generated,
                                                                const StopPolicy& caller_stop) {
    switch (reason) {
    case FinishReason::OutputLimit:
    case FinishReason::ContextCapacity:
        return true;
    case FinishReason::StopToken:
        return !generated.empty() &&
               std::find(caller_stop.token_ids.begin(), caller_stop.token_ids.end(),
                         generated.back()) == caller_stop.token_ids.end();
    case FinishReason::None:
    case FinishReason::StopString:
    case FinishReason::Cancelled:
        return false;
    }
    return false;
}

// Refund the failed attempt's allowance while retaining its work and intervention provenance.
inline void replace_reasoning_attempt(ReasoningLimitStats& stats, bool limit_retry) noexcept {
    stats.prior_attempt_tokens = stats.total_used_tokens();
    stats.used_tokens          = 0;
    if (limit_retry) { ++stats.retries; }
}

[[nodiscard]] constexpr bool ascii_digit(char byte) noexcept { return byte >= '0' && byte <= '9'; }

// One entry per vocabulary ID. A missing ID is represented by an empty byte string.
template <typename TokenBytes>
[[nodiscard]] std::vector<std::uint8_t> make_digit_token_table(std::size_t domain,
                                                               TokenBytes token_bytes) {
    std::vector<std::uint8_t> digits(domain);
    for (std::size_t i = 0; i < domain; ++i) {
        const std::string_view bytes = token_bytes(static_cast<TokenId>(i));
        digits[i] = !bytes.empty() && std::all_of(bytes.begin(), bytes.end(), ascii_digit);
    }
    return digits;
}

// Rolling fingerprint only locates candidates. Callers compare represented token IDs exactly.
template <std::size_t Width>
class RepetitionWindowHash {
public:
    [[nodiscard]] std::uint64_t push(std::span<const TokenId> tokens, std::size_t index) {
        if (index >= Width) { hash_ -= atom(tokens[index - Width]) * power_; }
        hash_ = hash_ * base_ + atom(tokens[index]);
        return hash_;
    }

private:
    static constexpr std::uint64_t atom(TokenId token) {
        return static_cast<std::uint32_t>(token) + std::uint64_t{1};
    }

    static constexpr std::uint64_t base_  = 0x100000001b3ULL;
    static constexpr std::uint64_t power_ = [] {
        std::uint64_t result = 1;
        for (std::size_t i = 1; i < Width; ++i) { result *= base_; }
        return result;
    }();
    std::uint64_t hash_ = 0;
};

// Three non-overlapping occurrences of the same 256-token passage,
// plus >=4096 distinct generated tokens covered by repeat passages. Overlapping
// windows count their covered tokens only once. This leaves room for shorter
// loops to escape naturally without paying for a full-context retry.
// Unlike a fixed-period square, this survives small insertions/deletions elsewhere
// in a multi-paragraph loop. Hashes only locate candidates; exact class IDs prove identity.
// Callers supply one current generated span, never prompt tokens.
class RepeatedTokenSpan {
public:
    static constexpr std::size_t window                  = 256;
    static constexpr std::size_t minimum_repeated_tokens = 4096;

    [[nodiscard]] bool observe(std::span<const TokenId> generated) {
        if (generated.size() < processed_) { *this = {}; }
        while (processed_ < generated.size()) {
            const auto hash = hash_.push(generated, processed_++);
            if (processed_ < window) { continue; }
            const auto begin        = processed_ - window;
            const auto [first, end] = occurrences_.equal_range(hash);
            bool found              = false;
            for (auto candidate = first; candidate != end; ++candidate) {
                auto& occurrence = candidate->second;
                if (!std::equal(generated.begin() + begin, generated.begin() + processed_,
                                generated.begin() + occurrence.first_begin)) {
                    continue;
                }
                found = true;
                if (begin >= occurrence.first_begin + window) {
                    repeated_tokens_ += processed_ - std::max(begin, covered_end_);
                    covered_end_ = processed_;
                }
                if (processed_ - occurrence.last_end >= window) {
                    occurrence.last_end = processed_;
                    has_three_ |= ++occurrence.copies >= 3;
                }
                if (has_three_ && repeated_tokens_ >= minimum_repeated_tokens) { return true; }
                break;
            }
            if (!found) { occurrences_.emplace(hash, Occurrence{begin, processed_, 1}); }
        }
        return false;
    }
private:
    struct Occurrence {
        std::size_t first_begin, last_end, copies;
    };

    std::size_t processed_       = 0;
    std::size_t repeated_tokens_ = 0, covered_end_ = 0;
    bool has_three_ = false;
    RepetitionWindowHash<window> hash_;
    std::unordered_multimap<std::uint64_t, Occurrence> occurrences_;
};

// Only genuine contiguous tokens of the selected channel are evidence. Other
// channels, tool arguments and framing gaps cannot manufacture a repeated span.
// A proved repeat stays latched even if the same decode round later reaches EOS.
template <typename Detector = RepeatedTokenSpan>
class RepeatedChannelSpan {
public:
    template <typename... DetectorArgs>
    void observe(std::span<const TokenId> tokens,
                 std::span<const std::optional<OutputChannel>> channels, OutputChannel channel,
                 std::span<const std::uint8_t> digit_tokens = {}, const DetectorArgs&... args) {
        if (tokens.size() != channels.size()) {
            throw std::logic_error("repetition attribution size mismatch");
        }
        for (std::size_t i = 0; i < tokens.size() && !detected_; ++i) {
            if (channels[i] != channel) {
                break_span();
                continue;
            }
            const auto token = static_cast<std::size_t>(tokens[i]);
            // The synthetic ID is outside the model vocabulary. Non-digit IDs stay exact.
            tokens_.push_back(token < digit_tokens.size() && digit_tokens[token] ? -1 : tokens[i]);
            detected_ = detector_.observe(tokens_, args...);
        }
    }

    void break_span() {
        if (tokens_.empty()) { return; }
        tokens_.clear();
        detector_ = {};
    }

    [[nodiscard]] bool detected() const noexcept { return detected_; }
private:
    std::vector<TokenId> tokens_;
    Detector detector_;
    bool detected_ = false;
};

} // namespace ninfer::runtime
