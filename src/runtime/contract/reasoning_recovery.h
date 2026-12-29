#pragma once

#include "ninfer/types.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
#include <unordered_map>

namespace ninfer::runtime {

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

// Three non-overlapping occurrences of the same 256-token passage,
// plus >=4096 distinct generated tokens covered by repeat passages. Overlapping
// windows count their covered tokens only once. This leaves room for shorter
// loops to escape naturally without paying for a full-context retry.
// Unlike a fixed-period square, this survives small insertions/deletions elsewhere
// in a multi-paragraph loop. Hashes only locate candidates; exact IDs prove identity.
// Callers supply one current generated span, never prompt tokens.
class RepeatedTokenSpan {
public:
    static constexpr std::size_t window                  = 256;
    static constexpr std::size_t minimum_repeated_tokens = 4096;

    // After detection: where the second copy of the passage that proved the repetition begins, in
    // tokens of the observed span.
    [[nodiscard]] std::size_t second_copy() const noexcept { return second_copy_; }

    [[nodiscard]] bool observe(std::span<const TokenId> generated) {
        if (generated.size() < processed_) { *this = {}; }
        while (processed_ < generated.size()) {
            const auto i = processed_++;
            if (i >= window) { hash_ -= atom(generated[i - window]) * power_; }
            hash_ = hash_ * base_ + atom(generated[i]);
            if (processed_ < window) { continue; }
            const auto begin        = processed_ - window;
            const auto [first, end] = occurrences_.equal_range(hash_);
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
                    if (++occurrence.copies == 2) { occurrence.second_begin = begin; }
                    has_three_ |= occurrence.copies >= 3;
                }
                if (has_three_ && repeated_tokens_ >= minimum_repeated_tokens) {
                    // An overlapping window has not completed a second copy yet; its own begin
                    // is then the latest bound.
                    second_copy_ = occurrence.copies >= 2 ? occurrence.second_begin : begin;
                    return true;
                }
                break;
            }
            if (!found) { occurrences_.emplace(hash_, Occurrence{begin, processed_, 1, begin}); }
        }
        return false;
    }
private:
    struct Occurrence {
        std::size_t first_begin, last_end, copies, second_begin;
    };

    static constexpr std::uint64_t atom(TokenId token) {
        return static_cast<std::uint32_t>(token) + std::uint64_t{1};
    }

    static constexpr std::uint64_t base_  = 0x100000001b3ULL;
    static constexpr std::uint64_t power_ = [] {
        std::uint64_t result = 1;
        for (std::size_t i = 1; i < window; ++i) { result *= base_; }
        return result;
    }();
    std::size_t processed_       = 0;
    std::size_t repeated_tokens_ = 0, covered_end_ = 0;
    std::size_t second_copy_ = 0;
    bool has_three_          = false;
    std::uint64_t hash_      = 0;
    std::unordered_multimap<std::uint64_t, Occurrence> occurrences_;
};

// Only genuine contiguous tokens of the selected channel are evidence. Other
// channels, tool arguments and framing gaps cannot manufacture a repeated span.
// A proved repeat stays latched even if the same decode round later reaches EOS.
class RepeatedChannelSpan {
public:
    RepeatedChannelSpan() = default;

    // Observes an attempt from token `position` on.
    explicit RepeatedChannelSpan(std::size_t position) : position_(position) {}

    void observe(std::span<const TokenId> tokens,
                 std::span<const std::optional<OutputChannel>> channels, OutputChannel channel) {
        if (tokens.size() != channels.size()) {
            throw std::logic_error("repetition attribution size mismatch");
        }
        for (std::size_t i = 0; i < tokens.size() && !detected_; ++i, ++position_) {
            if (channels[i] != channel) {
                tokens_.clear();
                detector_ = {};
                continue;
            }
            tokens_.push_back(tokens[i]);
            detected_ = detector_.observe(tokens_);
            if (detected_) {
                second_copy_ = position_ + 1 - tokens_.size() + detector_.second_copy();
            }
        }
    }

    [[nodiscard]] bool detected() const noexcept { return detected_; }

    // After detection: RepeatedTokenSpan::second_copy() in token indices of the attempt.
    [[nodiscard]] std::size_t second_copy() const noexcept { return second_copy_; }
private:
    std::size_t position_    = 0;
    std::size_t second_copy_ = 0;
    std::vector<TokenId> tokens_;
    RepeatedTokenSpan detector_;
    bool detected_ = false;
};

} // namespace ninfer::runtime
