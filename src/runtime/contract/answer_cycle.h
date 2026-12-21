#pragma once

#include "runtime/contract/reasoning_recovery.h"

#include <deque>
#include <string>

namespace ninfer::runtime {

// Early tool-call recovery looks for exact returns of complete lines, adjacent nonblank
// pairs or longer passages. New numbered lines indicate progress unless numbered lines
// themselves recur densely. A new leading number (e.g. a log timestamp) can mark progress for
// a whole diagnostic block. No digits or varying fields are normalized.
class RepeatedAnswerSpan {
public:
    // Observe growing prefixes of one contiguous answer span. token_bytes returns stable
    // vocabulary bytes; a caller replaces the detector on a channel gap.
    template <typename TokenBytes>
    [[nodiscard]] bool observe(std::span<const TokenId> tokens, const TokenBytes& token_bytes) {
        while (processed_ < tokens.size()) {
            const auto index = processed_++;
            observe_lines(token_bytes(tokens[index]));
            const bool prose_repeat = observe_passage(tokens, index);
            const bool long_repeat  = long_span_.observe(tokens.first(processed_));
            if (processed_ < suffix_) { continue; }
            const auto lines = recent_lines_.size();
            const bool numbered_returns =
                repeated_numbered_lines_ >= 3 && repeated_numbered_lines_ * 3 >= 2 * lines;
            const bool progress_header = last_progress_header_end_ != 0 &&
                                         processed_ - last_progress_header_end_ < lookback_;
            if (progress_header || (novel_numbered_lines_ > 1 && !numbered_returns)) { continue; }
            if (lines < 3) {
                if (novel_numbered_lines_ == 0 && (prose_repeat || long_repeat)) { return true; }
                continue;
            }
            if (novel_lines_ * 3 > lines) { continue; }
            if (long_repeat ||
                (recent_lines_.back().end - recent_lines_.front().end >= suffix_ / 2 &&
                 (numbered_returns || (repeated_pairs_ >= 2 && repeated_pairs_ * 3 >= lines)))) {
                return true;
            }
        }
        return false;
    }

private:
    void observe_lines(std::string_view bytes) {
        for (const char byte : bytes) {
            if (byte == '\n') {
                if (oversized_line_) {
                    record_line(
                        {.end = processed_, .novel = true, .numbered_novel = current_numbered_});
                    previous_line_ = 0;
                } else if (current_line_.find_first_not_of(" \t\r") != std::string::npos) {
                    const auto [it, inserted] =
                        lines_.try_emplace(current_line_, LineOccurrence{lines_.size() + 1, 0});
                    auto& [line, last_end] = it->second;
                    const bool numbered_return =
                        current_numbered_ && !inserted && processed_ - last_end < lookback_;
                    last_end = processed_;
                    if (inserted && current_numbered_) {
                        const auto start = current_line_.find_first_not_of(" \t\r[");
                        if (start != std::string::npos && ascii_digit(current_line_[start])) {
                            last_progress_header_end_ = processed_;
                        }
                    }
                    ++line_ordinal_;
                    bool pair_repeat = false;
                    if (previous_line_ != 0) {
                        auto& pair = pairs_[{previous_line_, line}];
                        // Count disjoint copies; adjacent pairs share a line. The third copy
                        // proves a local return only if both earlier copies are in reach.
                        if (pair.last_line + 1 < line_ordinal_) {
                            pair_repeat =
                                pair.earlier_end != 0 && processed_ - pair.earlier_end < lookback_;
                            pair = {line_ordinal_, processed_, pair.last_end};
                        }
                    }
                    record_line({.end               = processed_,
                                 .novel             = inserted,
                                 .pair_repeated     = pair_repeat,
                                 .numbered_novel    = inserted && current_numbered_,
                                 .numbered_repeated = numbered_return});
                    previous_line_ = line;
                }
                current_line_.clear();
                current_numbered_ = false;
                oversized_line_   = false;
            } else {
                current_numbered_ |= ascii_digit(byte);
                if (current_line_.size() < max_line_bytes_) {
                    current_line_.push_back(byte);
                } else {
                    oversized_line_ = true;
                }
            }
        }
        while (!recent_lines_.empty() && recent_lines_.front().end + suffix_ <= processed_) {
            const auto& old = recent_lines_.front();
            novel_lines_ -= old.novel;
            repeated_pairs_ -= old.pair_repeated;
            novel_numbered_lines_ -= old.numbered_novel;
            repeated_numbered_lines_ -= old.numbered_repeated;
            recent_lines_.pop_front();
        }
    }

    struct LineEvidence {
        std::size_t end;
        bool novel             = false;
        bool pair_repeated     = false;
        bool numbered_novel    = false;
        bool numbered_repeated = false;
    };

    void record_line(LineEvidence line) {
        recent_lines_.push_back(line);
        novel_lines_ += line.novel;
        repeated_pairs_ += line.pair_repeated;
        novel_numbered_lines_ += line.numbered_novel;
        repeated_numbered_lines_ += line.numbered_repeated;
    }

    // Delay insertion until an earlier passage is disjoint from the current one. Each exact
    // passage needs only its latest eligible occurrence; identical windows never create a chain
    // to walk. Compare IDs even when hashes match. The ring expires keys at the lookback edge.
    [[nodiscard]] bool observe_passage(std::span<const TokenId> tokens, std::size_t index) {
        const auto hash = passage_hash_.push(tokens, index);
        if (processed_ < passage_) { return false; }
        const auto begin = processed_ - passage_;
        const auto find  = [&](std::uint64_t key, std::size_t start) {
            const auto [first, end] = passages_.equal_range(key);
            const auto match        = std::find_if(first, end, [&](const auto& prior) {
                return std::equal(tokens.begin() + start, tokens.begin() + start + passage_,
                                  tokens.begin() + prior.second);
            });
            return match == end ? passages_.end() : match;
        };
        auto& old_hash = passage_hashes_[begin % lookback_];
        if (begin >= lookback_) {
            const auto expired = find(old_hash, begin - lookback_);
            if (expired != passages_.end() && expired->second == begin - lookback_) {
                passages_.erase(expired);
            }
        }
        if (begin >= passage_) {
            const auto start = begin - passage_;
            const auto key   = passage_hashes_[start % lookback_];
            const auto prior = find(key, start);
            if (prior == passages_.end()) {
                passages_.emplace(key, start);
            } else {
                prior->second = start;
            }
        }
        old_hash               = hash;
        const bool repeated    = find(hash, begin) != passages_.end();
        auto& past             = passage_returns_[begin % suffix_];
        passage_returns_count_ = passage_returns_count_ + repeated - past;
        past                   = repeated;
        return passage_returns_count_ >= 192;
    }

    struct LinePair {
        std::size_t first;
        std::size_t second;
        bool operator==(const LinePair&) const = default;
    };

    struct HashLinePair {
        std::size_t operator()(const LinePair& pair) const noexcept {
            return pair.first * 31 + pair.second;
        }
    };

    static constexpr std::size_t suffix_         = 256;
    static constexpr std::size_t passage_        = 24;
    static constexpr std::size_t lookback_       = 768;
    static constexpr std::size_t max_line_bytes_ = 4096;
    std::size_t processed_                       = 0;
    std::string current_line_;
    bool current_numbered_ = false;
    bool oversized_line_   = false;

    struct PairReturns {
        std::size_t last_line   = 0;
        std::size_t last_end    = 0;
        std::size_t earlier_end = 0;
    };

    struct LineOccurrence {
        std::size_t id;
        std::size_t last_end;
    };

    std::unordered_map<std::string, LineOccurrence> lines_;
    std::unordered_map<LinePair, PairReturns, HashLinePair> pairs_;
    std::size_t previous_line_ = 0, line_ordinal_ = 0, last_progress_header_end_ = 0;
    std::deque<LineEvidence> recent_lines_;
    std::size_t novel_lines_ = 0, repeated_pairs_ = 0, novel_numbered_lines_ = 0,
                repeated_numbered_lines_ = 0;
    std::array<bool, suffix_> passage_returns_{};
    std::size_t passage_returns_count_ = 0;
    std::array<std::uint64_t, lookback_> passage_hashes_{};
    RepetitionWindowHash<passage_> passage_hash_;
    std::unordered_multimap<std::uint64_t, std::size_t> passages_;
    RepeatedTokenSpan long_span_;
};

} // namespace ninfer::runtime
