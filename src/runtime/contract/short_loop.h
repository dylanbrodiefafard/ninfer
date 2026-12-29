#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace ninfer::runtime {

// A tail in which every token equals the token `period` places before it.
struct ShortCycle {
    // Index of the first repeated token, which starts the second copy of the unit.
    std::size_t begin                        = 0;
    std::uint32_t period                     = 0;
    std::uint32_t repeated                   = 0;
    bool operator==(const ShortCycle&) const = default;
};

// Tracks, for each period up to MaxPeriod, how long the tail has repeated exactly. Token IDs are
// compared literally, so counting is not a cycle. Constant memory and MaxPeriod comparisons per
// token.
template <std::uint32_t MaxPeriod>
class ShortCycleTail {
public:
    void push(TokenId token) {
        for (std::uint32_t period = 1; period <= MaxPeriod; ++period) {
            const bool repeats = size_ >= period && recent_[(size_ - period) % MaxPeriod] == token;
            runs_[period - 1]  = repeats ? runs_[period - 1] + 1 : 0;
        }
        recent_[size_++ % MaxPeriod] = token;
    }

    // The shortest period whose tail repeats for at least `minimum` tokens. `begin` counts from
    // the first token pushed.
    [[nodiscard]] std::optional<ShortCycle> cycle(std::uint32_t minimum) const {
        const auto run = std::ranges::find_if(
            runs_, [minimum](std::uint32_t repeated) { return repeated >= minimum; });
        if (run == runs_.end()) { return std::nullopt; }
        return ShortCycle{.begin    = size_ - *run,
                          .period   = static_cast<std::uint32_t>(run - runs_.begin()) + 1,
                          .repeated = *run};
    }

private:
    std::array<TokenId, MaxPeriod> recent_{};
    std::array<std::uint32_t, MaxPeriod> runs_{};
    std::size_t size_ = 0;
};

enum class ShortLoopKind : std::uint8_t { Reasoning, ToolArguments };

// A proved loop, in token indices of the attempt.
struct ShortLoop {
    ShortLoopKind kind = ShortLoopKind::Reasoning;
    ShortCycle cycle;
    // The attempt's tokens before this index stay when the loop is cut: everything up to the
    // second copy of a reasoning unit, or up to the tool block that holds the loop.
    std::size_t keep = 0;
};

// Watches one attempt's committed tokens for short exact loops in reasoning and inside an open
// tool block. Only contiguous tokens of the watched region are evidence.
class ShortLoopGuard {
public:
    static constexpr std::uint32_t kReasoningPeriod   = 8;
    static constexpr std::uint32_t kReasoningRepeated = 128;
    static constexpr std::uint32_t kArgumentPeriod    = 4;
    static constexpr std::uint32_t kArgumentRepeated  = 512;
    // Reasoning that repeats this long is withheld from publication until the repetition ends or
    // is cut, so a cut loop leaves only its first copies in the client's history.
    static constexpr std::uint32_t kHoldRepeated = 8;

    ShortLoopGuard() = default;

    // Resumes after a cut that kept the attempt's first `kept` tokens.
    explicit ShortLoopGuard(std::size_t kept) : position_(kept) {}

    // One committed round. `channels` attributes each token (nullopt inside a tool block), and
    // `in_tool_block` says whether the round ends inside one.
    void observe(std::span<const TokenId> tokens,
                 std::span<const std::optional<OutputChannel>> channels, bool in_tool_block) {
        if (tokens.size() != channels.size()) {
            throw std::logic_error("loop attribution size mismatch");
        }
        for (std::size_t i = 0; i < tokens.size(); ++i, ++position_) {
            if (channels[i] == OutputChannel::Reasoning) {
                const auto cycle = push(reasoning_, tokens[i], kReasoningRepeated);
                if (cycle) {
                    report(ShortLoopKind::Reasoning, *cycle, cycle->begin);
                } else {
                    dismissed_[static_cast<std::size_t>(ShortLoopKind::Reasoning)] = false;
                }
            } else {
                reasoning_.reset();
                dismissed_[static_cast<std::size_t>(ShortLoopKind::Reasoning)] = false;
            }
            // The block opens at the end of the round that enters it, so a cut never splits a
            // committed round.
            if (!channels[i] && block_) {
                const auto cycle = push(arguments_, tokens[i], kArgumentRepeated);
                if (cycle) { report(ShortLoopKind::ToolArguments, *cycle, *block_); }
            } else {
                arguments_.reset();
            }
        }
        if (!in_tool_block) {
            block_.reset();
            arguments_.reset();
        } else if (!block_) {
            block_ = position_;
        }
    }

    [[nodiscard]] const std::optional<ShortLoop>& found() const noexcept { return found_; }

    // Judges the found loop later: its tail is reported again with the next token that extends it.
    void defer() noexcept { found_.reset(); }

    // Leaves the found loop alone: the same tail is not reported again. A later loop in reasoning
    // is, one in tool arguments is not.
    void dismiss() noexcept {
        if (found_) { dismissed_[static_cast<std::size_t>(found_->kind)] = true; }
        found_.reset();
    }

    [[nodiscard]] bool holds_reasoning() const {
        return !dismissed_[static_cast<std::size_t>(ShortLoopKind::Reasoning)] && reasoning_ &&
               reasoning_->tail.cycle(kHoldRepeated).has_value();
    }

private:
    template <std::uint32_t MaxPeriod>
    struct Region {
        std::size_t begin = 0;
        ShortCycleTail<MaxPeriod> tail;
    };

    // Extends the region and returns its cycle, in token indices of the attempt.
    template <std::uint32_t MaxPeriod>
    [[nodiscard]] std::optional<ShortCycle> push(std::optional<Region<MaxPeriod>>& region,
                                                 TokenId token, std::uint32_t minimum) const {
        Region<MaxPeriod>& open =
            region ? *region : region.emplace(Region<MaxPeriod>{.begin = position_, .tail = {}});
        open.tail.push(token);
        auto cycle = open.tail.cycle(minimum);
        if (cycle) { cycle->begin += open.begin; }
        return cycle;
    }

    void report(ShortLoopKind kind, const ShortCycle& cycle, std::size_t keep) {
        if (found_ || dismissed_[static_cast<std::size_t>(kind)]) { return; }
        found_ = ShortLoop{.kind = kind, .cycle = cycle, .keep = keep};
    }

    std::size_t position_ = 0;
    std::optional<Region<kReasoningPeriod>> reasoning_;
    std::optional<Region<kArgumentPeriod>> arguments_;
    std::optional<std::size_t> block_;
    std::optional<ShortLoop> found_;
    std::array<bool, 2> dismissed_{};
};

} // namespace ninfer::runtime
