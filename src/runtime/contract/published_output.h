#pragma once

// The text an output session publishes for one committed round: at most two channel records,
// adjacent records of different channels, each holding its text and token logprobs.

#include "ninfer/types.h"
#include "runtime/contract/attributed_text.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace ninfer::runtime {

struct PositionedLogprob {
    TokenLogprob value;
    std::uint32_t position;
};

struct PublishedDelta : OutputDelta {
    std::vector<TextOrigin> origins;
    std::vector<std::uint32_t> scored_positions;

    PublishedDelta() = default;

    explicit PublishedDelta(OutputDelta delta, std::vector<TextOrigin> source = {})
        : OutputDelta(std::move(delta)), origins(std::move(source)) {}

    [[nodiscard]] AttributedText take_text() { return {std::move(text), std::move(origins)}; }
};

class PublishedOutput {
public:
    using iterator       = std::array<PublishedDelta, 2>::iterator;
    using const_iterator = std::array<PublishedDelta, 2>::const_iterator;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;

    PublishedOutput(PublishedOutput&& other) noexcept
        : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

    PublishedOutput& operator=(PublishedOutput&& other) noexcept {
        if (this != &other) {
            values_ = std::move(other.values_);
            size_   = std::exchange(other.size_, 0);
        }
        return *this;
    }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.begin() + size_; }

    [[nodiscard]] const_iterator end() const noexcept { return values_.begin() + size_; }

    [[nodiscard]] PublishedDelta& back() noexcept { return values_[size_ - 1]; }

    [[nodiscard]] const PublishedDelta& back() const noexcept { return values_[size_ - 1]; }

    void clear() noexcept {
        for (std::size_t index = 0; index < size_; ++index) { values_[index] = PublishedDelta{}; }
        size_ = 0;
    }

    // Appends to the last record when it has the same channel; otherwise starts a record. Throws
    // std::logic_error on a third record.
    void push_back(OutputDelta value) { push_back(PublishedDelta(std::move(value))); }

    void push_back(PublishedDelta value) {
        if (size_ != 0 && back().channel == value.channel) {
            auto& previous    = back();
            const auto offset = previous.text.size();
            previous.text += value.text;
            for (auto origin : value.origins) {
                origin.begin += offset;
                origin.end += offset;
                previous.origins.push_back(origin);
            }
            previous.scored_positions.insert(previous.scored_positions.end(),
                                             value.scored_positions.begin(),
                                             value.scored_positions.end());
            previous.logprobs.insert(previous.logprobs.end(),
                                     std::make_move_iterator(value.logprobs.begin()),
                                     std::make_move_iterator(value.logprobs.end()));
            return;
        }
        if (size_ == values_.size()) {
            throw std::logic_error("output decoder produced more than two channel transitions");
        }
        values_[size_++] = std::move(value);
    }

    void append_text(OutputChannel channel, AttributedText text) {
        if (!text.bytes.empty()) {
            push_back(PublishedDelta(OutputDelta{.channel = channel, .text = std::move(text.bytes)},
                                     std::move(text.origins)));
        }
    }

private:
    std::array<PublishedDelta, 2> values_{};
    std::size_t size_ = 0;
};

} // namespace ninfer::runtime
