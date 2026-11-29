#include "runtime/contract/published_output.h"

#include <iterator>
#include <stdexcept>
#include <utility>

namespace ninfer::runtime {

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    // Withheld publications can span rounds; adjacent records still belong to one channel.
    if (size_ != 0 && values_[size_ - 1].channel == value.channel) {
        auto& previous = values_[size_ - 1];
        previous.text += value.text;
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

} // namespace ninfer::runtime
