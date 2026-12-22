#pragma once

#include <cstdint>
#include <string_view>

namespace ninfer::runtime {

// What a committed round did to a reasoning close that the model sampled in answer text. A target
// can hide the first one and withhold the text after it until a tool call proves that the model
// had not finished.
enum class ContentCloseAction : std::uint8_t {
    // The close was hidden; the round published only text before it.
    Hidden,
    // A valid call completed: the withheld text belongs to the answer.
    Released,
    // No call followed: the withheld text is discarded and the turn ends as if at the close.
    Dropped,
};

struct ContentCloseUpdate {
    ContentCloseAction action = ContentCloseAction::Hidden;
    // Dropped: why no call followed. A string literal from the closed set of recovery causes.
    std::string_view cause;
};

} // namespace ninfer::runtime
