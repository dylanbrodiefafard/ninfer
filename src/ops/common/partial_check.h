#pragma once

#include "ninfer/ops/partial_check.h"

#include <cstdint>

namespace ninfer::ops::detail {

// The host-checkable part of the PartialCheck contract: off with the default limit, or both
// addresses set and aligned with a finite limit.
[[nodiscard]] inline bool partial_check_valid(const PartialCheck& check) {
    if (check.counts == nullptr) {
        return check.raised == nullptr && check.magnitude_limit == kPartialCheckOffLimit;
    }
    const auto aligned = [](const void* pointer) {
        return reinterpret_cast<std::uintptr_t>(pointer) % alignof(std::uint32_t) == 0;
    };
    return check.raised != nullptr && check.magnitude_limit < kBf16InfinityBits &&
           aligned(check.counts) && aligned(check.raised);
}

} // namespace ninfer::ops::detail
