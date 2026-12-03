#pragma once

// Flash-Next's split-round and mirror-side geometry, and the maximum columns per request
// supported by either family's helper graph. The transport bounds the packed round separately.

#include "core/expert_mailbox_protocol.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::runtime::expert_offload {

inline constexpr std::int32_t kExpertRoundMaxRows =
    static_cast<std::int32_t>(kQwenMaximumConcurrency);
inline constexpr std::int32_t kExpertRoundMaxWidth = 8;
static_assert(kMaximumConcurrency * kExpertRoundMaxWidth <= kExpertMailboxMaxTokens);

} // namespace ninfer::runtime::expert_offload
