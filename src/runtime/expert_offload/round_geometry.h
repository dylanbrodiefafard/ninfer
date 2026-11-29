#pragma once

// The round geometry the expert-offload runtime serves: the mailbox's expert layers, the Engine's
// request rows per round and the packed columns per row its decode ring carries.

#include "core/expert_mailbox_protocol.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::runtime::expert_offload {

// Expert layers of a helper round (the mailbox protocol's layer field).
inline constexpr std::int32_t kExpertOffloadLayers =
    static_cast<std::int32_t>(kExpertMailboxLayers);
// Request rows of one decode or verification round: the Engine's concurrency ceiling.
inline constexpr std::int32_t kExpertRoundMaxRows = static_cast<std::int32_t>(kMaximumConcurrency);
// Packed columns per row of the widest round: the decode ring's tokens over its rows.
inline constexpr std::int32_t kExpertRoundMaxWidth =
    static_cast<std::int32_t>(kExpertMailboxMaxTokens) / kExpertRoundMaxRows;
static_assert(kExpertRoundMaxRows * kExpertRoundMaxWidth ==
              static_cast<std::int32_t>(kExpertMailboxMaxTokens));

} // namespace ninfer::runtime::expert_offload
