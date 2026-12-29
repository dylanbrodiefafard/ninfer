#pragma once

// What the Flash-Next expert helper's mailbox carries. No runtime headers, so host code that only
// accounts for the traffic can include it.
#include "targets/qwen4/impl/leaf_namespace.h"

#include "core/expert_mailbox_protocol.h"

#include <cstdint>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
// The helper's mailbox payload: 48 layers of BF16 [2560] activations, ten routes and BF16 [2560]
// partial sums. A prefill request carries BF16 activations, or E4M3 codes with one FP32 row scale.
inline constexpr ExpertMailboxGeometry kHelperGeometry{
    .layers           = 48,
    .routes           = 10,
    .activation_bytes = 5120,
    .scale_bytes      = 0,
    .result_bytes     = 5120,
    .prefill_a8       = {.activation_bytes = 2560, .scale_bytes = 4},
    .prefill_a16      = true};
static_assert(expert_mailbox_geometry_valid(kHelperGeometry));
using HelperResult = std::uint16_t; // BF16 bits of a partial sum the helper returns.
// Prefill requests in flight: request k is collected after request k + 1 was published, so the
// mailbox ring and the panels a deferred join still needs have two entries each, indexed by
// k % kHelperPrefillEntries. The helper keeps as many result buffers for its response stream.
inline constexpr std::uint32_t kHelperPrefillEntries = 2;
} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
