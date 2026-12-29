#pragma once

// What the Mistral 5 expert helper's mailbox carries, and the extents of its rounds. No runtime
// headers, so the HIP translation unit and host-only code include it.

#include "targets/mistral5/impl/leaf_namespace.h"

#include "core/expert_mailbox_protocol.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_helper_contract.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

inline constexpr const ops::MoeGeometry& kHelperMoe = ops::kNanoMoe;

// The trunk's MoE layers. The MTP head never uses a helper: a draft step has almost no work beside
// its experts that could hide an exchange.
inline constexpr std::uint32_t kHelperLayers = 28;

// BF16 latent activations and ten routes out, FP32 partial sums back, in decode and in prefill.
inline constexpr ExpertMailboxGeometry kHelperGeometry{
    .layers           = kHelperLayers,
    .routes           = static_cast<std::uint32_t>(kHelperMoe.top_k),
    .activation_bytes = static_cast<std::uint32_t>(2 * kHelperMoe.hidden),
    .scale_bytes      = 0,
    .result_bytes     = static_cast<std::uint32_t>(4 * kHelperMoe.hidden),
    .prefill_a8       = {},
    .prefill_a16      = true};
static_assert(expert_mailbox_geometry_valid(kHelperGeometry));

// The most columns of a decode or verification round: the extent of the helper Op's narrow route,
// whose completion signal publishes the response.
inline constexpr std::uint32_t kHelperRoundTokens =
    static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);

// Entries of the prefill ring: a layer publishes the request of every sub-chunk before it takes the
// first answer, and a chunk has at most four sub-chunks.
inline constexpr std::uint32_t kHelperPrefillEntries = 4;
// Result buffers on the helper. It reuses one after its own copy to the ring, not after the
// RTX 5090's join, so two keep a copy and the next computation apart.
inline constexpr std::uint32_t kHelperPrefillResults = 2;
// The most columns of one prefill request (a sub-chunk), and the fewest a ring is built for: the
// helper Op's grouped route starts above the narrow one. Every prefill request takes the grouped
// route, whatever its width, and that route rounds each expert's contribution to BF16 before it
// sums them in FP32. A sub-chunk of at most kHelperRoundTokens columns is therefore less exact than
// a round of the same width, whose contributions stay FP32 on both cards; it is as exact as any
// wider prefill.
inline constexpr std::uint32_t kHelperPrefillMaxTokens = 4096;
inline constexpr std::uint32_t kHelperPrefillMinTokens = kHelperRoundTokens + 1;

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
