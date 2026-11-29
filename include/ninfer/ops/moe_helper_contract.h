#pragma once

// Pure host constants of the Qwen3.8-Flash-Next expert-helper split, shared by the CUDA
// partition, local-partial and join Ops and the HIP helper Op
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md). No device-runtime dependency.

#include "ninfer/ops/moe_expert_record.h"

#include <cstdint>

namespace ninfer::ops {

// Tokens of one helper round (one decode or verify round of up to twelve requests, eight chain
// columns each), route entries per token (moe_route's top-k), and the routed experts of one layer.
inline constexpr std::int32_t kMoeHelperMaxTokens      = 96;
inline constexpr std::int32_t kMoeHelperRoutesPerToken = 10;
inline constexpr std::int32_t kMoeHelperExperts        = 512;

// Largest max_tokens of moe_helper_experts' persistent route (a decode or narrow verification
// round), the only route with a completion signal. Wider calls (verification rounds up to
// kMoeHelperMaxTokens, and prefill chunks) take the grouped route, the only one that also offers
// the BF16 return and the A8 profile.
inline constexpr std::int32_t kMoeHelperPersistentMaxTokens = 48;

// The persistent route is exactly the FP32-contribution band of the shared contribution storage
// profile (ninfer/ops/moe_expert_record.h): rounds of at most 48 columns sum FP32 contributions on
// both cards, and every wider call (the grouped route: verification rounds up to
// kMoeHelperMaxTokens and prefill chunks) stores BF16 contributions on both cards.
static_assert(kMoeHelperPersistentMaxTokens == kMoeFp32ContributionMaxTokens);

// Expert id of a compact route entry the helper does not own. Every id outside [0,512) is
// inactive; this is the value producers write.
inline constexpr std::int32_t kMoeHelperInactiveExpert = -1;

// A per-layer expert bitset is U32 [16]: bit e % 32 of word e / 32 is set when expert e is local
// (resident on or streamed to the RTX 5090) and clear when the helper owns it.
inline constexpr std::int32_t kMoeExpertMaskWords = kMoeHelperExperts / 32;

// The card that runs a decode or verification route whose record is resident both on the RTX 5090
// (a mirror in one of its slots) and on helper h (its master copy), stored as the I32 word
// moe_expert_partition reads: Primary is 0 and Helper(h) is h + 1. One helper exists, so Helper0
// is the only helper value.
enum class MoeMirrorSide : std::int32_t { Primary = 0, Helper0 = 1 };

} // namespace ninfer::ops
