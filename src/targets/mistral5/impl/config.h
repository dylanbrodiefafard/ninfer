#pragma once

// Mistral 5 family constants derived from the leaf's geometry (impl/leaf.h), shared by the lane
// state, the forward pass, the Program and the Engine adapter.

#include "targets/mistral5/impl/leaf.h"

#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Concurrent requests a Program serves at most: the Engine's concurrency bound.
inline constexpr std::int32_t kMaxLanes = static_cast<std::int32_t>(kMaximumConcurrency);
// Rows of the vocabulary head and the sampling token domain: every row is a tokenizer id.
inline constexpr std::int32_t kVocabRows   = Geometry::vocab_rows;
inline constexpr std::int32_t kTokenDomain = Geometry::vocab_rows;
// U32 words of one lane's token-eligibility bitset.
inline constexpr std::int32_t kAllowedTokenWords = (kTokenDomain + 31) / 32;
// Draft tokens of one speculative round at most (the MTP head's depth), and the columns a round
// verifies per lane: the anchor, then its drafts.
inline constexpr std::int32_t kMaxDrafts   = Geometry::mtp_depth;
inline constexpr std::int32_t kVerifyWidth = kMaxDrafts + 1;

// Whether the Program runs the MTP drafter (startup-fixed): the lanes then carry its state, and
// its routed layer is the hottest of the record bank.
enum class MtpExecution : std::uint8_t { Disabled, Enabled };

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
