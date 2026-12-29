#pragma once

// Mistral 5 family constants derived from the leaf's geometry (impl/leaf.h), shared by the lane
// state, the forward pass, the Program and the Engine adapter.

#include "targets/mistral5/impl/leaf.h"

#include "ninfer/types.h"

#include <algorithm>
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
// Packed columns (rows times width) of one decode or verification round at most. Up to 48 columns
// every MXFP8 projection reads its weights once and the routed experts sum FP32 contributions;
// wider calls read them twice and round the contributions to BF16.
inline constexpr std::int32_t kMaxRoundColumns = 48;
static_assert(kMaxLanes <= kMaxRoundColumns);

// Drafts per row at most in a round of `rows` active rows, rows in [1, kMaxLanes]: the widest
// count, up to kMaxDrafts, whose round stays within kMaxRoundColumns.
[[nodiscard]] constexpr std::int32_t round_draft_limit(std::int32_t rows) noexcept {
    return std::min(kMaxDrafts, kMaxRoundColumns / rows - 1);
}

// Packed columns of any round over at most `lanes` rows.
[[nodiscard]] constexpr std::int32_t max_round_columns(std::int32_t lanes) noexcept {
    return std::min(lanes * kVerifyWidth, kMaxRoundColumns);
}

// Whether the Program runs the MTP drafter (startup-fixed): the lanes then carry its state, and
// its routed layer is the hottest of the record bank.
enum class MtpExecution : std::uint8_t { Disabled, Enabled };

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
