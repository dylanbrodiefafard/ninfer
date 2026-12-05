#pragma once

// Qwen4-35B-A3B's per-batch DFlash2 speculation table, supplied to the Qwen4-family speculation
// policy (NINFER_QWEN4_LEAF_SPECULATION). No arm is measured on this target yet (plans/
// qwen4-35b-a3b.md, S7 and S8 measure them), so every batch size defaults to K0 and the adaptive
// path drafts nothing; fixed arms still run.

#include "targets/qwen4/impl/runtime/speculative_batch_policy.h"

#include <array>
#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b::detail {

inline constexpr std::array<SpeculativeBatchPolicy, 1> kPrimaryOnlyRows{{{0, {}, {}}}};
inline constexpr std::array<std::uint8_t, kMaxLanes> kPrimaryOnlyRowOfBatch{};

} // namespace ninfer::targets::qwen4_35b_a3b::detail
