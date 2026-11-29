#pragma once

// The completion signal of the second-GPU expert-helper Ops (moe_helper_experts for
// Qwen3.8-Flash-Next, iq_clamped_experts_helper for DeepSeek-V4.1-Flash): pure host type, no
// device-runtime dependency. Each Op states the calls that accept a signal.

#include <cstdint>

namespace ninfer::ops {

/**
 * Completion signal of a helper Op call, for an observer on another agent (the expert-helper
 * mailbox's response publication word):
 *
 *   flag   U64, 8-byte aligned, may be host memory mapped into the device: receives *value.
 *   value  U64 [1], 8-byte aligned device memory, read on the device when the call executes.
 *
 * The call's last workgroup to finish stores *value to *flag with one system-scope release store,
 * after which the call writes no memory an observer may read: every store that precedes the call
 * in stream order and every store of the call's output (including mapped output) happens-before
 * any system-scope acquire that reads that value. A null flag means no signal.
 */
struct MoeHelperCompletionSignal {
    std::uint64_t* flag        = nullptr;
    const std::uint64_t* value = nullptr;
};

} // namespace ninfer::ops
