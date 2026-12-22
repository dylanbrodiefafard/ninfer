#pragma once

#include <cstdint>

namespace ninfer::ops {

// BF16 magnitude bits (without the sign) of infinity; larger ones are NaNs.
inline constexpr std::uint16_t kBf16InfinityBits = 0x7F80;
// The magnitude limit of a check that is off: no value exceeds it.
inline constexpr std::uint16_t kPartialCheckOffLimit = 0x7FFF;

// What a PartialCheck found among the BF16 values a join added.
struct PartialFaultCounts {
    // Infinities and NaNs.
    std::uint32_t nonfinite;
    // Finite values above PartialCheck::magnitude_limit.
    std::uint32_t out_of_range;
};

/**
 * Optional validation of the BF16 remote partial a join Op adds (iq_pair_mailbox_acquire_join,
 * iq_expert_join and mhc_write). Every value the join adds, and no other, is classified; the sum
 * itself is unchanged. A default-constructed check is off.
 *
 * For each kind found, the Op adds the number of values to *counts and then stores 1 to *raised.
 * It only ever writes on a finding, so a clean join performs no extra memory access. The counts
 * are totals over every join since the owner last cleared them (modulo 2^32).
 *
 * `counts` is device memory; `raised` is the device address of a mapped host word, so the host
 * learns of a finding from its own memory once it has joined the stream. The owner clears both only
 * while no join is in flight. Both or neither are set, 4-byte aligned, disjoint from every other
 * operand and live until the stream work is done.
 */
struct PartialCheck {
    PartialFaultCounts* counts = nullptr;
    std::uint32_t* raised      = nullptr;
    // The largest plausible magnitude as BF16 bits, below kBf16InfinityBits when the check is on.
    std::uint16_t magnitude_limit = kPartialCheckOffLimit;
};

} // namespace ninfer::ops
