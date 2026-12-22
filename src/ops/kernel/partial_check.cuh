#pragma once

// ninfer::ops - classification of the BF16 values of a remote partial
// (include/ninfer/ops/partial_check.h), shared by the join kernels.

#include "ninfer/ops/partial_check.h"

#include <cuda/atomic>

#include <cstdint>

namespace ninfer::ops::detail {

// True when any of the eight BF16 values of `bits` has a magnitude above the check's limit, which
// covers the infinities and NaNs. Per 16-bit half, magnitude + (0x7FFF - limit) reaches bit 15
// exactly when magnitude > limit, and never carries out of the half (both terms are at most
// 0x7FFF). It is always false for a check that is off.
__device__ __forceinline__ bool partial_suspect(const PartialCheck& check, uint4 bits) {
    constexpr std::uint32_t kMagnitudes = 0x7FFF7FFFU;
    constexpr std::uint32_t kExceeds    = 0x80008000U;
    const std::uint32_t bias            = (0x7FFFU - check.magnitude_limit) * 0x00010001U;
    return ((((bits.x & kMagnitudes) + bias) | ((bits.y & kMagnitudes) + bias) |
             ((bits.z & kMagnitudes) + bias) | ((bits.w & kMagnitudes) + bias)) &
            kExceeds) != 0U;
}

// The cold path of a check that is on: classifies the eight values and reports them. The counters
// are device memory, so threads add atomically; `raised` is mapped host memory, on which every
// writer stores the same value (atomic read-modify-writes are not supported there).
__device__ __forceinline__ void count_partial_faults(const PartialCheck& check, uint4 bits) {
    std::uint32_t nonfinite     = 0;
    std::uint32_t out_of_range  = 0;
    const std::uint32_t pairs[] = {bits.x, bits.y, bits.z, bits.w};
    for (const std::uint32_t pair : pairs) {
        for (const std::uint32_t half : {pair & 0x7FFFU, (pair >> 16U) & 0x7FFFU}) {
            if (half >= kBf16InfinityBits) {
                ++nonfinite;
            } else if (half > check.magnitude_limit) {
                ++out_of_range;
            }
        }
    }
    if (nonfinite != 0U) { atomicAdd(&check.counts->nonfinite, nonfinite); }
    if (out_of_range != 0U) { atomicAdd(&check.counts->out_of_range, out_of_range); }
    if ((nonfinite | out_of_range) != 0U) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(*check.raised)
            .store(1U, cuda::memory_order_relaxed);
    }
}

} // namespace ninfer::ops::detail
