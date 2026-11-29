#pragma once

// Torn-word fuzz of the decode publication word (ninfer_expert_mailbox_test word-atomicity),
// shared by its CUDA and HIP kernels. One device republishes a mapped word with the values of
// writer steps 0, 1, 2, ... while the other polls it. Step i carries the sequence
// kFuzzBase + 1025 i, so both 32-bit halves of the word change on every step (sequence bits 0 and
// 10), and fields that are a fixed hash of i. A racing read that combines halves of two steps
// therefore fails fuzz_step, and one that returns an older step than a previous read fails the
// reader's monotonicity check.
#include "core/expert_mailbox_protocol.h"

#include <cstdint>

namespace ninfer::mailbox_fuzz {
inline constexpr std::uint64_t kFuzzBase   = (std::uint64_t{1} << 32) + 1;
inline constexpr std::uint64_t kFuzzStride = 1025;
// Steps whose sequences stay below kExpertSequenceLimit.
inline constexpr std::uint64_t kFuzzMaxSteps = (kExpertSequenceLimit - kFuzzBase) / kFuzzStride;

// Reader results, in device memory: reads issued, value changes observed, changes that skipped
// writer steps (the writer stored more than once between two reads, so its stores kept arriving
// while the reader's loads were in flight), values that are no writer step (tears), values older
// than an earlier observation, and 1 when the reader gave up waiting for the writer's stop flag.
struct FuzzResult {
    std::uint64_t reads, changes, skips, tears, regressions, timed_out;
};

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint64_t
fuzz_word(std::uint64_t step) noexcept {
    const std::uint64_t hash = (step + 1) * 0x9e3779b97f4a7c15ULL;
    return expert_decode_word(
        kFuzzBase + step * kFuzzStride, static_cast<std::uint32_t>(hash >> 58),
        static_cast<ExpertDecodeStatus>(1 + (hash >> 20) % 3),
        static_cast<std::uint32_t>(hash >> 40), static_cast<std::uint32_t>(hash >> 30));
}

// The writer step whose word is `word`, or -1 when no step has that word. The initial zero word
// is step -2 (before the first write).
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::int64_t
fuzz_step(std::uint64_t word) noexcept {
    if (word == 0) { return -2; }
    const std::uint64_t sequence = expert_decode_sequence(word);
    if (sequence < kFuzzBase || (sequence - kFuzzBase) % kFuzzStride != 0) { return -1; }
    const std::uint64_t step = (sequence - kFuzzBase) / kFuzzStride;
    return fuzz_word(step) == word ? static_cast<std::int64_t>(step) : -1;
}

static_assert(fuzz_step(fuzz_word(0)) == 0 && fuzz_step(fuzz_word(12345)) == 12345);
// Halves of consecutive steps never form a step.
static_assert(fuzz_step((fuzz_word(7) & 0xffffffff00000000ULL) | (fuzz_word(6) & 0xffffffffULL)) ==
              -1);
static_assert(fuzz_step((fuzz_word(6) & 0xffffffff00000000ULL) | (fuzz_word(7) & 0xffffffffULL)) ==
              -1);
} // namespace ninfer::mailbox_fuzz
