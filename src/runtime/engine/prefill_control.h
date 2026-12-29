#pragma once

#include <algorithm>
#include <cstdint>

namespace ninfer::runtime {

inline constexpr std::uint32_t kPrefillChunkQuantum = 128;

template <class Package>
inline constexpr bool kSupportsServingPrefillControl =
    requires { requires Package::supports_serving_prefill_control; };

[[nodiscard]] constexpr bool valid_prefill_chunk(std::uint32_t tokens,
                                                 std::uint32_t startup_limit) noexcept {
    return tokens != 0 && tokens <= startup_limit && tokens % kPrefillChunkQuantum == 0;
}

// With a switch, one startup-width step (or one decoded token) is represented by this many
// quanta. Plan totals and cached backfill credits never depend on the selected runtime width.
[[nodiscard]] constexpr std::uint64_t prefill_work_scale(std::uint32_t startup_chunk) noexcept {
    return startup_chunk / kPrefillChunkQuantum;
}

[[nodiscard]] constexpr std::uint64_t planned_prefill_work(std::uint32_t suffix,
                                                           std::uint32_t startup_chunk) noexcept {
    const auto steps = (std::uint64_t{suffix} + startup_chunk - 1) / startup_chunk;
    return std::max(std::uint64_t{1}, steps) * prefill_work_scale(startup_chunk);
}

// Earlier dispatches are aligned to a quantum. The final dispatch consumes the rounding in
// the startup-sized plan, including a full startup step for an exact hit (sampling only).
[[nodiscard]] constexpr std::uint64_t prefill_dispatch_work(std::uint32_t suffix,
                                                            std::uint32_t already_processed,
                                                            std::uint32_t dispatched,
                                                            std::uint32_t startup_chunk) noexcept {
    if (dispatched == suffix - already_processed) {
        return planned_prefill_work(suffix, startup_chunk) -
               already_processed / kPrefillChunkQuantum;
    }
    return dispatched / kPrefillChunkQuantum;
}

[[nodiscard]] constexpr std::uint32_t prefill_dispatch_tokens(std::uint32_t remaining,
                                                              std::uint32_t chunk) noexcept {
    return std::min(remaining, chunk);
}

} // namespace ninfer::runtime
