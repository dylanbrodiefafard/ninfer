#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::targets::qwen3_8_flash_next {

// Headroom on the primary *after* the graphs and fixed expert pools. This is slack for
// allocation granularity and CUDA runtime work, not a budget for instantiating graphs.
inline constexpr std::size_t kHelperCudaHeadroomBytes = std::size_t{128} << 20;

class StartupMemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct GraphMemory {
    std::size_t count             = 0;
    std::size_t free_before_bytes = 0;
    std::size_t free_after_bytes  = 0;

    [[nodiscard]] std::size_t bytes() const noexcept {
        return free_before_bytes > free_after_bytes ? free_before_bytes - free_after_bytes : 0;
    }
};

// Called on a snapshot taken after graph upload and other persistent primary allocations.
// An explicit zero is allowed (no fixed pool); auto must have room to plan one.
[[nodiscard]] inline std::size_t
helper_fixed_cache_budget(std::size_t free_bytes, std::optional<std::size_t> requested_bytes) {
    if (free_bytes < kHelperCudaHeadroomBytes ||
        (!requested_bytes && free_bytes == kHelperCudaHeadroomBytes) ||
        requested_bytes.value_or(0) > free_bytes - kHelperCudaHeadroomBytes) {
        throw StartupMemoryError(
            "Flash-Next helper: " + std::to_string(free_bytes) +
            " free primary bytes after CUDA Graph capture cannot fit the fixed expert cache and " +
            std::to_string(kHelperCudaHeadroomBytes) + " bytes of runtime headroom");
    }
    return requested_bytes.value_or(free_bytes - kHelperCudaHeadroomBytes);
}

} // namespace ninfer::targets::qwen3_8_flash_next
