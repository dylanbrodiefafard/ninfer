#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::targets::qwen3_8_flash_next {

// Free primary bytes a helper Program keeps when it sizes the fixed expert pools from the free
// memory after its graph set is uploaded (the graphs themselves are measured, not budgeted). Every
// later primary allocation comes out of it: the device mappings of the pinned tail store and of the
// Engine's checkpoint and RAM-tier arenas, the KV disk tier's page staging, kernels outside the
// graphs that load on first launch, and allocation granularity. The expert-helper qualification
// in docs/maintainer/qwen3.8-flash-next-plan.md measures what they take.
inline constexpr std::size_t kHelperCudaHeadroomBytes = std::size_t{128} << 20;

// Helper startup could not fit its CUDA Graphs or its fixed expert pools in the primary's memory.
class StartupMemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The CUDA Graphs a helper Forward uploads at construction: their count and the device-wide free
// bytes before the first capture and after the last upload. bytes() is the difference, which also
// includes any other process's allocations in between (zero if free memory grew).
struct GraphMemory {
    std::size_t count             = 0;
    std::size_t free_before_bytes = 0;
    std::size_t free_after_bytes  = 0;

    [[nodiscard]] std::size_t bytes() const noexcept {
        return free_before_bytes > free_after_bytes ? free_before_bytes - free_after_bytes : 0;
    }
};

// The fixed expert-pool budget from `free_bytes`, the device free bytes after the graph set is
// uploaded: requested_bytes, or every byte above kHelperCudaHeadroomBytes when it is empty. Throws
// StartupMemoryError when free_bytes is below the headroom, when the request exceeds free_bytes
// minus the headroom, or when the automatic budget would be zero.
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
