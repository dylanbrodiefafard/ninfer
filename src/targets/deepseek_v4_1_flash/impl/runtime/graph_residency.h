#pragma once

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

enum class GraphFamily : std::uint8_t { Verify, Speculative };

// One lazily captured shape: the graphs that a round of `batch` rows x `width` columns needs
// together, with or without the mirror partitions.
struct GraphShape {
    GraphFamily family = GraphFamily::Speculative;
    std::int32_t batch = 0;
    std::int32_t width = 0;
    bool mirrored      = false;

    friend auto operator<=>(const GraphShape&, const GraphShape&) = default;
};

/**
 * Chooses which lazily captured shapes keep their CUDA Graph executables.
 *
 * Destroying an executable does not raise the free device memory that cudaMemGetInfo reports: the
 * driver keeps the memory and reuses it for later executables. cudaDeviceGraphMemTrim does not
 * return it either, because it covers only the memory of graph allocation nodes, which these
 * graphs do not have. Evicting until free memory rises would thus empty the cache. This
 * policy grows the cache while free memory is at or above the floor. Below the floor, a new shape
 * replaces the least recently used one, so that its executables take the pooled memory. If free
 * memory still falls during such a build, one more shape is evicted, which leaves the pool room
 * for differences in size. Every eviction is thus paid for by a build, and the resident count
 * settles. The builds that first cross the floor may overshoot it by their own size.
 *
 * The policy holds no CUDA state. Each member that returns a shape has removed it from the
 * resident set, and the caller must destroy that shape's executables before building another. The
 * shape being built is never returned. Single-threaded, like the Program that owns it.
 */
class GraphResidency {
public:
    explicit GraphResidency(std::size_t free_floor_bytes) noexcept : floor_(free_floor_bytes) {}

    // Makes `shape` the most recently used. Returns true if it was not resident, in which case the
    // caller builds it between begin_build() and finish_build().
    [[nodiscard]] bool use(const GraphShape& shape) {
        const auto at = std::find(resident_.begin(), resident_.end(), shape);
        if (at == resident_.end()) {
            resident_.push_back(shape);
            return true;
        }
        std::rotate(at, at + 1, resident_.end());
        return false;
    }

    // Starts a build with `free_bytes` of device memory free. `building` is the resident shape
    // being built, or null for a graph outside the cache. Returns the shape to replace, if any.
    [[nodiscard]] std::optional<GraphShape> begin_build(const GraphShape* building,
                                                        std::size_t free_bytes) noexcept {
        build_free_ = free_bytes;
        return free_bytes < floor_ ? evict_oldest(building) : std::nullopt;
    }

    // Whether a build was begun and not finished; a build that threw stays pending.
    [[nodiscard]] bool building() const noexcept { return build_free_.has_value(); }

    // Ends the build begun last. Returns the shape to evict if the build started below the floor
    // and took more memory from the device.
    [[nodiscard]] std::optional<GraphShape> finish_build(const GraphShape* building,
                                                         std::size_t free_bytes) noexcept {
        const auto before = build_free_;
        build_free_.reset();
        return before && *before < floor_ && free_bytes < *before ? evict_oldest(building)
                                                                  : std::nullopt;
    }

    // The least recently used shape other than `keep`, to retry a failed device allocation;
    // nullopt when no other shape is resident.
    [[nodiscard]] std::optional<GraphShape> evict_oldest(const GraphShape* keep) noexcept {
        const auto oldest =
            std::find_if(resident_.begin(), resident_.end(), [&](const GraphShape& shape) {
                return keep == nullptr || shape != *keep;
            });
        if (oldest == resident_.end()) { return std::nullopt; }
        const GraphShape victim = *oldest;
        resident_.erase(oldest);
        return victim;
    }

    // Removes a shape that will run without graphs.
    void forget(const GraphShape& shape) noexcept { std::erase(resident_, shape); }

    [[nodiscard]] std::size_t resident() const noexcept { return resident_.size(); }

private:
    std::size_t floor_;
    // Least recently used first.
    std::vector<GraphShape> resident_;
    // Free device memory at the start of the pending build.
    std::optional<std::size_t> build_free_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
