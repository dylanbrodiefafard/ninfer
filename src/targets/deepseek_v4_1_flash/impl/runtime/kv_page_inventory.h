#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// Host ownership of the compressed KV pages. Flex loans never count against admission; take()
// retires all loans through the highest selected extent before assigning any of its pages.
inline constexpr std::int32_t kFlexExtentPages = 1024;

class KvPageInventory {
public:
    KvPageInventory(std::int32_t pages, bool flex)
        : first_extent_page_(flex ? pages % kFlexExtentPages : pages),
          extent_free_(flex ? static_cast<std::size_t>(pages / kFlexExtentPages) : 0,
                       kFlexExtentPages),
          free_(static_cast<std::size_t>(pages)) {
        for (std::int32_t i = 0; i < pages; ++i) {
            free_[static_cast<std::size_t>(i)] = pages - 1 - i;
        }
    }

    [[nodiscard]] std::int32_t free_pages() const noexcept {
        return static_cast<std::int32_t>(free_.size());
    }

    [[nodiscard]] std::int32_t first_extent_page() const noexcept { return first_extent_page_; }

    [[nodiscard]] std::span<const std::int32_t> extent_free_pages() const noexcept {
        return extent_free_;
    }

    // count must fit in free_pages(). If reclaim throws, neither reservation changes. The
    // caller's vector lists a lane's pages in logical order, not necessarily physical order.
    void take(std::vector<std::int32_t>& owned, std::size_t count,
              const std::function<void(std::size_t)>& reclaim) {
        if (count == 0) { return; }
        owned.reserve(owned.size() + count);
        const auto highest = free_.at(free_.size() - count);
        if (const auto extent = extent_of(highest)) { reclaim(*extent); }
        for (std::size_t i = 0; i < count; ++i) {
            const auto page = free_.back();
            owned.push_back(page);
            if (const auto extent = extent_of(page)) { --extent_free_[*extent]; }
            free_.pop_back();
        }
    }

    void release(std::vector<std::int32_t>& owned) {
        const auto split = static_cast<std::ptrdiff_t>(free_.size());
        std::ranges::sort(owned, std::greater<>{});
        for (const auto page : owned) {
            if (const auto extent = extent_of(page)) { ++extent_free_[*extent]; }
        }
        free_.insert(free_.end(), owned.begin(), owned.end());
        std::inplace_merge(free_.begin(), free_.begin() + split, free_.end(), std::greater<>{});
        owned.clear();
    }

private:
    [[nodiscard]] std::optional<std::size_t> extent_of(std::int32_t page) const noexcept {
        if (page < first_extent_page_) { return std::nullopt; }
        return static_cast<std::size_t>((page - first_extent_page_) / kFlexExtentPages);
    }

    std::int32_t first_extent_page_;
    std::vector<std::int32_t> extent_free_;
    // Descending order puts the lowest free physical pages at the back, including after release.
    std::vector<std::int32_t> free_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
