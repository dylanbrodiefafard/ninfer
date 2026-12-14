#pragma once

#include "core/paged_kv_cache.h"

#include <functional>
#include <optional>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {

inline constexpr std::uint32_t kFlexExtentPages = 1024;

// Whole physical runs at the high end of the DeepSeek KV pool. The pool outlives this view
// and owns all page state. Only this view withholds or restores its runs, at settled boundaries.
class KvFlexExtents {
public:
    using ExtentAction = std::function<void(std::size_t)>;

    explicit KvFlexExtents(PagedKVPool& pool) : pool_(pool) {
        for (std::size_t x = 0; x < count(); ++x) {
            pool_.withhold_pages(first_page(x), kFlexExtentPages);
        }
    }

    [[nodiscard]] std::size_t count() const noexcept {
        return pool_.page_group_count() / kFlexExtentPages;
    }

    [[nodiscard]] std::uint32_t first_page(std::size_t extent) const noexcept {
        return pool_.page_group_count() % kFlexExtentPages +
               static_cast<std::uint32_t>(extent) * kFlexExtentPages;
    }

    // The next mapping takes `pages` lowest physical IDs, including loans. Retire all crossed
    // loans in one publication before returning any pages to the allocator. If retirement
    // fails, no borrowed page becomes mappable.
    void reclaim_for(std::uint32_t pages, const ExtentAction& retire_through) {
        std::optional<std::size_t> highest;
        std::uint32_t reclaimed = 0;
        for (std::size_t x = 0; x < count(); ++x) {
            const auto first = first_page(x);
            if (pool_.free_pages_before(first) + reclaimed >= pages) { break; }
            if (pool_.page_withheld(first)) {
                highest = x;
                reclaimed += kFlexExtentPages;
            }
        }
        if (!highest) { return; }
        if (!retire_through) { throw std::logic_error("DeepSeek KV: no flex retirement callback"); }
        retire_through(*highest);
        for (std::size_t x = 0; x <= *highest; ++x) {
            const auto first = first_page(x);
            if (pool_.page_withheld(first)) { pool_.restore_pages(first, kFlexExtentPages); }
        }
    }

    // At each returned run, `lend` exposes the withheld bytes to the mirror directory. It must
    // order the borrower's writes after the previous KV readers, including tier copies.
    void lend_free(const ExtentAction& lend) {
        for (std::size_t x = 0; x < count(); ++x) {
            const auto first = first_page(x);
            if (!pool_.pages_free(first, kFlexExtentPages)) { continue; }
            pool_.withhold_pages(first, kFlexExtentPages);
            lend(x);
        }
    }

private:
    PagedKVPool& pool_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
