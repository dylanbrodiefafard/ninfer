#pragma once

// The shared DSA pool's idle pages as routed-expert copy slots: whole extents of consecutive pages
// that hold no KV are withheld from the pool and lent to the ExpertResidency, whose copy slots hold
// copies of host-pool records, and the pool takes them back before it maps their pages. A copied
// record keeps its durable host copy, so taking an extent back only drops copies.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"

#include "core/paged_kv_cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

/**
 * Lends the idle pages of the shared DSA pool to the routed-expert residency, in extents.
 *
 * Geometry. With P pool pages and E = kExtentPages, the region is the top X = floor(P / E)
 * extents: extent x covers pages first_page() + [x E, (x + 1) E), with first_page() = P - X E.
 * Pages below the region are never lent, and make_room takes back the extent nearest them first;
 * the pool's allocator maps the lowest free pages, so whole extents at the top stay free longest.
 * Within extent x every plane p contributes floor(E * page_bytes(p) / R) records of
 * R = ExpertResidency::kRecordBytes at plane(p).data + (first page of x) * page_bytes(p) + k R,
 * plane after plane in pool order. These S records per extent are copy slots S x + j of the
 * residency, so slot_addresses() lists S X addresses, each 256-byte aligned (plane bases, page
 * strides and R are multiples of 256), pairwise disjoint and inside one extent's pages.
 *
 * States. Every extent is CacheHeld (its pages withheld from the pool, its slots the residency's)
 * or KvLent (its pages returned to the pool, its slots borrowed out of the residency).
 * Construction starts every extent CacheHeld while the pool is idle and allocates no device
 * memory. Invariants: a CacheHeld extent has no mapped page, so no lane's block table names it,
 * and a KvLent extent's slots hold no copy and are never read through an expert table.
 *
 * Ordering. Extent transitions run on the compute stream in call order, between forward calls.
 * make_room has the store give the extents up (RoutedExpertStore::reclaim) before the caller maps
 * their pages: every reader of a dropped copy and every promotion into the extent precede the KV
 * writes that follow on the compute stream. Tier producers record each lane's last submitted copy
 * with record_tier_copy; before closing or shrinking that lane, the adapter calls wait_tier_copy
 * for its fence and drains any disk restore the lane owns. give_back then returns fully free
 * extents after those joins and the block-table unmap of State::close or State::resize; the
 * residency writes a returned slot only from a later prepare, whose host wait on the call's routed
 * ids follows all of that compute-stream work. DSA consumers never read a slot before writing it,
 * so pages taken back hold record bytes without zeroing. Not thread-safe; the pool and the
 * residency must outlive this object.
 */
class KvExtents {
public:
    // Pages of one extent: 26,112 tokens. A record is exactly 204 pages of a DSA code plane
    // (16,384 B per page) and 408 pages of the index-code plane (8,192 B per page), so an extent
    // holds two records in each code plane and one in the index-code plane: five per DSA layer,
    // 98.2% of the layer's 17.0 MB. The scale planes (256 B per page) hold none.
    static constexpr std::uint32_t kExtentPages = 408;

    KvExtents(PagedKVPool& pool, cudaStream_t stream, cudaStream_t copy_stream);

    KvExtents(const KvExtents&)            = delete;
    KvExtents& operator=(const KvExtents&) = delete;

    [[nodiscard]] std::uint32_t extent_pages() const noexcept { return kExtentPages; }

    [[nodiscard]] std::int32_t extents() const noexcept {
        return static_cast<std::int32_t>(lent_.size());
    }

    [[nodiscard]] std::int32_t slots_per_extent() const noexcept { return slots_per_extent_; }

    // The S X copy slot addresses in slot order, for ExpertResidency.
    [[nodiscard]] std::span<std::byte* const> slot_addresses() const noexcept { return addresses_; }

    // Extents that the residency holds.
    [[nodiscard]] std::int32_t held_extents() const noexcept {
        return static_cast<std::int32_t>(std::ranges::count(lent_, false));
    }

    // Extents the residency can hold now: CacheHeld ones, and KvLent ones whose pages are all
    // free. Free pages below the region and in partly mapped extents are not lendable.
    [[nodiscard]] std::int32_t lendable_extents() const noexcept;

    // Takes CacheHeld extents back, the lowest ones, until the pool has at least `pages` free pages
    // or every extent is lent. The store learns of all of them before any page returns, so that it
    // moves no copy from one into the next. Free plus withheld pages cover every materialization
    // the pool's entitlement admits, so a shortfall remains only for growth the pool refuses
    // anyway, which then fails with the pool's own error.
    void make_room(std::uint32_t pages, RoutedExpertStore& experts);

    // Lends fully free KvLent extents back to the residency, highest first, while at least one
    // extent of free pages remains outside them. That spare extent keeps a lane that grows and
    // shrinks across an extent boundary from taking back and lending the same extent every
    // request, which would drop its S copies each time.
    void give_back(RoutedExpertStore& experts);

    // Joins the event's previous record into the copy stream, then records the copy stream's
    // current work on it: the final use of a lane's pages and images by its tier copies.
    void record_tier_copy(cudaEvent_t done) const;
    // Enqueues the recorded use before subsequent compute, including unmapping and give_back.
    void wait_tier_copy(cudaEvent_t done) const;

private:
    [[nodiscard]] std::uint32_t extent_first_page(std::size_t extent) const noexcept;

    PagedKVPool& pool_;
    cudaStream_t stream_;
    cudaStream_t copy_stream_;
    std::uint32_t first_page_      = 0;
    std::int32_t slots_per_extent_ = 0;
    std::vector<std::byte*> addresses_;
    // Per extent: KvLent.
    std::vector<bool> lent_;
};

// The routed-expert tier's demand for KV extents, the Engine's idle-eviction measure: the extents
// whose copy slots the routable records outside the VRAM slots would fill, capped at the region.
struct FlexDemand {
    std::int32_t extents = 0;
};

[[nodiscard]] FlexDemand plan_flex_demand(const ExpertResidency& experts,
                                          const KvExtents& extents) noexcept;

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
