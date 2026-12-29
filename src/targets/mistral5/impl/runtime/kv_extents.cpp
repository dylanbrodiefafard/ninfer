#include "targets/mistral5/impl/runtime/kv_extents.h"

#include "core/device.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kSlotAlignment = 256;

// Bytes of one page in a PageMajor plane: the stride between consecutive pages.
std::size_t plane_page_bytes(const Tensor& plane) {
    if (plane.nb[3] <= 0) { throw std::logic_error("KvExtents: invalid plane page stride"); }
    return static_cast<std::size_t>(plane.nb[3]);
}

} // namespace

KvExtents::KvExtents(PagedKVPool& pool, cudaStream_t stream, cudaStream_t copy_stream)
    : pool_(pool), stream_(stream), copy_stream_(copy_stream) {
    if (pool.plane_order() != PagedKVPlaneOrder::PageMajor) {
        throw std::invalid_argument("KvExtents: the pool must be PageMajor");
    }
    if (pool.mapped_pages() != 0 || pool.entitled_pages() != 0 || pool.withheld_pages() != 0) {
        throw std::invalid_argument("KvExtents: the pool must be idle");
    }
    constexpr std::size_t record = ExpertResidency::kRecordBytes;
    std::vector<std::size_t> records_per_plane(pool.plane_count());
    std::size_t per_extent = 0;
    for (std::size_t p = 0; p < pool.plane_count(); ++p) {
        records_per_plane[p] = std::size_t{kExtentPages} * plane_page_bytes(pool.plane(p)) / record;
        per_extent += records_per_plane[p];
    }
    const std::uint32_t pages = pool.page_group_count();
    const std::uint32_t count = per_extent == 0 ? 0 : pages / kExtentPages;
    first_page_               = pages - count * kExtentPages;
    if (std::size_t{count} * per_extent >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("KvExtents: too many copy slots");
    }
    slots_per_extent_ = static_cast<std::int32_t>(per_extent);

    addresses_.reserve(std::size_t{count} * per_extent);
    for (std::uint32_t x = 0; x < count; ++x) {
        const std::uint32_t first = extent_first_page(x);
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            const Tensor& plane     = pool.plane(p);
            const std::size_t bytes = plane_page_bytes(plane);
            std::byte* const base =
                static_cast<std::byte*>(plane.data) + std::size_t{first} * bytes;
            for (std::size_t k = 0; k < records_per_plane[p]; ++k) {
                std::byte* const slot = base + k * record;
                if (reinterpret_cast<std::uintptr_t>(slot) % kSlotAlignment != 0) {
                    throw std::logic_error("KvExtents: a copy slot is not 256-byte aligned");
                }
                addresses_.push_back(slot);
            }
        }
        pool_.withhold_pages(first, kExtentPages);
    }
    lent_.assign(count, false);
}

std::uint32_t KvExtents::extent_first_page(std::size_t extent) const noexcept {
    return first_page_ + static_cast<std::uint32_t>(extent) * kExtentPages;
}

std::int32_t KvExtents::lendable_extents() const noexcept {
    std::int32_t count = 0;
    for (std::size_t x = 0; x < lent_.size(); ++x) {
        if (!lent_[x] || pool_.pages_free(extent_first_page(x), kExtentPages)) { ++count; }
    }
    return count;
}

void KvExtents::make_room(std::uint32_t pages, RoutedExpertStore& experts) {
    std::vector<std::int32_t> taken;
    for (std::size_t x = 0; x < lent_.size(); ++x) {
        const std::uint64_t free = pool_.free_pages() + std::uint64_t{kExtentPages} * taken.size();
        if (free >= pages) { break; }
        if (!lent_[x]) { taken.push_back(static_cast<std::int32_t>(x)); }
    }
    if (taken.empty()) { return; }
    experts.reclaim(taken, stream_);
    for (const std::int32_t extent : taken) {
        const auto x = static_cast<std::size_t>(extent);
        pool_.restore_pages(extent_first_page(x), kExtentPages);
        lent_[x] = true;
    }
}

void KvExtents::give_back(RoutedExpertStore& experts) {
    std::vector<std::int32_t> returned;
    // Lending x withholds E free pages, so at least E stay free while 2 E are free before it.
    for (std::size_t x = lent_.size(); x-- > 0 && pool_.free_pages() >= 2 * kExtentPages;) {
        if (!lent_[x] || !pool_.pages_free(extent_first_page(x), kExtentPages)) { continue; }
        pool_.withhold_pages(extent_first_page(x), kExtentPages);
        returned.push_back(static_cast<std::int32_t>(x));
        lent_[x] = false;
    }
    if (!returned.empty()) { experts.return_extents(returned, stream_); }
}

void KvExtents::record_tier_copy(cudaEvent_t done) const {
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, done, 0));
    CUDA_CHECK(cudaEventRecord(done, copy_stream_));
}

void KvExtents::wait_tier_copy(cudaEvent_t done) const {
    CUDA_CHECK(cudaStreamWaitEvent(stream_, done, 0));
}

FlexDemand plan_flex_demand(const ExpertResidency& experts, const KvExtents& extents) noexcept {
    const std::int64_t per_extent = extents.slots_per_extent();
    if (per_extent == 0) { return {}; }
    const std::int64_t wanted = (experts.copyable_records() + per_extent - 1) / per_extent;
    return FlexDemand{
        .extents = static_cast<std::int32_t>(std::min<std::int64_t>(wanted, extents.extents()))};
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
