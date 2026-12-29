#include "core/paged_kv_cache.h"

#include "core/device.h"
#include "core/host_copy.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

std::int32_t checked_i32(std::uint32_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(label) + " must fit positive int32");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    if (tokens == 0) { return 0; }
    return 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

namespace {

void validate_distinct_pools(std::span<const PagedKVReservation> reservations) {
    for (std::size_t i = 0; i < reservations.size(); ++i) {
        if (reservations[i].pool == nullptr || reservations[i].page_entitlement == 0) {
            throw std::invalid_argument("Paged KV reservation must name a pool and pages");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (reservations[i].pool == reservations[j].pool) {
                throw std::invalid_argument("Paged KV bundle contains the same pool twice");
            }
        }
    }
}

} // namespace

PagedKVPoolLayout plan_paged_kv_pool(LayoutBuilder& builder, const PagedKVPoolSpec& spec) {
    const std::int32_t physical_pages = checked_i32(spec.page_group_count, "Paged KV page count");
    const std::int32_t logical_pages =
        checked_i32(spec.logical_page_capacity, "Paged KV logical page capacity");
    if (spec.table_rows <= 0) {
        throw std::invalid_argument("Paged KV table row count must be positive");
    }
    if (spec.planes.empty()) { throw std::invalid_argument("Paged KV pool must contain planes"); }

    PagedKVPoolLayout layout;
    LayoutBuilder host_builder;
    layout.spec = spec;
    layout.planes.reserve(spec.planes.size());
    for (std::size_t index = 0; index < spec.planes.size(); ++index) {
        const PagedKVPlaneSpec& plane = spec.planes[index];
        if (plane.leading_extent <= 0 || plane.head_extent <= 0) {
            throw std::invalid_argument("Paged KV plane extents must be positive");
        }
        const std::string label = "Paged KV plane " + std::to_string(index);
        PagedKVPlaneLayout planned;
        planned.spec = plane;
        LayoutBuilder& target =
            plane.placement == PagedKVPlacement::Device ? builder : host_builder;
        if (spec.plane_order == PagedKVPlaneOrder::PageMajor) {
            planned.storage = target.add_tensor(
                plane.dtype,
                {plane.leading_extent, kPagedKVPageSize, plane.head_extent, physical_pages},
                plane.alignment, label);
        } else {
            planned.storage = target.add_tensor(
                plane.dtype,
                {plane.leading_extent, kPagedKVPageSize, physical_pages, plane.head_extent},
                plane.alignment, label);
        }
        layout.planes.push_back(planned);
    }
    layout.block_tables = builder.add_tensor(DType::I32, {logical_pages, spec.table_rows}, 256,
                                             "Paged KV block tables");
    layout.host_bytes   = host_builder.finish(1, "Paged KV host planes");
    return layout;
}

std::size_t PagedKVPoolLayout::payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const PagedKVPlaneLayout& plane : planes) { total += plane.storage.region.bytes; }
    return total;
}

std::size_t PagedKVPoolLayout::metadata_bytes() const noexcept { return block_tables.region.bytes; }

PagedKVPool::PagedKVPool(DeviceSpan backing, const PagedKVPoolLayout& layout)
    : spec_(layout.spec), block_tables_(layout.block_tables.bind(backing)),
      row_in_use_(static_cast<std::size_t>(layout.spec.table_rows), false),
      page_withheld_(layout.spec.page_group_count, false) {
    if (layout.planes.size() != spec_.planes.size() || layout.planes.empty()) {
        throw std::invalid_argument("Paged KV layout plane inventory is inconsistent");
    }
    if (block_tables_.dtype != DType::I32 ||
        block_tables_.ne[0] !=
            checked_i32(spec_.logical_page_capacity, "Paged KV logical page capacity") ||
        block_tables_.ne[1] != spec_.table_rows) {
        throw std::logic_error("Paged KV block-table layout is inconsistent");
    }

    DeviceSpan host_span;
    if (layout.host_bytes != 0) {
        host_backing_.emplace(layout.host_bytes);
        host_span = DeviceSpan{host_backing_->data(), host_backing_->size()};
    }
    planes_.reserve(layout.planes.size());
    for (std::size_t index = 0; index < layout.planes.size(); ++index) {
        const PagedKVPlaneLayout& plane = layout.planes[index];
        if (plane.spec.dtype != spec_.planes[index].dtype ||
            plane.spec.leading_extent != spec_.planes[index].leading_extent ||
            plane.spec.head_extent != spec_.planes[index].head_extent ||
            plane.spec.placement != spec_.planes[index].placement) {
            throw std::logic_error("Paged KV plane layout does not match its spec");
        }
        planes_.push_back(plane.storage.bind(
            plane.spec.placement == PagedKVPlacement::Device ? backing : host_span));
    }

    free_page_ids_.reserve(spec_.page_group_count);
    for (std::uint32_t page = 0; page < spec_.page_group_count; ++page) {
        free_page_ids_.push_back(static_cast<std::int32_t>(page));
    }
}

std::uint32_t PagedKVPool::page_group_count() const noexcept { return spec_.page_group_count; }

std::uint32_t PagedKVPool::logical_page_capacity() const noexcept {
    return spec_.logical_page_capacity;
}

std::int32_t PagedKVPool::table_row_count() const noexcept { return spec_.table_rows; }

std::size_t PagedKVPool::plane_count() const noexcept { return planes_.size(); }

PagedKVPlaneOrder PagedKVPool::plane_order() const noexcept { return spec_.plane_order; }

const Tensor& PagedKVPool::plane(std::size_t index) const { return planes_.at(index); }

PagedKVPlacement PagedKVPool::plane_placement(std::size_t index) const {
    return spec_.planes.at(index).placement;
}

const Tensor& PagedKVPool::block_tables() const noexcept { return block_tables_; }

Tensor PagedKVPool::block_table_row(std::int32_t row) const {
    if (row < 0 || row >= table_row_count()) {
        throw std::out_of_range("Paged KV block-table row out of range");
    }
    return block_tables_.slice(1, row, 1).view(
        {static_cast<std::int32_t>(logical_page_capacity())});
}

std::uint32_t PagedKVPool::entitled_pages() const noexcept { return entitled_pages_; }

std::uint32_t PagedKVPool::mapped_pages() const noexcept { return mapped_pages_; }

std::uint32_t PagedKVPool::free_pages() const noexcept {
    return static_cast<std::uint32_t>(free_page_ids_.size());
}

std::uint32_t PagedKVPool::withheld_pages() const noexcept { return withheld_pages_; }

bool PagedKVPool::pages_free(std::uint32_t first, std::uint32_t count) const noexcept {
    if (count == 0 || first >= page_group_count() || count > page_group_count() - first) {
        return false;
    }
    // The free set is sorted and duplicate-free, so the run is free exactly when its first page
    // is present and the following count - 1 entries continue it.
    const auto it        = std::lower_bound(free_page_ids_.begin(), free_page_ids_.end(),
                                            static_cast<std::int32_t>(first));
    const auto available = static_cast<std::size_t>(free_page_ids_.end() - it);
    return available >= count && *it == static_cast<std::int32_t>(first) &&
           *(it + static_cast<std::ptrdiff_t>(count - 1)) ==
               static_cast<std::int32_t>(first + count - 1);
}

void PagedKVPool::withhold_pages(std::uint32_t first, std::uint32_t count) {
    if (!pages_free(first, count)) {
        throw std::invalid_argument("Paged KV withheld run must consist of free pages");
    }
    const auto begin = std::lower_bound(free_page_ids_.begin(), free_page_ids_.end(),
                                        static_cast<std::int32_t>(first));
    free_page_ids_.erase(begin, begin + static_cast<std::ptrdiff_t>(count));
    for (std::uint32_t page = first; page < first + count; ++page) { page_withheld_[page] = true; }
    withheld_pages_ += count;
}

void PagedKVPool::restore_pages(std::uint32_t first, std::uint32_t count) {
    if (count == 0 || first >= page_group_count() || count > page_group_count() - first ||
        !std::all_of(page_withheld_.begin() + static_cast<std::ptrdiff_t>(first),
                     page_withheld_.begin() + static_cast<std::ptrdiff_t>(first) +
                         static_cast<std::ptrdiff_t>(count),
                     [](bool withheld) { return withheld; })) {
        throw std::invalid_argument("Paged KV restored run must consist of withheld pages");
    }
    // A withheld run holds no free id, so it inserts as one block at its sorted position. The free
    // set reserved every page at construction, so the insertion allocates nothing and cannot throw:
    // a borrower may enqueue device work for the run before restoring it.
    const auto position =
        static_cast<std::size_t>(std::lower_bound(free_page_ids_.begin(), free_page_ids_.end(),
                                                  static_cast<std::int32_t>(first)) -
                                 free_page_ids_.begin());
    const std::size_t old_size = free_page_ids_.size();
    free_page_ids_.resize(old_size + count);
    std::move_backward(free_page_ids_.begin() + static_cast<std::ptrdiff_t>(position),
                       free_page_ids_.begin() + static_cast<std::ptrdiff_t>(old_size),
                       free_page_ids_.end());
    for (std::uint32_t offset = 0; offset < count; ++offset) {
        free_page_ids_[position + offset] = static_cast<std::int32_t>(first + offset);
    }
    for (std::uint32_t page = first; page < first + count; ++page) { page_withheld_[page] = false; }
    withheld_pages_ -= count;
}

bool PagedKVPool::can_reserve(std::uint32_t page_entitlement) const noexcept {
    return page_entitlement != 0 && page_entitlement <= logical_page_capacity() &&
           page_entitlement <= page_group_count() - entitled_pages_;
}

bool PagedKVPool::can_replace_entitlement(std::uint32_t old_pages,
                                          std::uint32_t new_pages) const noexcept {
    return old_pages <= entitled_pages_ && new_pages <= logical_page_capacity() &&
           new_pages <= page_group_count() - (entitled_pages_ - old_pages);
}

PagedKVAllocation PagedKVPool::reserve(std::uint32_t page_entitlement) {
    if (!can_reserve(page_entitlement)) { throw std::bad_alloc(); }
    PagedKVAllocation allocation(*this, page_entitlement);
    add_entitlement(page_entitlement);
    return allocation;
}

void PagedKVPool::zero_pages(std::span<const std::int32_t> page_ids, cudaStream_t stream) {
    if (host_backing_) { throw std::logic_error("Paged KV cannot zero pinned host planes"); }
    std::vector<std::int32_t> sorted(page_ids.begin(), page_ids.end());
    if (sorted.empty()) { return; }
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || sorted.back() >= static_cast<std::int32_t>(page_group_count())) {
        throw std::out_of_range("Paged KV physical page is out of range");
    }
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        throw std::invalid_argument("Paged KV physical pages must be distinct");
    }

    const auto zero_run = [&](std::int32_t first, std::int32_t count) {
        for (const Tensor& plane : planes_) {
            auto* base = static_cast<unsigned char*>(plane.data);
            if (spec_.plane_order == PagedKVPlaneOrder::PageMajor) {
                CUDA_CHECK(cudaMemsetAsync(base + static_cast<std::int64_t>(first) * plane.nb[3], 0,
                                           static_cast<std::size_t>(count) * plane.nb[3], stream));
            } else {
                CUDA_CHECK(cudaMemset2DAsync(base + static_cast<std::int64_t>(first) * plane.nb[2],
                                             plane.nb[3], 0,
                                             static_cast<std::size_t>(count) * plane.nb[2],
                                             static_cast<std::size_t>(plane.ne[3]), stream));
            }
        }
    };

    std::size_t begin = 0;
    while (begin < sorted.size()) {
        std::size_t end = begin + 1;
        while (end < sorted.size() && sorted[end] == sorted[end - 1] + 1) { ++end; }
        zero_run(sorted[begin], static_cast<std::int32_t>(end - begin));
        begin = end;
    }
}

std::vector<std::int32_t> PagedKVPool::take_pages(std::uint32_t count) {
    if (count == 0) { return {}; }
    if (count > free_page_ids_.size()) {
        throw std::logic_error("Paged KV entitlement could not be materialized");
    }

    // Lowest-first placement leaves the highest whole free extents available for expert slots.
    // The same allocator serves admission, growth and tier restores; no old physical ids survive
    // a restore, and contiguity never takes precedence over a lower free hole.
    const auto last = free_page_ids_.begin() + static_cast<std::ptrdiff_t>(count);
    std::vector<std::int32_t> out(free_page_ids_.begin(), last);
    free_page_ids_.erase(free_page_ids_.begin(), last);
    mapped_pages_ += count;
    return out;
}

void PagedKVPool::return_pages(std::span<const std::int32_t> pages) noexcept {
    if (pages.empty()) { return; }
    free_page_ids_.insert(free_page_ids_.end(), pages.begin(), pages.end());
    std::sort(free_page_ids_.begin(), free_page_ids_.end());
    mapped_pages_ -= static_cast<std::uint32_t>(pages.size());
}

void PagedKVPool::add_entitlement(std::uint32_t pages) noexcept { entitled_pages_ += pages; }

void PagedKVPool::replace_entitlement(std::uint32_t old_pages, std::uint32_t new_pages) noexcept {
    entitled_pages_ = entitled_pages_ - old_pages + new_pages;
}

void PagedKVPool::acquire_row(std::int32_t row) {
    if (row < 0 || row >= table_row_count()) {
        throw std::out_of_range("Paged KV block-table row out of range");
    }
    if (row_in_use_[static_cast<std::size_t>(row)]) {
        throw std::logic_error("Paged KV block-table row is already bound");
    }
    row_in_use_[static_cast<std::size_t>(row)] = true;
}

void PagedKVPool::release_row(std::int32_t row) noexcept {
    row_in_use_[static_cast<std::size_t>(row)] = false;
}

PagedKVAllocation::PagedKVAllocation(PagedKVPool& pool, std::uint32_t page_entitlement)
    : pool_(&pool), page_entitlement_(page_entitlement) {
    page_ids_.reserve(page_entitlement);
}

PagedKVAllocation::~PagedKVAllocation() { release(); }

PagedKVAllocation::PagedKVAllocation(PagedKVAllocation&& other) noexcept
    : pool_(other.pool_), page_ids_(std::move(other.page_ids_)),
      page_entitlement_(other.page_entitlement_), bound_row_(other.bound_row_) {
    other.pool_             = nullptr;
    other.page_entitlement_ = 0;
    other.bound_row_        = -1;
}

PagedKVAllocation& PagedKVAllocation::operator=(PagedKVAllocation&& other) noexcept {
    if (this == &other) { return *this; }
    release();
    pool_                   = other.pool_;
    page_ids_               = std::move(other.page_ids_);
    page_entitlement_       = other.page_entitlement_;
    bound_row_              = other.bound_row_;
    other.pool_             = nullptr;
    other.page_entitlement_ = 0;
    other.bound_row_        = -1;
    return *this;
}

bool PagedKVAllocation::valid() const noexcept { return pool_ != nullptr; }

std::uint32_t PagedKVAllocation::page_entitlement() const noexcept { return page_entitlement_; }

std::uint32_t PagedKVAllocation::mapped_page_count() const noexcept {
    return static_cast<std::uint32_t>(page_ids_.size());
}

std::uint32_t PagedKVAllocation::mapped_token_capacity() const noexcept {
    return mapped_page_count() * static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::int32_t PagedKVAllocation::bound_row() const noexcept { return bound_row_; }

std::span<const std::int32_t> PagedKVAllocation::page_ids() const noexcept { return page_ids_; }

bool PagedKVAllocation::belongs_to(const PagedKVPool& pool) const noexcept {
    return pool_ == &pool;
}

void PagedKVAllocation::set_page_entitlement(std::uint32_t pages) {
    if (!valid() || pages < mapped_page_count()) {
        throw std::invalid_argument("Paged KV entitlement is smaller than mapped pages");
    }
    if (!pool_->can_replace_entitlement(page_entitlement_, pages)) { throw std::bad_alloc(); }
    page_ids_.reserve(pages);
    pool_->replace_entitlement(page_entitlement_, pages);
    page_entitlement_ = pages;
}

void PagedKVAllocation::cancel_unmapped_entitlement() noexcept {
    if (!valid()) { return; }
    const std::uint32_t mapped = mapped_page_count();
    pool_->replace_entitlement(page_entitlement_, mapped);
    page_entitlement_ = mapped;
}

void PagedKVAllocation::materialize_pages(std::uint32_t pages, cudaStream_t stream) {
    if (!valid() || pages < mapped_page_count() || pages > page_entitlement_) {
        throw std::invalid_argument("Paged KV materialize extent is outside entitlement");
    }
    const std::uint32_t old_count = mapped_page_count();
    const std::uint32_t count     = pages - old_count;
    if (count == 0) { return; }
    std::vector<std::int32_t> acquired = pool_->take_pages(count);
    page_ids_.insert(page_ids_.end(), acquired.begin(), acquired.end());
    if (bound_row_ >= 0) { publish_range(old_count, count, stream); }
}

void PagedKVAllocation::materialize_tokens(std::uint32_t tokens, cudaStream_t stream) {
    materialize_pages(pages_for_tokens(tokens), stream);
}

void PagedKVAllocation::trim_pages(std::uint32_t pages) {
    if (!valid()) { throw std::logic_error("Cannot trim an empty Paged KV allocation"); }
    if (pages > mapped_page_count()) {
        throw std::invalid_argument("Paged KV trim extent exceeds mapped pages");
    }
    if (pages == mapped_page_count()) { return; }
    pool_->return_pages(std::span<const std::int32_t>(
        page_ids_.data() + pages, static_cast<std::size_t>(mapped_page_count() - pages)));
    page_ids_.resize(pages);
}

void PagedKVAllocation::trim_tokens(std::uint32_t tokens) { trim_pages(pages_for_tokens(tokens)); }

void PagedKVAllocation::bind_row(std::int32_t row, cudaStream_t stream) {
    if (!valid()) { throw std::logic_error("Cannot bind an empty Paged KV allocation"); }
    if (bound_row_ >= 0) { throw std::logic_error("Paged KV allocation is already bound"); }
    pool_->acquire_row(row);
    bound_row_ = row;
    publish_mapping(stream);
}

void PagedKVAllocation::publish_mapping(cudaStream_t stream) const {
    if (bound_row_ < 0) { throw std::logic_error("Paged KV allocation is not bound"); }
    publish_range(0, mapped_page_count(), stream);
}

void PagedKVAllocation::publish_range(std::uint32_t first_page, std::uint32_t page_count,
                                      cudaStream_t stream) const {
    if (page_count == 0) { return; }
    Tensor row         = pool_->block_table_row(bound_row_);
    auto* destination  = static_cast<std::int32_t*>(row.data) + first_page;
    const auto* source = page_ids_.data() + first_page;
    CUDA_CHECK(cudaMemcpyAsync(destination, source,
                               static_cast<std::size_t>(page_count) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
}

void PagedKVAllocation::unbind_row() noexcept {
    if (bound_row_ < 0) { return; }
    pool_->release_row(bound_row_);
    bound_row_ = -1;
}

Tensor PagedKVAllocation::block_table() const {
    if (bound_row_ < 0) { throw std::logic_error("Paged KV allocation is not bound"); }
    return pool_->block_table_row(bound_row_);
}

void PagedKVAllocation::release() noexcept {
    if (!valid()) { return; }
    unbind_row();
    pool_->return_pages(page_ids_);
    pool_->replace_entitlement(page_entitlement_, 0);
    page_ids_.clear();
    page_entitlement_ = 0;
    pool_             = nullptr;
}

std::vector<PagedKVAllocation>
reserve_paged_kv_bundle(std::span<const PagedKVReservation> reservations) {
    validate_distinct_pools(reservations);
    for (const PagedKVReservation& reservation : reservations) {
        if (!reservation.pool->can_reserve(reservation.page_entitlement)) {
            throw std::bad_alloc();
        }
    }

    std::vector<PagedKVAllocation> allocations;
    allocations.reserve(reservations.size());
    for (const PagedKVReservation& reservation : reservations) {
        allocations.push_back(reservation.pool->reserve(reservation.page_entitlement));
    }
    return allocations;
}

void resize_paged_kv_bundle(std::span<const PagedKVResize> changes) {
    for (std::size_t i = 0; i < changes.size(); ++i) {
        const PagedKVResize& change = changes[i];
        if (change.allocation == nullptr || !change.allocation->valid()) {
            throw std::invalid_argument("Paged KV resize must name a live allocation");
        }
        if (change.mapped_pages > change.allocation->mapped_page_count() ||
            change.mapped_pages > change.page_entitlement) {
            throw std::invalid_argument("Paged KV resize extents are inconsistent");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (change.allocation == changes[j].allocation ||
                change.allocation->pool_ == changes[j].allocation->pool_) {
                throw std::invalid_argument("Paged KV resize contains the same pool twice");
            }
        }
        if (!change.allocation->pool_->can_replace_entitlement(change.allocation->page_entitlement_,
                                                               change.page_entitlement)) {
            throw std::bad_alloc();
        }
    }
    // Complete every potentially throwing host allocation before changing any pool accounting.
    for (const PagedKVResize& change : changes) {
        change.allocation->page_ids_.reserve(change.page_entitlement);
    }
    for (const PagedKVResize& change : changes) {
        change.allocation->trim_pages(change.mapped_pages);
        change.allocation->set_page_entitlement(change.page_entitlement);
    }
}

namespace {

// cudaMemcpyAsync and cudaMemcpy2DAsync for the page transfers. CUDA performs a copy between two
// host addresses synchronously with the caller, so those run as host functions of the stream
// instead.
void copy_async(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
                cudaStream_t stream) {
    if (kind == cudaMemcpyHostToHost) {
        const HostCopy copy{.dst = destination, .src = source, .bytes = bytes};
        enqueue_host_copies(std::span(&copy, 1), stream);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind, stream));
}

void copy_2d_async(void* destination, std::size_t destination_pitch, const void* source,
                   std::size_t source_pitch, std::size_t width, std::size_t height,
                   cudaMemcpyKind kind, cudaStream_t stream) {
    if (kind == cudaMemcpyHostToHost) {
        if (destination_pitch == width && source_pitch == width) {
            copy_async(destination, source, width * height, kind, stream);
            return;
        }
        for (std::size_t row = 0; row < height; ++row) {
            copy_async(static_cast<std::byte*>(destination) + row * destination_pitch,
                       static_cast<const std::byte*>(source) + row * source_pitch, width, kind,
                       stream);
        }
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(destination, destination_pitch, source, source_pitch, width,
                                 height, kind, stream));
}

// The copy kinds of a plane's pages into and out of a host image.
cudaMemcpyKind capture_kind(PagedKVPlacement placement) {
    return placement == PagedKVPlacement::Device ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
}

cudaMemcpyKind restore_kind(PagedKVPlacement placement) {
    return placement == PagedKVPlacement::Device ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost;
}

std::size_t plane_page_bytes(const Tensor& plane, PagedKVPlaneOrder order) {
    if (order == PagedKVPlaneOrder::PageMajor) {
        if (plane.nb[3] <= 0) {
            throw std::logic_error("Paged KV PageMajor plane has invalid page stride");
        }
        return static_cast<std::size_t>(plane.nb[3]);
    }
    if (plane.ne[3] <= 0 || plane.nb[2] <= 0) {
        throw std::logic_error("Paged KV HeadMajor plane has invalid page geometry");
    }
    return static_cast<std::size_t>(plane.ne[3]) * static_cast<std::size_t>(plane.nb[2]);
}

void pack_page_major_pages(unsigned char* out, unsigned char* base, std::int64_t page_stride,
                           std::size_t bpp, std::span<const std::int32_t> pages,
                           cudaMemcpyKind kind, cudaStream_t stream) {
    std::size_t begin = 0;
    while (begin < pages.size()) {
        if (begin + 1 >= pages.size()) {
            copy_async(out + begin * bpp,
                       base + static_cast<std::int64_t>(pages[begin]) * page_stride, bpp, kind,
                       stream);
            break;
        }
        const std::int32_t delta = pages[begin + 1] - pages[begin];
        if (delta <= 0) {
            copy_async(out + begin * bpp,
                       base + static_cast<std::int64_t>(pages[begin]) * page_stride, bpp, kind,
                       stream);
            ++begin;
            continue;
        }
        std::size_t end = begin + 1;
        while (end + 1 < pages.size() && pages[end + 1] - pages[end] == delta) { ++end; }
        const std::size_t count = end - begin + 1;
        if (delta == 1) {
            copy_async(out + begin * bpp,
                       base + static_cast<std::int64_t>(pages[begin]) * page_stride, count * bpp,
                       kind, stream);
        } else {
            const std::size_t pitch =
                static_cast<std::size_t>(delta) * static_cast<std::size_t>(page_stride);
            copy_2d_async(out + begin * bpp, bpp,
                          base + static_cast<std::int64_t>(pages[begin]) * page_stride, pitch, bpp,
                          count, kind, stream);
        }
        begin = end + 1;
    }
}

void unpack_page_major_pages(unsigned char* base, std::int64_t page_stride, std::size_t bpp,
                             const unsigned char* in, std::span<const std::int32_t> pages,
                             std::uint32_t dst_extent, cudaMemcpyKind kind, cudaStream_t stream) {
    std::size_t begin = 0;
    while (begin < dst_extent) {
        if (begin + 1 >= dst_extent) {
            copy_async(base + static_cast<std::int64_t>(pages[begin]) * page_stride,
                       in + begin * bpp, bpp, kind, stream);
            break;
        }
        const std::int32_t delta = pages[begin + 1] - pages[begin];
        if (delta <= 0) {
            copy_async(base + static_cast<std::int64_t>(pages[begin]) * page_stride,
                       in + begin * bpp, bpp, kind, stream);
            ++begin;
            continue;
        }
        std::size_t end = begin + 1;
        while (end + 1 < dst_extent && pages[end + 1] - pages[end] == delta) { ++end; }
        const std::size_t count = end - begin + 1;
        if (delta == 1) {
            copy_async(base + static_cast<std::int64_t>(pages[begin]) * page_stride,
                       in + begin * bpp, count * bpp, kind, stream);
        } else {
            const std::size_t pitch =
                static_cast<std::size_t>(delta) * static_cast<std::size_t>(page_stride);
            copy_2d_async(base + static_cast<std::int64_t>(pages[begin]) * page_stride, pitch,
                          in + begin * bpp, bpp, bpp, count, kind, stream);
        }
        begin = end + 1;
    }
}

} // namespace

std::size_t paged_kv_host_image_bytes(const PagedKVPool& pool, std::uint32_t page_count) {
    std::size_t total             = 0;
    const PagedKVPlaneOrder order = pool.plane_order();
    for (std::size_t index = 0; index < pool.plane_count(); ++index) {
        const std::size_t bpp = plane_page_bytes(pool.plane(index), order);
        if (page_count != 0 && bpp > std::numeric_limits<std::size_t>::max() / page_count) {
            throw std::overflow_error("Paged KV host image exceeds size_t");
        }
        const std::size_t plane_bytes = bpp * static_cast<std::size_t>(page_count);
        if (total > std::numeric_limits<std::size_t>::max() - plane_bytes) {
            throw std::overflow_error("Paged KV host image exceeds size_t");
        }
        total += plane_bytes;
    }
    return total;
}

void pack_paged_kv_allocation_to_host(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                      void* dst, cudaStream_t stream) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("Paged KV pack requires an allocation from the named pool");
    }
    pack_paged_kv_allocation_to_host(allocation, pool, dst, allocation.mapped_page_count(), stream);
}

void pack_paged_kv_allocation_to_host(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                      void* dst, std::uint32_t page_count, cudaStream_t stream) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("Paged KV pack requires an allocation from the named pool");
    }
    if (page_count > allocation.mapped_page_count()) {
        throw std::invalid_argument("Paged KV pack extent exceeds mapped pages");
    }
    if (dst == nullptr && page_count != 0) {
        throw std::invalid_argument("Paged KV pack destination is null");
    }
    // A zero-page pack copies nothing and accepts a null destination.
    if (page_count == 0) { return; }
    const std::span<const std::int32_t> pages = allocation.page_ids().first(page_count);
    const PagedKVPlaneOrder order             = pool.plane_order();
    auto* out                                 = static_cast<unsigned char*>(dst);
    for (std::size_t plane_index = 0; plane_index < pool.plane_count(); ++plane_index) {
        const Tensor& plane       = pool.plane(plane_index);
        const std::size_t bpp     = plane_page_bytes(plane, order);
        auto* base                = static_cast<unsigned char*>(plane.data);
        const cudaMemcpyKind kind = capture_kind(pool.plane_placement(plane_index));
        if (order == PagedKVPlaneOrder::PageMajor) {
            pack_page_major_pages(out, base, plane.nb[3], bpp, pages, kind, stream);
        } else {
            for (std::size_t i = 0; i < pages.size(); ++i) {
                copy_2d_async(out + i * bpp, static_cast<std::size_t>(plane.nb[2]),
                              base + static_cast<std::int64_t>(pages[i]) * plane.nb[2],
                              static_cast<std::size_t>(plane.nb[3]),
                              static_cast<std::size_t>(plane.nb[2]),
                              static_cast<std::size_t>(plane.ne[3]), kind, stream);
            }
        }
        out += pages.size() * bpp;
    }
}

void unpack_paged_kv_allocation_from_host(PagedKVAllocation& allocation, const PagedKVPool& pool,
                                          const void* src, std::uint32_t src_page_count,
                                          std::uint32_t dst_extent, cudaStream_t stream) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("Paged KV unpack requires an allocation from the named pool");
    }
    if (dst_extent > src_page_count) {
        throw std::logic_error("Paged KV unpack extent exceeds the captured image");
    }
    if (dst_extent > allocation.mapped_page_count()) {
        throw std::logic_error("Paged KV unpack extent exceeds mapped destination pages");
    }
    if (src == nullptr && dst_extent != 0) {
        throw std::invalid_argument("Paged KV unpack source is null");
    }
    const std::span<const std::int32_t> pages = allocation.page_ids();
    const PagedKVPlaneOrder order             = pool.plane_order();
    const auto* in                            = static_cast<const unsigned char*>(src);
    for (std::size_t plane_index = 0; plane_index < pool.plane_count(); ++plane_index) {
        const Tensor& plane       = pool.plane(plane_index);
        const std::size_t bpp     = plane_page_bytes(plane, order);
        auto* base                = static_cast<unsigned char*>(plane.data);
        const cudaMemcpyKind kind = restore_kind(pool.plane_placement(plane_index));
        if (order == PagedKVPlaneOrder::PageMajor) {
            unpack_page_major_pages(base, plane.nb[3], bpp, in, pages, dst_extent, kind, stream);
        } else {
            for (std::uint32_t i = 0; i < dst_extent; ++i) {
                copy_2d_async(
                    base + static_cast<std::int64_t>(pages[i]) * plane.nb[2],
                    static_cast<std::size_t>(plane.nb[3]), in + static_cast<std::size_t>(i) * bpp,
                    static_cast<std::size_t>(plane.nb[2]), static_cast<std::size_t>(plane.nb[2]),
                    static_cast<std::size_t>(plane.ne[3]), kind, stream);
            }
        }
        in += static_cast<std::size_t>(src_page_count) * bpp;
    }
}

void copy_paged_kv_allocation(const PagedKVAllocation& source, PagedKVAllocation& destination,
                              const PagedKVPool& pool, std::uint32_t page_count,
                              cudaStream_t stream) {
    if (!source.belongs_to(pool) || !destination.belongs_to(pool) ||
        page_count > source.mapped_page_count() || page_count > destination.mapped_page_count()) {
        throw std::invalid_argument(
            "Paged KV copy requires mapped allocations from the named pool");
    }
    const auto source_pages      = source.page_ids().first(page_count);
    const auto destination_pages = destination.page_ids().first(page_count);
    if (&source == &destination) {
        throw std::invalid_argument("Paged KV copy requires disjoint physical pages");
    }
    // Distinct allocations from one pool own disjoint pages. Coalesce paired physical runs
    // so a resident prefix usually transfers in one DMA per plane, including scale planes.
    for (std::size_t index = 0; index < pool.plane_count(); ++index) {
        const Tensor& plane       = pool.plane(index);
        auto* bytes               = static_cast<unsigned char*>(plane.data);
        const cudaMemcpyKind kind = pool.plane_placement(index) == PagedKVPlacement::Device
                                        ? cudaMemcpyDeviceToDevice
                                        : cudaMemcpyHostToHost;
        for (std::uint32_t first = 0; first < page_count;) {
            std::uint32_t end = first + 1;
            while (end < page_count && source_pages[end] == source_pages[end - 1] + 1 &&
                   destination_pages[end] == destination_pages[end - 1] + 1) {
                ++end;
            }
            const auto count = static_cast<std::size_t>(end - first);
            if (pool.plane_order() == PagedKVPlaneOrder::PageMajor) {
                copy_async(bytes +
                               static_cast<std::int64_t>(destination_pages[first]) * plane.nb[3],
                           bytes + static_cast<std::int64_t>(source_pages[first]) * plane.nb[3],
                           count * static_cast<std::size_t>(plane.nb[3]), kind, stream);
            } else {
                copy_2d_async(bytes +
                                  static_cast<std::int64_t>(destination_pages[first]) * plane.nb[2],
                              static_cast<std::size_t>(plane.nb[3]),
                              bytes + static_cast<std::int64_t>(source_pages[first]) * plane.nb[2],
                              static_cast<std::size_t>(plane.nb[3]),
                              count * static_cast<std::size_t>(plane.nb[2]),
                              static_cast<std::size_t>(plane.ne[3]), kind, stream);
            }
            first = end;
        }
    }
}

void copy_paged_kv_rows_to_device(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                  std::size_t plane_index, std::uint32_t first_token,
                                  std::uint32_t tokens, void* destination, cudaStream_t stream) {
    if (tokens == 0) { return; }
    const Tensor& plane = pool.plane(plane_index);
    if (!allocation.belongs_to(pool) || pool.plane_order() != PagedKVPlaneOrder::PageMajor ||
        plane.ne[2] != 1 || destination == nullptr) {
        throw std::invalid_argument("Paged KV row copy requires mapped one-head PageMajor rows");
    }
    const std::uint64_t end = std::uint64_t{first_token} + tokens;
    if (end > allocation.mapped_token_capacity()) {
        throw std::invalid_argument("Paged KV row copy exceeds the mapped pages");
    }
    const std::span<const std::int32_t> pages = allocation.page_ids();
    constexpr auto kPage                      = static_cast<std::uint64_t>(kPagedKVPageSize);
    const auto row_bytes                      = static_cast<std::size_t>(plane.nb[1]);
    const auto page_bytes                     = static_cast<std::size_t>(plane.nb[3]);
    const auto* base                          = static_cast<const unsigned char*>(plane.data);
    auto* out                                 = static_cast<unsigned char*>(destination);
    const cudaMemcpyKind kind = pool.plane_placement(plane_index) == PagedKVPlacement::Device
                                    ? cudaMemcpyDeviceToDevice
                                    : cudaMemcpyHostToDevice;
    for (std::uint64_t token = first_token; token < end;) {
        const std::uint64_t page = token / kPage;
        // Physically consecutive pages continue one run.
        std::uint64_t last = page;
        while ((last + 1) * kPage < end && pages[last + 1] == pages[last] + 1) { ++last; }
        const std::uint64_t run_end = std::min(end, (last + 1) * kPage);
        const std::size_t bytes     = static_cast<std::size_t>(run_end - token) * row_bytes;
        copy_async(out,
                   base + static_cast<std::size_t>(pages[page]) * page_bytes +
                       static_cast<std::size_t>(token % kPage) * row_bytes,
                   bytes, kind, stream);
        out += bytes;
        token = run_end;
    }
}

std::size_t paged_kv_logical_page_bytes(const PagedKVPool& pool) {
    return paged_kv_host_image_bytes(pool, 1);
}

void pack_paged_kv_logical_page_to_host(const PagedKVAllocation& allocation,
                                        const PagedKVPool& pool, std::uint32_t logical_index,
                                        void* dst, cudaStream_t stream) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("Paged KV pack requires an allocation from the named pool");
    }
    if (logical_index >= allocation.mapped_page_count()) {
        throw std::logic_error("Paged KV logical page index exceeds mapped pages");
    }
    if (dst == nullptr) {
        throw std::invalid_argument("Paged KV logical-page pack destination is null");
    }
    const std::int32_t page_id    = allocation.page_ids()[logical_index];
    const PagedKVPlaneOrder order = pool.plane_order();
    auto* out                     = static_cast<unsigned char*>(dst);
    for (std::size_t plane_index = 0; plane_index < pool.plane_count(); ++plane_index) {
        const Tensor& plane       = pool.plane(plane_index);
        const std::size_t bpp     = plane_page_bytes(plane, order);
        auto* base                = static_cast<unsigned char*>(plane.data);
        const cudaMemcpyKind kind = capture_kind(pool.plane_placement(plane_index));
        if (order == PagedKVPlaneOrder::PageMajor) {
            copy_async(out, base + static_cast<std::int64_t>(page_id) * plane.nb[3], bpp, kind,
                       stream);
        } else {
            copy_2d_async(out, static_cast<std::size_t>(plane.nb[2]),
                          base + static_cast<std::int64_t>(page_id) * plane.nb[2],
                          static_cast<std::size_t>(plane.nb[3]),
                          static_cast<std::size_t>(plane.nb[2]),
                          static_cast<std::size_t>(plane.ne[3]), kind, stream);
        }
        out += bpp;
    }
}

void unpack_paged_kv_logical_page_from_host(PagedKVAllocation& allocation, const PagedKVPool& pool,
                                            const void* src, std::uint32_t logical_index,
                                            cudaStream_t stream) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("Paged KV unpack requires an allocation from the named pool");
    }
    if (logical_index >= allocation.mapped_page_count()) {
        throw std::logic_error("Paged KV logical page index exceeds mapped destination pages");
    }
    if (src == nullptr) {
        throw std::invalid_argument("Paged KV logical-page unpack source is null");
    }
    const std::int32_t page_id    = allocation.page_ids()[logical_index];
    const PagedKVPlaneOrder order = pool.plane_order();
    const auto* in                = static_cast<const unsigned char*>(src);
    for (std::size_t plane_index = 0; plane_index < pool.plane_count(); ++plane_index) {
        const Tensor& plane       = pool.plane(plane_index);
        const std::size_t bpp     = plane_page_bytes(plane, order);
        auto* base                = static_cast<unsigned char*>(plane.data);
        const cudaMemcpyKind kind = restore_kind(pool.plane_placement(plane_index));
        if (order == PagedKVPlaneOrder::PageMajor) {
            copy_async(base + static_cast<std::int64_t>(page_id) * plane.nb[3], in, bpp, kind,
                       stream);
        } else {
            copy_2d_async(base + static_cast<std::int64_t>(page_id) * plane.nb[2],
                          static_cast<std::size_t>(plane.nb[3]), in,
                          static_cast<std::size_t>(plane.nb[2]),
                          static_cast<std::size_t>(plane.nb[2]),
                          static_cast<std::size_t>(plane.ne[3]), kind, stream);
        }
        in += bpp;
    }
}

void logical_page_host_slices(const void* image, const PagedKVPool& pool,
                              std::uint32_t src_page_count, std::uint32_t logical_index,
                              std::vector<std::pair<const void*, std::size_t>>& out) {
    if (logical_index >= src_page_count) {
        throw std::logic_error("Paged KV gather index exceeds the captured image");
    }
    if (image == nullptr) { throw std::invalid_argument("Paged KV gather source is null"); }
    const PagedKVPlaneOrder order = pool.plane_order();
    const auto* in                = static_cast<const unsigned char*>(image);
    out.clear();
    out.reserve(pool.plane_count());
    for (std::size_t plane_index = 0; plane_index < pool.plane_count(); ++plane_index) {
        const std::size_t bpp = plane_page_bytes(pool.plane(plane_index), order);
        out.emplace_back(in + static_cast<std::size_t>(logical_index) * bpp, bpp);
        in += static_cast<std::size_t>(src_page_count) * bpp;
    }
}

void gather_logical_page_from_host_image(const void* image, const PagedKVPool& pool,
                                         std::uint32_t src_page_count, std::uint32_t logical_index,
                                         void* dst) {
    if (dst == nullptr) { throw std::invalid_argument("Paged KV gather destination is null"); }
    std::vector<std::pair<const void*, std::size_t>> slices;
    logical_page_host_slices(image, pool, src_page_count, logical_index, slices);
    auto* out = static_cast<unsigned char*>(dst);
    for (const auto& slice : slices) {
        if (slice.second != 0) { std::memcpy(out, slice.first, slice.second); }
        out += slice.second;
    }
}

} // namespace ninfer
