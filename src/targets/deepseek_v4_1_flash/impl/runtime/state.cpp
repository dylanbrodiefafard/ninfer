#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/device.h"
#include "core/layout.h"

#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::int32_t kRingRowBytes  = 528;
constexpr std::int32_t kMainRowBytes  = 288;
constexpr std::int32_t kCodeRowBytes  = 64;
constexpr std::int32_t kScaleRowBytes = 4;
constexpr std::size_t kRingBytes    = static_cast<std::size_t>(kRingRowBytes) * ops::kSwaRingSlots;
constexpr std::size_t kPendingBytes = static_cast<std::size_t>(kKvDim) * 2 * sizeof(float);
// Bytes of one lane's slot, and per lane of an image: rings of every layer, then pending pairs.
constexpr std::size_t kLaneSlotBytes = kLayers * kRingBytes + kPendingSources * kPendingBytes;
// The planes of one source, in pool order.
constexpr std::array<std::int32_t, 3> kPlaneRowBytes{kMainRowBytes, kCodeRowBytes, kScaleRowBytes};
constexpr std::size_t kPlanesPerSource = kPlaneRowBytes.size();

// A pool plane is storage only: its page holds `rows` rows of `row_bytes`, declared as
// [row_bytes rows / 64, 64, 1] U8 so the core pool's 64-position page owns exactly those bytes.
PagedKVPlaneSpec plane_spec(std::int32_t row_bytes, std::int32_t rows) {
    const std::int32_t page_bytes = row_bytes * rows;
    if (page_bytes % kPagedKVPageSize != 0) {
        throw std::logic_error(
            "DeepSeek state: a page plane is not a whole number of 64-byte rows");
    }
    return PagedKVPlaneSpec{.dtype          = DType::U8,
                            .leading_extent = page_bytes / kPagedKVPageSize,
                            .head_extent    = 1,
                            .alignment      = 256};
}

} // namespace

State::State(std::int32_t lanes, std::int32_t pages, std::int32_t max_pages_per_lane, bool flex)
    : lanes_(lanes), max_pages_per_lane_(max_pages_per_lane) {
    if (lanes <= 0 || pages <= 0 || max_pages_per_lane <= 0) {
        throw std::invalid_argument("DeepSeek state: lanes and pages must be positive");
    }
    const auto r = static_cast<std::size_t>(lanes);
    // Two complete images, followed by provisional pending pairs outside both images.
    slots_ = DeviceBuffer((2 * kLaneSlotBytes + kPendingSources * kPendingBytes) * r);
    slots_.fill(0);
    auto* slot = static_cast<std::byte*>(slots_.p);
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        rings_.at(static_cast<std::size_t>(layer)).rows =
            Tensor(slot, DType::U8, {kRingRowBytes, ops::kSwaRingSlots, lanes});
        slot += kRingBytes * r;
    }
    for (std::int32_t s = 0; s < kPendingSources; ++s) {
        pending_.at(static_cast<std::size_t>(s)) = Tensor(slot, DType::FP32, {kKvDim, 2, lanes});
        checkpoint_pending_.at(static_cast<std::size_t>(s)) =
            Tensor(slot + kLaneSlotBytes * r, DType::FP32, {kKvDim, 2, lanes});
        staged_pending_.at(static_cast<std::size_t>(s)) =
            Tensor(slot + (2 * kLaneSlotBytes - kLayers * kRingBytes) * r, DType::FP32,
                   {kKvDim, 2, lanes});
        slot += kPendingBytes * r;
    }

    PagedKVPoolSpec spec{.page_group_count      = static_cast<std::uint32_t>(pages),
                         .logical_page_capacity = static_cast<std::uint32_t>(max_pages_per_lane),
                         .table_rows            = lanes,
                         .plane_order           = PagedKVPlaneOrder::PageMajor,
                         .planes                = {}};
    spec.planes.reserve(kKvSourceLayers.size() * kPlanesPerSource);
    for (const std::int32_t layer : kKvSourceLayers) {
        const std::int32_t rows = compressed_rows_per_page(compress_ratio(layer));
        for (const std::int32_t row_bytes : kPlaneRowBytes) {
            spec.planes.push_back(plane_spec(row_bytes, rows));
        }
    }
    LayoutBuilder builder;
    const PagedKVPoolLayout layout = plan_paged_kv_pool(builder, spec);
    pool_payload_bytes_            = layout.payload_bytes();
    pool_memory_                   = DeviceBuffer(builder.finish(256, "DeepSeek KV pool"));
    pool_ = std::make_unique<PagedKVPool>(DeviceSpan{pool_memory_.p, pool_memory_.bytes}, layout);
    if (flex) { flex_.emplace(*pool_); }
    // Every table entry starts unmapped (-1: all bits set).
    CUDA_CHECK(cudaMemset(pool_->block_tables().data, 0xFF, pool_->block_tables().bytes()));

    for (std::int32_t s = 0; s < kKvSources; ++s) {
        const std::int32_t ratio = compress_ratio(kKvSourceLayers.at(static_cast<std::size_t>(s)));
        const std::int32_t rows  = compressed_rows_per_page(ratio);
        const auto view          = [&](std::size_t plane, std::int32_t row_bytes) {
            return Tensor(pool_->plane(static_cast<std::size_t>(s) * kPlanesPerSource + plane).data,
                          DType::U8, {row_bytes, rows, pages});
        };
        ops::CompressedKvState& state = compressed_.at(static_cast<std::size_t>(s));
        state.ratio                   = ratio;
        state.main                    = view(0, kMainRowBytes);
        state.index_codes             = view(1, kCodeRowBytes);
        state.index_scales            = view(2, kScaleRowBytes);
        state.block_tables            = pool_->block_tables();
    }
    allocations_.resize(r);
    unmapped_row_.assign(static_cast<std::size_t>(max_pages_per_lane), -1);
}

std::array<DeviceSpan, 3 * kKvSources> State::flex_ranges(std::size_t extent) const {
    if (!flex_ || extent >= flex_->count()) {
        throw std::out_of_range("DeepSeek state: flex extent");
    }
    const auto first = static_cast<std::size_t>(flex_->first_page(extent));
    std::array<DeviceSpan, 3 * kKvSources> ranges{};
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const Tensor& plane = pool_->plane(i);
        const auto stride   = static_cast<std::size_t>(plane.nb[3]);
        ranges[i]           = {static_cast<std::byte*>(plane.data) + first * stride,
                               kFlexExtentPages * stride};
    }
    return ranges;
}

void State::lend_flex(const KvFlexExtents::ExtentAction& lend) {
    if (flex_) { flex_->lend_free(lend); }
}

PagedKVAllocation& State::allocation(std::int32_t lane) {
    if (lane < 0 || lane >= lanes_) { throw std::invalid_argument("DeepSeek state: bad lane"); }
    return allocations_[static_cast<std::size_t>(lane)];
}

const PagedKVAllocation& State::allocation(std::int32_t lane) const {
    if (lane < 0 || lane >= lanes_) { throw std::invalid_argument("DeepSeek state: bad lane"); }
    return allocations_[static_cast<std::size_t>(lane)];
}

std::int64_t State::pages_to_reserve(std::int32_t lane, std::int64_t positions) const {
    if (positions < 0) {
        throw std::invalid_argument("DeepSeek state: position count out of range");
    }
    const std::uint64_t needed = pages_for(static_cast<std::uint64_t>(positions));
    if (needed > static_cast<std::uint64_t>(max_pages_per_lane_)) { return -1; }
    const std::uint64_t owned = allocation(lane).mapped_page_count();
    return needed <= owned ? 0 : static_cast<std::int64_t>(needed - owned);
}

bool State::reserve(std::int32_t lane, std::int64_t positions, cudaStream_t stream,
                    const KvFlexExtents::ExtentAction& retire_through) {
    const std::int64_t added = pages_to_reserve(lane, positions);
    if (added < 0 || added > free_pages()) { return false; }
    if (added == 0) { return true; }
    if (flex_) { flex_->reclaim_for(static_cast<std::uint32_t>(added), retire_through); }
    PagedKVAllocation& owned = allocation(lane);
    const auto needed =
        static_cast<std::uint32_t>(pages_for(static_cast<std::uint64_t>(positions)));
    if (owned.valid()) {
        owned.set_page_entitlement(needed);
    } else {
        owned = pool_->reserve(needed);
        owned.bind_row(lane, stream);
    }
    owned.materialize_pages(needed, stream);
    return true;
}

void State::trim(std::int32_t lane, std::int64_t positions, cudaStream_t stream) {
    if (positions < 0) {
        throw std::invalid_argument("DeepSeek state: position count out of range");
    }
    PagedKVAllocation& owned = allocation(lane);
    const auto kept = static_cast<std::uint32_t>(pages_for(static_cast<std::uint64_t>(positions)));
    if (!owned.valid() || kept >= owned.mapped_page_count()) { return; }
    if (kept == 0) {
        release(lane, stream);
        return;
    }
    unmap_entries(lane, kept, owned.mapped_page_count() - kept, stream);
    owned.trim_pages(kept);
    owned.cancel_unmapped_entitlement();
}

void State::release(std::int32_t lane, cudaStream_t stream) {
    PagedKVAllocation& owned = allocation(lane);
    if (!owned.valid()) { return; }
    unmap_entries(lane, 0, owned.mapped_page_count(), stream);
    owned.release();
}

void State::unmap_entries(std::int32_t lane, std::uint32_t first, std::uint32_t count,
                          cudaStream_t stream) {
    if (count == 0) { return; }
    const Tensor row = pool_->block_table_row(lane);
    // A pageable source: the copy is staged before the call returns.
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(row.data) + first, unmapped_row_.data(),
                               static_cast<std::size_t>(count) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
}

void State::copy_pages(std::int32_t destination, std::int32_t source, std::int64_t positions,
                       cudaStream_t stream) {
    if (destination == source || positions < 1) {
        throw std::invalid_argument("DeepSeek state: a page copy needs two lanes and positions");
    }
    const auto pages = static_cast<std::uint32_t>(pages_for(static_cast<std::uint64_t>(positions)));
    copy_paged_kv_allocation(allocation(source), allocation(destination), *pool_, pages, stream);
}

void State::copy_slot(SlotImage to, std::int32_t to_lane, SlotImage from, std::int32_t from_lane,
                      SlotParts parts, cudaStream_t stream) {
    static_cast<void>(allocation(to_lane));
    static_cast<void>(allocation(from_lane));
    if (to == from && to_lane == from_lane) {
        throw std::invalid_argument("DeepSeek state: a slot copy onto itself");
    }
    // The lane's block of every layer's ring, then of every pending source: equal-sized blocks
    // lanes blocks apart, one strided copy each.
    const auto r          = static_cast<std::size_t>(lanes_);
    auto* base            = static_cast<std::byte*>(slots_.p);
    const auto image_base = [&](SlotImage image) {
        return base + (image == SlotImage::Checkpoint ? kLaneSlotBytes * r : 0);
    };
    std::byte* to_base         = image_base(to);
    const std::byte* from_base = image_base(from);
    const auto copy_blocks     = [&](std::size_t offset, std::size_t block, std::size_t count) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            to_base + offset + block * static_cast<std::size_t>(to_lane), block * r,
            from_base + offset + block * static_cast<std::size_t>(from_lane), block * r, block,
            count, cudaMemcpyDeviceToDevice, stream));
    };
    if (parts != SlotParts::Pending) { copy_blocks(0, kRingBytes, kLayers); }
    if (parts != SlotParts::Rings) {
        copy_blocks(kLayers * kRingBytes * r, kPendingBytes, kPendingSources);
    }
}

void State::stage_pending(std::int32_t lane, cudaStream_t stream) {
    static_cast<void>(allocation(lane));
    const auto r      = static_cast<std::size_t>(lanes_);
    const auto offset = kPendingBytes * static_cast<std::size_t>(lane);
    auto* base        = static_cast<std::byte*>(slots_.p);
    CUDA_CHECK(cudaMemcpy2DAsync(base + 2 * kLaneSlotBytes * r + offset, kPendingBytes * r,
                                 base + kLayers * kRingBytes * r + offset, kPendingBytes * r,
                                 kPendingBytes, kPendingSources, cudaMemcpyDeviceToDevice, stream));
}

void State::promote_pending(std::int32_t lane, cudaStream_t stream) {
    static_cast<void>(allocation(lane));
    const auto r      = static_cast<std::size_t>(lanes_);
    const auto offset = kPendingBytes * static_cast<std::size_t>(lane);
    auto* base        = static_cast<std::byte*>(slots_.p);
    CUDA_CHECK(cudaMemcpy2DAsync(base + (kLaneSlotBytes + kLayers * kRingBytes) * r + offset,
                                 kPendingBytes * r, base + 2 * kLaneSlotBytes * r + offset,
                                 kPendingBytes * r, kPendingBytes, kPendingSources,
                                 cudaMemcpyDeviceToDevice, stream));
}

std::size_t State::lane_slot_bytes() noexcept { return kLaneSlotBytes; }

void State::save_slot(SlotImage image, std::int32_t lane, void* host, cudaStream_t stream) const {
    static_cast<void>(allocation(lane));
    // A lane's block of each layer's ring, then of each pending source, are equal-sized blocks
    // lanes blocks apart on the device and consecutive on the host: one strided copy each.
    const auto r          = static_cast<std::size_t>(lanes_);
    const auto lane_index = static_cast<std::size_t>(lane);
    const auto* base      = static_cast<const std::byte*>(slots_.p) +
                            (image == SlotImage::Checkpoint ? kLaneSlotBytes * r : 0);
    auto* out             = static_cast<std::byte*>(host);
    CUDA_CHECK(cudaMemcpy2DAsync(out, kRingBytes, base + kRingBytes * lane_index, kRingBytes * r,
                                 kRingBytes, kLayers, cudaMemcpyDeviceToHost, stream));
    const std::size_t pending = kLayers * kRingBytes * r;
    CUDA_CHECK(cudaMemcpy2DAsync(out + kLayers * kRingBytes, kPendingBytes,
                                 base + pending + kPendingBytes * lane_index, kPendingBytes * r,
                                 kPendingBytes, kPendingSources, cudaMemcpyDeviceToHost, stream));
}

void State::load_slot(SlotImage image, std::int32_t lane, const void* host, cudaStream_t stream) {
    static_cast<void>(allocation(lane));
    const auto r          = static_cast<std::size_t>(lanes_);
    const auto lane_index = static_cast<std::size_t>(lane);
    auto* base            = static_cast<std::byte*>(slots_.p) +
                            (image == SlotImage::Checkpoint ? kLaneSlotBytes * r : 0);
    const auto* in        = static_cast<const std::byte*>(host);
    CUDA_CHECK(cudaMemcpy2DAsync(base + kRingBytes * lane_index, kRingBytes * r, in, kRingBytes,
                                 kRingBytes, kLayers, cudaMemcpyHostToDevice, stream));
    const std::size_t pending = kLayers * kRingBytes * r;
    CUDA_CHECK(cudaMemcpy2DAsync(base + pending + kPendingBytes * lane_index, kPendingBytes * r,
                                 in + kLayers * kRingBytes, kPendingBytes, kPendingBytes,
                                 kPendingSources, cudaMemcpyHostToDevice, stream));
}

} // namespace ninfer::targets::deepseek_v4_1_flash
