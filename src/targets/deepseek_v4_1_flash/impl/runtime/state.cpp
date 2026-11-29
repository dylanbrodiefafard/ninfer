#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::int32_t kRingRowBytes  = 528;
constexpr std::int32_t kMainRowBytes  = 288;
constexpr std::int32_t kCodeRowBytes  = 64;
constexpr std::int32_t kScaleRowBytes = 4;
constexpr std::size_t kRingBytes    = static_cast<std::size_t>(kRingRowBytes) * ops::kSwaRingSlots;
constexpr std::size_t kPendingBytes = static_cast<std::size_t>(kKvDim) * 2 * sizeof(float);

} // namespace

State::State(std::int32_t lanes, std::int32_t pages, std::int32_t max_pages_per_lane)
    : lanes_(lanes), pages_(pages), max_pages_per_lane_(max_pages_per_lane) {
    if (lanes <= 0 || pages <= 0 || max_pages_per_lane <= 0) {
        throw std::invalid_argument("DeepSeek state: lanes and pages must be positive");
    }
    const auto r = static_cast<std::size_t>(lanes);
    const auto p = static_cast<std::size_t>(pages);
    slots_       = DeviceBuffer(kLayers * kRingBytes * r + kPendingSources * kPendingBytes * r);
    slots_.fill(0);
    auto* slot = static_cast<std::byte*>(slots_.p);
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        rings_.at(static_cast<std::size_t>(layer)).rows =
            Tensor(slot, DType::U8, {kRingRowBytes, ops::kSwaRingSlots, lanes});
        slot += kRingBytes * r;
    }
    for (std::int32_t s = 0; s < kPendingSources; ++s) {
        pending_.at(static_cast<std::size_t>(s)) = Tensor(slot, DType::FP32, {kKvDim, 2, lanes});
        slot += kPendingBytes * r;
    }

    std::size_t page_bytes = 0;
    for (const std::int32_t layer : kKvSourceLayers) {
        page_bytes += static_cast<std::size_t>(compressed_rows_per_page(compress_ratio(layer))) *
                      (kMainRowBytes + kCodeRowBytes + kScaleRowBytes);
    }
    pool_   = DeviceBuffer(page_bytes * p);
    tables_ = DeviceBuffer(static_cast<std::size_t>(max_pages_per_lane) * r * sizeof(std::int32_t));
    table_host_.assign(static_cast<std::size_t>(max_pages_per_lane) * r, -1);
    tables_.copy_from_host(table_host_.data(), table_host_.size() * sizeof(std::int32_t));
    const Tensor tables(tables_.p, DType::I32, {max_pages_per_lane, lanes});

    auto* plane = static_cast<std::byte*>(pool_.p);
    for (std::int32_t s = 0; s < kKvSources; ++s) {
        const std::int32_t ratio = compress_ratio(kKvSourceLayers.at(static_cast<std::size_t>(s)));
        const std::int32_t rows  = compressed_rows_per_page(ratio);
        const auto make          = [&](std::int32_t row_bytes) {
            Tensor t(plane, DType::U8, {row_bytes, rows, pages});
            plane += static_cast<std::size_t>(row_bytes) * rows * p;
            return t;
        };
        ops::CompressedKvState& state = compressed_.at(static_cast<std::size_t>(s));
        state.ratio                   = ratio;
        state.main                    = make(kMainRowBytes);
        state.index_codes             = make(kCodeRowBytes);
        state.index_scales            = make(kScaleRowBytes);
        state.block_tables            = tables;
    }

    lane_pages_.resize(r);
    free_.resize(p);
    // Lowest pages first: free_ is consumed from the back.
    for (std::int32_t i = 0; i < pages; ++i) { free_[static_cast<std::size_t>(i)] = pages - 1 - i; }
}

bool State::reserve(std::int32_t lane, std::int64_t positions, cudaStream_t stream) {
    if (lane < 0 || lane >= lanes_ || positions < 0) {
        throw std::invalid_argument("DeepSeek state: lane or position count out of range");
    }
    std::vector<std::int32_t>& owned = lane_pages_.at(static_cast<std::size_t>(lane));
    const std::int64_t needed =
        (positions + ops::kCompressedPageTokens - 1) / ops::kCompressedPageTokens;
    if (needed <= static_cast<std::int64_t>(owned.size())) { return true; }
    const std::int64_t added = needed - static_cast<std::int64_t>(owned.size());
    if (needed > max_pages_per_lane_ || added > static_cast<std::int64_t>(free_.size())) {
        return false;
    }
    for (std::int64_t i = 0; i < added; ++i) {
        owned.push_back(free_.back());
        free_.pop_back();
    }
    upload_row(lane, stream);
    return true;
}

void State::release(std::int32_t lane, cudaStream_t stream) {
    if (lane < 0 || lane >= lanes_) { throw std::invalid_argument("DeepSeek state: bad lane"); }
    std::vector<std::int32_t>& owned = lane_pages_.at(static_cast<std::size_t>(lane));
    free_.insert(free_.end(), owned.rbegin(), owned.rend());
    owned.clear();
    upload_row(lane, stream);
}

void State::upload_row(std::int32_t lane, cudaStream_t stream) {
    const std::vector<std::int32_t>& owned = lane_pages_.at(static_cast<std::size_t>(lane));
    const auto row = static_cast<std::size_t>(lane) * static_cast<std::size_t>(max_pages_per_lane_);
    auto* host_row = table_host_.data() + row;
    std::fill(host_row, host_row + max_pages_per_lane_, -1);
    std::copy(owned.begin(), owned.end(), host_row);
    // A pageable source: the copy is staged before the call returns, so the mirror may change
    // afterwards.
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(tables_.p) + row, host_row,
                               static_cast<std::size_t>(max_pages_per_lane_) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
}

} // namespace ninfer::targets::deepseek_v4_1_flash
