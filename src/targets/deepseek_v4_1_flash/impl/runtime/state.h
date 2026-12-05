#pragma once

// Request state of DeepSeek-V4.1-Flash (plans/deepseek-v4.1-flash.md Section 4.2): per-lane
// sliding-window rings and compressor pending pairs in fixed slots, and the compressed KV and
// index keys of the four KV source layers in one paged pool of 64-position pages.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/kv_page_inventory.h"

#include "core/arena.h"
#include "ninfer/ops/sparse_mqa.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

/**
 * Device state of `lanes` lanes over a pool of `pages` physical pages.
 *
 * Fixed slots: rings[L] is U8 [528, 256, lanes] (the E4M3/UE8M0-32 window row of position p of a
 * lane in slot p mod 256), and pending[s] FP32 [512, 2, lanes] the half-group of ratio-2 source s.
 * The pool: a page holds 64 positions of every source, compressed rows [q G, q G + G) of source s
 * (G = 64 / ratio) in its main, index-code and index-scale planes; compressed[s] views source s
 * with the shared block table I32 [max_pages_per_lane, lanes] (logical page q of lane r at
 * physical page table[q + max_pages_per_lane r], -1 unmapped). Page bytes are 56,960 (890 per
 * position).
 *
 * Pages are owned by lanes on the host: reserve() maps fresh pages to a lane's logical pages up
 * to a position count and uploads its table row; release() returns them. Page contents need no
 * initialization: a compressed row is written by the forward that completes its group before any
 * column can see it. The object is used from one thread; uploads are enqueued on the caller's
 * stream.
 */
class State {
public:
    State(std::int32_t lanes, std::int32_t pages, std::int32_t max_pages_per_lane, bool flex);

    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return lanes_; }

    [[nodiscard]] std::int32_t free_pages() const noexcept { return page_inventory_.free_pages(); }

    [[nodiscard]] std::span<const std::int32_t> extent_free_pages() const noexcept {
        return page_inventory_.extent_free_pages();
    }

    // Each extent's twelve disjoint physical subranges, one in each plane. No record may
    // straddle subranges. The borrowed device addresses stay valid for this State's lifetime.
    [[nodiscard]] std::array<DeviceSpan, 3 * kKvSources> flex_ranges(std::size_t extent) const;

    // Maps pages so that lane `lane` holds positions [0, positions). Returns false (and maps
    // nothing) when the pool or the lane's table row cannot hold them. The table upload is
    // enqueued on `stream` from host memory this object owns until the next call. With flex,
    // `reclaim` settles loans through the highest selected extent before any page is mapped.
    [[nodiscard]] bool reserve(std::int32_t lane, std::int64_t positions, cudaStream_t stream,
                               const std::function<void(std::size_t)>& reclaim);

    // Returns every page of `lane` and clears its table row (enqueued on `stream`).
    void release(std::int32_t lane, cudaStream_t stream);

    [[nodiscard]] const ops::SwaRing& ring(std::int32_t layer) const {
        return rings_.at(static_cast<std::size_t>(layer));
    }

    [[nodiscard]] ops::SwaRing& ring(std::int32_t layer) {
        return rings_.at(static_cast<std::size_t>(layer));
    }

    [[nodiscard]] ops::CompressedKvState& compressed(std::int32_t source) {
        return compressed_.at(static_cast<std::size_t>(source));
    }

    [[nodiscard]] Tensor& pending(std::int32_t source) {
        return pending_.at(static_cast<std::size_t>(source));
    }

    // Device bytes of the fixed slots and of the pool.
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slots_.bytes; }

    [[nodiscard]] std::size_t pool_bytes() const noexcept { return pool_.bytes; }

private:
    void upload_row(std::int32_t lane, cudaStream_t stream);

    std::int32_t lanes_;
    std::int32_t max_pages_per_lane_;
    KvPageInventory page_inventory_;
    DeviceBuffer slots_;
    DeviceBuffer pool_;
    DeviceBuffer tables_;
    std::array<ops::SwaRing, kLayers> rings_{};
    std::array<ops::CompressedKvState, kKvSources> compressed_{};
    std::array<Tensor, kPendingSources> pending_{};
    // Host mirror of the block table and each lane's pages in logical order.
    std::vector<std::int32_t> table_host_;
    std::vector<std::vector<std::int32_t>> lane_pages_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
