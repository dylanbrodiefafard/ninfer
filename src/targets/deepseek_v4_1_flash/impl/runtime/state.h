#pragma once

// Request state of DeepSeek-V4.1-Flash (plans/deepseek-v4.1-flash.md Section 4.2): per-lane
// sliding-window rings and compressor pending pairs in fixed slots, and the compressed KV and
// index keys of the four KV source layers in one paged pool of 64-position pages.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/kv_flex_extents.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/sparse_mqa.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// The two images of every lane's fixed slot: the live state the forwards read and write, and the
// turn checkpoint, a copy the Program takes when a prompt completes.
enum class SlotImage : std::uint8_t { Live, Checkpoint };

// The parts of a slot a copy covers.
enum class SlotParts : std::uint8_t { Rings, Pending, All };

/**
 * Device state of `lanes` lanes over a pool of `pages` physical pages.
 *
 * Fixed slots: rings[L] is U8 [528, 256, lanes] (the E4M3/UE8M0-32 window row of position p of a
 * lane in slot p mod 256), and pending[s] FP32 [512, 2, lanes] the half-group of ratio-2 source s.
 * A lane's slot is therefore one 135,168-byte block per layer and one 4,096-byte block per
 * pending source, each lanes blocks apart. The checkpoint image repeats that layout after the live
 * one. When a revocable prefill must preserve an existing checkpoint, provisional pending pairs
 * sit outside both images until prefill completion is accepted.
 *
 * The pool is a core PagedKVPool (64 positions per page, one block-table row per lane) of twelve
 * storage planes, source-major: the main, index-code and index-scale planes of each KV source. A
 * page holds the compressed rows [q G, q G + G) of source s (G = 64 / ratio); compressed[s] views
 * its planes as U8 [row bytes, G, pages] with the shared block table I32 [max_pages_per_lane,
 * lanes] (logical page q of lane r at physical page table[q + max_pages_per_lane r], -1
 * unmapped). Page bytes are 56,960 (890 per position).
 *
 * Each lane owns one allocation whose entitlement always equals its mapped pages: reserve() maps
 * fresh pages up to a position count, trim() returns those beyond one, release() returns all, and
 * each rewrites the lane's table row. Page contents need no initialization: a compressed row is
 * written by the forward that completes its group before any column can see it. The object is used
 * from one thread; device work is enqueued on the caller's stream.
 */
class State {
public:
    State(std::int32_t lanes, std::int32_t pages, std::int32_t max_pages_per_lane, bool flex);

    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return lanes_; }

    // Admission counts loans as available: reserve retires them before mapping.
    [[nodiscard]] std::int32_t free_pages() const noexcept {
        return static_cast<std::int32_t>(pool_->free_pages() + pool_->withheld_pages());
    }

    [[nodiscard]] std::size_t flex_extent_count() const noexcept {
        return flex_ ? flex_->count() : 0;
    }

    // The twelve disjoint plane ranges of an extent. Addresses remain stable for this State's
    // lifetime; borrowers may touch them only while the extent is withheld.
    [[nodiscard]] std::array<DeviceSpan, 3 * kKvSources> flex_ranges(std::size_t extent) const;

    // Lends only wholly free extents; `lend` must order mirror writes after the KV readers.
    void lend_flex(const KvFlexExtents::ExtentAction& lend);

    // Additional physical pages needed for reserve(lane, positions), possibly from reclaimed
    // loans. Returns -1 when the lane's table row cannot hold positions.
    [[nodiscard]] std::int64_t pages_to_reserve(std::int32_t lane, std::int64_t positions) const;

    // Maps pages so that lane `lane` holds positions [0, positions). Returns false (and maps
    // nothing) when the pool or the lane's table row cannot hold them. `retire_through` settles
    // loans through the highest extent selected before the table upload on `stream`.
    [[nodiscard]] bool reserve(std::int32_t lane, std::int64_t positions, cudaStream_t stream,
                               const KvFlexExtents::ExtentAction& retire_through);

    // Returns the pages of `lane` beyond those holding positions [0, positions) and unmaps them in
    // its table row (enqueued on `stream`).
    void trim(std::int32_t lane, std::int64_t positions, cudaStream_t stream);

    // Returns every page of `lane` and clears its table row (enqueued on `stream`).
    void release(std::int32_t lane, cudaStream_t stream);

    // Copies the pages holding lane `source`'s positions [0, positions) into lane `destination`,
    // which must already hold those positions and differ from the source. Enqueued on `stream`;
    // both lanes must keep their pages until it completes.
    void copy_pages(std::int32_t destination, std::int32_t source, std::int64_t positions,
                    cudaStream_t stream);

    // Copies `parts` of image `from` of lane `from_lane` over image `to` of lane `to_lane` (the
    // two differ in image or lane), enqueued on `stream`.
    void copy_slot(SlotImage to, std::int32_t to_lane, SlotImage from, std::int32_t from_lane,
                   SlotParts parts, cudaStream_t stream);

    // Bytes of one lane's slot in one image: its block of every layer's ring, then of every
    // pending source.
    [[nodiscard]] static std::size_t lane_slot_bytes() noexcept;

    // Copies image `image` of `lane`'s slot to `host` (lane_slot_bytes() bytes in the order
    // lane_slot_bytes() describes), enqueued on `stream`; the caller keeps the lane's slot
    // unchanged and `host` alive until the copy completes.
    void save_slot(SlotImage image, std::int32_t lane, void* host, cudaStream_t stream) const;

    // Copies `host` (a save_slot image) over image `image` of `lane`'s slot, enqueued on
    // `stream`; the caller keeps `host` unchanged until the copy completes.
    void load_slot(SlotImage image, std::int32_t lane, const void* host, cudaStream_t stream);

    // The pool and a lane's allocation in it (the host KV tiers copy pages through them).
    [[nodiscard]] PagedKVPool& pool() noexcept { return *pool_; }

    [[nodiscard]] PagedKVAllocation& pages(std::int32_t lane) { return allocation(lane); }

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

    // The checkpoint image's pending pairs of ratio-2 source s, FP32 [512, 2, lanes].
    [[nodiscard]] Tensor& checkpoint_pending(std::int32_t source) {
        return checkpoint_pending_.at(static_cast<std::size_t>(source));
    }

    // Provisional P−1 pending pairs, outside both continuation images, FP32 [512, 2, lanes].
    [[nodiscard]] Tensor& staged_pending(std::int32_t source) {
        return staged_pending_.at(static_cast<std::size_t>(source));
    }

    void stage_pending(std::int32_t lane, cudaStream_t stream);
    void promote_pending(std::int32_t lane, cudaStream_t stream);

    // Device bytes of the fixed slots (both images) and of the pool's page planes.
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slots_.bytes; }

    [[nodiscard]] std::size_t pool_bytes() const noexcept { return pool_payload_bytes_; }

private:
    [[nodiscard]] PagedKVAllocation& allocation(std::int32_t lane);
    [[nodiscard]] const PagedKVAllocation& allocation(std::int32_t lane) const;
    // Writes -1 into table entries [first, first + count) of `lane`'s row.
    void unmap_entries(std::int32_t lane, std::uint32_t first, std::uint32_t count,
                       cudaStream_t stream);

    std::int32_t lanes_;
    std::int32_t max_pages_per_lane_;
    DeviceBuffer slots_;
    DeviceBuffer pool_memory_;
    std::unique_ptr<PagedKVPool> pool_;
    std::optional<KvFlexExtents> flex_;
    std::size_t pool_payload_bytes_ = 0;
    std::array<ops::SwaRing, kLayers> rings_{};
    std::array<ops::CompressedKvState, kKvSources> compressed_{};
    std::array<Tensor, kPendingSources> pending_{};
    std::array<Tensor, kPendingSources> checkpoint_pending_{};
    std::array<Tensor, kPendingSources> staged_pending_{};
    std::vector<PagedKVAllocation> allocations_;
    // A table row of unmapped entries, the source of unmap_entries' uploads.
    std::vector<std::int32_t> unmapped_row_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
