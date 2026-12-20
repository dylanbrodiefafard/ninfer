#pragma once

// The routed-expert residency of the Mistral 5 family (plans/mistral5-nano.md, Section 6): every
// record has exactly one durable in-memory copy, in a VRAM slot or in a slot of one pinned,
// device-mapped host pool, and the artifact file is the home of every record. VRAM is a recency
// cache over the bank: a routed record that lives in the host pool is read by moe_experts through
// its mapped address, or, in a decode-width call, promoted into a spare VRAM slot on the promotion
// stream while the block's mixer runs (the router reads the block-start streams, so the routed set
// is known one mixer early) and read from there through moe_experts' deferral. Wide prefill borrows
// spare slots for host records with multiple jobs through the same deferral. The least recently
// used VRAM record that the call does not route then moves into the host slot the promoted record
// vacated, on the eviction stream, so the two tiers stay exclusive. The two streams use the copy
// engines of both PCIe directions at once, and no stream waits for an eviction unless it reads
// what that eviction writes: a host slot it filled, or the VRAM slot it freed. When the host pool
// holds the whole remainder of the bank (vram + host slots >= records), the file is read only at
// startup; a smaller pool drops its least recently used record to make room for a record read
// from the file.
//
// Copy slots extend the VRAM cache into idle KV pages (kv_extents.h): a copy slot holds a copy of
// a host-pool record, which keeps its host slot, so dropping a copy needs no transfer. VRAM and
// copy slots share one recency order. A decode promotion fills a free copy slot when one exists;
// otherwise it replaces the least recently used record the call does not route, overwriting its
// copy slot directly or, for a VRAM slot, taking a spare and evicting that record to the host.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"
#include "targets/mistral5/impl/runtime/cuda_event.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Cumulative routed-record lookups by where each was served from.
// Where one traffic class's routed records were read, one count per routed record per prepare:
// the record's VRAM slot, a copy slot, a VRAM or copy slot the call copied it into, or its host
// slot through the mapped address.
struct ExpertLookupStats {
    std::uint64_t vram_hits    = 0;
    std::uint64_t copy_hits    = 0;
    std::uint64_t promotions   = 0;
    std::uint64_t mapped_reads = 0;
};

struct ExpertResidencyStats {
    ExpertLookupStats decode;
    ExpertLookupStats prefill;
    std::uint64_t decode_evictions = 0; // decode promotions that moved a VRAM record to host
    std::uint64_t file_reads       = 0; // records read from the artifact into the host pool
    double file_seconds            = 0.0;
};

// One MoE call's operands for moe_experts: the expert table and, when the call promotes records,
// the deferral that names their VRAM slots and the event that completes their copies.
struct PreparedExperts {
    Tensor table;
    ops::MoeExpertsDeferral deferral;
    bool deferred = false;

    [[nodiscard]] const ops::MoeExpertsDeferral* deferral_or_null() const noexcept {
        return deferred ? &deferral : nullptr;
    }
};

// What an MoE call is: decode traffic (decode, verification and draft rounds, at most
// kMaxLanes * kVerifyWidth tokens), whose routed host records are promoted into spare VRAM slots
// and whose lookups update recency and the lookup counts; or prefill traffic (prompt chunks and
// scoring), which reads host records (or their copies) in place or stages them temporarily in
// spare slots. Prefill leaves the decode recency and lookup counts untouched.
enum class ExpertTraffic : std::uint8_t { Decode, Prefill };

class ExpertResidency {
public:
    static constexpr std::int32_t kExperts = Geometry::moe.experts;
    static constexpr std::int64_t kRecords = std::int64_t{Geometry::routed_layers} * kExperts;
    static constexpr std::size_t kRecordBytes =
        Geometry::moe.record_bytes(Geometry::moe.base_codec());
    // The most routed host records one decode call promotes; it reads any further ones through
    // their mapped addresses.
    static constexpr std::int32_t kDecodePromotions = 2 * Geometry::moe.top_k;
    // VRAM slots kept free: decode promotion destinations, and the temporary staging slots of a
    // wide prefill call, which copies its host records with the most routes into them so that
    // their later 64-route expert jobs read VRAM instead of mapped host memory. On Nano, 128
    // spares take 32,379 prompt tokens in 4,096-token chunks in 6.17 s against 8.08 s at 20 (200
    // measure 6.13 s), for 2.2% of C12 decode throughput (plans/mistral5-nano.md, Section 9.8).
    static constexpr std::int32_t kSpareSlots = 128;
    static_assert(kDecodePromotions <= kSpareSlots);

    /**
     * Places the records in rank order: the vram_slots - kSpareSlots first in VRAM slots, the
     * next host_slots in the host pool, the rest in the file only. With `mtp` enabled the MTP
     * head's routed layer ranks first, since every draft step routes through it; disabled, it
     * ranks last, since nothing routes through it. The trunk records rank by
     * Geometry::expert_placement_prior, the compiled decode lookup counts. Requires
     * kSpareSlots < vram_slots and kExperts <= host_slots (so a call's routed records outside
     * VRAM fit the pool at once); throws std::invalid_argument otherwise.
     *
     * `copy_slots` are device addresses of kRecordBytes each (KvExtents::slot_addresses), all
     * held by the residency at construction; they must stay valid for its lifetime. Their memory
     * may have pending writes on any stream, which construction joins with a device
     * synchronization before warming them with copies of the highest-ranked host records that a
     * routed layer can use, the hottest in the highest slots. Opens its own Reader on file.path.
     * Throws artifact::ArtifactError on a short or failed read and propagates allocation and
     * CUDA failures. Returns after every placed record and copy is in place.
     */
    ExpertResidency(const ExpertRecordFile& file, std::int32_t vram_slots, std::int32_t host_slots,
                    MtpExecution mtp, std::span<std::byte* const> copy_slots);
    ~ExpertResidency();

    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;

    /**
     * Makes every expert in `expert_ids` (the routed ids of one MoE layer's pass, k per column, in
     * [0,E), any order) readable for routed layer `layer` (a trunk MoE block, or
     * Geometry::mtp_routed_layer for the MTP head) and returns its moe_experts operands; `traffic`
     * selects durable promotions or temporary staging as described by ExpertTraffic.
     * Records read from the file land in the host pool before this returns; promotions and the
     * evictions they cause are enqueued on the residency's own streams. A kernel on `stream`
     * copies the expert table and deferral slots from pinned staging, since a DMA would queue
     * behind the promotions on the host-to-device copy engine; `stream` waits for an eviction
     * only when the call reads a host slot that the eviction writes.
     *
     * Preconditions: every earlier reader of the bank, the operands and their staging on `stream`
     * has completed. The forward pass guarantees it by calling this after synchronizing on the
     * call's routed ids, which `stream` writes after routing the call, which follows every
     * earlier moe_experts. The returned operands are passed to the moe_experts calls enqueued on
     * `stream` before the next prepare, which together read the routes of `expert_ids` (the
     * sub-chunks of a prefill chunk, or a decode-width call's single call). Throws
     * std::invalid_argument for an id or layer out of range and propagates read and CUDA failures.
     */
    [[nodiscard]] PreparedExperts prepare(std::int32_t layer,
                                          std::span<const std::int32_t> expert_ids,
                                          ExpertTraffic traffic, cudaStream_t stream);

    [[nodiscard]] std::int32_t vram_slots() const noexcept { return vram_slots_; }

    [[nodiscard]] std::int32_t host_slots() const noexcept { return host_slots_; }

    [[nodiscard]] std::int32_t copy_slots() const noexcept {
        return static_cast<std::int32_t>(copy_address_.size());
    }

    // Copy slots the cache holds: those not borrowed back by the KV pool.
    [[nodiscard]] std::int32_t held_copy_slots() const noexcept { return held_copy_slots_; }

    // Records outside the VRAM placement that a routed layer can use (the MTP layer only with
    // the drafter): the most that copy slots can hold usefully.
    [[nodiscard]] std::int64_t copyable_records() const noexcept { return copyable_records_; }

    /**
     * Takes copy slots [first, first + count), all held, out of the cache: drops their copies
     * and makes `stream` wait for every promotion enqueued so far, so writes that follow on
     * `stream` come after any copy into those slots, including one no MoE call consumed. Every
     * reader of a dropped copy precedes them on `stream`: copies are read only by moe_experts
     * on the stream given to prepare, which must be `stream`. Throws std::invalid_argument for a
     * range outside the slots or a slot already out of the cache; propagates CUDA failures.
     */
    void borrow_copy_slots(std::int32_t first, std::int32_t count, cudaStream_t stream);

    /**
     * Returns copy slots [first, first + count), all borrowed, to the cache, empty. The next
     * prepare may write them on the promotion stream, so every earlier use of their memory must
     * precede the routed ids that prepare's caller waits on (prepare's precondition). Throws
     * std::invalid_argument for a range outside the slots or a slot already held.
     */
    void return_copy_slots(std::int32_t first, std::int32_t count);

    [[nodiscard]] const ExpertResidencyStats& stats() const noexcept { return stats_; }

    // Decode-width lookups per record since construction, layer-major [routed_layers, E]: the
    // source of a compiled placement prior.
    [[nodiscard]] std::span<const std::uint64_t> lookup_counts() const noexcept {
        return lookup_counts_;
    }

private:
    // An intrusive least-recently-used order over slot indices [0, n).
    class SlotOrder {
    public:
        explicit SlotOrder(std::int32_t slots);
        void push_newest(std::int32_t slot);
        void remove(std::int32_t slot);
        void touch(std::int32_t slot);
        // The oldest slot for which skip(slot) is false, or -1.
        template <class Skip>
        [[nodiscard]] std::int32_t oldest(Skip&& skip) const;

    private:
        std::vector<std::int32_t> prev_;
        std::vector<std::int32_t> next_;
        std::vector<bool> linked_;
        std::int32_t oldest_ = -1;
        std::int32_t newest_ = -1;
    };

    // Where a record lives: kind and slot index, and for a host record the copy slot that holds
    // its copy, or -1.
    enum class Tier : std::uint8_t { File, Vram, Host };

    struct Location {
        Tier tier         = Tier::File;
        std::int32_t slot = -1;
        std::int32_t copy = -1;
    };

    // Where a decode promotion writes: an entry of the recency order (VRAM slot v is entry v,
    // copy slot c entry vram_slots + c), and the VRAM slot whose record it evicts, or -1.
    struct Destination {
        std::int32_t entry  = -1;
        std::int32_t victim = -1;
    };

    // Evictions are numbered in batches, one per call that evicts, from 1; batch b's completion is
    // recorded in eviction_events_[b % kEvictionEvents]. A batch more than kEvictionEvents behind
    // the latest has completed: an event is re-recorded only after the batch it held completes.
    static constexpr std::uint64_t kEvictionEvents = 16;

    // Makes `stream` wait for eviction batch `batch` (0 names none) unless it is known complete.
    void wait_for_eviction(cudaStream_t stream, std::uint64_t batch) const;
    // Records the completion of eviction batch eviction_batches_ + 1, whose copies are enqueued on
    // the eviction stream, and makes it the latest.
    void record_eviction_batch();

    [[nodiscard]] std::byte* vram_address(std::int32_t slot) const;
    [[nodiscard]] std::byte* host_address(std::int32_t slot) const;
    // The device address of a recency-order entry: a VRAM slot or a copy slot.
    [[nodiscard]] std::byte* entry_address(std::int32_t entry) const;
    // The record a recency-order entry holds, or -1.
    [[nodiscard]] std::int64_t entry_owner(std::int32_t entry) const;
    // Clears copy slot `copy`'s copy and unlinks it from the recency order; the caller then
    // reuses, frees or borrows the slot.
    void drop_copy(std::int32_t copy);
    // Adds copy slot `copy` to the free slots, which stay sorted so the highest is taken first.
    void free_copy_slot(std::int32_t copy);
    // Validates that [first, first + count) lies inside the copy slots.
    void check_copy_range(std::int32_t first, std::int32_t count) const;
    // The destination of a decode promotion: a free copy slot, else the least recently used entry
    // whose record `routed` does not exclude: a copy slot is overwritten in place, and a VRAM
    // victim yields a spare slot. None (entry -1) when that victim is a VRAM record but no spare
    // remains. Throws std::logic_error when `routed` excludes every entry.
    template <class Routed>
    [[nodiscard]] Destination take_destination(Routed&& routed);
    // Reads `records` (global indices) from the file into the matching `destinations`, each a
    // device or pinned host address of kRecordBytes; returns after every copy has completed.
    void read_records(std::span<const std::int64_t> records,
                      std::span<std::byte* const> destinations);
    // Moves `record` from the file into a host slot, dropping the host pool's least recently used
    // record that the current call does not route.
    void load_from_file(std::int64_t record, std::span<const bool> routed_in_call,
                        std::int32_t layer);

    artifact::Reader reader_;
    artifact::FileRange records_;
    CudaStream promotion_stream_; // host-to-device promotions
    CudaStream eviction_stream_;  // device-to-host evictions
    std::int32_t vram_slots_ = 0;
    std::int32_t host_slots_ = 0;
    DeviceBuffer vram_records_;
    PinnedHostBuffer host_records_;
    std::vector<Location> location_;       // per record
    std::vector<std::int64_t> vram_owner_; // per VRAM slot: record, or -1 when spare
    std::vector<std::int64_t> host_owner_; // per host slot: record, or -1 when free
    // Per host slot: the eviction batch that last wrote it, 0 for none.
    std::vector<std::uint64_t> host_written_by_;
    // Per VRAM slot: the eviction batch that freed it, 0 for none; meaningful while it is spare.
    std::vector<std::uint64_t> vram_freed_by_;
    // Spare VRAM slots, oldest freed first, so a promotion takes the one whose eviction is the
    // most likely to have completed.
    std::deque<std::int32_t> spare_slots_;
    std::vector<std::int32_t> free_host_slots_;
    // Copy slots: device address, record or -1, and whether the cache holds it (not borrowed as
    // KV pages); the free held slots in ascending order.
    std::vector<std::byte*> copy_address_;
    std::vector<std::int64_t> copy_owner_;
    std::vector<bool> copy_held_;
    std::int32_t held_copy_slots_ = 0;
    std::vector<std::int32_t> free_copy_slots_;
    std::int64_t copyable_records_ = 0;
    // One recency order over VRAM and copy slots (Destination::entry).
    SlotOrder vram_order_;
    SlotOrder host_order_;
    // The moe_experts operands, I64 [2,E]: the expert table, then the deferral slots.
    DeviceBuffer operands_;
    // Their pinned host staging, in the same layout.
    PinnedHostBuffer staging_;
    CudaEvent promoted_{cudaEventDisableTiming};
    std::array<CudaEvent, kEvictionEvents> eviction_events_;
    std::uint64_t eviction_batches_ = 0;
    std::vector<std::uint64_t> lookup_counts_;
    ExpertResidencyStats stats_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
