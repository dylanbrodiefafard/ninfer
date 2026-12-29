#pragma once

// The routed-expert residency of the Mistral 5 family. The artifact file is the home of every
// record; a cache of device slots and one pinned, device-mapped host pool hold them in memory. A
// routed record that only the host pool holds is read by moe_experts through its mapped address,
// or, in a decode-width call, promoted into the cache on the promotion stream while the block's
// mixer runs (the router reads the block-start streams, so the routed set is known one mixer
// early) and read from there through moe_experts' deferral. Prefill stages its most routed host
// records in the spare slots through the same deferral. When the cache and the host pool
// together hold the whole bank, the file is read only at startup; a smaller pool drops its least
// used record to make room for a record read from the file.
//
// The cache's entries are VRAM slots and copy slots, which lie in memory lent to the cache: idle KV
// pages (kv_extents.h) and the region of a parked draft head (draft_head.h).
// A cached record is clean when it also has a host slot and exclusive otherwise. Replacing a clean
// record costs no transfer; replacing an exclusive one copies it to the host, and that traffic
// takes host-to-device bandwidth from the promotions that decode waits for: on a Gen5 x16 link
// with an RTX 5090, copies of whole records run at 56 GB/s to the device alone and at 32 GB/s in
// each direction together. The policy therefore keeps the records with the most use exclusive and
// lets the marginal ones, which are replaced most, stay clean:
// - A record's use score counts the decode-width calls that routed it, each worth half as much
//   after kUseHalfLife rounds. A promotion replaces the lowest score, an exclusive record counting
//   as kExclusiveUses uses more.
// - A replaced exclusive record takes the host slot of the clean record with the highest score,
//   which becomes exclusive. A copy slot can hold only a clean record, since its owner may take
//   the slot back at any call, so that record first moves to a spare VRAM slot.
// Every host slot beyond those that uncached records need keeps one cached record clean, so the
// number of clean records is the filled copy slots plus the host pool's surplus.
//
// Promotions and evictions run on separate streams, and no stream waits for an eviction unless it
// reads what that eviction writes: a host slot it filled, or the VRAM slot it freed.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"
#include "core/cuda_handles.h"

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
    std::uint64_t decode_evictions = 0; // exclusive records that decode promotions moved to host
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
// and whose lookups update the use scores and the lookup counts; or prefill traffic (prompt chunks
// and scoring), which stages the host records with the most routes in the spare slots for the call
// and reads the others in place. The copies overlap the mixer and the resident experts and use the
// whole link, which mapped reads do not: a 1,000-token append, which routes to about 175 host
// records per layer, takes 0.36 s staged against 0.48 s in place. Prefill leaves the use scores
// and lookup counts untouched.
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
    // prefill call. On Nano, 128 spares take 32,379 prompt tokens in 4,096-token chunks in 6.17 s
    // against 8.08 s at 20 (200 measure 6.13 s), for 2.2% of C12 decode throughput.
    static constexpr std::int32_t kSpareSlots = 128;
    static_assert(kDecodePromotions <= kSpareSlots);
    // Decode rounds after which a use counts half. Replayed routes of four to twelve coding-agent
    // sessions promote within 2% of the fewest records at 16 to 64 rounds.
    static constexpr float kUseHalfLife = 32.0F;
    // How many current uses the device-to-host copy of an exclusive record weighs when a
    // promotion chooses what to replace. On the same routes, 0.5 to 2 give the same bus time
    // within 2%.
    static constexpr float kExclusiveUses = 1.0F;

    /**
     * Places the records in rank order: the vram_slots - kSpareSlots first in VRAM slots, the
     * next host_slots in the host pool, the rest in the file only. Host slots left over hold
     * second copies of the lowest-ranked VRAM records, which start clean. With `mtp` enabled the
     * MTP head's routed layer ranks first, since every draft step routes through it; disabled, it
     * ranks last, since nothing routes through it. The trunk records rank by
     * Geometry::expert_placement_prior, the compiled decode lookup counts. Requires
     * kSpareSlots < vram_slots and kExperts <= host_slots (so a call's routed records outside
     * VRAM fit the pool at once); throws std::invalid_argument otherwise.
     *
     * `copy_slots` are device addresses of kRecordBytes each (KvExtents, DraftHead), all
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

    // Copy slots the cache holds: those not borrowed back by their owner.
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
    // Where a record is held: a cache entry (VRAM slot v is entry v, copy slot c is entry
    // vram_slots + c), a host slot, or both. With neither, only the file holds it.
    struct Location {
        std::int32_t entry = -1;
        std::int32_t host  = -1;
    };

    // A cache entry a promotion may replace, with its score and exclusive surcharge.
    struct Victim {
        float cost         = 0.0F;
        std::int32_t entry = -1;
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
    // The device address of a cache entry.
    [[nodiscard]] std::byte* entry_address(std::int32_t entry) const;

    [[nodiscard]] bool is_copy_slot(std::int32_t entry) const noexcept {
        return entry >= vram_slots_;
    }

    // Caches `record`, which has no entry, in the empty entry `entry`.
    void fill_entry(std::int32_t entry, std::int64_t record);
    // Empties `entry` and returns the record it held; the caller refills, frees or spares it.
    std::int64_t empty_entry(std::int32_t entry);
    // Gives `record` the host slot `host`, which no other record holds.
    void hold_host_slot(std::int64_t record, std::int32_t host);
    // Takes and returns `record`'s host slot; a cached record becomes exclusive.
    std::int32_t release_host_slot(std::int64_t record);
    // Starts a decode round for the use scores: earlier uses decay.
    void age_use_scores();
    // Counts one use of `record`.
    void count_use(std::int64_t record);
    // Writes the entries that cost the least to replace to `victims`, cheapest first, leaving out
    // the records `routed` accepts, and returns how many it found, at most victims.size().
    template <class Routed>
    [[nodiscard]] std::size_t find_victims(std::span<Victim> victims, Routed&& routed) const;
    // The entry of the clean record with the highest use score that `routed` does not accept, or
    // -1 when there is none.
    template <class Routed>
    [[nodiscard]] std::int32_t most_used_clean_entry(Routed&& routed) const;
    // Adds copy slot `copy` to the free slots, which stay sorted so the highest is taken first.
    void free_copy_slot(std::int32_t copy);
    // Validates that [first, first + count) lies inside the copy slots.
    void check_copy_range(std::int32_t first, std::int32_t count) const;
    // Reads `records` (global indices) from the file into the matching `destinations`, each a
    // device or pinned host address of kRecordBytes; returns after every copy has completed.
    void read_records(std::span<const std::int64_t> records,
                      std::span<std::byte* const> destinations);
    // Moves `record` from the file into a host slot. With no slot free it takes that of the least
    // used record the current call does not route, which stays only in its VRAM slot, if it has
    // one, and otherwise only in the file.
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
    std::vector<Location> location_;        // per record
    std::vector<std::int64_t> entry_owner_; // per cache entry: record, or -1 when empty
    std::vector<std::int64_t> host_owner_;  // per host slot: record, or -1 when free
    // Per record: the use score, in units where a use in the current round adds use_increment_.
    // The increment grows by the decay factor each round instead of every score shrinking.
    std::vector<float> use_score_;
    float use_increment_ = 1.0F;
    // Per cache entry, contiguous for the scans over every entry: its record's use score, infinity
    // when empty, and 1 when the record is exclusive, 0 otherwise.
    std::vector<float> entry_score_;
    std::vector<float> entry_exclusive_;
    // Per host slot: the eviction batch that last wrote it, 0 for none.
    std::vector<std::uint64_t> host_written_by_;
    // Per VRAM slot: the eviction batch that freed it, 0 for none; meaningful while it is spare.
    std::vector<std::uint64_t> vram_freed_by_;
    // Spare VRAM slots, oldest freed first, so a promotion takes the one whose eviction is the
    // most likely to have completed.
    std::deque<std::int32_t> spare_slots_;
    std::vector<std::int32_t> free_host_slots_;
    // Copy slots: device address, and whether the cache holds it (not borrowed as KV pages); the
    // free held slots in ascending order.
    std::vector<std::byte*> copy_address_;
    std::vector<bool> copy_held_;
    std::int32_t held_copy_slots_ = 0;
    std::vector<std::int32_t> free_copy_slots_;
    std::int64_t copyable_records_ = 0;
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
