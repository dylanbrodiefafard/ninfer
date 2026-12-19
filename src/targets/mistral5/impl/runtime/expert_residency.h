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
struct ExpertResidencyStats {
    std::uint64_t vram_hits    = 0;
    std::uint64_t promotions   = 0; // host records copied into VRAM and read there
    std::uint64_t mapped_reads = 0; // host records read through their mapped address
    std::uint64_t file_reads   = 0; // records read from the artifact into the host pool
    double file_seconds        = 0.0;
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
// scoring), which reads host records in place or stages them temporarily in spare slots. Prefill
// leaves the decode recency and lookup counts untouched.
enum class ExpertTraffic : std::uint8_t { Decode, Prefill };

class ExpertResidency {
public:
    static constexpr std::int32_t kExperts = Geometry::moe.experts;
    static constexpr std::int64_t kRecords = std::int64_t{Geometry::routed_layers} * kExperts;
    static constexpr std::size_t kRecordBytes =
        Geometry::moe.record_bytes(Geometry::moe.base_codec());
    // VRAM slots kept free as promotion destinations: one decode call promotes at most this many,
    // and reads any further routed host records through their mapped addresses.
    static constexpr std::int32_t kSpareSlots = 2 * Geometry::moe.top_k;

    /**
     * Places the records in rank order: the vram_slots - kSpareSlots first in VRAM slots, the
     * next host_slots in the host pool, the rest in the file only. With `mtp` enabled the MTP
     * head's routed layer ranks first, since every draft step routes through it; disabled, it
     * ranks last, since nothing routes through it. The other records rank by `prior` (decode
     * lookup counts per record, layer-major; empty means ascending record order). Requires
     * kSpareSlots < vram_slots, kExperts <= host_slots (so a call's routed records outside VRAM
     * fit the pool at once), and prior of size 0 or kRecords; throws
     * std::invalid_argument otherwise. Opens its own Reader on file.path. Throws
     * artifact::ArtifactError on a short or failed read and propagates allocation and CUDA
     * failures. Returns after every placed record is in place.
     */
    ExpertResidency(const ExpertRecordFile& file, std::int32_t vram_slots, std::int32_t host_slots,
                    std::span<const std::uint32_t> prior, MtpExecution mtp);
    ~ExpertResidency();

    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;

    /**
     * Makes every expert in `expert_ids` (the routed ids of one MoE call, k per column, in [0,E),
     * any order) readable for routed layer `layer` (a trunk MoE block, or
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
     * earlier moe_experts. The returned operands are passed to the one moe_experts call enqueued
     * on `stream` before the next prepare. Throws std::invalid_argument for an id or layer out of
     * range and propagates read and CUDA failures.
     */
    [[nodiscard]] PreparedExperts prepare(std::int32_t layer,
                                          std::span<const std::int32_t> expert_ids,
                                          ExpertTraffic traffic, cudaStream_t stream);

    [[nodiscard]] std::int32_t vram_slots() const noexcept { return vram_slots_; }

    [[nodiscard]] std::int32_t host_slots() const noexcept { return host_slots_; }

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

    // Where a record lives: kind and slot index.
    enum class Tier : std::uint8_t { File, Vram, Host };

    struct Location {
        Tier tier         = Tier::File;
        std::int32_t slot = -1;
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
