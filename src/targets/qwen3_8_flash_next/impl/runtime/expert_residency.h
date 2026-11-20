#pragma once

// Qwen3.8-Flash-Next routed-expert residency (docs/maintainer/qwen3.8-flash-next-plan.md, "Expert
// residency design"): the routed-expert records the 5090 reads from device-mapped pinned host
// memory (every record, or only the tail with an expert helper), a VRAM slot cache of two record
// size classes, and the device tables that ops::moe_expert_cache_admit/commit and ops::moe_experts
// read. Replacement runs on the device inside those Ops; this file owns the storage, its sizing
// and the initial state.

#include "runtime/cuda_event.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {

inline constexpr std::int32_t kExpertLayers  = 48;
inline constexpr std::int32_t kRoutedExperts = ops::kMoeExperts;

// Bytes of one pinned host chunk of the production store: 13 chunks for the 50.3 GB store.
inline constexpr std::size_t kExpertHostChunkBytes = std::size_t{4} << 30;

/**
 * Pinned, device-mapped host memory holding the kept routed-expert records.
 *
 * codecs gives the codec of every expert, layer-major ([layer * 512 + expert]); its size is
 * layers * 512 with 1 <= layers <= 48. kept is empty (every record is kept) or U32 [layers, 16]
 * bitsets (bit e % 32 of word e / 32 of layer l's row) selecting the records the store holds; the
 * others have no host copy. Kept records of ops::moe_expert_record_bytes(codec) bytes are packed
 * in layer-major order, at 256-byte aligned offsets, into HostPinnedArena chunks of at most
 * chunk_bytes (a chunk always holds at least one record; no kept record means no chunk). Records
 * start zeroed. Invalid arguments throw std::invalid_argument; allocation and CUDA registration
 * failures propagate.
 *
 * The loader fills each kept record once with write_record before device work reads it;
 * concurrent write_record calls for distinct records are safe. Records are then immutable:
 * moe_experts reads them through device_addresses() while the store lives. Moving the store keeps
 * every address.
 */
class ExpertHostStore {
public:
    ExpertHostStore(std::span<const ops::MoeExpertCodec> codecs, std::size_t chunk_bytes,
                    std::span<const std::uint32_t> kept = {});

    ExpertHostStore(const ExpertHostStore&)            = delete;
    ExpertHostStore& operator=(const ExpertHostStore&) = delete;
    ExpertHostStore(ExpertHostStore&&) noexcept        = default;
    ExpertHostStore& operator=(ExpertHostStore&&)      = default;
    ~ExpertHostStore()                                 = default;

    // Copies record, whose size must equal the expert's record bytes, into the store. Throws
    // std::out_of_range (out of range or not kept) or std::invalid_argument.
    void write_record(std::int32_t layer, std::int32_t expert, std::span<const std::byte> record);

    // The kept record's bytes; std::out_of_range for a record that is not kept.
    [[nodiscard]] std::span<const std::byte> record(std::int32_t layer, std::int32_t expert) const;
    [[nodiscard]] ops::MoeExpertCodec codec(std::int32_t layer, std::int32_t expert) const;
    [[nodiscard]] bool kept(std::int32_t layer, std::int32_t expert) const;

    [[nodiscard]] std::int32_t layers() const noexcept { return layers_; }

    [[nodiscard]] std::size_t chunk_count() const noexcept { return chunks_.size(); }

    // Record bytes the store holds.
    [[nodiscard]] std::size_t kept_bytes() const noexcept { return kept_bytes_; }

    // Every record's device-mapped address with its codec in bit 0, layer-major; a record that is
    // not kept has address 0 (only its codec tag), which no Op may read through.
    [[nodiscard]] std::span<const std::uint64_t> device_addresses() const noexcept {
        return device_addresses_;
    }

    // Records of each codec over all entries (kept or not), indexed by ops::MoeExpertCodec.
    [[nodiscard]] std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts() const noexcept {
        return codec_counts_;
    }

private:
    [[nodiscard]] std::size_t index(std::int32_t layer, std::int32_t expert) const;
    [[nodiscard]] std::size_t kept_record_index(std::int32_t layer, std::int32_t expert) const;

    std::int32_t layers_    = 0;
    std::size_t kept_bytes_ = 0;
    std::vector<HostPinnedArena> chunks_;
    std::vector<ops::MoeExpertCodec> codecs_;
    std::vector<std::byte*> records_;
    std::vector<std::uint64_t> device_addresses_;
    std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts_{};
};

// Slots of each pool, indexed by ops::MoeExpertCodec.
struct ExpertSlotPlan {
    std::array<std::int32_t, ops::kMoeCacheCodecTags> slots{};

    [[nodiscard]] std::size_t bytes() const noexcept;
};

// Share of the slot budget given to the NVFP4 pool, in percent. The plan's cache simulation on
// recorded decode routing (two LRU pools, fill on miss) found PCIe time per step flat for 600 to
// 1,200 NVFP4 slots at both 20 GB and 23.4 GB, and worse when the pool holds every NVFP4 expert
// (effectively pinning them); 11% of the budget lands inside that optimum at both sizes.
inline constexpr std::size_t kNvfp4BudgetPercent = 11;

/**
 * Splits a VRAM byte budget between the two slot pools: the NVFP4 pool takes kNvfp4BudgetPercent
 * of the budget, F3 slots take the rest, and NVFP4 slots then grow into budget the F3 pool cannot
 * use. No pool exceeds its expert count. For 20 GB and the chosen store this is 795 NVFP4 and
 * 8,915 F3 slots. Exact; never throws.
 */
[[nodiscard]] ExpertSlotPlan
plan_expert_slots(std::size_t budget_bytes,
                  std::array<std::int32_t, ops::kMoeCacheCodecTags> expert_counts);

// Replacement policy, from replaying lane-batched decode traces through the exact admit model
// (tools/parity/qwen3_8_flash_next/replay_cache.py; docs/maintainer/qwen3.8-flash-next-plan.md,
// "Expert admission policy"): GCLOCK counters capped at 8 save 4-11% of miss bytes against CLOCK
// bits at C = 1..6, and the frequency filter, with counts halved every 8 x (total slots) lookups,
// saves a further 2-8% at C >= 2 (16% at C = 4 and 6 together) but costs about 10% at C = 1, so
// the Forward applies it to decode rounds of two or more lanes only.
inline constexpr std::int32_t kExpertReferenceLimit  = 8;
inline constexpr std::int64_t kFrequencyHalvingSlots = 8;

class ExpertHelper;

struct WarmExpertMirror {
    std::int32_t code;
    std::size_t flex_slot;
};

// Reserves the highest flex slots for the admitted tail, regardless of its counts. Fills the
// remaining slots from highest to lowest with the most-used mirrors, ties by ascending code.
// The disjoint masks have one bit per count; empty counts disable warm start.
[[nodiscard]] std::vector<WarmExpertMirror>
plan_warm_mirrors(std::span<const std::uint32_t> admission, std::span<const std::uint32_t> domain,
                  std::span<const std::uint64_t> counts, std::size_t flex_slots);

// The static tiers of the expert-helper placement as the 5090 cache sees them
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md, "Three-tier placement"). The spans are all
// empty (CUDA-only), or primary_slots and admit_eligibility are complete and mirror_domain is
// empty or complete.
//
//   primary_slots     I32 [L * 512], layer-major: the fixed slot of each pinned record P in its
//                     codec's pool, -1 for every other record. The pinned records of each codec
//                     fill that pool's fixed slots exactly, each slot once.
//   admit_eligibility U32 [L,16] bitsets (bit e % 32 of word e / 32 of layer l's row): the records
//                     the cache may admit, which are F3 records outside P and outside the helper's
//                     bank (the tail). Only flex slots hold them.
//   pinned_pools      the fixed pools already filled with P. Residency adopts them.
//   mirror_domain     U32 [L,16] bitsets: helper F3 records that flex slots may hold as mirrors.
//   warm_mirrors      caller-filled flex slots, from plan_warm_mirrors; residency publishes them.
//   helper            immutable source bank and staging for mirror refills; outlives residency.
struct ExpertTiers {
    std::span<const std::int32_t> primary_slots;
    std::span<const std::uint32_t> admit_eligibility;
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags>* pinned_pools = nullptr;
    std::span<const std::uint32_t> mirror_domain{};
    std::span<const WarmExpertMirror> warm_mirrors{};
    ExpertHelper* helper = nullptr;
};

// Live frequency count a nonresident mirror record needs before refill copies it: its second
// counted decode/verification lookup since the counts were last halved. A mirror costs a 2 MB
// PCIe copy to save a few microseconds of helper time per later use, so a single route does not
// earn one.
inline constexpr std::int32_t kMirrorAdmitCount = 2;

// Benefit of one use of a resident tail record relative to one use of a mirror
// (ops::MoeCacheMirrors::primary_weight): a nonresident tail record costs a 1,996,800-byte mapped
// read inside the 5090's expert kernel, about 42 us at the measured 47-49 GB/s Gen5 mapped-read
// rate, while a mirror saves the R9700 about 4.3-5.4 us per route (C8 helper-round attribution).
// The tail read hides under the join wait while the R9700 is the critical side (C8) but not when
// the 5090 is (C1); the weight uses the 5090-critical ratio, so a mirror keeps its slot against a
// tail record only when it is used more than ten times as often.
inline constexpr std::int32_t kMirrorPrimaryWeight = 10;

/**
 * The device expert cache over an ExpertHostStore of L layers: the slot pools of plan, their CLOCK
 * state, and the tables (I64 holding U64 addresses, column l = layer l)
 *
 *   expert_table [512,L]: the address moe_experts reads each expert from (slot or mapped host
 *                         record, codec in bit 0); column l is that layer's MoeExpertBank table;
 *   host_table   [512,L]: every record's tagged mapped host address (read only);
 *   fill_table   [512,L]: pending fills of the current layer call (0 between calls), which
 *                         moe_expert_cache_fill copies and moe_expert_cache_commit publishes.
 *
 * Each table starts 4096-byte aligned, so every layer column (4096 bytes) is too. cache() carries
 * the slot index I32 [512,L] (the inverse of the owners, which the Ops maintain),
 * reference_limit kExpertReferenceLimit, each pool's CLOCK range and the frequency state (counts
 * I32 [512,L], zeroed, halved every kFrequencyHalvingSlots x (admittable slots) lookups, below).
 *
 * The F3 pool has plan.slots[F3] fixed slots in its own allocation and, after them, one flex slot
 * per entry of flex_addresses (ops::MoeExpertSlotPool): device addresses of F3-record-sized,
 * 256-byte aligned, pairwise disjoint memory that another owner lends (KvExpertExtents, pages of
 * the shared QSA pool). The memory must be idle during construction and stay valid for this
 * object's lifetime; its owner borrows and returns the flex slots through the Ops. The NVFP4 pool
 * has fixed slots only.
 *
 * calib_counts is empty or holds one calibration routing count per expert, layer-major. Warm
 * start: each pool receives its codec's experts with nonzero count in descending count order
 * (ties to the lower layer-major index), as many as it has slots, fixed and flex. The hottest
 * takes the last slot (the highest flex slot, which KvExpertExtents takes back last) and the
 * coldest admitted one follows the empty slots. Every reference counter is 0 and each hand starts
 * at the first slot of its pool's CLOCK range (slot 0 without tiers), so CLOCK first reclaims empty
 * slots, then the coldest records. Without counts every slot starts empty and every
 * entry names the host record. The constructor copies the warm records on stream and synchronizes
 * it; it throws std::invalid_argument for invalid arguments and propagates CUDA failures.
 *
 * With tiers, the pinned records P arrive in their fixed slots (tiers.pinned_pools) and are never a
 * victim (the Op's pinning, ops::MoeExpertSlotPool): each such slot has owner
 * kMoeCacheBorrowedSlot for the object's lifetime, its expert_table entry names the slot
 * permanently, its slot_index stays -1 because no owner code names the slot, and each pool's
 * CLOCK range starts past its fixed slots (clock_first = F), so admit visits only the F3 flex
 * slots and the NVFP4 pool admits nothing. P records lie outside every admit_eligibility domain,
 * so the Ops that read the eligibility (admit, stage, refill select) never look at them: that
 * exclusion, not the slot state, keeps the Op domain's "table names the slot iff slot_index >= 0"
 * invariant true for every record those Ops touch. Callers must pass tiers.admit_eligibility to
 * every admit and stage, and must never borrow or return a fixed slot (the streaming windows);
 * only flex slots are lent. Nonempty calib_counts warms as many eligible F3 records as fit, the
 * hottest first and zero counts included, into the highest flex slots. The caller writes the
 * warm mirrors into slots below them before constructing residency. KvExpertExtents takes
 * those slots back first.
 *
 * Mirrors (tiers.mirror_domain nonempty): mirror records are copies of the helper's records, the
 * master. Only warm start and refill place them; refill replacement, KV reclaims and demand
 * admission remove them, and a mirror never takes a tail record's slot. Admits never take the slot
 * of a mirror their call routes, hits do not raise a mirror's reference counter, and a tail miss
 * takes a mirror's slot only when kMirrorPrimaryWeight times its count is at least the mirror's,
 * so a tail miss evicts cold, unreferenced mirrors before referenced tail records while a hot
 * mirror survives a cold tail record. A layer's partition reads its local set, P union T union its
 * resident mirrors; until the layer's local partial only its own admit changes that set, adding
 * tail records and removing unrouted mirrors, so the routed part stays exact.
 * Callers pass mirror_state() to every admit (ops::MoeCacheMirrors, counted in
 * decode/verification rounds), to every borrow of flex slots and to moe_expert_partition, and call
 * note_decode_round after each settled round, which requests a refill while placement is open so
 * that live counts can replace cold mirrors (MoeRefillMirrors with kMirrorAdmitCount). Refill
 * places mirrors only while the flex slots the cache holds exceed the tail's flex demand
 * (admittable F3 records beyond the admit-fixed F3 slots) by at least the margin set_flex_held
 * gives (one KV extent): as the KV pool takes extents back, mirror placement stops while the tail
 * still fits after the next reclaim, and refill then serves only the tail (DisplaceOnly), whose
 * candidates take leftover mirrors' slots under kMoeCacheMaxPrimaryWeight.
 *
 * The mirror activity (ops::MoeMirrorState) makes a closed placement free once the last mirror
 * leaves: this object writes the placement entry, in stream order, whenever set_flex_held changes
 * it, and starts the slot count at the warm mirrors; the Ops keep the count. While both are zero
 * (a filled KV pool), the partition is the static split, admits run without their mirror steps
 * and no settled round requests a refill, so decode costs what it costs without mirrors.
 *
 * The frequency halving period counts the slots of the CLOCK ranges, which are the slots that can
 * hold admitted records (fixed and flex without tiers, flex with them). Without any, the period
 * is ops::kMoeCacheMaxHalvingLookups: the counts then decide nothing, and no halving pass runs in
 * practice.
 *
 * The store holds the records the 5090 reads through mapped memory or copies into slots: with
 * tiers only the tail, without them every record. It must outlive this object. The views stay valid
 * for its lifetime; the Program passes them to the moe_expert_cache Ops and moe_experts, which own
 * every later state change.
 */
class ExpertResidency {
public:
    ExpertResidency(const ExpertHostStore& store, const ExpertSlotPlan& plan,
                    std::span<const std::uint64_t> flex_addresses,
                    std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                    const ExpertTiers& tiers = {});

    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;
    ExpertResidency(ExpertResidency&&)                 = delete;
    ExpertResidency& operator=(ExpertResidency&&)      = delete;
    ~ExpertResidency();

    [[nodiscard]] ops::MoeExpertCache cache();
    [[nodiscard]] Tensor expert_table();
    [[nodiscard]] Tensor host_table();
    [[nodiscard]] Tensor fill_table();

    // A returned empty flex run requests refill until no empty eligible placement remains.
    // At a settled boundary service publishes only completed copies, then optionally reserves
    // and copies one live-frequency candidate on copy_stream. Demand can run meanwhile; the slot
    // remains protected until publication. join_refill orders the copy and publication before
    // a KV reclaim or prefill window; it waits on the host only for an unfinished cross-runtime
    // handoff. Streams and the flex address span must outlive this object.
    void request_refill();
    [[nodiscard]] bool service_refill(cudaStream_t stream, cudaStream_t copy_stream, bool allow);
    void join_refill(cudaStream_t stream);
    // After a settled decode/verification round: while mirror placement is open its counted
    // lookups changed the ranking of mirror candidates, so a refill is requested again.
    void note_decode_round();
    // The flex slots the cache holds now (not lent to the KV pool) and the room mirrors require
    // beyond the tail's flex demand; KvExpertExtents reports both after every lend or return, on
    // the compute stream, which orders the placement entry of the mirror activity it may write
    // before the next round.
    void set_flex_held(std::int32_t held_slots, std::int32_t margin_slots, cudaStream_t stream);

    // The mirror state on the device: the domain, U32 [L,16], and the activity, I32 [2] (both null
    // without a mirror domain).
    [[nodiscard]] ops::MoeMirrorState mirror_state();

    // Mirror records resident in flex slots now; synchronizes the stream. Diagnostics only.
    [[nodiscard]] std::int32_t resident_mirrors(cudaStream_t stream);

    // The fixed slots of each pool.
    [[nodiscard]] const ExpertSlotPlan& plan() const noexcept { return plan_; }

    // The F3 pool's flex slots.
    [[nodiscard]] std::int32_t flex_slots() const noexcept { return flex_slots_; }

    // F3 records the residency may admit: every F3 record, or those set in the tiers' admission
    // eligibility. The admitted F3 records beyond admit_fixed_f3_slots() can be resident only in
    // flex slots, and NVFP4 records never use them.
    [[nodiscard]] std::int64_t admittable_f3_records() const noexcept {
        return admittable_f3_records_;
    }

    // F3 fixed slots that admitted records may occupy: plan().slots of F3, or none when the fixed
    // slots hold the pinned tier.
    [[nodiscard]] std::int32_t admit_fixed_f3_slots() const noexcept {
        return pinned_ ? 0 : plan_.slots[static_cast<std::size_t>(ops::MoeExpertCodec::F3G32)];
    }

    // Mirror records warm start placed.
    [[nodiscard]] std::int32_t warm_mirrors() const noexcept { return warm_mirrors_; }

    // How decode/verification admits count mirror lookups (ops::MoeCacheMirrors::lookups):
    // Counted, or CountedPacing when no record is admittable, whose own lookups would never
    // advance the halving period.
    [[nodiscard]] ops::MoeMirrorLookups decode_mirror_lookups() const noexcept {
        return decode_mirror_lookups_;
    }

private:
    // Whether refill may place mirrors: a nonempty domain, and held flex beyond the tail's flex
    // demand by the margin.
    [[nodiscard]] bool mirror_room() const noexcept;
    // Polls, or forces, a cross-runtime handoff. After it succeeds, the CUDA event orders publish.
    [[nodiscard]] bool advance_refill(bool wait);

    std::int32_t layers_ = 0;
    ExpertSlotPlan plan_;
    std::int32_t flex_slots_            = 0;
    std::int64_t admittable_f3_records_ = 0;
    bool pinned_                        = false; // fixed slots hold the pinned tier
    std::int32_t warm_mirrors_          = 0;
    std::vector<std::uint32_t> mirror_bits_;   // host copy of the mirror domain, empty without
    bool mirrors_enabled_             = false; // the mirror domain has a record
    std::int32_t held_flex_slots_     = 0;     // flex slots not lent to the KV pool (all at start)
    std::int32_t mirror_margin_slots_ = 0;     // set_flex_held's margin
    bool placement_open_              = false; // mirror_room() as last written to the device
    ops::MoeMirrorLookups decode_mirror_lookups_ = ops::MoeMirrorLookups::Counted;
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags> slots_;
    // Tables (each layer column 4096-byte aligned), the slot index, hands, the flex address table,
    // and per-pool owner and reference arrays (fixed and flex slots), carved once from metadata_.
    DeviceArena metadata_;
    DeviceSpan expert_table_;
    DeviceSpan host_table_;
    DeviceSpan fill_table_;
    DeviceSpan slot_index_;
    DeviceSpan clock_hands_;
    DeviceSpan frequency_counts_;
    DeviceSpan frequency_lookups_;
    DeviceSpan flex_address_;
    std::array<DeviceSpan, ops::kMoeCacheCodecTags> owner_;
    std::array<DeviceSpan, ops::kMoeCacheCodecTags> referenced_;
    // Separate from demand fill columns and every graph-captured address; allocated at startup.
    DeviceBuffer refill_storage_;
    Tensor refill_state_;
    Tensor refill_source_;
    Tensor refill_destination_;
    Tensor refill_eligible_;
    Tensor refill_mirrors_;
    Tensor mirror_activity_;
    ExpertHelper* helper_ = nullptr;
    std::span<const std::uint64_t> flex_addresses_;

    // Feedback identifies a remote reservation and stops empty scans; it does not publish.
    struct RefillResult {
        std::int32_t code;
        std::int32_t slot;
    };

    static_assert(sizeof(RefillResult) == 2 * sizeof(std::int32_t));
    enum class RefillPhase { Idle, LocalCopy, Selection, HelperRead, MirrorCopy };
    PinnedHostBuffer refill_result_{sizeof(RefillResult)};
    CudaEvent refill_selected_{cudaEventDisableTiming};
    CudaEvent refill_done_{cudaEventDisableTiming};
    std::optional<cudaStream_t> refill_copy_stream_;
    std::uint64_t refill_generation_   = 0;
    std::uint64_t selected_generation_ = 0;
    bool refill_requested_             = false;
    RefillPhase refill_phase_          = RefillPhase::Idle;
    bool refill_enabled_               = true;
};

} // namespace ninfer::targets::qwen3_8_flash_next
