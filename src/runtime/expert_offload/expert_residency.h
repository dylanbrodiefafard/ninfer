#pragma once

// Routed-expert residency of the MoE record codecs (designed with Flash-Next,
// docs/maintainer/qwen3.8-flash-next-plan.md, "Expert residency design"): the routed-expert
// records the 5090 reads from device-mapped pinned host memory (every record, or only the tail
// with an expert helper), a VRAM slot cache of two record size classes, and the device tables that
// ops::moe_expert_cache_admit/commit and ops::moe_experts read. Replacement runs on the device
// inside those Ops; this file owns the storage, its sizing and the initial state. Target policy
// enters as values: the warm flex assignments a target ranks (WarmFlexRecord) and the refill
// primary weight it supplies per settled round.

#include "core/cuda_event.h"
#include "runtime/expert_offload/flex_record.h"
#include "runtime/expert_offload/expert_model.h"
#include "runtime/expert_offload/round_geometry.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_residency_tables.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

inline constexpr std::int32_t kExpertLayers  = kMoeOffloadLayers;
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
 * concurrent write_record calls for distinct records are safe. record() and device_addresses()
 * describe that startup placement. With static residency the records are then immutable. With
 * adaptive residency the store's chunks are RAM slots of the ExpertDirectory, and a record changes
 * only through writable_record while the directory holds its slot busy for a move. Moving the
 * store keeps every address.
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

    // The bytes of each pinned chunk, in order, that a store constructed from these arguments
    // registers (one HostPinnedArena each), without allocating. Throws as the constructor does
    // for invalid arguments.
    [[nodiscard]] static std::vector<std::size_t>
    chunk_sizes(std::span<const ops::MoeExpertCodec> codecs, std::size_t chunk_bytes,
                std::span<const std::uint32_t> kept = {});

    // Copies record, whose size must equal the expert's record bytes, into the store. Throws
    // std::out_of_range (out of range or not kept) or std::invalid_argument.
    void write_record(std::int32_t layer, std::int32_t expert, std::span<const std::byte> record);

    // The kept record's bytes; std::out_of_range for a record that is not kept.
    [[nodiscard]] std::span<const std::byte> record(std::int32_t layer, std::int32_t expert) const;
    // The kept record's host bytes for a writer that the record's readers are ordered against (the
    // residency directory's RAM slots); std::out_of_range for a record that is not kept.
    [[nodiscard]] std::span<std::byte> writable_record(std::int32_t layer, std::int32_t expert);
    [[nodiscard]] ops::MoeExpertCodec codec(std::int32_t layer, std::int32_t expert) const;
    [[nodiscard]] bool kept(std::int32_t layer, std::int32_t expert) const;

    [[nodiscard]] std::int32_t layers() const noexcept { return layers_; }

    // Every record's codec, layer-major.
    [[nodiscard]] std::span<const ops::MoeExpertCodec> codecs() const noexcept { return codecs_; }

    // Each pinned chunk's host bytes, for a second runtime's registration.
    [[nodiscard]] std::vector<std::span<std::byte>> chunk_spans() const;

    // Teardown after a failed drain of another device's copies into or out of the chunks: keeps
    // every chunk (pinned and registered) until process exit instead of freeing it.
    void release_on_teardown() noexcept;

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
//   pinned_pools      each codec's fixed-slot memory, already holding P at its primary slots
//                     (slots * record bytes, nothing for a codec without fixed slots). Residency
//                     adopts it; it is null exactly when the tiers are empty.
//   mirror_domain     U32 [L,16] bitsets: helper F3 records that flex slots may hold as mirrors.
//                     The store keeps none of them (address 0 with the codec tag).
//   warm_flex         the target's ranked warm flex assignments (Flash-Next: plan_warm_flex). The
//                     caller has filled the mirror slots;
//                     residency fills the tail slots from the store and publishes both.
//   warm_primary_weight the refill's primary weight (ops::MoeRefillMirrors) until a round
//                     settles: the target's value of a primary-resident record use against a
//                     mirror's at the startup request width, in [1,
//                     ops::kMoeCacheMaxPrimaryWeight].
//   helper            the immutable source bank and readback staging of live mirror refills,
//                     null without a helper (then refill never places a mirror); it outlives
//                     residency.
//   bank_addresses    empty, or [L * 512] R9700 bank addresses of the helper's records (0 for
//                     every other record, ExpertHelper::bank_addresses): with them residency
//                     keeps the durable placement in an ExpertDirectory over P, the bank and the
//                     store's kept records (helper Programs only).
//   ram_slack         empty RAM slots the directory adds to the store's (adaptive residency).
//   local             with bank_addresses, U32 [L,16] bitsets of the records the 5090 computes (P
//                     and the tail); the directory's local bitset must equal it.
struct ExpertTiers {
    std::span<const std::int32_t> primary_slots;
    std::span<const std::uint32_t> admit_eligibility;
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags>* pinned_pools = nullptr;
    std::span<const std::uint32_t> mirror_domain{};
    std::span<const WarmFlexRecord> warm_flex{};
    ExpertHelper* helper = nullptr;
    // 0 (unset) is rejected: the weight is target policy and has no neutral default.
    std::int32_t warm_primary_weight = 0;
    std::span<const std::uint64_t> bank_addresses{};
    // Adaptive residency's empty RAM slots, by codec tag (ExpertSlot with address and host
    // address, no record); empty for a static placement.
    std::array<std::span<const ExpertSlot>, ops::kMoeCacheCodecTags> ram_slack{};
    std::span<const std::uint32_t> local{};
};

// Live frequency count a nonresident mirror record needs before refill copies it: its second
// counted decode/verification lookup since the counts were last halved. A mirror costs a 2 MB
// PCIe copy to save a few microseconds of helper time per later use, so a single route does not
// earn one.
inline constexpr std::int32_t kMirrorAdmitCount = 2;

/**
 * The device expert cache over an ExpertHostStore of L layers: the slot pools of plan, their CLOCK
 * state, and the tables (I64 holding U64 addresses, column l = layer l)
 *
 *   expert_table [512,L]: the address moe_experts reads each expert from (slot or mapped host
 *                         record, codec in bit 0); column l is that layer's MoeExpertBank table;
 *   host_table   [512,L]: every record's tagged mapped host address, or with tiers address 0
 *                         and the codec tag for a record the store does not keep (read only);
 *   fill_table   [512,L]: pending fills of the current layer call (0 between calls), which
 *                         moe_expert_cache_fill copies and moe_expert_cache_commit publishes.
 *
 * Each table starts 4096-byte aligned, so every layer column (4096 bytes) is too. cache() carries
 * the slot index I32 [512,L] (the inverse of the owners, which the Ops maintain),
 * reference_limit kExpertReferenceLimit, each pool's CLOCK range and the frequency state (counts
 * I32 [512,L], zeroed, halved every kFrequencyHalvingSlots x (admittable slots) lookups, below).
 *
 * Without tiers the F3 pool has plan.slots[F3] fixed slots in its own allocation and, after them,
 * one flex slot per entry of flex_addresses (ops::MoeExpertSlotPool): device addresses of
 * F3-record-sized, 256-byte aligned, pairwise disjoint memory that another owner lends
 * (KvExpertExtents, pages of the shared QSA pool). The memory must be idle during construction and
 * stay valid for this object's lifetime; its owner borrows and returns the flex slots through the
 * Ops. The NVFP4 pool has fixed slots only. With tiers the cache views hold no fixed slot (below).
 *
 * calib_counts is empty or holds one calibration routing count per expert, layer-major. Warm
 * start: each pool receives its codec's experts with nonzero count in descending count order
 * (ties to the lower layer-major index), as many as it has slots, fixed and flex. The hottest
 * takes the last slot (the highest flex slot, which KvExpertExtents takes back last) and the
 * coldest admitted one follows the empty slots. Every reference counter is 0 and each hand starts
 * at slot 0, so CLOCK first reclaims empty slots, then the coldest records. Without counts every
 * slot starts empty and every entry names the host record. The constructor (populate_tiers for
 * a helper Program) copies the warm records on stream and synchronizes it; it throws
 * std::invalid_argument for invalid arguments and propagates CUDA failures.
 *
 * With tiers, the pinned records P arrive in their fixed slots (tiers.pinned_pools). Only the
 * expert_table points at these slots; they have no owner or slot index in the cache view. CLOCK
 * operates over the zero-based F3 flex slots alone. This makes the captured cache view independent
 * of P's eventual size. P must be outside the eligibility domain so every record an Op examines
 * still satisfies "table names an admittable slot iff slot_index >= 0". Callers pass the tier
 * eligibility to every admit and stage, and can only borrow or return flex slots. warm_flex
 * supplies the common weighted order of tail records and mirrors. Before population the caller
 * copies selected mirrors; residency copies selected tail records from the store and publishes
 * both. Refill is off when no record is admit-eligible and no helper bank can supply mirrors.
 *
 * Mirrors (tiers.mirror_domain nonempty): mirror records are copies of the helper's records, the
 * master. Only warm start and refill place them; refill replacement, KV reclaims and demand
 * admission remove them. Refill replaces either class by weighted value. Admits never take the
 * slot of a mirror their call routes; hits do not raise a mirror's reference counter. Demand uses
 * the same weighted comparison against a mirror victim, with the primary weight the target gives
 * for the round's request rows.
 * A layer's partition reads its local set, P union T union its
 * resident mirrors; until the layer's local partial only its own admit changes that set, adding
 * tail records and removing unrouted mirrors, so the routed part stays exact.
 * Callers pass mirror_state() to every admit (ops::MoeCacheMirrors, counted in
 * decode/verification rounds), to every borrow of flex slots and to moe_expert_partition, and call
 * note_decode_round after each settled round, which sets the refill weight and requests a scan
 * while placement is open (MoeRefillMirrors with kMirrorAdmitCount). Placement can use any
 * cache-held flex slot while a helper bank supplies mirrors. KV demand has priority over both
 * classes, and mirrors do not contribute to the idle-KV eviction target (FlexDemand).
 *
 * The mirror activity (ops::MoeMirrorState) makes a closed placement free once the last mirror
 * leaves: this object writes the placement entry, in stream order, whenever set_flex_held changes
 * it, and starts the slot count at the warm mirrors; the Ops keep the count. It sets the pacing
 * entry (ops::kMoeMirrorPaces) only when no record is admit-eligible: the cache's own lookups then
 * never advance the halving period, so the counted decode mirror lookups do. While placement and
 * count are zero (a filled KV pool), the partition is the static split, admits run without their
 * mirror steps and no settled round requests a refill, so decode costs what it costs without
 * mirrors.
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
class ExpertResidency final : public ExpertResidencyTables {
public:
    ExpertResidency(const ExpertHostStore& store, const ExpertSlotPlan& plan,
                    std::span<const std::uint64_t> flex_addresses,
                    std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                    const ExpertTiers& tiers = {});

    // A helper Program's cache in two steps, so its graphs can be captured before P is sized. The
    // constructor allocates every device view the graphs and Ops read (tables, flex owner and
    // reference arrays, the 48-layer eligibility and mirror bitsets, the mirror activity), whose
    // geometry depends only on the flex slots; no Op may use the cache until populate_tiers has
    // returned. populate_tiers then adopts the filled pinned pools and writes the placement into
    // those views, as the tiered constructor above does; tiers.helper must be `helper`, and the
    // tiers must hold the full 48-layer eligibility and mirror domain. It throws std::logic_error
    // when called twice or with a mismatched placement.
    ExpertResidency(ExpertHelper& helper, std::span<const std::uint64_t> flex_addresses);
    // The store is non-const: its kept records become the directory's RAM slots, which movement
    // writes.
    void populate_tiers(ExpertHostStore& store, const ExpertSlotPlan& plan,
                        std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                        const ExpertTiers& tiers);

    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;
    ExpertResidency(ExpertResidency&&)                 = delete;
    ExpertResidency& operator=(ExpertResidency&&)      = delete;
    ~ExpertResidency() override;

    [[nodiscard]] ops::MoeExpertCache cache();
    [[nodiscard]] Tensor expert_table();
    [[nodiscard]] Tensor host_table();
    [[nodiscard]] Tensor fill_table();

    // A returned empty flex run requests refill until no empty eligible placement remains.
    // At a settled boundary service (on `stream`) advances the one outstanding reservation and
    // publishes it once its copy is complete, then, when allowed, reserves one live-frequency
    // candidate: select on `stream`, the tail record's mapped fill and the feedback on
    // copy_stream. A mirror reservation then needs, over later boundaries, the helper's bank
    // readback and a CUDA copy from its staging on a refill stream of this object's own, so tier
    // traffic on copy_stream never delays it; service only polls their events. Demand can run
    // meanwhile; the slot remains protected until publication or release. Service polls any
    // abandoned helper readback even when new refills are disallowed. Returns whether another
    // boundary is needed: Draining while an abandoned helper readback is still busy (no refill
    // can start until it settles), Pending for an outstanding reservation or more eligible
    // refill work, Idle otherwise.
    // Every call passes the same copy_stream (std::invalid_argument otherwise), which with
    // `stream` and the flex address span must outlive this object.
    //
    // join_refill settles the reservation before KV reclaim, prefill or scoring without a host
    // wait. A queued CUDA fill or mirror copy publishes after a stream wait. A mirror whose CUDA
    // copy was never queued is released (ops::moe_expert_cache_refill_release_mirror) for later
    // reselection; any HIP readback drains separately into its own staging.
    enum class RefillService : std::uint8_t { Idle, Pending, Draining };
    void request_refill();

    // Qualification only (ExpertMovementParams::reader_delay_us): holds the copy stream for this
    // many microseconds (0: none) in front of every refill copy, so the copy still reads its
    // source slot at later boundaries.
    void set_refill_copy_delay(std::uint32_t microseconds) noexcept {
        refill_copy_delay_us_ = microseconds;
    }

    [[nodiscard]] RefillService service_refill(cudaStream_t stream, cudaStream_t copy_stream,
                                               bool allow);
    void join_refill(cudaStream_t stream);
    // At a settled decode/verification boundary: the target's primary weight for the latest
    // round's request rows, in [1, ops::kMoeCacheMaxPrimaryWeight], weights the next refills.
    // std::invalid_argument outside that range.
    void note_decode_round(std::int32_t primary_weight);
    // KvExpertExtents reports the cache-held slots after each reclaim or return on the compute
    // stream, which orders any write of the placement gate before the next round.
    void set_flex_held(std::int32_t held_slots, cudaStream_t stream);

    // The mirror state on the device: the domain, U32 [L,16], and the activity, I32 [3] (both null
    // without a mirror domain).
    [[nodiscard]] ops::MoeMirrorState mirror_state();

    // Device bitsets I32 [16,L] holding U32 bits: the records the 5090 computes (P union the
    // store's records; a helper Program's partition reads it) and the records its cache may admit,
    // stage or refill (the tiers' admission eligibility). Null tensors where they do not exist:
    // local without a helper, both without tiers. Fixed addresses for the object's lifetime.
    [[nodiscard]] Tensor local_bits() const { return local_bits_; }

    [[nodiscard]] Tensor admission_bits() const { return refill_eligible_; }

    // The durable placement of a helper Program (null otherwise, and before populate_tiers).
    [[nodiscard]] const ExpertDirectory* directory() const noexcept {
        return directory_ ? &*directory_ : nullptr;
    }

    // The movement executor's access to the same directory (null where directory() is).
    [[nodiscard]] ExpertDirectory* mutable_directory() noexcept {
        return directory_ ? &*directory_ : nullptr;
    }

    // Commits moved records (§17.3; ExpertResidencyTables) on `stream`:
    // ops::moe_expert_residency_commit over their entries (moe_commit_entry), then a synchronous
    // read of its error word. Updates the host mirror shadow and requests a refill (a released
    // flex slot). Throws ExpertMoveError when the Op skipped an entry, and std::invalid_argument
    // for an empty or oversized batch. Requires a directory.
    void commit_moves(std::span<const ExpertCommit> moves, cudaStream_t stream) override;

    // The cache's slot_index (ExpertResidencyTables).
    [[nodiscard]] Tensor flex_slot_index() const override;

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

private:
    ExpertResidency(std::int32_t layers, const ExpertSlotPlan& cache_plan,
                    std::span<const std::uint64_t> flex_addresses, ExpertHelper* helper,
                    std::size_t eligibility_bytes, std::size_t mirror_domain_bytes,
                    std::size_t local_bytes);
    void populate(const ExpertHostStore& store, const ExpertSlotPlan& plan,
                  std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                  const ExpertTiers& tiers);
    // The directory of the tiered placement over P (the adopted fixed pools), the helper's bank
    // and the store's kept records; populate_tiers checks its bitsets against the tiers'.
    void build_directory(ExpertHostStore& store, const ExpertTiers& tiers);

    // Selection feedback: the reserved record and its absolute F3 slot, or {-1,-1}.
    struct RefillResult {
        std::int32_t code;
        std::int32_t slot;
    };

    static_assert(sizeof(RefillResult) == 2 * sizeof(std::int32_t));

    // The selection feedback the refill copy stream last delivered.
    [[nodiscard]] RefillResult refill_result() const noexcept;
    // Polls the reservation's handoff forward (selection feedback, bank readback, CUDA copy).
    // Returns false while a step is unfinished; once it returns true, refill_done_ orders
    // publication after every copy into the slot.
    [[nodiscard]] bool advance_refill();

    std::int32_t layers_ = 0;
    ExpertSlotPlan plan_;
    // Helper graphs capture only the flex cache: pinned expert addresses are table entries.
    ExpertSlotPlan cache_plan_;
    std::int32_t flex_slots_            = 0;
    std::int64_t admittable_f3_records_ = 0;
    bool pinned_                        = false; // fixed slots hold the pinned tier
    std::int32_t warm_mirrors_          = 0;
    std::vector<std::uint32_t> mirror_bits_;     // host copy of the mirror domain, empty without
    bool mirrors_enabled_               = false; // the mirror domain has a record
    std::int32_t refill_primary_weight_ = 1;
    bool placement_open_ = false; // a mirror source and held flex, as last written to the device
    bool populated_      = false;
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags> slots_;
    // Tables (each layer column 4096-byte aligned), the slot index, hands, the flex address table,
    // and per-pool owner and reference arrays for admittable slots, carved once from metadata_.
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
    std::uint32_t refill_copy_delay_us_ = 0;
    Tensor refill_destination_;
    Tensor refill_eligible_;
    Tensor local_bits_;
    std::optional<ExpertDirectory> directory_;
    // Commit staging: entries and the error word on the host (pinned) and the device, and the
    // event the host synchronizes on (allocated with the directory).
    std::optional<PinnedHostBuffer> commit_host_;
    DeviceBuffer commit_device_;
    CudaEvent commit_done_{cudaEventDisableTiming};
    Tensor refill_mirrors_;
    Tensor mirror_activity_;
    ExpertHelper* helper_ = nullptr;
    std::span<const std::uint64_t> flex_addresses_;

    // The outstanding reservation's progress. LocalCopy: its fill, if any, is queued and
    // refill_done_ follows it (a tail record, or no record). Selection: placement was open, so the
    // feedback must show whether a mirror was selected. HelperRead: the mirror's bank readback
    // is running. MirrorCopy: its CUDA copy is queued and refill_done_ follows it.
    enum class RefillPhase : std::uint8_t { Idle, LocalCopy, Selection, HelperRead, MirrorCopy };
    PinnedHostBuffer refill_result_{sizeof(RefillResult)};
    CudaEvent refill_selected_{cudaEventDisableTiming};
    CudaEvent refill_done_{cudaEventDisableTiming};
    // Follows the latest mirror copy out of the helper's staging, which no later readback may
    // overwrite before it completes (never recorded: complete).
    CudaEvent mirror_copied_{cudaEventDisableTiming};
    std::optional<cudaStream_t> refill_copy_stream_;
    // The selected mirror's slot, validated against the flex range, while HelperRead.
    void* mirror_destination_          = nullptr;
    std::uint64_t refill_generation_   = 0;
    std::uint64_t selected_generation_ = 0;
    bool refill_requested_             = false;
    RefillPhase refill_phase_          = RefillPhase::Idle;
    bool refill_enabled_               = true;
    // Carries mirror copies from the helper's staging into flex slots, created exactly when a
    // helper and a nonempty mirror domain meet flex slots. Last member: its destruction drains it
    // before the events and before the helper (destroyed after this object) frees the staging.
    std::optional<CudaStream> mirror_copy_stream_;
};

} // namespace ninfer::runtime::expert_offload
