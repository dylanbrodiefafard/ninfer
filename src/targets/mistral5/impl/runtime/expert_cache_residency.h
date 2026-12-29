#pragma once

// The routed experts' memory in helper mode (plans/mistral5-nano-helper.md, Section 3.2): the
// primary's record slots, the pinned host pool, the copies between them and the expert table. It
// carries out what ExpertCachePolicy decides. ExpertResidency serves an Engine without a helper.
//
// Slots are of two kinds: the home slots of the records at home on the primary, loaded once and
// never written again, and the cache slots, the fixed ones followed by the KV extents' ones. The
// host pool holds the tail records and the copies of helper records, also loaded once. A mirror of
// a helper record without such a copy comes from the helper's bank: the helper copies the record
// into a buffer in host memory, and the settlement that finds it there starts the copy into the
// slot.
//
// Prefill has operands of its own: a table, an upload ring and a copy stream. So one prefill step
// may run on another compute stream, prepared from another thread, while rounds run and settle. It
// reads home slots and host RAM, its staging slots, and copies of the cache that it pins for as
// long as one layer reads them.
//
// Streams. The compute stream is the caller's: it runs every reader of a slot but the prefill's,
// the uploads and the moves inside the primary. The demand stream carries the copies a layer waits
// for, the fill stream the background ones. Three rules keep them apart; breaking one gives wrong
// answers without an error:
//   - A slot that becomes empty may still have readers or KV users queued on the compute stream.
//     After every change that empties slots, end_staging and return_extents included, an event is
//     recorded there, and the demand and fill streams wait for the latest one before they write.
//   - A plan is carried out in this order: table entries on the host; the compute stream waits for
//     cancelled background copies; the moves; the event; then new copies or KV writes.
//   - Uploads are staged in a ring of pinned buffers with one event each. The host waits for a
//     buffer's event before it writes the buffer again, since a prefill chunk returns before the
//     primary has read its last upload.
//
// The primary has one copy engine for each direction of its link (asyncEngineCount 2), and it runs
// the copies of all streams one after the other. Stream priorities do not order them. So a round
// queues no copy while a prefill step or a background copy may have one there.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"
#include "targets/mistral5/impl/runtime/expert_bank_reader.h"
#include "targets/mistral5/impl/runtime/expert_cache_policy.h"
#include "targets/mistral5/impl/runtime/expert_placement_planner.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/routed_expert_store.h"
#include "targets/mistral5/impl/runtime/routed_prepare.h"

#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

struct ExpertCacheOptions {
    // Slots of kRecordBytes in the primary's memory outside the KV pool: the placement's Primary
    // records plus the cache's fixed part, which gets what those records leave.
    std::int32_t primary_slots = 0;
    // layers, experts, fixed_slots, extents, slots_per_extent and bank_mirrors are set by the
    // residency.
    mistral5::ExpertCacheConfig cache;
    mistral5::ExpertSavings savings;
    // Per helper the reads of its bank, for mirrors of records without a host copy; they outlive
    // the residency. Empty: only records with a host copy have mirrors.
    std::vector<ExpertBankReader*> bank_readers;
};

class ExpertCacheResidency;

// A prefill's hold on its staging slots. Destroying it returns them on every exit: end,
// interruption, cancellation and error. It must not outlive its residency.
class ExpertStaging {
public:
    ExpertStaging() = default;
    ~ExpertStaging();

    ExpertStaging(ExpertStaging&& other) noexcept;
    ExpertStaging& operator=(ExpertStaging&& other) noexcept;

private:
    friend class ExpertCacheResidency;

    ExpertStaging(ExpertCacheResidency& owner, cudaStream_t compute)
        : owner_(&owner), compute_(compute) {}

    ExpertCacheResidency* owner_ = nullptr;
    cudaStream_t compute_        = nullptr;
};

/**
 * The Engine's thread calls everything but a prefill's prepare, always with the same compute
 * stream.
 *
 *   host round:   publish, prepare per MoE layer, join, account_round, settle
 *   published:    begin_published_round, read its view, join, account_round, settle
 *   prefill step:  begin_prefill_step, prepare per MoE layer of each chunk, join,
 *                  end_prefill_step
 *   between them:  reclaim, return_extents, begin_staging, plan_fills, in any order
 *
 * A prefill step may run beside rounds, its prepare calls on one other thread and compute stream.
 * reclaim, begin_staging and the end of a staging hold wait for the end of the step. return_extents
 * may come during one, because it only adds empty slots. The caller also orders the step's compute
 * stream behind the rounds' one before its first chunk. Calls from both threads take turns.
 *
 * publish comes after the last of the other calls and before the first fork of a round to another
 * stream. From there until the next settle, reclaim or begin_staging no entry of the rounds' table
 * and no mask changes. In a round prepare copies records for its own layer, and may take the slot
 * of an earlier layer's copy that the round did not use. That copy's table entry and, for a mirror,
 * the helper's mask change at settle, so the helper takes the record over with the next round.
 *
 * A failed round contributes no lookup totals and poisons the cache; only destruction may
 * follow. A successfully executed round settles even if it publishes no tokens.
 */
class ExpertCacheResidency final : public RoutedExpertStore {
public:
    static constexpr std::int32_t kExperts      = Geometry::moe.experts;
    static constexpr std::int64_t kRecords      = ExpertResidency::kRecords;
    static constexpr std::size_t kRecordBytes   = ExpertResidency::kRecordBytes;
    static constexpr std::int32_t kTrunkRecords = Geometry::moe_blocks * kExperts;
    // Words of one layer's expert bit mask.
    static constexpr std::int32_t kMaskWords = kExperts / 32;

    /**
     * Loads the Primary records into home slots and the tail and the host copies into the host
     * pool, then fills the cache with the most valuable copies. placement covers all kRecords
     * records. With the drafter every record of Geometry::mtp_routed_layer is at home on the
     * primary; without it that layer is never routed, and its records are neither loaded nor
     * counted whatever home they name. column_rates holds per trunk record the share of trunk
     * columns that route to it, in [0, 1]. extent_slots are KvExtents::slot_addresses, all held by
     * the cache; their memory outlives this object, and construction joins the device before it
     * writes them.
     *
     * Throws std::invalid_argument when primary_slots does not hold the Primary records, the ready
     * and the staging slots, or the placement breaks a rule above; artifact::ArtifactError on a
     * short or failed read; and propagates allocation and CUDA failures.
     */
    ExpertCacheResidency(const ExpertRecordFile& file, const mistral5::ExpertPlacement& placement,
                         std::span<const double> column_rates, const ExpertCacheOptions& options,
                         MtpExecution mtp, std::span<std::byte* const> extent_slots,
                         std::int32_t slots_per_extent, cudaStream_t compute);
    ~ExpertCacheResidency() override;

    // Host bytes the constructor pins for this placement, for the caller's memory check.
    [[nodiscard]] static std::size_t host_pool_bytes(const mistral5::ExpertPlacement& placement,
                                                     MtpExecution mtp);

    // Uploads the expert table's columns that changed since the last publish.
    void publish(cudaStream_t compute);

    // Tail-free only. Uploads on compute before any reader forks; ownership is frozen until
    // settlement. The masks obtained immediately afterwards belong to the same generation.
    [[nodiscard]] PublishedExpertTable begin_published_round(cudaStream_t compute);

    // Select the next round's mirror share and refill value before publishing the route masks.
    void select_return_band(std::int32_t columns);

    // After the joined execution, count routes against the still-live generation. The host
    // path already staged its per-call counts. A later fatal failure rolls back saved totals.
    void account_round(const mistral5::RoundUse& trunk, std::int32_t draft_columns = 0,
                       std::span<const std::int32_t> drafts = {});

    // Bit e % 32 of word layer * kMaskWords + e / 32 is set when `helper` computes expert e of
    // trunk layer `layer` in decode: it is e's home, and e has no mirror or one that rests
    // (ExpertCachePolicy::mirror_computes). [moe_blocks * kMaskWords] words of
    // host memory, valid until the next settle, reclaim or begin_staging.
    [[nodiscard]] std::span<const std::uint32_t> helper_mask(mistral5::ExpertHome helper) const;

    /**
     * The moe_experts operands of routed layer `layer`: its expert table column, I64 [E], and the
     * deferral when records are being copied. The column names each record's home or cache slot,
     * else its mapped host address (tail), else 0 (a helper record without a mirror). expert_ids
     * are all routed ids of the pass in any order.
     *
     * Decode (rounds and draft steps): a routed tail record that is not resident is copied into a
     * ready slot, then into that of an earlier layer's copy that is worth less, or else read
     * through its mapped address. While a prefill step is open or a background copy is queued, it
     * is always read there, which shares the link instead of waiting for it, and settle may start
     * its copy.
     *
     * Prefill: a resident copy of a tail record is pinned until the step's next prepare or its end.
     * If the prefill holds the staging slots, the other tail records are copied into them, the most
     * routed first, as many as the link brings while the layer's mixers run; `compute` waits for
     * them here, and the column names the slots, so there is no deferral. The call returns when all
     * but the last copy have arrived, and rounds may prepare and settle meanwhile. What is left is
     * read through its mapped address. No use is counted for the cache.
     *
     * The operands stay valid until the work that reads them completes.
     */
    [[nodiscard]] PreparedExperts prepare(std::int32_t layer,
                                          std::span<const std::int32_t> expert_ids,
                                          ExpertTraffic traffic, cudaStream_t compute) override;

    // Before a prefill step that runs beside rounds starts. Its copies include the answers of the
    // helper, which the residency does not see.
    void begin_prefill_step();

    // After a prefill step: its copies may leave their slots again. Its work is complete, or queued
    // on the rounds' own compute stream, behind which every later write to a slot waits.
    void end_prefill_step() noexcept;

    // After account_round, makes finished copies resident and chooses the next generation.
    // A max_fills of zero allows no new background copies while a restore has the link.
    void settle(std::span<const float> waits_us, std::int32_t max_fills, cudaStream_t compute);

    // The idle engine's background copies: makes finished ones resident and starts others. Whether
    // any is in flight, so that the caller comes back.
    bool plan_fills(cudaStream_t compute);

    // Staging slots for a prefill whose chunks are wide enough to use them, held by the result.
    // Throws std::logic_error while another prefill holds them.
    [[nodiscard]] ExpertStaging begin_staging(cudaStream_t compute);

    // Records why the Program's round failed, unless a failure is already known: its claims stay
    // open, so no later plan is safe. From then on return_extents, which closing lanes still
    // reaches, does nothing and every other call but the counters rethrows the first failure. A
    // failure inside this class records itself.
    void fail(std::exception_ptr cause) noexcept;

    void reclaim(std::span<const std::int32_t> extents, cudaStream_t compute) override;
    void return_extents(std::span<const std::int32_t> extents, cudaStream_t compute) override;

    // Extents worth taking from idle chats.
    [[nodiscard]] std::int32_t demand_extents() const noexcept { return policy_->demand_extents(); }

    // The rounds' expert table of one MoE layer on the device, I64 [E], as last published.
    [[nodiscard]] Tensor round_table(std::int32_t layer) const {
        return Tensor(static_cast<std::int64_t*>(operands_.p) +
                          static_cast<std::ptrdiff_t>(layer) * kExperts,
                      DType::I64, {kExperts});
    }

    // Columns that routed to each trunk record since construction, for a placement by own traffic.
    [[nodiscard]] std::span<const std::uint64_t> lookup_counts() const noexcept {
        return round_counts_.trunk();
    }

    // As lookup_counts, for the draft steps' routes to the draft head, [experts].
    [[nodiscard]] std::span<const std::uint64_t> draft_lookup_counts() const noexcept {
        return round_counts_.draft_routes();
    }

    // Draft steps that used each expert of the draft head, whatever their columns, [experts].
    [[nodiscard]] std::span<const std::uint64_t> draft_use_counts() const noexcept {
        return round_counts_.draft_uses();
    }

    // As lookup_counts, for prefill. A copy, because a prefill step may run beside the caller; its
    // chunk in progress is counted up to the layer that it has reached.
    [[nodiscard]] std::vector<std::uint64_t> prefill_lookup_counts() const {
        const std::lock_guard lock(mutex_);
        return prefill_lookup_counts_;
    }

    [[nodiscard]] ExpertCacheUses uses(ExpertTraffic traffic) const {
        const std::lock_guard lock(mutex_);
        return traffic == ExpertTraffic::Decode ? round_counts_.uses() : prefill_uses_;
    }

    [[nodiscard]] const mistral5::ExpertCachePolicy& policy() const noexcept { return *policy_; }

private:
    friend class ExpertStaging;

    // A background copy under way. `event` numbers its event in fill_events_ and, while the helper
    // still copies the record into host memory, its buffer there.
    struct Fill {
        enum class Stage : std::uint8_t {
            FromBank,  // the helper copies into the buffer; nothing is queued for the slot
            Abandoned, // as FromBank, but the slot is another's
            ToSlot,
            Cancelled // as ToSlot, but the slot is another's once the queued copy has passed
        };

        mistral5::CacheFill copy;
        std::size_t event        = 0;
        Stage stage              = Stage::ToSlot;
        ExpertBankReader* reader = nullptr; // of the helper that has the record, before ToSlot
    };

    [[nodiscard]] ExpertBankReader& bank_reader(std::int32_t record) const;
    // Queues the copy of a fill's record from `source` into its slot.
    void copy_to_slot(const Fill& fill, const std::byte* source);
    // Whether a round's copy could wait for another one on the link.
    [[nodiscard]] bool link_taken() const;
    // Moves a copy on; whether it is over.
    [[nodiscard]] bool advance_fill(Fill& fill);
    // The most copies that the policy may have under way: one that lost its slot keeps its event
    // and its buffer until it is over.
    [[nodiscard]] std::int32_t fill_limit() const;

    void end_staging(cudaStream_t compute) noexcept;
    void finish_fills();
    void carry_out(const mistral5::CachePlan& plan, cudaStream_t compute);
    void start_fills(const std::vector<mistral5::CacheFill>& fills);
    // Table entry of a record by the homes and the policy's present slots.
    [[nodiscard]] std::int64_t entry(std::int32_t record) const;
    // As entry, as if the cache were empty.
    [[nodiscard]] std::int64_t uncached_entry(std::int32_t record) const;
    void require_usable() const;
    // Runs `change` unless a failure is known, and records one that it throws.
    template <class Change>
    decltype(auto) guarded(Change&& change);
    // Orders the demand and fill streams' next writes behind the work queued on `compute`.
    void slots_emptied(cudaStream_t compute);
    void update_entry(std::int32_t record);
    void account_fixed_home(std::size_t record, ExpertCacheUses& uses) const;
    // Brings the masks of the layers whose share of computing mirrors changed up to date.
    void update_shares();

    // Pinned upload buffers of one table column each, used in turn, with the event after each one's
    // last upload.
    struct UploadRing {
        explicit UploadRing(std::size_t columns);

        // Copies a column to the device on `compute`, after any earlier use of its buffer.
        void upload(std::span<const std::int64_t> column, std::int64_t* destination,
                    cudaStream_t compute);

        PinnedHostBuffer memory;
        std::deque<CudaEvent> uploaded;
        std::size_t next = 0;
    };

    // Routes per expert of the layer.
    using RouteCounts = std::array<std::int32_t, kExperts>;
    [[nodiscard]] PreparedExperts prepare_round(std::int32_t layer,
                                                std::span<const std::int32_t> expert_ids,
                                                const RouteCounts& routes, cudaStream_t compute);
    // Pins the layer's cached copies, chooses the records to stage and uploads the table column,
    // which names the slots of both. `columns` are the pass's tokens.
    [[nodiscard]] Tensor plan_prefill(std::int32_t layer, const RouteCounts& routes,
                                      std::size_t columns, std::vector<mistral5::CacheFill>& staged,
                                      cudaStream_t compute);
    // Copies the records into their staging slots and lets `compute` wait for them. Runs without
    // the lock: it touches only what the prefill's thread owns.
    void stage(std::span<const mistral5::CacheFill> records, cudaStream_t compute);
    [[nodiscard]] std::byte* host_address(std::int64_t record) const;

    // Held by every call that changes or reads what the rounds' and the prefill's thread share: the
    // policy, the uses and the failure. Recursive, because a failing begin_staging ends its hold.
    mutable std::recursive_mutex mutex_;
    std::vector<ExpertBankReader*> bank_readers_;
    CudaStream demand_stream_;
    CudaStream fill_stream_;
    CudaStream prefill_stream_; // copies into the staging slots
    DeviceBuffer primary_records_;
    PinnedHostBuffer host_records_;
    std::vector<mistral5::ExpertHome> home_; // per trunk record
    std::vector<std::byte*> cache_slot_;     // per policy slot
    std::vector<std::byte*> home_slot_;      // per record: its home slot, or null
    std::vector<std::int32_t> host_slot_;    // per record: its place in the host pool, or -1
    std::unique_ptr<mistral5::ExpertCachePolicy> policy_;
    // I64 [E, routed_layers] on the device: the rounds' expert table, then their deferral slots.
    DeviceBuffer operands_;
    DeviceBuffer prefill_operands_;           // the prefill's expert table
    std::vector<std::int64_t> table_;         // the rounds' expert table on the host
    std::vector<std::int64_t> prefill_table_; // the prefill's, as last uploaded
    std::vector<std::int32_t> mirror_shares_; // per trunk layer, as in the masks
    std::vector<bool> changed_;               // per layer: its table column since the last publish
    // A round uploads at most two columns per layer, a chunk one.
    static constexpr std::size_t kUploads = 2 * std::size_t{Geometry::routed_layers} + 2;
    UploadRing uploads_{kUploads};
    UploadRing prefill_uploads_{std::size_t{Geometry::routed_layers} + 1};
    std::array<std::vector<std::uint32_t>, mistral5::kExpertHomes> helper_mask_;
    CudaEvent emptied_{cudaEventDisableTiming};
    CudaEvent staging_emptied_{cudaEventDisableTiming}; // the slots of the present staging hold
    std::deque<CudaEvent> demand_ready_;                // per routed layer
    // After the last staged copy. Only one is queued at a time, so that the background copies and
    // the helper's answers take turns with them.
    CudaEvent staged_{cudaEventDisableTiming};
    bool prefill_open_ = false; // between begin_prefill_step and end_prefill_step
    std::deque<CudaEvent> fill_events_;
    std::vector<std::size_t> free_fill_events_;
    std::vector<Fill> fills_;
    // Records that claims of the open round copied or dropped; their entries change at settle.
    std::vector<std::int32_t> changed_records_;
    std::vector<std::int32_t> staging_; // the slots a prefill holds
    // A failure of end_staging, which a destructor cannot throw; the next call does.
    std::exception_ptr failure_;
    RoundExpertCounts round_counts_;
    bool round_counted_ = false; // Accounted but not yet resolved by settle.
    std::vector<std::uint64_t> prefill_lookup_counts_;
    ExpertCacheUses prefill_uses_{};
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
