#pragma once

#include "ninfer/types.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "targets/qwen3_6/impl/runtime/kv_gpu_snapshot.h"
#include "runtime/kv_tiers/kv_ram_snapshot.h"
#include "runtime/kv_tiers/kv_disk_snapshot.h"
#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {
struct DeviceContext;
class HostPinnedArena;
} // namespace ninfer

namespace ninfer::targets::qwen3_6 {

enum class TextPhase {
    Prefill,
    Verify,
};

struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};

namespace detail {
template <class Variant>
struct SequencePlanImpl;
template <class Variant>
struct SequencePlannerImpl;
template <class Variant>
struct RequestPlanImpl;
template <class Variant>
struct RequestBasePlanImpl;
template <class Variant>
class ProgramImpl;
} // namespace detail

template <class Variant>
class SequencePlanner;

// These are the complete family execution types. Exact packages bind them to a private Variant;
// target selection remains outside this layer and happens once in the closed Engine registry.
template <class Variant>
class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t request_transient_capacity_bytes() const noexcept;

public:
    // Family-private construction/storage seam; exact packages expose only the completed alias.
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl<Variant>> impl_;

    template <class V>
    friend class SequencePlanner;
    template <class V>
    friend class detail::ProgramImpl;
};

template <class Variant>
class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    [[nodiscard]] SequencePlan<Variant> finalize(std::uint32_t main_page_groups) &&;

public:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl_;

    template <class V>
    friend SequencePlanner<V> make_sequence_planner(DeviceContext&, const EngineOptions&,
                                                    typename V::WeightsProfile);
};

template <class Variant>
class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

public:
    explicit RequestBasePlan(std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl_;
};

template <class Variant>
class RequestPlan {
public:
    RequestPlan(RequestPlan&&) noexcept;
    RequestPlan& operator=(RequestPlan&&) noexcept;
    ~RequestPlan();

    RequestPlan(const RequestPlan&)            = delete;
    RequestPlan& operator=(const RequestPlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

public:
    // Family-private construction/storage seam. This header is repository-internal; exact
    // packages expose only the completed alias and never inspect this pointer.
    explicit RequestPlan(std::unique_ptr<detail::RequestPlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::RequestPlanImpl<Variant>> impl_;
};

template <class Variant>
class Program {
public:
    ~Program() noexcept;

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;

    // Engine-internal fixed-lane execution surface. The public Engine owns scheduling; Program
    // owns target state images and executes one immutable decode batch membership.
    [[nodiscard]] RequestBasePlan<Variant>
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan<Variant> plan_request_for_lane(std::uint32_t lane,
                                                             const PreparedPrompt& prompt,
                                                             const RequestBasePlan<Variant>& base);
    [[nodiscard]] RequestPlan<Variant> plan_ram_reuse(const PreparedPrompt& prompt,
                                                      const RequestBasePlan<Variant>& base);
    [[nodiscard]] RequestPlan<Variant> plan_disk_reuse(const PreparedPrompt& prompt,
                                                       const RequestBasePlan<Variant>& base);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane,
                                      const RequestPlan<Variant>& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan<Variant>& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_releasing(std::uint32_t lane, const RequestPlan<Variant>& plan,
                                   std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether `resources` fit on `lane` (counting the lane's own reservation) once the retained
    // `release_lanes` are released. Unlike admission it accepts an occupied lane (window growth).
    [[nodiscard]] bool
    kv_fits_after_releasing(std::uint32_t lane, const runtime::AdmissionResources& resources,
                            std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether `plan`, planned for retained `lane`, reuses that lane's VRAM state through its
    // last prompt (up to its turn-closure checkpoint), so running it in place loses no other
    // conversation's turn. A cold or reset plan never extends the lane.
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t lane,
                                                 const RequestPlan<Variant>& plan) const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;
    // RAM-on windows retain lifetime output limits. Plans carry exact rounded pool vectors
    // and contiguous live-image budgets; grants/shrinks run only at settled boundaries.
    // A live owner keeps its image credit through every transfer. finish_suspend releases
    // the source lane only after suspension_ready; finish_resume rebinds all destination
    // state only after resume_ready. discard_suspended fences readers before image retirement.
    [[nodiscard]] bool chunked_execution_enabled() const noexcept;
    [[nodiscard]] runtime::AdmissionResources
    completion_resources(const RequestBasePlan<Variant>& base,
                         std::uint32_t prompt_token_bound) const;
    [[nodiscard]] bool shrink_window(std::uint32_t lane, const runtime::ExecutionWindow& window);
    [[nodiscard]] runtime::ExecutionWindow plan_window(std::uint32_t lane,
                                                       std::uint32_t output_tokens) const;
    [[nodiscard]] runtime::ExecutionWindow plan_suspended_window(std::uint64_t owner,
                                                                 std::uint32_t output_tokens) const;
    [[nodiscard]] bool grant_window(std::uint32_t lane, const runtime::ExecutionWindow& window);
    [[nodiscard]] bool reserve_suspension_credit(std::uint64_t owner, std::size_t bytes);
    void release_suspension_credit(std::uint64_t owner);
    [[nodiscard]] bool start_suspend(std::uint32_t lane, std::uint64_t owner);
    [[nodiscard]] bool suspension_ready(std::uint64_t owner) const;
    void finish_suspend(std::uint32_t lane, std::uint64_t owner);
    [[nodiscard]] bool start_resume(std::uint32_t lane, std::uint64_t owner,
                                    const runtime::ExecutionWindow& window);
    [[nodiscard]] bool resume_ready(std::uint64_t owner) const;
    void finish_resume(std::uint32_t lane, std::uint64_t owner);
    void discard_suspended(std::uint64_t owner);

    [[nodiscard]] runtime::PrefillStepResult
    start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan<Variant>&& plan,
                       runtime::TransientRegion transient, runtime::PrefillPace pace,
                       const OutputSession* output = nullptr);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::PrefillPace pace);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets);
    // Staged uncached suffix and whether its text-only state can yield without a transient lease.
    [[nodiscard]] std::uint32_t prefill_remaining_tokens(std::uint32_t lane) const;
    [[nodiscard]] bool prefill_suspendable(std::uint32_t lane) const;
    // Restage shared bindings after another prefill, preserving all lane-owned generation state.
    void resume_prefill_lane(std::uint32_t lane);
    [[nodiscard]] bool prefill_mixable(std::uint32_t lane) const;
    [[nodiscard]] runtime::MixedGeneratedRound
    decode_batch_with_prefill(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets,
                              std::uint32_t owner_lane);
    void set_suppressed_tokens_lane(std::uint32_t lane, std::span<const TokenId> tokens);
    void clear_suppressed_tokens_lane(std::uint32_t lane);
    void set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled);
    void resolve_prefill_lane(std::uint32_t lane, bool terminal);
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled,
                               std::span<const std::uint8_t> rejected = {});
    void abort_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] bool retain_reusable_lane(std::uint32_t lane);
    [[nodiscard]] bool copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const;
    [[nodiscard]] bool revert_cancelled_prefill_lane(std::uint32_t lane);
    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint64_t retained_use_tick(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool retained_lane_precedes(std::uint32_t left,
                                              std::uint32_t right) const noexcept;
    void fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                            const RequestPlan<Variant>& plan);
    void retarget_plan_to_ram(RequestPlan<Variant>& plan, std::uint64_t entry_id);
    [[nodiscard]] bool preserve_retained_lane(std::uint32_t lane, std::uint64_t& entry_id,
                                              bool may_block, bool& deferred,
                                              std::span<const std::uint64_t> keep);
    void evict_retained_lane(std::uint32_t lane) noexcept;
    void mark_turn_closed(std::uint32_t lane) noexcept;
    [[nodiscard]] bool capture_retained_lane(std::uint32_t lane,
                                             std::uint64_t* ram_entry_id = nullptr,
                                             bool may_block = true, bool* deferred = nullptr,
                                             std::span<const std::uint64_t> attempt_ram_ids = {});
    void restore_ram_entry(std::uint32_t lane, std::uint64_t entry_id,
                           const RequestPlan<Variant>& plan);
    void restore_disk_entry(std::uint32_t lane, std::uint64_t entry_id,
                            const RequestPlan<Variant>& plan);
    [[nodiscard]] bool has_ram_entry(std::uint64_t entry_id) const;
    // Whether a RAM entry's capture copies have landed, so its restore starts without waiting.
    [[nodiscard]] bool ram_restore_ready(std::uint64_t entry_id) const;
    [[nodiscard]] bool disk_restore_ready(std::uint64_t entry_id) const;
    [[nodiscard]] bool kv_ram_reclaim_pending() const;
    void claim_ram_entry(std::uint64_t entry_id);
    void release_ram_entry(std::uint64_t entry_id);
    void finish_ram_restore(std::uint64_t entry_id, runtime::CacheReadIntent intent);
    [[nodiscard]] bool claim_disk_entry(std::uint64_t entry_id, std::uint32_t expected_frontier,
                                        std::uint64_t hash_lo, std::uint64_t hash_hi,
                                        std::uint32_t expected_reuse_base,
                                        PrefixReusePath expected_reuse,
                                        std::uint64_t expected_committed_generation);
    void release_disk_entry(std::uint64_t entry_id);
    void invalidate_disk_entry(std::uint64_t entry_id);
    void consume_disk_entry(std::uint64_t entry_id);
    void prefetch_disk_window(std::uint64_t entry_id, std::uint32_t text_pages,
                              std::uint32_t backend_pages);
    void prefetch_disk_plan(std::uint64_t entry_id, const RequestPlan<Variant>& plan);
    void pump_disk_restore();
    void cancel_disk_restore();
    void begin_copy_hold_cancel();
    [[nodiscard]] bool copy_hold_cancel_settled() const;
    void discard_ram_capture(std::uint64_t ram_id);
    void shutdown_kv_tiers(LoadProgress progress = {});
    void set_cache_idle(bool idle);
    [[nodiscard]] runtime::kv_tiers::KvRamSnapshot kv_ram_snapshot() const noexcept;
    runtime::kv_tiers::KvRamCopySeconds harvest_kv_ram_copy_seconds();
    [[nodiscard]] std::optional<runtime::kv_tiers::KvDiskSnapshot>
    try_kv_disk_snapshot() const noexcept;
    runtime::kv_tiers::KvDiskCopySeconds harvest_kv_disk_copy_seconds();
    [[nodiscard]] qwen3_6::detail::KvGpuSnapshot kv_gpu_snapshot() const noexcept;
    [[nodiscard]] bool kv_ram_copies_ready() const;
    [[nodiscard]] bool kv_disk_copies_ready() const;
    [[nodiscard]] bool kv_disk_restore_failed() const;
    [[nodiscard]] bool kv_copies_ready() const;
    void wait_kv_ram_copies_on_compute();
    void wait_kv_ram_copies();
    void wait_kv_disk_copies();
    [[nodiscard]] std::uint64_t pending_disk_restore_ticket() const noexcept;
    void synchronize_all();
    [[nodiscard]] std::uint64_t kv_ram_index_version() const noexcept;
    [[nodiscard]] std::uint64_t kv_disk_index_version() const noexcept;
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t
    captured_context_checkpoint_tokens_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t
    restored_context_checkpoint_tokens_lane(std::uint32_t lane) const noexcept;

    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;

    // Teacher-forced NLL. Generate/serve do not call this.
    [[nodiscard]] ScoreResult score(PreparedPrompt&& prompt, RequestPlan<Variant>&& plan,
                                    runtime::TransientRegion transient, ScoreOptions options = {});

private:
    explicit Program(std::unique_ptr<detail::ProgramImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl<Variant>> impl_;

    template <class V>
    friend std::unique_ptr<Program<V>>
    create_program(const typename V::ModelView&, typename V::WeightsProfile, SequencePlan<V>&&,
                   DeviceContext&, std::unique_ptr<HostPinnedArena>);
};

template <class Variant>
[[nodiscard]] SequencePlanner<Variant>
make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                      typename Variant::WeightsProfile weights_profile);

template <class Variant>
[[nodiscard]] std::unique_ptr<Program<Variant>>
create_program(const typename Variant::ModelView& model,
               typename Variant::WeightsProfile weights_profile, SequencePlan<Variant>&& plan,
               DeviceContext& device, std::unique_ptr<HostPinnedArena> kv_ram_arena);

} // namespace ninfer::targets::qwen3_6
