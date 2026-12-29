// The paged-Program EngineProgram surface: RequestBasePlan, RequestPlan and EngineProgram, the
// adapter through which the Engine's ConcurrentExecutor drives the family Program of a target whose
// model state is one shared paged KV pool plus a fixed-size continuation image per lane (the Qwen4
// family, targets/qwen4/impl/runtime/program.h). Its definitions
// (runtime/engine/paged_program/engine_program_impl.h) are compiled once per leaf against the
// Program contract that impl header documents.
//
// This file is included once per leaf from that leaf's package header, with
// NINFER_PAGED_PROGRAM_SURFACE_NS defined as the leaf's namespace under ninfer::targets; it
// declares the surface in that namespace, so a translation unit may include several leaves'
// packages (the target registry does). It therefore has no include guard: the leaf's package
// header guards it. It names no geometry and no family macro.
//
// Adapter mapping (executor call -> Program call, or the fixed answer for a feature the target
// lacks). Executor lanes and Program lanes are distinct indices: an executor lane maps to the
// Program lane its open_lane returned. A closed turn keeps that binding until consuming reuse or
// eviction; disposable reuse copies into another independently allocated Program lane.
//
//   plan_request_base, plan_request_for_lane   host plan: pages for prompt + output - 1 tokens
//   can_admit_lane(_after_*)                   executor lane free && Program::can_admit
//   admission_capacity                         {lanes, kv_capacity_tokens / 64, 0}
//   start_prefill_lane, advance_prefill_lane   open_lane or reuse_lane, then prefill_step
//                                              (one super-chunk) per call; masks re-armed before
//                                              the completing step. Shared pace on a Program that
//                                              overlaps prefill: starts the step or polls it
//   prefill_remaining_tokens                   prompt tokens not yet appended
//   prefill_suspendable / resume_prefill_lane  true / nothing to restage (per-lane state)
//   prefill_mixable / decode_batch_with_prefill false / std::logic_error
//   decode_batch                               mask arming and one compact decode_round(); rows
//                                              with no eligible token close and report an error
//   resolve_prefill_lane, resolve_pending_batch authoritative licensed prefix publication; native
//                                              speculation, including K0, defers model/count
//                                              commits and preserves state on zero publication
//   abort_lane                                 close_lane
//   set_suppressed_tokens_lane & co.           set_sampling before the next sampled token
//   score                                      Program::score (prefill schedule only)
//   memory_summary / kv_gpu_snapshot           Program::memory / reserved pages
//   retained lanes, prefix reuse               current frontier, typed frontend rewrite and one
//                                              occupy rollback image; exact token prefix at that
//                                              frontier, complete continuation state, no LCP
//                                              rollback
//   fork_retained_lane                         independent page/continuation copy, source unchanged
//   RAM/disk tiers                             shared FIFO/pack store, exact KV pages and
//                                              complete target-owned continuation images
//   windows, live suspension                   funded output windows, secured complete-state RAM
//                                              images with request and sampling history preserved
//   speculation                                the Program's optional native chain drafter;
//                                              complete context and request-stat transport
//   context checkpoints                        absent (rejected at startup)

#ifndef NINFER_PAGED_PROGRAM_SURFACE_NS
#    error "define NINFER_PAGED_PROGRAM_SURFACE_NS as the leaf namespace before including this surface"
#endif

#include "core/arena.h"
#include "ninfer/types.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/engine/idle_lane_policy.h"
#include "targets/qwen3_6/impl/runtime/kv_disk_snapshot.h"
#include "targets/qwen3_6/impl/runtime/kv_gpu_snapshot.h"
#include "targets/qwen3_6/impl/runtime/kv_ram_snapshot.h"
#include <ninfer/targets/qwen3_6/frontend.h>
#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

struct DeviceContext;

namespace targets::NINFER_PAGED_PROGRAM_SURFACE_NS {

class LoadedModel;
class EngineProgram;

/**
 * A request's plan, independent of the lane it runs on. Its summary carries the executor's
 * admission accounting: one lane and KV pages of the prompt plus the funded output window
 * (full completion with RAM off). The last sampled token is never appended. There are no backend
 * pages or request-transient bytes.
 */
class RequestBasePlan {
public:
    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept { return summary_; }

private:
    friend class EngineProgram;

    runtime::RequestPlanSummary summary_;
    // Tokens open_lane reserves.
    std::uint32_t reserve_tokens_ = 0;
    ResolvedSamplingParameters sampling_;
    std::vector<TokenId> suppressed_tokens_;
    bool token_logprobs_ = false;
    bool allow_reuse_    = false;
    bool force_cold_     = false;
    bool cache_write_    = true;
    std::optional<qwen3_6::RewriteCheckpointSpec> rewrite_;
};

/** A base plan bound to the executor lane it was planned for. */
class RequestPlan {
public:
    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept {
        return base_.summary();
    }

private:
    friend class EngineProgram;

    RequestBasePlan base_;
    std::uint32_t lane_ = 0;
};

/**
 * The ConcurrentExecutor's Program surface over the target Program (see the mapping above). It
 * owns the target Program and the per-lane request bookkeeping the Program does not hold: the
 * unappended prompt, the sampled-but-unresolved token, the output-session binding that supplies
 * token masks and cycle-exclusion policy, and per-request timings. Calls come from the executor's
 * worker thread, except memory_summary, kv_gpu_snapshot, routed_expert_snapshot and the snapshot
 * queries, which take no lane state; the executor serializes them with execution.
 */
class EngineProgram {
public:
    using PreparedPrompt = qwen3_6::PreparedPrompt;
    using OutputSession  = qwen3_6::OutputSession;

    // The Engine's pinned host regions: the continuation-image slab (two images per lane, three
    // with a KV RAM tier) and the KV RAM tier's arena (null without one).
    struct HostArenas {
        std::unique_ptr<HostPinnedArena> checkpoint_slab;
        std::unique_ptr<HostPinnedArena> kv_ram;
    };

    // Checks the host memory budget for the regions now (std::runtime_error) and allocates and
    // registers them on another thread bound to `device`, so the work overlaps the model load.
    // They are registered before the Program measures device memory, so their mappings never
    // enter its plans. `device` must outlive the future.
    [[nodiscard]] static std::future<HostArenas> start_host_arenas(const EngineOptions& options,
                                                                   const DeviceContext& device);

    // Joins `arenas` before the Program allocates any device state.
    EngineProgram(const LoadedModel& model, const EngineOptions& options, DeviceContext& device,
                  std::future<HostArenas> arenas);
    ~EngineProgram();

    EngineProgram(const EngineProgram&)            = delete;
    EngineProgram& operator=(const EngineProgram&) = delete;
    EngineProgram(EngineProgram&&)                 = delete;
    EngineProgram& operator=(EngineProgram&&)      = delete;

    // ---- Planning and admission --------------------------------------------------------------

    [[nodiscard]] RequestBasePlan
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t lane,
                                                    const PreparedPrompt& prompt,
                                                    const RequestBasePlan& base);
    // Shared host tiers use the same complete-state prefix proof as retained VRAM lanes.
    [[nodiscard]] RequestPlan plan_ram_reuse(const PreparedPrompt& prompt,
                                             const RequestBasePlan& base);
    [[nodiscard]] RequestPlan plan_disk_reuse(const PreparedPrompt& prompt,
                                              const RequestBasePlan& base);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept;

    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_releasing(std::uint32_t lane, const RequestPlan& plan,
                                   std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether `resources` fit on `lane` (counting the pages the lane already reserves) once the
    // retained `release_lanes` are released. Unlike admission it accepts an occupied lane.
    [[nodiscard]] bool
    kv_fits_after_releasing(std::uint32_t lane, const runtime::AdmissionResources& resources,
                            std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether reusing retained `lane` in place for `plan` loses no other conversation's turn:
    // the plan reuses the lane's last prompt, through its turn-closure checkpoint.
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t lane,
                                                 const RequestPlan& plan) const noexcept;

    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;

    [[nodiscard]] bool chunked_execution_enabled() const noexcept;
    [[nodiscard]] runtime::AdmissionResources
    completion_resources(const RequestBasePlan& base, std::uint32_t prompt_token_bound) const;

    // ---- Funded execution windows and secured live suspension --------------------------------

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

    // ---- Prefill and decode ------------------------------------------------------------------

    // Opens or claims a retained Program lane, then prefills the first suffix super-chunk (an
    // exact hit only finalizes from retained logits). Internal rewrite captures do not create
    // scheduling boundaries. `output`
    // must stay alive until the lane closes; `transient` is empty (no request transient). The
    // super-chunk is the target's only interruption unit at either pace. On a Program that runs
    // decode rounds beside a prefill step, Shared only starts the step and returns in_progress;
    // decode_batch may then run for other lanes, and closing the lane or reverting it waits for the
    // step and drops it. `latch` runs only when the call opens a token-bearing step.
    [[nodiscard]] runtime::PrefillStepResult
    start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan&& plan,
                       runtime::TransientRegion transient, runtime::PrefillPace pace,
                       const OutputSession* output = nullptr, runtime::PrefillStepLatch latch = {});
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::PrefillPace pace,
                                                                  runtime::PrefillStepLatch latch = {});
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets,
                 std::span<const std::uint64_t> request_ids = {});
    [[nodiscard]] bool speculation_logging() const noexcept;
    // Executor-owned identity and output totals survive lane reuse, suspension and recovery.
    void log_request_completion(std::uint64_t request, std::uint32_t prompt_tokens,
                                std::size_t output_tokens,
                                const ResolvedSamplingParameters& sampling,
                                std::optional<FinishReason> reason) noexcept;
    [[nodiscard]] std::uint32_t prefill_remaining_tokens(std::uint32_t lane) const;
    [[nodiscard]] PrefillChunkUpdate set_prefill_chunk(std::uint32_t tokens) noexcept;
    [[nodiscard]] std::uint32_t effective_prefill_chunk() const noexcept;
    // Every lane's prompt state (KV pages and continuation state) is its own, so a suspended
    // owner resumes with nothing to restage.
    [[nodiscard]] bool prefill_suspendable(std::uint32_t lane) const;
    void resume_prefill_lane(std::uint32_t lane) const;

    [[nodiscard]] bool prefill_mixable(std::uint32_t /*lane*/) const noexcept { return false; }

    // Whether a Shared prefill step runs beside decode rounds.
    [[nodiscard]] bool overlaps_prefill() const noexcept;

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

    // ---- Retained lanes and exact complete-state prefix reuse --------------------------------

    [[nodiscard]] bool retain_reusable_lane(std::uint32_t lane);
    [[nodiscard]] bool copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const;
    [[nodiscard]] bool revert_cancelled_prefill_lane(std::uint32_t lane);
    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool retained_lane_precedes(std::uint32_t left,
                                              std::uint32_t right) const noexcept;

    void fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                            const RequestPlan& plan);
    void retarget_plan_to_ram(RequestPlan& plan, std::uint64_t entry_id);
    [[nodiscard]] bool preserve_retained_lane(std::uint32_t lane, std::uint64_t& entry_id,
                                              bool may_block, bool& deferred);

    // Scheduler-boundary maintenance. Capture retains the source and claims its complete RAM
    // image; a later boundary closes only after its copy fence is ready and returns the lane to
    // invalidate. Failed captures keep retention and retry a full timeout later. Disposable state
    // releases without capture. No active request can own this lane.
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> idle_lane_deadline() const;
    [[nodiscard]] std::optional<std::uint32_t> expire_idle_lane();

    // Optional Program diagnostics after the executor publishes all results of the round.
    void report_decode_publication();

    // Publishes completed refill copies and optionally starts one. While refill work remains,
    // returns the delay after which an idle executor arranges its next control boundary
    // (Program::service_expert_refill).
    [[nodiscard]] std::optional<std::chrono::milliseconds> service_expert_refill(bool allow_refill);
    // Whether rounds may refill slowly while service_expert_refill is not allowed; nothing for a
    // Program without it (Program::allow_slow_expert_refill).
    void allow_slow_expert_refill(bool allow) noexcept;

    // Releases a retained lane for the request that `for_lane` is meant for, which needs the lane
    // itself or its pages.
    void evict_retained_lane(std::uint32_t lane, std::uint32_t for_lane);
    // For the idle log: when the request that starts in `lane` next arrived and was admitted.
    void note_request_times(std::uint32_t lane, std::chrono::steady_clock::time_point arrived,
                            std::chrono::steady_clock::time_point admitted);
    // Writes the idle log's periodic record when it is due and returns when the next one is, or
    // nullopt without a log or without a chat in VRAM. `waiting` counts the queued requests.
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point>
    service_idle_log(std::size_t waiting);
    void mark_turn_closed(std::uint32_t lane) noexcept;
    // How the finished request's reply ended, known only after its lane was retained; decides how
    // long the lane may stay idle. Without effect on a lane that was not retained.
    void set_reply_ending(std::uint32_t lane, runtime::ReplyEnding ending);

    [[nodiscard]] bool capture_retained_lane(std::uint32_t lane,
                                             std::uint64_t* ram_entry_id = nullptr,
                                             bool may_block = true, bool* deferred = nullptr,
                                             std::span<const std::uint64_t> attempt_ram_ids = {});

    // ---- Shared host KV tiers --------------------------------------------------------------

    void restore_ram_entry(std::uint32_t lane, std::uint64_t entry_id, const RequestPlan& plan);
    void restore_disk_entry(std::uint32_t lane, std::uint64_t entry_id, const RequestPlan& plan);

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
    void prefetch_disk_plan(std::uint64_t entry_id, const RequestPlan& plan);

    void pump_disk_restore();
    void cancel_disk_restore();
    void begin_copy_hold_cancel();
    [[nodiscard]] bool copy_hold_cancel_settled() const;

    void discard_ram_capture(std::uint64_t ram_id);

    void shutdown_kv_tiers(const LoadProgress& progress = {});
    void set_cache_idle(bool idle);
    [[nodiscard]] qwen3_6::detail::KvRamSnapshot kv_ram_snapshot() const noexcept;
    [[nodiscard]] qwen3_6::detail::KvRamCopySeconds harvest_kv_ram_copy_seconds();
    [[nodiscard]] std::optional<qwen3_6::detail::KvDiskSnapshot> try_kv_disk_snapshot() const;
    [[nodiscard]] qwen3_6::detail::KvDiskCopySeconds harvest_kv_disk_copy_seconds();

    [[nodiscard]] qwen3_6::detail::KvGpuSnapshot kv_gpu_snapshot() const noexcept;
    // The routed-expert residency's statistics; empty for a target without a record residency.
    [[nodiscard]] std::optional<RoutedExpertStats> routed_expert_snapshot() const noexcept;

    [[nodiscard]] bool kv_ram_copies_ready() const;
    [[nodiscard]] bool kv_disk_copies_ready() const;
    [[nodiscard]] bool kv_disk_restore_failed() const;
    [[nodiscard]] bool kv_copies_ready() const;
    void wait_kv_ram_copies_on_compute();
    void wait_kv_ram_copies();
    void wait_kv_disk_copies();
    [[nodiscard]] std::uint64_t pending_disk_restore_ticket() const noexcept;
    [[nodiscard]] std::uint64_t kv_ram_index_version() const noexcept;
    [[nodiscard]] std::uint64_t kv_disk_index_version() const;

    // Drains the device; every Program call already returns with its work complete.
    void synchronize_all();

    // ---- Reporting ---------------------------------------------------------------------------

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept;

    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const;

    [[nodiscard]] std::uint32_t
    captured_context_checkpoint_tokens_lane(std::uint32_t /*lane*/) const noexcept {
        return 0;
    }

    [[nodiscard]] std::uint32_t
    restored_context_checkpoint_tokens_lane(std::uint32_t /*lane*/) const noexcept {
        return 0;
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept;

    void reset_memory_peaks() const noexcept {}

    // Teacher-forced NLL over the prompt on a free Program lane; only ScoreSchedule::Prefill
    // (the target has no teacher-forced decode path), else std::invalid_argument.
    [[nodiscard]] ScoreResult score(PreparedPrompt&& prompt, RequestPlan&& plan,
                                    runtime::TransientRegion transient, ScoreOptions options = {});

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace targets::NINFER_PAGED_PROGRAM_SURFACE_NS
} // namespace ninfer
