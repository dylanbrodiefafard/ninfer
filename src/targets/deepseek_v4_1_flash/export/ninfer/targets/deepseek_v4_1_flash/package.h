#pragma once

// The registered deepseek-v4.1-flash/gsq-rco-coder package: identity, Engine option checks,
// loading, the DeepSeek frontend, and EngineProgram, the adapter through which the Engine's
// ConcurrentExecutor drives the target's lane Program (impl/runtime/program.h).
//
// Adapter mapping (executor call -> Program call, or the fixed answer for a feature the identity
// does not have in this version). Executor lane i binds the Program lane its open_lane returned
// for the request it admits; a finished request closes its Program lane.
//
//   plan_request_base                          host plan: pages for prompt + output - 1 tokens
//   plan_request_for_lane                      exact-prefix reuse of the lane's retained state
//                                              at its frontier (VramResident, AppendAtFrontier)
//                                              or turn checkpoint (RestoreTurnCheckpoint)
//   can_admit_lane(_after_*)                   Program::can_admit for a free lane,
//                                              Program::can_reopen for a consumed retained
//                                              lane; releasing retained lanes credits their
//                                              pages
//   admission_capacity                         {lanes, kv_capacity_tokens / 64, 0}
//   start_prefill_lane, advance_prefill_lane   open_lane, reopen_lane (retained) or the fork's
//                                              lane, then prefill_step (one super-chunk of
//                                              --prefill-step tokens, split at a system-prefix
//                                              frontier)
//                                              per call; the session's mask is armed before the
//                                              completing step
//   prefill_suspendable / resume_prefill_lane  true while prefilling / nothing to restage
//   revert_cancelled_prefill_lane              Program::retain_at_checkpoint of a continuation
//   copy_reusable_prompt                       the settled active or retained lane's prompt tokens
//   decode_batch                               cycle-exit and mask arming, then one compact
//                                              Program::decode, or with DSpark one
//                                              Program::speculate round whose verify columns
//                                              also give the licensed tokens' log probabilities
//   resolve_prefill_lane, resolve_pending_batch the published token becomes the next input; a
//                                              terminal row retains its Program lane
//                                              (Program::retain_lane) or closes it
//   abort_lane, evict_retained_lane            close_lane
//   fork_retained_lane                         Program::fork_lane (cache_write: false)
//   set_suppressed_tokens_lane & co.           set_sampling before the next sampled token
//   score                                      Program::score (prefill schedule only), after
//                                              releasing retained lanes it needs
//   plan_ram_reuse, plan_disk_reuse            the longest token-prefix match of a host tier
//                                              entry at its frontier or turn checkpoint
//                                              (HostRam, HostDisk)
//   capture_retained_lane, restore_*_entry     a retained lane's pages, ledger and
//                                              continuation images into the RAM tier; a
//                                              restore opens an empty lane (open_lane) and
//                                              its first prefill step loads the image
//                                              (kv_tiers_impl.h)
//   speculation_logging, log_request_completion the speculation log (--speculation-log)
//   windows, live suspension, mixed prefill, context checkpoints
//                                              absent: chunked execution is off
//
// Retention (plans/deepseek-v4.1-flash.md Section 4.2): a request that allows prefix reuse and
// ends after its prompt (terminal resolution, or cancellation in or between rounds) keeps its
// Program lane at the exact state of the tokens it appended: its prompt and every published token
// but the last, or every published token when a cancelled round appended the last one. A later
// request whose prompt extends those tokens by at least Program::minimum_held_append() tokens
// continues the lane; one that extends only the tokens before the lane's turn checkpoint
// (Program::checkpoint: its last captured prompt's turn frontier, or the state a
// reverted continuation resumed) rewinds the lane there first; a
// disposable request (cache_write: false) forks it into another lane and
// leaves it unchanged. A cancelled prefill of a cache-writing request that continued retained or
// restored state returns the lane to retention at the state it resumed: the continuation makes
// that state the lane's turn checkpoint before its first step (Program::checkpoint_position), so
// the earlier turn checkpoint is gone once the continuation starts at the frontier, and the pages
// past it return to the pool. Any other cancelled prefill, a request without prefix reuse and a
// failed request release their lanes.
//
// Generation recovery (runtime::GenerationRecoveryContext, the frontend's DeepSeek splice): a
// retry prefers the matching turn checkpoint and keeps it for the client's next turn. An edited
// tool retry that cannot reuse it runs without cache writes, beside its retained source if a
// spare lane and its KV reservation fit. Otherwise the executor attempts a complete RAM capture
// before rebuilding the source lane. While a request reasons, each decode round can arm the
// cycle exit of its first sampled token (runtime/contract/typical_cycle.h).
//
// Host KV tiers (opt-in --kv-ram-capacity, with the SSD tier --kv-disk-* behind it): before the
// executor releases a cache-writing retained lane it stores the lane in the RAM tier, keyed by its
// tokens alone; a later prompt that extends an entry's frontier or turn checkpoint by
// minimum_held_append() tokens restores it into an empty lane, bitwise the state the retained lane
// held. Chunked execution stays off: retention, capture and restore follow request completion.
//
// System-prompt entries (--kv-ram-system-prompts N with the RAM tier): a chat prompt that opens
// with a system turn and a user turn names its system-prefix frontier F
// (PreparedPrompt::system_prompt_frontier). Its prefill splits at F, and when the tier holds no
// entry of that prefix the step stores the lane's state there (its pages of [0, F), the ledger and
// the live image with a fresh DSpark calibration: the append-only pool needs no page copy) as one
// of at most N RAM-only system-prompt entries, which later conversations restore without
// consuming them. Because every prompt of that prefix splits at F, a conversation resumed from the
// entry continues exactly as its cold prefill would.

#include "ninfer/types.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/kv_tiers/kv_disk_snapshot.h"
#include "targets/qwen3_6/impl/runtime/kv_gpu_snapshot.h"
#include "runtime/kv_tiers/kv_ram_snapshot.h"
#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Reader;
struct LoadProgress;
} // namespace artifact

namespace targets::deepseek_v4_1_flash {

class LoadedModel;
class EngineProgram;
class Program;

/** A request's plan, independent of the lane it runs on: one lane and the pages of the prompt
 *  plus the whole output (the last sampled token is never appended). */
class RequestBasePlan {
public:
    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept { return summary_; }

private:
    friend class EngineProgram;

    runtime::RequestPlanSummary summary_;
    // Positions open_lane reserves.
    std::uint32_t reserve_tokens_ = 0;
    ResolvedSamplingParameters sampling_;
    std::vector<TokenId> suppressed_tokens_;
    bool token_logprobs_ = false;
    // The request's end state may be retained (allow_prefix_reuse).
    bool retain_ = false;
    // Its prompt may reuse a retained lane (allow_prefix_reuse and not force_cold_prefill).
    bool reuse_ = false;
    // False: a disposable turn, which forks a retained lane instead of consuming it.
    bool cache_write_ = true;
    // The prompt is a generation-recovery splice: when it rewinds its retained lane to the turn
    // checkpoint, its completing step keeps that checkpoint (Program's
    // TurnCheckpoint::KeepExisting) instead of taking its own.
    bool recovery_splice_ = false;
    // With system-prompt entries: the prompt's system-prefix frontier, where a prefill that
    // starts before it ends a step (PreparedPrompt::system_prompt_frontier).
    std::optional<std::uint32_t> system_frontier_;
    // The Program's prefill step (EngineOptions::prefill_step), which the service work counts.
    std::uint32_t prefill_step_ = 0;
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
 * owns the Program and the per-lane request bookkeeping the Program does not hold: the
 * unappended prompt, the sampled but unresolved token, the output session that supplies the
 * reasoning-close mask, and per-request timings. Calls come from the executor's worker thread,
 * except memory_summary, kv_gpu_snapshot and the tier snapshots, which read no lane state.
 */
class EngineProgram {
public:
    // A tool-history edit before the turn checkpoint needs an independent continuation.
    static constexpr bool isolate_edited_tool_retries = true;
    using PreparedPrompt                              = deepseek_v4_1_flash::PreparedPrompt;
    using OutputSession                               = deepseek_v4_1_flash::OutputSession;

    EngineProgram(const LoadedModel& model, const EngineOptions& options, DeviceContext& device);
    ~EngineProgram();

    EngineProgram(const EngineProgram&)            = delete;
    EngineProgram& operator=(const EngineProgram&) = delete;
    EngineProgram(EngineProgram&&)                 = delete;
    EngineProgram& operator=(EngineProgram&&)      = delete;

    // ---- Planning and admission --------------------------------------------------------------

    // std::invalid_argument for an empty or oversized prompt, invalid sampling and a context
    // checkpoint request.
    [[nodiscard]] RequestBasePlan
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options) const;
    // The longest prefix that `prompt` shares with a retained lane or a RAM tier entry, resumable
    // or not (GenerationResult::longest_kept_prefix_tokens).
    [[nodiscard]] std::uint32_t longest_kept_prefix(const PreparedPrompt& prompt) const;
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t lane,
                                                    const PreparedPrompt& prompt,
                                                    const RequestBasePlan& base) const;
    // The longest exact-prefix match of a host tier entry (its frontier or turn checkpoint), or
    // the base plan, cold, without a tier or match.
    [[nodiscard]] RequestPlan plan_ram_reuse(const PreparedPrompt& prompt,
                                             const RequestBasePlan& base) const;
    [[nodiscard]] RequestPlan plan_disk_reuse(const PreparedPrompt& prompt,
                                              const RequestBasePlan& base) const;
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept;
    // Whether the plan fits once the retained lanes `release_lanes` (and `lane` itself, unless
    // the plan consumes it) are released; a fork's source is never released.
    [[nodiscard]] bool
    can_admit_lane_after_releasing(std::uint32_t lane, const RequestPlan& plan,
                                   std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether `resources` fit on `lane` (counting the pages the lane already reserves) once the
    // retained `release_lanes` are released. Unlike admission it accepts an occupied lane.
    [[nodiscard]] bool
    kv_fits_after_releasing(std::uint32_t lane, const runtime::AdmissionResources& resources,
                            std::span<const std::uint32_t> release_lanes) const noexcept;
    // Whether reusing retained `lane` in place for `plan` loses no other conversation's turn:
    // the plan is a VRAM reuse of the lane's own state, which plan_request_for_lane admits only
    // at the retained frontier or the lane's turn checkpoint, both covering its last prompt
    // through the turn checkpoint.
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t lane,
                                                 const RequestPlan& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan& plan) const noexcept;

    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;

    [[nodiscard]] bool chunked_execution_enabled() const noexcept { return false; }

    // ---- Funded execution windows and live suspension: absent (chunked execution is off) ----

    [[nodiscard]] runtime::AdmissionResources completion_resources(const RequestBasePlan&,
                                                                   std::uint32_t) const {
        unsupported("completion resources");
    }

    [[nodiscard]] bool shrink_window(std::uint32_t, const runtime::ExecutionWindow&) {
        unsupported("execution windows");
    }

    [[nodiscard]] runtime::ExecutionWindow plan_window(std::uint32_t, std::uint32_t) const {
        unsupported("execution windows");
    }

    [[nodiscard]] runtime::ExecutionWindow plan_suspended_window(std::uint64_t,
                                                                 std::uint32_t) const {
        unsupported("execution windows");
    }

    [[nodiscard]] bool grant_window(std::uint32_t, const runtime::ExecutionWindow&) {
        unsupported("execution windows");
    }

    [[nodiscard]] bool reserve_suspension_credit(std::uint64_t, std::size_t) {
        unsupported("live suspension");
    }

    void release_suspension_credit(std::uint64_t) { unsupported("live suspension"); }

    [[nodiscard]] bool start_suspend(std::uint32_t, std::uint64_t) {
        unsupported("live suspension");
    }

    [[nodiscard]] bool suspension_ready(std::uint64_t) const { unsupported("live suspension"); }

    void finish_suspend(std::uint32_t, std::uint64_t) { unsupported("live suspension"); }

    [[nodiscard]] bool start_resume(std::uint32_t, std::uint64_t, const runtime::ExecutionWindow&) {
        unsupported("live suspension");
    }

    [[nodiscard]] bool resume_ready(std::uint64_t) const { unsupported("live suspension"); }

    void finish_resume(std::uint32_t, std::uint64_t) { unsupported("live suspension"); }

    void discard_suspended(std::uint64_t) { unsupported("live suspension"); }

    // ---- Prefill and decode ------------------------------------------------------------------

    // Opens a Program lane for the plan and prefills the first super-chunk, or, at Shared pace with
    // a --prefill-step below the default, returns a step without tokens so that the first
    // super-chunk waits its turn too. `output` must stay alive until the lane closes; `transient`
    // is empty (no request transient). advance_prefill_lane does not use `pace`, because the
    // super-chunk is the target's only interruption unit.
    [[nodiscard]] runtime::PrefillStepResult
    start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan&& plan,
                       runtime::TransientRegion transient, runtime::PrefillPace pace,
                       const OutputSession* output = nullptr);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::PrefillPace pace);
    // `request_ids` (one per row, or empty) are the rows' opaque Engine ids, which the speculation
    // log records.
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets,
                 std::span<const std::uint64_t> request_ids = {});
    // Whether the Engine writes the speculation log (--speculation-log); the executor then passes
    // request ids to decode_batch and reports every request's completion.
    [[nodiscard]] bool speculation_logging() const noexcept;
    // Appends a request record to the speculation log (nothing without it); a null reason is a
    // failed request.
    void log_request_completion(std::uint64_t request, std::uint32_t prompt_tokens,
                                std::size_t output_tokens,
                                const ResolvedSamplingParameters& sampling,
                                std::optional<FinishReason> reason) noexcept;
    [[nodiscard]] std::uint32_t prefill_remaining_tokens(std::uint32_t lane) const;

    // Every lane's prompt state (slot, pages, DSpark rings, Engram history) is its own and each
    // prefill step completes its device work, helper rounds included, before it returns, so a
    // prefilling lane may stand at a step boundary while another lane prefills, and resumes with
    // nothing to restage. resume_prefill_lane: std::logic_error for a lane that is not prefilling.
    [[nodiscard]] bool prefill_suspendable(std::uint32_t lane) const;
    void resume_prefill_lane(std::uint32_t lane) const;

    [[nodiscard]] bool prefill_mixable(std::uint32_t /*lane*/) const noexcept { return false; }

    [[nodiscard]] runtime::MixedGeneratedRound
    decode_batch_with_prefill(std::span<const std::uint32_t>, std::span<const runtime::RoundBudget>,
                              std::uint32_t) {
        unsupported("mixed prefill and decode forward");
    }

    void set_suppressed_tokens_lane(std::uint32_t lane, std::span<const TokenId> tokens);
    void clear_suppressed_tokens_lane(std::uint32_t lane);

    // Whether the lane's next decode rounds arm the cycle exit (the executor's generation
    // recovery while the request is in reasoning); decode_batch reports each armed row in
    // cycle_exclusions.
    void set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled);

    void resolve_prefill_lane(std::uint32_t lane, bool terminal);
    // A zero-count nonterminal row discards the sampled prefix but settles its decode input.
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled,
                               std::span<const std::uint8_t> rejected = {});
    // Diagnostic-only lookup after batch resolution and before decoding the lane again.
    [[nodiscard]] ToolTokenSource tool_token_source(std::uint32_t lane, std::uint32_t index,
                                                    std::uint32_t row_stride) const;
    void abort_lane(std::uint32_t lane) noexcept;

    // ---- Retention and prefix reuse ------------------------------------------------------------

    // Ends a decode-ready lane's cancelled request: retains its state at the published frontier
    // when the request allows reuse (true), or closes the lane (false).
    [[nodiscard]] bool retain_reusable_lane(std::uint32_t lane);

    // A generation-recovery retry's splice prefix: the first `prompt_tokens` tokens of the
    // retained lane's state (its request's prompt), and in `rewrite_frontier` its turn checkpoint
    // when that lies within them (else 0). False, with both cleared, unless the lane is retained
    // with that many tokens.
    [[nodiscard]] bool copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const;

    // Ends a prefilling lane's cancelled request. A cache-writing request that continued retained
    // or restored state returns the lane to retention at the state it resumed, which is then also
    // its turn checkpoint (true); any other lane is left to the executor to close (false).
    [[nodiscard]] bool revert_cancelled_prefill_lane(std::uint32_t lane);
    // Cancels either a partial step or a revocable completion without resolving its sample.
    void cancel_prefill_lane(std::uint32_t lane);

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t lane) const noexcept;
    // Release order: disposable branches first, then least recently used.
    [[nodiscard]] bool retained_lane_precedes(std::uint32_t left,
                                              std::uint32_t right) const noexcept;

    // Opens `destination`'s Program lane as an independent copy of retained lane `source` for
    // the disposable plan (planned on the source lane); the source is unchanged.
    void fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                            const RequestPlan& plan);

    // Preserving a fork source in place, which can_admit_lane_after_releasing rules out: a
    // disposable turn forks a retained lane into another lane or restores a host tier entry. A call
    // is a broken invariant.
    void retarget_plan_to_ram(RequestPlan&, std::uint64_t) { unsupported("the KV RAM tier"); }

    [[nodiscard]] bool preserve_retained_lane(std::uint32_t, std::uint64_t&, bool, bool&,
                                              std::span<const std::uint64_t>) {
        unsupported("the KV RAM tier");
    }

    void evict_retained_lane(std::uint32_t lane);

    // The turn checkpoint is taken at every completed prompt, so a closed turn needs no cut.
    void mark_turn_closed(std::uint32_t /*lane*/) noexcept {}

    // Stores a retained, cache-writing lane's complete continuation (its frontier and turn
    // checkpoint images, pages and tokens) in the RAM tier before the executor evicts the lane.
    // Returns whether it was stored (*ram_id: its entry). Without `may_block`, making room that
    // needs a pending copy or disk spill sets *deferred and stores nothing. A disposable lane,
    // an entry larger than the tier and a failed allocation store nothing (the latter two are
    // counted drops); without a RAM tier nothing is stored.
    [[nodiscard]] bool capture_retained_lane(std::uint32_t lane, std::uint64_t* ram_id = nullptr,
                                             bool may_block = true, bool* deferred = nullptr,
                                             std::span<const std::uint64_t> keep = {});

    // ---- Host KV tiers (opt-in RAM tier, SSD tier behind it) --------------------------------

    // Opens the lane's Program lane with the plan's reservation and copies the entry's pages and
    // continuation images in; the request's first prefill step loads the images once the
    // executor has waited for the copies (wait_kv_ram_copies_on_compute).
    void restore_ram_entry(std::uint32_t lane, std::uint64_t entry_id, const RequestPlan& plan);
    void restore_disk_entry(std::uint32_t lane, std::uint64_t entry_id, const RequestPlan& plan);

    [[nodiscard]] bool has_ram_entry(std::uint64_t entry_id) const;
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

    // Stores every retained lane, writes the RAM entries the SSD tier does not yet hold and
    // syncs it, so the SSD tier survives a restart.
    void shutdown_kv_tiers(const LoadProgress& progress = {});
    void set_cache_idle(bool idle);

    // Polls pending expert movement when the executor has no requests. A failure poisons the
    // executor. A returned delay asks for another poll unless ingress wakes the worker first.
    [[nodiscard]] std::optional<std::chrono::milliseconds> poll_idle_expert_movement();
    // Rechecks a small part of the expert helpers' resident records if the last recheck is long
    // enough ago, and returns when to call again; nullopt when there is nothing to recheck. The
    // executor calls it while idle and after every decode round. A failure poisons the executor.
    [[nodiscard]] std::optional<std::chrono::milliseconds> recheck_experts();
    [[nodiscard]] bool has_decode_expert_refill() const noexcept;
    // Called after a joined decode only with no queued, active or interrupted prefill.
    void poll_decode_expert_refill();

    [[nodiscard]] runtime::kv_tiers::KvRamSnapshot kv_ram_snapshot() const noexcept;
    [[nodiscard]] EngramStats engram_stats() const noexcept;
    // Program::expert_helper_faults. Callable from any thread.
    [[nodiscard]] std::vector<ExpertHelperFaultStats> expert_helper_faults() const;
    [[nodiscard]] runtime::kv_tiers::KvRamCopySeconds harvest_kv_ram_copy_seconds();
    [[nodiscard]] std::optional<runtime::kv_tiers::KvDiskSnapshot> try_kv_disk_snapshot() const;
    [[nodiscard]] runtime::kv_tiers::KvDiskCopySeconds harvest_kv_disk_copy_seconds();

    [[nodiscard]] qwen3_6::detail::KvGpuSnapshot kv_gpu_snapshot() const noexcept;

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

    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept;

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

    // Teacher-forced NLL over the prompt on a free Program lane; only ScoreSchedule::Prefill,
    // else std::invalid_argument.
    [[nodiscard]] ScoreResult score(PreparedPrompt&& prompt, RequestPlan&& plan,
                                    runtime::TransientRegion transient, ScoreOptions options = {});

    // Qualification only: the lane Program this adapter drives, through which the helper real
    // tests inject expert-helper faults before an executor runs it. Valid for this object's
    // lifetime; calls follow the Program's single-thread rule.
    [[nodiscard]] Program& program() noexcept;

private:
    // The executor reaches the absent features only through answers above that keep it out of
    // them; a call is a broken invariant.
    [[noreturn]] static void unsupported(std::string_view feature) {
        throw std::logic_error(std::string("deepseek-v4.1-flash/gsq-rco-coder has no ") +
                               std::string(feature));
    }

    // Whether the plan continues `lane`'s retained state in place (a cache-writing VRAM reuse),
    // or forks its planned lane's retained state into another lane (a disposable VRAM reuse).
    [[nodiscard]] static bool consumes_retained_lane(std::uint32_t lane,
                                                     const RequestPlan& plan) noexcept;
    [[nodiscard]] static bool forks_retained_lane(const RequestPlan& plan) noexcept;

    class Impl;
    std::unique_ptr<Impl> impl_;
};

struct Package {
    static constexpr bool supports_context_checkpoints = false;
    static constexpr std::string_view model_id         = "deepseek-v4.1-flash";
    static constexpr std::string_view weights_id       = "gsq-rco-coder";
    static constexpr std::string_view target_key       = "deepseek_v4_1_flash";

    using LoadedModel     = deepseek_v4_1_flash::LoadedModel;
    using Frontend        = deepseek_v4_1_flash::Frontend;
    using PreparedPrompt  = deepseek_v4_1_flash::PreparedPrompt;
    using OutputSession   = deepseek_v4_1_flash::OutputSession;
    using Program         = EngineProgram;
    using RequestBasePlan = deepseek_v4_1_flash::RequestBasePlan;
    using RequestPlan     = deepseek_v4_1_flash::RequestPlan;

    // The presets of requests that opt out of p-less sampling (package.cpp).
    [[nodiscard]] static ModelSamplingDefaults sampling_defaults();
    // Rejects the options plans/deepseek-v4.1-flash.md Section 1.4 rejects (among them a
    // speculative backend other than DSpark, a KV dtype other than the default nvfp4, idle KV
    // eviction and a speculation log without DSpark), a missing Engram tier, and bounds outside
    // the Program's; std::invalid_argument names the option and the identity.
    static void validate_options(const EngineOptions& options,
                                 const std::filesystem::path& sysfs_root = "/sys");
    // Binds and materializes the dense model; the reader must outlive the call only.
    // `expert_primary_pins` and `expert_placement_counts` are the EngineOptions of these names.
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    load(const artifact::Reader& reader, DeviceContext& device, artifact::LoadProgress* progress,
         std::string_view expert_profile = {}, std::string_view expert_primary_pins = {},
         std::string_view expert_placement_counts = {});
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model);
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, const EngineOptions& options, DeviceContext& device);
};

} // namespace targets::deepseek_v4_1_flash
} // namespace ninfer
