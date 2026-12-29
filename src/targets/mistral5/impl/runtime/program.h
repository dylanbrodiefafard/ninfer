#pragma once

// The Mistral 5 family Program of 1..24 concurrent lanes:
// the lane State over one shared paged DSA pool, the routed-expert residency and the Forward over
// the leaf's LoadedModel (NINFER_MISTRAL5_LEAF_MODEL), sized from the device at construction. It
// is the family side of the shared paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_impl.h documents the contract it serves).

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/expert_cache_residency.h"
#include "targets/mistral5/impl/runtime/expert_counts_file.h"
#include "targets/mistral5/impl/runtime/expert_counts_history.h"
#include "targets/mistral5/impl/runtime/expert_helpers.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/kv_extents.h"
#include "targets/mistral5/impl/runtime/prefill_worker.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/cuda_handles.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/types.h"
#include "runtime/engine/paged_program/program_types.h"
#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/chain_log.h"

#include <cuda_runtime.h>

#include <array>
#include <bitset>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen3_6 {
class OutputSession;
} // namespace ninfer::targets::qwen3_6

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// The leaf's resident model, defined by its binder (NINFER_MISTRAL5_LEAF_MODEL).
class LoadedModel;

// A lane: one admitted request's slot, in [0, lanes).
using Lane = std::int32_t;

// The paged-Program contract's vocabulary (runtime/engine/paged_program/program_types.h).
using runtime::paged_program::HazardEvidence;
using runtime::paged_program::LaneSampling;
using runtime::paged_program::PrefillStep;
using runtime::paged_program::PrefillTail;
using runtime::paged_program::RestorePhase;
using runtime::paged_program::RoundLogprobs;

// How a Program with the MTP drafter picks each round's draft count.
enum class DraftSelection : std::uint8_t {
    // Every round drafts ProgramOptions::draft_tokens (fewer where a row has no
    // room, and at most round_draft_limit(rows) in a round of many rows).
    Fixed,
    // The adaptive chain controller (runtime/generation/adaptive_chain.h) chooses each round's
    // count in [0, min(draft_tokens, round_draft_limit(rows))] from each request's acceptance
    // evidence and the measured service
    // time of each count at the round's batch size, exchange path and length band.
    Adaptive,
};

struct ProgramOptions {
    // Longest context one request may reach (prompt plus output), in [1, ops::kDsaMaximumCapacity].
    std::int32_t context_tokens = 4096;
    // Concurrent requests, in [1, kMaxLanes]: lanes 0 .. lanes - 1, each with its own GDP state.
    std::int32_t lanes = 1;
    // Tokens of DSA state shared by all lanes (the --kv-capacity pool, rounded up to whole
    // 64-token pages, at least one lane's context). nullopt sizes it to lanes * context_tokens,
    // so every lane can reach the full context.
    std::optional<std::int64_t> kv_capacity_tokens;
    // Device bytes left free beside the Program's own kDeviceReserveBytes, for other users of the
    // GPU (the Engine's --kv-capacity-headroom); the VRAM expert slots take the rest.
    std::size_t kv_capacity_headroom_bytes = 0;
    // Tokens of one prefill step: the unit at which other lanes' decode rounds may run, and the
    // widest forward call. In [1, Forward::kMaxChunkTokens].
    std::int32_t prefill_chunk_tokens = 4096;
    bool observe_serving              = false;
    bool observe_prefill_waits        = false;
    // Pinned host bytes of routed-expert records beyond the VRAM slots. nullopt pins every record
    // the VRAM slots do not hold; fewer leave the remainder to be read from the artifact file on
    // demand. Must hold at least one MoE block's experts.
    // With an expert helper: pinned host bytes of second copies of the helpers' records, for the
    // expert cache; nullopt selects kDefaultHelperCopyBytes. The tail is pinned besides them.
    std::optional<std::size_t> expert_host_bytes;
    // Expert helpers, one normalized PCI address each, at most kMaxExpertHelpers; none for the RTX
    // 5090 alone. Every trunk record then has a fixed home (expert_placement_planner.h) and the
    // adaptive ExpertCacheResidency replaces ExpertResidency. HIP-enabled builds only.
    std::vector<std::string> expert_helper_pci;
    ExpertHelperDispatch expert_helper_dispatch = ExpertHelperDispatch::Serial;
    std::optional<ExpertHelperReturn> expert_helper_return;
    std::optional<RoutedPrepare> routed_prepare;
    // With an expert helper: prefill steps on a Forward of their own, so that decode rounds can run
    // at the same time. It costs the device memory of that Forward's workspace.
    bool overlap_prefill = true;
    // The SMs that Forward's kernels may occupy, also while no round runs (core/sm_partition.h);
    // 0 for all.
    std::uint32_t overlap_prefill_sms = 0;
    // Rounds go before prefill steps on the helper, too (ExpertHelperOptions::prefill_yields).
    bool helper_prefill_yields = true;
    // Host bytes the caller has already pinned for chats (the RAM tier of the KV cache), named when
    // the experts' host memory does not fit beside them.
    std::size_t pinned_chat_bytes = 0;
    // With an expert helper: whether every one of its experts can have a mirror on the RTX 5090,
    // read from the helper's memory while serving, or only those with a copy in host memory
    // (expert_host_bytes).
    bool mirror_any_expert = false;
    // How speculative rounds compute their logits (Forward); Mxfp8Rescore needs the drafter and
    // the device memory of an MXFP8 copy of the output head.
    OutputHead output_head = OutputHead::Bf16;
    // With an expert helper: the server's own decode counts, read for the placement and saved by
    // the Program (expert_counts_file.h); empty for the compiled counts alone.
    std::filesystem::path expert_counts_path;
    // With an expert helper: the history of the server's expert use, one record per
    // Program::kHistoryInterval with rounds (expert_counts_history.h); empty for none.
    std::filesystem::path expert_counts_history_path;
    // Draft tokens per round at most with the MTP drafter, in [0, kMaxDrafts]; 0 runs without it.
    // A round of more rows than kMaxRoundColumns / (draft_tokens + 1) drafts fewer.
    std::int32_t draft_tokens      = 0;
    DraftSelection draft_selection = DraftSelection::Fixed;
    // Qualification only, with adaptive selection: every round drafts this count in
    // [0, min(draft_tokens, round_draft_limit(lanes))] (force_adaptive_arm).
    std::optional<std::int32_t> forced_draft_tokens;
    // With the drafter, the numeric speculation log (runtime/generation/chain_log.h); empty for
    // none.
    std::filesystem::path speculation_log_path;
};

/** Device bytes of the Program's parts, for memory reporting. */
struct ProgramMemory {
    std::size_t state_bytes      = 0; // GDP, paged DSA and sampling state of every lane
    std::size_t activation_bytes = 0;
    std::size_t workspace_bytes  = 0;
    // Routed-expert records: the VRAM slots (spare promotion slots included), the pinned host
    // pool read through mapped memory, and the records neither holds at startup, read from the
    // artifact file on demand.
    std::size_t resident_expert_bytes = 0;
    std::size_t tail_expert_bytes     = 0;
    std::size_t file_expert_bytes     = 0;
    // The records at home in the expert helpers' banks.
    std::size_t helper_expert_bytes = 0;
    // The copy slots over lent KV extents: pool memory, counted in state_bytes as well.
    std::size_t flex_cache_bytes = 0;
    // The paged-Program contract's slot-cache and CUDA Graph fields, which this family does not
    // have: always zero.
    std::size_t expert_cache_bytes    = 0;
    std::size_t graph_bytes           = 0;
    std::size_t graph_allowance_bytes = 0;
};

/**
 * One decode round's packet, valid until the next Program call: per row `width` columns
 * (row-major), the first counts[i] of them the row's licensed tokens, and, for a round that
 * reports them, each column's log probability and kTopLogprobs ranked alternatives. Without the
 * drafter width and every count are 1. A mask failure at the root is returned in row_errors.
 */
struct RoundRows {
    std::int32_t width = 1;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> counts;
    std::span<const std::exception_ptr> row_errors;
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids;
    std::span<const float> top_logprobs;
};

/**
 * Owns the parts of the Program and wires them in dependency order: the State of every lane, the
 * Forward, the KvExtents over the State's DSA pool, then the ExpertResidency, whose VRAM slots
 * take the device memory the first two leave beyond kDeviceReserveBytes and the configured
 * headroom, whose host pool is pinned after them, and whose copy slots are the extents' slots.
 * With expert helpers the ExpertHelpers come before the Forward, which splits every trunk MoE block
 * with them, and an ExpertCacheResidency over the planned homes takes the ExpertResidency's place.
 * A failed helper round ends the Program: every later forward call throws.
 *
 * With helpers and overlap_prefill a second Forward, with streams, buffers and a host thread of its
 * own, runs the prefill steps, so rounds of other lanes run at the same time (start_prefill_step).
 * It shares the model, the State, whose lanes the two never have in common, and the expert cache.
 * The rounds' streams have the higher priority: the constructor replaces the device's compute
 * stream (DeviceContext::raise_compute_priority). Otherwise the one Forward does both in turn.
 * Every lane operation that maps DSA pages first takes back the extents it needs
 * (KvExtents::make_room), and every one that releases pages lends fully free extents back
 * (give_back), so only pages no lane reserves hold expert copies. The model must outlive the
 * Program. Invalid options throw std::invalid_argument; device
 * memory too small for the expert slots throws std::runtime_error.
 *
 * Lanes follow the request lifecycle the Engine adapter drives. Calls come from one thread. A
 * lane is open from open_lane until close_lane; between those its prompt is appended by
 * prefill_step calls (one chunk each, the unit at which other lanes' decode rounds may run) and
 * then its tokens by decode rounds. Every call returns with its device work complete enough for
 * the host results it reports.
 *
 * With the MTP drafter (draft_tokens > 0) a decode round is speculative and deferred: it drafts,
 * verifies and accepts at once (Forward::speculate), but its lanes advance only when
 * resolve_round settles the published prefix, and no other forward call may run in between.
 */
class Program {
public:
    // Device memory left free for the CUDA runtime, allocator slack and transient allocations.
    static constexpr std::size_t kDeviceReserveBytes = std::size_t{1} << 30;
    // How often an idle Engine compares the helpers' banks with what was read from the artifact.
    static constexpr std::chrono::minutes kBankCheckInterval{10};
    // How often an idle Engine asks whether the driver has stopped the helpers' queues for good
    // (ExpertHelpers::check_queues); an idle Engine with helpers wakes at this rate.
    static constexpr std::chrono::seconds kQueueCheckInterval{1};
    // Time between two records of the expert counts history, also under load.
    static constexpr std::chrono::minutes kHistoryInterval{10};
    // Host memory that a start with a helper leaves available, for the other programs of the host.
    static constexpr std::uint64_t kHelperHostReserveBytes = std::uint64_t{20} << 30;
    static constexpr std::size_t kDefaultHelperCopyBytes   = std::size_t{8} << 30;

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);

    // The routed-expert store is destroyed before forward_, so the Forward's queued work, which
    // reads the store's records, is drained before any member is.
    ~Program();

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return state_.lanes(); }

    [[nodiscard]] std::int32_t prefill_chunk_tokens() const noexcept {
        return prefill_forward().max_chunk_tokens();
    }

    // Shared DSA pool size and the tokens not yet reserved by open lanes.
    [[nodiscard]] std::int64_t kv_capacity_tokens() const noexcept { return state_.pool_tokens(); }

    [[nodiscard]] std::int64_t kv_free_tokens() const noexcept { return state_.free_tokens(); }

    // Opens a lane at position 0 with pages reserved for reserve_tokens (prompt plus output
    // bound, at most context_tokens), or nullopt when no lane or pages are free.
    [[nodiscard]] std::optional<Lane> open_lane(std::int64_t reserve_tokens,
                                                const LaneSampling& sampling);
    // Releases the lane and its pages; valid at any point after open_lane (abort included).
    void close_lane(Lane lane);
    // Moves an open lane's exact frontier and page reservation at an execution boundary
    // (State::resize). The caller restores the recurrent state and tail logits separately before
    // executing from an older frontier.
    void resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens);
    // Starts another request on an open retained lane at an exact complete-state frontier. If
    // image is non-null it supplies continuation_bytes() pinned bytes for that prefix; otherwise
    // the current continuation must already describe it. Resets request-local sampling counts and
    // masks and reserves the incoming lifetime. The phase is accepted for the contract: without
    // adaptive drafting every phase restores the same state.
    void reuse_lane(Lane lane, std::int64_t reserve_tokens, std::span<const std::int32_t> prefix,
                    const LaneSampling& sampling, const void* image = nullptr,
                    RestorePhase phase = RestorePhase::Prompt);
    // Installs a host-tier image on a freshly opened, empty lane after its DSA page transfer is
    // ordered before the compute stream. The pinned image must live through stream completion.
    // Decoding resumes the lane's decode without sampling; the caller restores its sampling counts
    // after this call resets them. A live resume (Decoding) passes the request's cumulative
    // speculative statistics, which must record no speculation; other phases pass none.
    void restore_lane(Lane lane, std::span<const std::int32_t> prefix, const LaneSampling& sampling,
                      const void* image, RestorePhase phase = RestorePhase::Prompt,
                      const SpeculativeStats* cumulative_stats = nullptr);
    // Replaces the lane's sampling from its next sampled token on. Throws std::invalid_argument
    // for invalid parameters.
    void set_sampling(Lane lane, const LaneSampling& sampling);
    // Arms a root mask (kAllowedTokenWords U32; bit v % 32 of word v / 32 marks token v eligible),
    // intersected with suppressed tokens, for the lane's next sampled token. At least one token
    // must be eligible. A supplied session defines eligibility for each draft prefix.
    void set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                            const qwen3_6::OutputSession* output = nullptr);

    // Tokens the lane holds (prompt and output so far).
    [[nodiscard]] std::int32_t committed(Lane lane) const { return state_.committed(lane); }

    // Appends the first min(remaining.size(), prefill_chunk_tokens, token_limit when positive)
    // tokens of `remaining` (the prompt tokens not yet appended, non-empty) to the lane; when that
    // completes the prompt, samples the first output token. Capture retains the head of the
    // step's last token for an exact continuation at that boundary.
    [[nodiscard]] PrefillStep prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                           std::int32_t token_limit = 0,
                                           PrefillTail tail         = PrefillTail::Skip);

    // Whether rounds can run while a prefill step does.
    [[nodiscard]] bool overlaps_prefill() const noexcept { return prefill_forward_.has_value(); }

    /**
     * prefill_step in two halves. start_prefill_step takes its arguments and, when
     * overlaps_prefill, returns while the step runs; else it returns after it. `remaining` stays
     * valid and no call names the lane until finish_prefill_step, which waits for the step and
     * returns or throws what prefill_step does. In between, decode_round, resolve_round,
     * set_sampling, set_allowed_tokens, close_lane, resize_lane and reuse_lane run beside the step
     * for other lanes, but a resize_lane or reuse_lane that needs more KV pages than are free waits
     * for it first, since it takes the memory of expert copies that the step may read. open_lane
     * and restore_lane always wait. close_lane of its own lane waits for it and drops it. One step
     * at a time: std::logic_error for a second start, or a finish without a start.
     */
    void start_prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                            std::int32_t token_limit = 0, PrefillTail tail = PrefillTail::Skip);
    // Whether finish_prefill_step would return without waiting for the step.
    [[nodiscard]] bool prefill_step_finished() const;
    [[nodiscard]] PrefillStep finish_prefill_step();
    // Waits for an open step and forgets it: its lane has the step's tokens, but no result is
    // reported. The lane is then only good for close_lane or a return to an earlier image.
    void drop_prefill_step();

    [[nodiscard]] bool prefill_step_open() const noexcept { return open_prefill_.has_value(); }

    // Samples the first output token from the lane's retained tail logits.
    [[nodiscard]] PrefillStep finish_prompt(Lane lane);

    /**
     * One decode round: lanes[i] (distinct, prompt complete, committed < reserved tokens,
     * output_limits[i] >= 1) appends anchors[i] and samples its next token. Without the drafter
     * the lanes have advanced when this returns and resolve_round only settles the packet. With
     * it, row i also verifies up to min(k, output_limits[i] - 1, room - 1) MTP drafts (none
     * while an eligibility mask is armed, since a one-token mask cannot describe later columns),
     * and its lane advances in resolve_round. timing_sample marks a round whose wall time the
     * adaptive picker must not learn from.
     */
    [[nodiscard]] RoundRows decode_round(
        std::span<const Lane> lanes, std::span<const std::int32_t> anchors,
        std::span<const std::uint32_t> output_limits, RoundLogprobs logprobs,
        runtime::AdaptiveTimingSample timing_sample = runtime::AdaptiveTimingSample::Clean);
    // Settles the pending round: counts[i] in [0, packet count] per row, the published prefix of
    // its licensed tokens (0 for a row the caller drops or discards, which then continues from its
    // state before the round).
    void resolve_round(std::span<const std::int32_t> counts,
                       std::span<const std::uint64_t> request_ids = {});

    // Called by the Engine after committing and delivering the current round.
    void report_decode_publication();

    // Packed width actually submitted to concurrent receive in the latest decode/verify round.
    [[nodiscard]] std::uint32_t concurrent_return_width() const noexcept {
        return helpers_ ? helpers_->concurrent_return_width() : 0;
    }

    [[nodiscard]] std::uint64_t concurrent_receive_rounds() const noexcept {
        return concurrent_receive_rounds_;
    }

    // Whether the pending round is deferred: its lanes advance only in resolve_round.
    [[nodiscard]] bool pending_speculative() const noexcept {
        return pending_round_ && drafter_enabled();
    }

    [[nodiscard]] bool uses_online_draft_picker() const noexcept {
        return drafter_enabled() && draft_selection_ == DraftSelection::Adaptive;
    }

    // Qualification control: every later adaptive round drafts `arm`, in
    // [0, min(draft_tokens, round_draft_limit(lanes))], in
    // place of the controller's choice, until called with nullopt. Rows draft at most their room,
    // and the round narrows to K0 only when no row has room. Its acceptance still trains each
    // request's evidence; its time trains no price. Throws std::invalid_argument without adaptive
    // selection or for an arm outside that range.
    void force_adaptive_arm(std::optional<std::int32_t> arm);

    // The --speculation-log writer, or null.
    [[nodiscard]] runtime::ChainLog* speculation_log() const noexcept {
        return speculation_log_.get();
    }

    // The open lane's request statistics (disabled without the drafter).
    [[nodiscard]] SpeculativeStats speculative_stats(Lane lane) const;

    void flush_context(std::span<const Lane> lanes) const;

    [[nodiscard]] std::optional<std::chrono::milliseconds> service_expert_refill(bool allow);

    // Whether rounds may go on filling the expert cache, at a low rate, while service_expert_refill
    // is not allowed because prompts wait or are read: not while a restore or another transfer
    // needs the link. Otherwise the slots that the KV pool gives back would stay empty for as long
    // as prompts keep coming.
    void allow_slow_expert_refill(bool allow) noexcept { slow_refill_ = allow; }

    // Fixed without a helper; with one, what the expert cache's policy reports as worth having.
    [[nodiscard]] FlexDemand flex_demand() const noexcept;

    [[nodiscard]] const KvExtents& extents() const noexcept { return extents_; }

    // Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed on a
    // free lane that is closed again before returning; throws std::runtime_error when no lane or
    // pages are free.
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens);

    [[nodiscard]] ProgramMemory memory() const noexcept;

    [[nodiscard]] State& state() noexcept { return state_; }

    // The Forward that runs the prefill steps, for tools that drive it themselves while no step is
    // open.
    [[nodiscard]] Forward& prefill_forward() noexcept {
        return prefill_forward_ ? *prefill_forward_ : forward_;
    }

    [[nodiscard]] const Forward& prefill_forward() const noexcept {
        return prefill_forward_ ? *prefill_forward_ : forward_;
    }

    // The routed experts without a helper; std::logic_error with one.
    [[nodiscard]] const ExpertResidency& experts() const;

    // The expert store Forward's passes read, for callers that drive prefill_forward() themselves.
    [[nodiscard]] RoutedExpertStore& expert_store() noexcept { return *store_; }

    // The expert cache with a helper, or null.
    [[nodiscard]] const ExpertCacheResidency* expert_cache() const noexcept { return cache_.get(); }

    [[nodiscard]] ExpertCacheResidency* expert_cache() noexcept { return cache_.get(); }

    // With a helper: every record's home, else null.
    [[nodiscard]] const mistral5::ExpertPlacement* expert_placement() const noexcept {
        return cache_ ? &placement_ : nullptr;
    }

    // Where decode and prefill read routed records on the RTX 5090. With a helper, the records it
    // computes appear in expert_cache()->uses only.
    [[nodiscard]] ExpertResidencyStats expert_stats() const noexcept;

    [[nodiscard]] std::size_t helper_count() const noexcept {
        return helpers_ ? helpers_->count() : 0;
    }

    // ExpertHelpers::queue_evictions; helper < helper_count(). Any thread.
    [[nodiscard]] std::optional<KfdQueueEvictionCounts>
    helper_queue_evictions(std::size_t helper) const noexcept {
        return helpers_->queue_evictions(helper);
    }

    // The --expert-counts file as read at startup, or null without one.
    [[nodiscard]] const ExpertCountsFile* expert_counts() const noexcept {
        return counts_file_ ? &*counts_file_ : nullptr;
    }

private:
    enum class LanePhase : std::uint8_t { Closed, Prompt, Decoding };

    struct LaneControl {
        LanePhase phase = LanePhase::Closed;
        LaneSampling sampling;
        // An eligibility mask is in the lane's State storage for its next sampled token.
        bool mask_armed                           = false;
        const qwen3_6::OutputSession* mask_output = nullptr;
        SpeculativeStats speculative;
    };

    [[nodiscard]] bool drafter_enabled() const noexcept { return draft_tokens_ > 0; }

    // Builds residency_, or with helpers the placement, their banks and cache_, from the device
    // memory that every other part leaves.
    [[nodiscard]] RoutedPrepareChoice place_experts(const LoadedModel& model,
                                                    const ProgramOptions& options);
    // With a helper, before the first work of a round and after every KV change: uploads the
    // rounds' expert table and the split masks.
    void publish_experts(std::int32_t columns);
    // Reduces a published round without allocating, before its Forward buffers are reused.
    void collect_helper_timing();
    void log_cache_uses();
    [[nodiscard]] std::string_view helper_timing_suffix(std::span<char> buffer) const;

    // Orders the prefill's stream, if it has one of its own, behind the work queued on stream_,
    // such as the setup of a lane's pages and state. Comes before the first prefill work on a lane.
    void order_prefill_stream();

    // Waits for a prefill step on the worker's thread and lets the cache move its copies again. A
    // failure is kept for finish_prefill_step, and no later round or step can run after it.
    void join_prefill_work();
    // Ends the prefill's hold on staging slots if `lane` has it.
    void release_staging(Lane lane);
    // Adds this process's lookups to the --expert-counts file.
    void save_expert_counts() noexcept;
    // Between rounds: ends the history's interval once it is kHistoryInterval old.
    void cut_expert_history();
    [[nodiscard]] ExpertUseTotals expert_use_totals(std::span<const std::uint64_t> prefill) const;

    // Starts a request's drafting statistics and evidence on the lane (new request), or keeps
    // them (a live resume, which adopts the cumulative statistics and the image's evidence).
    void initialize_speculative(Lane lane, RestorePhase phase,
                                const SpeculativeStats* cumulative_stats);
    // The round's draft count over rows whose room, at most round_draft_limit(rows), is room[i]:
    // the controller's arm, the forced arm or the fixed count while any row has room, else 0. Sets
    // pending_chain_.
    [[nodiscard]] std::int32_t choose_drafts(std::span<const Lane> lanes,
                                             std::span<const std::int32_t> room, bool exchange,
                                             runtime::AdaptiveTimingSample timing_sample);
    // A lane or request lifecycle change: advances membership_ and ends the controller's timing
    // block (at the next choice when a round is pending).
    void note_lifecycle();
    // Writes the settled round's batch and row records; seconds is its service time.
    void log_round(std::span<const std::int32_t> counts, std::span<const std::uint64_t> request_ids,
                   double seconds) noexcept;
    [[nodiscard]] RoundRows speculative_round(std::span<const Lane> lanes,
                                              std::span<const std::int32_t> anchors,
                                              std::span<const std::uint32_t> output_limits,
                                              RoundLogprobs logprobs,
                                              runtime::AdaptiveTimingSample timing_sample);
    [[nodiscard]] double resolve_speculative(std::span<const std::int32_t> counts);
    // Whether the pending round's row walked completely and published every column of it (a
    // trial for the evidence): device count = accepted + 1, every mask column valid, and the
    // licensed and published counts equal to the device count.
    [[nodiscard]] bool complete_walk(std::size_t row, std::int32_t published) const noexcept;

    // The lane's control after checking that it is open; throws std::out_of_range otherwise.
    [[nodiscard]] LaneControl& open_control(Lane lane);
    // The device sampling configuration of the lane's next token.
    [[nodiscard]] ops::SamplingConfig sampling_config(Lane lane);
    // Copies the eligibility masks staged since the last upload to the device, those lanes' alone;
    // enqueued before the sampling call that reads them.
    void upload_masks();

    cudaStream_t stream_            = nullptr;
    std::int32_t draft_tokens_      = 0;
    DraftSelection draft_selection_ = DraftSelection::Fixed;
    State state_;
    std::unique_ptr<ExpertHelpers> helpers_; // null without a helper; forward_ uses them
    // With OutputHead::Mxfp8Rescore: the MXFP8 copy of the output head, which forward_ reads.
    DeviceBuffer mxfp8_head_storage_;
    std::optional<Weight> mxfp8_head_;
    Forward forward_;
    // With overlap_prefill: the SMs, the compute stream and the Forward of the prefill steps, and
    // the event by which a step follows everything queued on stream_ before it.
    std::optional<SmPartition> prefill_sms_;
    std::optional<CudaStream> prefill_stream_;
    std::optional<Forward> prefill_forward_;
    CudaEvent before_prefill_{cudaEventDisableTiming};
    KvExtents extents_;
    FlexDemand flex_demand_; // without a helper
    std::optional<ExpertCountsFile> counts_file_;
    std::chrono::steady_clock::time_point counts_saved_ = std::chrono::steady_clock::now();
    std::optional<ExpertCountsHistory> counts_history_;
    std::chrono::steady_clock::time_point history_cut_ = counts_saved_;
    mistral5::ExpertPlacement placement_; // with a helper
    std::int32_t primary_slots_ = 0; // with a helper: Primary records and the cache's fixed part
    // Exactly one of the two exists, and store_ names it.
    std::unique_ptr<ExpertResidency> residency_;
    std::unique_ptr<ExpertCacheResidency> cache_;
    RoutedExpertStore* store_ = nullptr;
    // The prefill that holds the cache's staging slots, and its hold.
    std::optional<Lane> staging_lane_;
    ExpertStaging staging_;
    // The Engine's latest word on whether background copies may use the link, and whether a round
    // was settled since.
    bool background_copies_ = false;
    bool slow_refill_       = false;
    const bool observe_serving_;
    bool mirrors_any_ = false; // ProgramOptions::mirror_any_expert
    const bool paired_dispatch_;
    const std::optional<ExpertHelperReturn> helper_return_;
    RoutedPrepare routed_prepare_ = RoutedPrepare::Host;
    // Baselines at the last periodic report.
    ExpertCacheUses uses_logged_;

    // Since that report, the primary's waits for the helper.
    struct RoundWaits {
        std::int64_t rounds = 0; // measured ones
        std::int64_t layers = 0; // with a wait
        double us           = 0.0;
    };

    RoundWaits waits_;
    std::uint64_t concurrent_receive_rounds_ = 0;

    struct HelperTiming {
        struct Card {
            std::uint64_t routed_layers = 0;
            std::uint64_t timed_layers  = 0;
            double wait_us              = 0.0;
        };

        std::array<Card, kMaxExpertHelpers> cards{};
        std::uint64_t rounds       = 0;
        std::uint64_t timed_rounds = 0;
        std::uint64_t both_timed   = 0;
        double publish_skew_us     = 0.0;
        bool concurrent            = false;
    };

    // The return cutover can split one packed-width class; unused limits repeat W48.
    const std::array<std::int32_t, 4> helper_width_limits_;
    std::array<HelperTiming, 4> helper_timing_{};
    bool helper_timing_pending_ = false;
    std::uint64_t fills_logged_ = 0;
    std::chrono::steady_clock::time_point next_cache_log_{};
    bool round_settled_ = false;
    // When the next pass of ExpertHelpers::check_banks is due; load() has just checked the banks.
    std::chrono::steady_clock::time_point next_bank_check_ =
        std::chrono::steady_clock::now() + kBankCheckInterval;
    // When the idle Engine next calls ExpertHelpers::check_queues, and whether it still does: not
    // once the helpers have said that they cannot read their queue events.
    std::chrono::steady_clock::time_point next_queue_check_{};
    bool queue_checks_ = true;
    std::vector<LaneControl> controls_;
    // Every lane's staged mask, kAllowedTokenWordStride words per lane, the image of the State's
    // allowed-token storage.
    PinnedHostBuffer mask_staging_;
    std::bitset<kMaxLanes> masks_staged_; // the lanes whose staged mask is not uploaded yet
    // The adaptive chain controller and the Program's membership generation, which advances on
    // every lifecycle change of a lane or request and when a round's ordered compact lanes differ
    // from the previous round's.
    runtime::ChainController<static_cast<std::uint32_t>(kMaxDrafts)> chain_;
    std::uint64_t membership_  = 0;
    std::size_t previous_rows_ = 0; // the previous round's compact lanes, pending_lanes_ prefix
    std::optional<std::int32_t> forced_arm_;
    std::unique_ptr<runtime::ChainLog> speculation_log_;
    std::uint64_t logged_batch_ = 0;
    // Decode-class routed records served from host memory (promotions plus mapped reads) when the
    // previous round was logged; a round's log records the difference.
    std::uint64_t logged_host_reads_ = 0;
    // The pending round: its rows' lanes, draft count, room caps, extents, packet counts, device
    // walks before licensing and mask validity, whether the controller chose its count, its start
    // on the host steady clock (its service time runs from there to the end of its settlement),
    // its timing class, longest committed length and exchange path, and, with the log, each row's
    // expected published tokens and common first-hop estimate before its update.
    static constexpr std::size_t kRoundColumns = static_cast<std::size_t>(kMaxLanes) * kVerifyWidth;
    bool pending_round_                        = false;
    bool pending_chain_                        = false;
    bool pending_exchange_                     = false;
    std::int32_t pending_rows_                 = 0;
    std::int32_t pending_drafts_               = 0;
    std::uint32_t pending_legal_max_           = 0;
    std::array<Lane, kMaxLanes> pending_lanes_ = {};
    std::array<std::uint32_t, kMaxLanes> pending_caps_        = {};
    std::array<std::int32_t, kMaxLanes> pending_extents_      = {};
    std::array<std::int32_t, kMaxLanes> pending_accepted_     = {};
    std::array<std::int32_t, kMaxLanes> pending_raw_counts_   = {};
    std::array<std::int32_t, kMaxLanes> pending_raw_accepted_ = {};
    std::array<std::uint8_t, kMaxLanes> pending_mask_valid_   = {};
    std::array<double, kMaxLanes> pending_predicted_          = {};
    std::array<double, kMaxLanes> pending_first_hop_          = {};
    std::chrono::steady_clock::time_point round_started_{};
    std::int64_t pending_length_                         = 0;
    runtime::AdaptiveTimingSample pending_timing_sample_ = runtime::AdaptiveTimingSample::Clean;
    // The pending round's packet storage.
    std::array<std::int32_t, kRoundColumns> round_tokens_                 = {};
    std::array<std::int32_t, kMaxLanes> round_counts_                     = {};
    std::array<float, kRoundColumns> round_logprobs_                      = {};
    std::array<std::int32_t, kRoundColumns * kTopLogprobs> round_top_ids_ = {};
    std::array<float, kRoundColumns * kTopLogprobs> round_top_logprobs_   = {};

    // The prefill step between its start and its finish.
    struct OpenPrefill {
        Lane lane             = -1;
        std::int32_t consumed = 0;
        bool complete         = false; // it ends the prompt
    };

    std::optional<OpenPrefill> open_prefill_;
    std::exception_ptr prefill_failure_;
    // Last, so that its thread ends before anything a step uses.
    std::optional<PrefillWorker> prefill_worker_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
