#pragma once

// The Mistral 5 family Program of 1..12 concurrent lanes (plans/mistral5-nano.md, Section 7.1):
// the lane State over one shared paged DSA pool, the routed-expert residency and the Forward over
// the leaf's LoadedModel (NINFER_MISTRAL5_LEAF_MODEL), sized from the device at construction. It
// is the family side of the shared paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_impl.h documents the contract it serves).

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/types.h"
#include "runtime/engine/paged_program/program_types.h"
#include "runtime/generation/adaptive_draft.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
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
    // Every round drafts ProgramOptions::draft_tokens (fewer only where a row has no room).
    Fixed,
    // The shared online picker (runtime/generation/adaptive_draft.h) chooses each round's count
    // in [0, draft_tokens] from the Program's hop hazards, each request's evidence and the
    // measured round times; one round in kAdaptiveExploreEvery probes a uniform arm, so every arm
    // keeps fresh hazards and times.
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
    // Pinned host bytes of routed-expert records beyond the VRAM slots. nullopt pins every record
    // the VRAM slots do not hold; fewer leave the remainder to be read from the artifact file on
    // demand. Must hold at least one MoE block's experts.
    std::optional<std::size_t> expert_host_bytes;
    // Decode lookup counts per record, layer-major [routed_layers, experts], placing the most
    // frequent records in VRAM and the next in host memory (ExpertResidency); empty places them in
    // ascending record order.
    std::span<const std::uint32_t> expert_prior;
    // Draft tokens per round at most with the MTP drafter, in [0, kMaxDrafts]; 0 runs without it.
    std::int32_t draft_tokens      = 0;
    DraftSelection draft_selection = DraftSelection::Fixed;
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
    // The paged-Program contract's slot-cache and CUDA Graph fields, which this family does not
    // have: always zero.
    std::size_t expert_cache_bytes    = 0;
    std::size_t flex_cache_bytes      = 0;
    std::size_t graph_bytes           = 0;
    std::size_t graph_allowance_bytes = 0;
};

/**
 * The DSA pool's whole extents for the Engine's idle-KV eviction measure. No expert cache borrows
 * KV pages, so every extent stays with the pool and lendable_extents() counts the whole extents
 * whose pages are all free; flex_demand() is zero, so idle retention is evicted only below the
 * configured headroom. The region is the top floor(P / kExtentPages) extents of the pool's P
 * pages. The tier-copy fences order a lane's host-image copies before compute that unmaps or
 * rewrites its pages. Not thread-safe; the pool must outlive this object.
 */
class KvExtents {
public:
    // Pages of one extent: 16,384 tokens, the eviction headroom's rounding unit.
    static constexpr std::uint32_t kExtentPages = 256;

    KvExtents(const PagedKVPool& pool, cudaStream_t stream, cudaStream_t copy_stream);

    [[nodiscard]] std::uint32_t extent_pages() const noexcept { return kExtentPages; }

    [[nodiscard]] std::int32_t extents() const noexcept { return extents_; }

    [[nodiscard]] std::int32_t lendable_extents() const noexcept;

    // Joins the event's previous record into the copy stream, then records the copy stream's
    // current work on it: the final use of a lane's pages and images by its tier copies.
    void record_tier_copy(cudaEvent_t done) const;
    // Enqueues the recorded use before subsequent compute, including unmapping.
    void wait_tier_copy(cudaEvent_t done) const;

private:
    const PagedKVPool& pool_;
    cudaStream_t stream_;
    cudaStream_t copy_stream_;
    std::int32_t extents_     = 0;
    std::uint32_t first_page_ = 0;
};

// The expert tier's demand for KV extents: none, since no slot cache borrows pool pages.
struct FlexDemand {
    std::int32_t extents = 0;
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
 * Forward, then the ExpertResidency, whose VRAM slots take the device memory the first two leave
 * beyond kDeviceReserveBytes and the configured headroom, and whose host pool is pinned after
 * them. The model must outlive the Program. Invalid options throw std::invalid_argument; device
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

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return state_.lanes(); }

    [[nodiscard]] std::int32_t prefill_chunk_tokens() const noexcept {
        return forward_.max_chunk_tokens();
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

    // Whether the pending round is deferred: its lanes advance only in resolve_round.
    [[nodiscard]] bool pending_speculative() const noexcept {
        return pending_round_ && drafter_enabled();
    }

    [[nodiscard]] bool uses_online_draft_picker() const noexcept {
        return drafter_enabled() && draft_selection_ == DraftSelection::Adaptive;
    }

    // The open lane's request statistics (disabled without the drafter).
    [[nodiscard]] SpeculativeStats speculative_stats(Lane lane) const;

    void flush_context(std::span<const Lane> lanes) const;

    [[nodiscard]] std::optional<std::chrono::milliseconds> service_expert_refill(bool allow) const;

    [[nodiscard]] const FlexDemand& flex_demand() const noexcept { return flex_demand_; }

    [[nodiscard]] const KvExtents& extents() const noexcept { return extents_; }

    // Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed on a
    // free lane that is closed again before returning; throws std::runtime_error when no lane or
    // pages are free.
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens);

    [[nodiscard]] ProgramMemory memory() const noexcept;

    [[nodiscard]] State& state() noexcept { return state_; }

    [[nodiscard]] Forward& forward() noexcept { return forward_; }

    [[nodiscard]] ExpertResidency& experts() noexcept { return experts_; }

    [[nodiscard]] const ExpertResidency& experts() const noexcept { return experts_; }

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

    // The adaptive picker's switching margin, in seconds added to every arm but the incumbent:
    // none, since the eager forward has no per-arm state (such as captured graphs) to switch.
    static constexpr float kAdaptiveSwitchSeconds = 0.0F;

    [[nodiscard]] bool drafter_enabled() const noexcept { return draft_tokens_ > 0; }

    // Starts a request's drafting statistics and evidence on the lane (new request), or keeps
    // them (a live resume, which adopts the cumulative statistics and the image's evidence).
    void initialize_speculative(Lane lane, RestorePhase phase,
                                const SpeculativeStats* cumulative_stats);
    // The round's draft count: the picker's arm, or the fixed count while any row has room.
    [[nodiscard]] std::int32_t choose_drafts(std::span<const Lane> lanes,
                                             std::span<const std::int32_t> room);
    [[nodiscard]] RoundRows speculative_round(std::span<const Lane> lanes,
                                              std::span<const std::int32_t> anchors,
                                              std::span<const std::uint32_t> output_limits,
                                              RoundLogprobs logprobs,
                                              runtime::AdaptiveTimingSample timing_sample);
    void resolve_speculative(std::span<const std::int32_t> counts);

    // The lane's control after checking that it is open; throws std::out_of_range otherwise.
    [[nodiscard]] LaneControl& open_control(Lane lane);
    // The device sampling configuration of the lane's next token.
    [[nodiscard]] ops::SamplingConfig sampling_config(Lane lane);
    // Copies the staged eligibility masks of every lane to the device when any was staged since
    // the last upload; enqueued before the sampling call that reads them.
    void upload_masks();

    cudaStream_t stream_            = nullptr;
    std::int32_t draft_tokens_      = 0;
    DraftSelection draft_selection_ = DraftSelection::Fixed;
    State state_;
    Forward forward_;
    KvExtents extents_;
    FlexDemand flex_demand_;
    // Measured after state_ and forward_ allocate, so the slots take the memory they leave.
    std::int32_t vram_slots_ = 0;
    ExpertResidency experts_;
    std::vector<LaneControl> controls_;
    // Every lane's staged mask, kAllowedTokenWordStride words per lane, the image of the State's
    // allowed-token storage.
    PinnedHostBuffer mask_staging_;
    bool masks_staged_ = false;
    // The adaptive picker's per-batch-size incumbents, the Program's hop hazards (by target law)
    // and round-time model, and the role of the pending round's arm.
    std::array<runtime::AdaptiveBatchKState, kMaxLanes> adaptive_batch_{};
    runtime::AdaptiveHopRates adaptive_hops_{};
    runtime::AdaptiveRoundTimeModel adaptive_time_{};
    runtime::AdaptiveRoundRole pending_role_ = runtime::AdaptiveRoundRole::Selected;
    // The pending round: its rows' lanes, draft count, extents, packet counts and accepted
    // drafts, its wall time and timing class, and the longest committed length it ran at.
    static constexpr std::size_t kRoundColumns = static_cast<std::size_t>(kMaxLanes) * kVerifyWidth;
    bool pending_round_                        = false;
    std::int32_t pending_rows_                 = 0;
    std::int32_t pending_drafts_               = 0;
    std::array<Lane, kMaxLanes> pending_lanes_ = {};
    std::array<std::int32_t, kMaxLanes> pending_extents_  = {};
    std::array<std::int32_t, kMaxLanes> pending_accepted_ = {};
    float pending_seconds_                                = 0.0F;
    std::uint32_t pending_length_                         = 0;
    runtime::AdaptiveTimingSample pending_timing_sample_  = runtime::AdaptiveTimingSample::Clean;
    // The pending round's packet storage.
    std::array<std::int32_t, kRoundColumns> round_tokens_                 = {};
    std::array<std::int32_t, kMaxLanes> round_counts_                     = {};
    std::array<float, kRoundColumns> round_logprobs_                      = {};
    std::array<std::int32_t, kRoundColumns * kTopLogprobs> round_top_ids_ = {};
    std::array<float, kRoundColumns * kTopLogprobs> round_top_logprobs_   = {};
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
