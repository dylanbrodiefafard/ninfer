#pragma once

// The Mistral 5 family Program of 1..12 concurrent lanes:
// the lane State over one shared paged DSA pool, the routed-expert residency and the Forward over
// the leaf's LoadedModel (NINFER_MISTRAL5_LEAF_MODEL), sized from the device at construction. It
// is the family side of the shared paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_impl.h documents the contract it serves).

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/draft_head.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/kv_extents.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/types.h"
#include "runtime/engine/paged_program/program_types.h"
#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/chain_log.h"
#include "runtime/generation/drafter_parking.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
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
    // The adaptive chain controller (runtime/generation/adaptive_chain.h) chooses each round's
    // count in [0, draft_tokens] from each request's acceptance evidence and the measured service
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
    // Pinned host bytes of routed-expert records beyond the VRAM slots. nullopt pins every record
    // the VRAM slots do not hold; fewer leave the remainder to be read from the artifact file on
    // demand. Must hold at least one MoE block's experts.
    std::optional<std::size_t> expert_host_bytes;
    // Draft tokens per round at most with the MTP drafter, in [0, kMaxDrafts]; 0 runs without it.
    std::int32_t draft_tokens      = 0;
    DraftSelection draft_selection = DraftSelection::Fixed;
    // Qualification only, with adaptive selection: every round drafts this count in
    // [0, draft_tokens] (force_adaptive_arm).
    std::optional<std::int32_t> forced_draft_tokens;
    // With the drafter, the numeric speculation log (runtime/generation/chain_log.h); empty for
    // none.
    std::filesystem::path speculation_log_path;
};

/** Device bytes of the Program's parts, for memory reporting. */
struct ProgramMemory {
    std::size_t state_bytes = 0; // GDP, paged DSA and sampling state of every lane
    // Forward activations and, with the drafter, the draft head's region.
    std::size_t activation_bytes = 0;
    std::size_t workspace_bytes  = 0;
    // Routed-expert records: the VRAM slots (spare promotion slots included), the pinned host
    // pool read through mapped memory, and the records neither holds at startup, read from the
    // artifact file on demand.
    std::size_t resident_expert_bytes = 0;
    std::size_t tail_expert_bytes     = 0;
    std::size_t file_expert_bytes     = 0;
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
 * headroom, whose host pool is pinned after them, and whose copy slots are the extents' slots and,
 * with the drafter, the draft head's region.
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
    static constexpr std::size_t kDeviceReserveBytes = std::size_t{512} << 20;

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);

    // experts_ is destroyed before forward_, so the Forward's queued work, which reads the
    // residency's records, is drained before any member is.
    ~Program() { forward_.drain(); }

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

    // Qualification control: every later adaptive round drafts `arm`, in [0, draft_tokens], in
    // place of the controller's choice, until called with nullopt. Rows draft at most their room,
    // and the round narrows to K0 only when no row has room. Its acceptance still trains each
    // request's evidence; its time trains no price. Throws std::invalid_argument without adaptive
    // selection or for an arm outside that range.
    void force_adaptive_arm(std::optional<std::int32_t> arm);

    // Whether the draft head is in device memory; parked, its region holds expert copies and every
    // round runs K0. Adaptive selection parks and resumes it by runtime::DrafterParking, a forced
    // count of 0 parks it, and any other configuration keeps it resident. False without the
    // drafter. A change takes effect at the start of a decode round.
    [[nodiscard]] bool drafter_resident() const noexcept { return drafter_resident_; }

    // The draft head's device region; null without the drafter.
    [[nodiscard]] const DraftHead* draft_head() const noexcept {
        return draft_head_ ? &*draft_head_ : nullptr;
    }

    // The --speculation-log writer, or null.
    [[nodiscard]] runtime::ChainLog* speculation_log() const noexcept {
        return speculation_log_.get();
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

    [[nodiscard]] bool drafter_enabled() const noexcept { return draft_tokens_ > 0; }

    // Starts a request's drafting statistics and evidence on the lane (new request), or keeps
    // them (a live resume, which adopts the cumulative statistics and the image's evidence).
    void initialize_speculative(Lane lane, RestorePhase phase,
                                const SpeculativeStats* cumulative_stats);
    // The round's draft count over rows whose room is room[i]: the controller's arm, the forced
    // arm or the fixed count while any row has room, else 0. Sets pending_chain_.
    [[nodiscard]] std::int32_t choose_drafts(std::span<const Lane> lanes,
                                             std::span<const std::int32_t> room, bool exchange,
                                             runtime::AdaptiveTimingSample timing_sample);
    // Makes the draft head resident or parks it, between rounds; no effect when it already is.
    void set_drafter_resident(bool resident);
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
    void resolve_speculative(std::span<const std::int32_t> counts,
                             std::span<const std::uint64_t> request_ids);
    // Whether the pending round's row walked completely and published every column of it (a
    // trial for the evidence): device count = accepted + 1, every mask column valid, and the
    // licensed and published counts equal to the device count.
    [[nodiscard]] bool complete_walk(std::size_t row, std::int32_t published) const noexcept;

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
    // Engaged with the drafter. Outlives forward_, whose draft steps read it, and experts_, whose
    // copies land in it while it is parked.
    std::optional<DraftHead> draft_head_;
    Forward forward_;
    KvExtents extents_;
    FlexDemand flex_demand_;
    // Measured after state_, draft_head_ and forward_ allocate, so the slots take the memory they
    // leave.
    std::int32_t vram_slots_ = 0;
    ExpertResidency experts_;
    std::vector<LaneControl> controls_;
    // Every lane's staged mask, kAllowedTokenWordStride words per lane, the image of the State's
    // allowed-token storage.
    PinnedHostBuffer mask_staging_;
    bool masks_staged_ = false;
    // The adaptive chain controller and the Program's membership generation, which advances on
    // every lifecycle change of a lane or request and when a round's ordered compact lanes differ
    // from the previous round's.
    runtime::ChainController<static_cast<std::uint32_t>(kMaxDrafts)> chain_;
    std::uint64_t membership_  = 0;
    std::size_t previous_rows_ = 0; // the previous round's compact lanes, pending_lanes_ prefix
    std::optional<std::int32_t> forced_arm_;
    // The draft head's residence, its first copy slot in experts_, the adaptive policy with its
    // answer for the next round, and the pending round's ranking for it.
    bool drafter_resident_        = false;
    std::int32_t draft_copy_slot_ = 0;
    runtime::DrafterParking parking_;
    bool drafter_wanted_                         = true;
    runtime::DraftPreference pending_preference_ = runtime::DraftPreference::None;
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
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
