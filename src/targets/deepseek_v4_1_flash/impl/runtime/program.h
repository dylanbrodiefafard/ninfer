#pragma once

// The DeepSeek-V4.1-Flash lane Program (plans/deepseek-v4.1-flash.md Sections 4.1 to 4.4 and 7.4):
// 1..16 lanes over one paged KV pool, the Forward with its decode and verify CUDA Graphs, on-device
// sampling, the Engram feeder and the static RTX 5090 plus pinned host tail expert placement.
// Prefill runs one lane in sub-chunks, as the full 40-layer forward or (PrefillMode::DecoderReplay)
// as decoder bounded replay (plan Section 4.3); decode appends one token to each lane of a compact
// batch per forward; verify appends W columns to each lane of a batch.

#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/dspark.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/graph_residency.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/mask_exchange.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_movement_policy.h"
#include "targets/expert_helper_roles.h"
#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
class ExpertMovement;
} // namespace ninfer::runtime::expert_offload

namespace ninfer::targets::deepseek_v4_1_flash {

class DecodeRoundTiming;
class PrimaryFlexCopy;
class PairExpertCopy;
enum class FlexRefillPhase : std::uint8_t;

// Adaptive residency's policy parameters for this identity (plans/deepseek-v4.1-flash.md Section
// 4.5). A decode column makes 240 routed-set lookups (40 layers of six), so the Flash-Next
// half-life of 2^25 lookups would be about 140,000 C1 tokens; 2^20 (about 4,400 C1 tokens) lets
// the placement follow a change of content within minutes of serving, and the guard keeps a quarter
// of it. The costs per lookup are the measured served decode fit: a mapped host-tail read of a
// record costs about 273 us (ms/token = 10.17 + 0.273 x tail records per token, S7c), a 5090 read
// about 6 us (an 8.9 MB record at 1.5 TB/s) and a helper read about 16 us (0.55 TB/s). P <-> H
// exchanges and the timing gate are off: the startup solver balances the two GPUs' expert time,
// and the policy trades the 5090's and the helper's coldest records with
// the host tail's hottest only.
[[nodiscard]] constexpr runtime::expert_offload::ExpertMovementParams expert_movement_defaults() {
    runtime::expert_offload::ExpertMovementParams params;
    params.half_life_lookups        = 1048576.0;
    params.guard_lookups            = 1048576.0 / 4;
    params.cost_us                  = {6.0, 16.0, 273.0};
    params.criticality_gate         = false;
    params.primary_helper_exchanges = false;
    return params;
}

// How decode and verify forwards run: replays of their captured CUDA Graphs, or the same enqueue
// issued eagerly (the graph's bit-identity reference).
enum class DecodeExecution : std::uint8_t { Graph, Eager };

// Totals over a Program's lifetime. A replay of a resident graph counts nowhere.
struct GraphActivity {
    // Graphs captured and instantiated, at construction or later.
    std::uint64_t preparations = 0;
    // Shapes (GraphShape) whose graphs were destroyed to make room, and shapes built again after
    // such an eviction.
    std::uint64_t evictions  = 0;
    std::uint64_t recaptures = 0;
};

struct ProgramOptions {
    std::filesystem::path engram_tier;
    // The Engram RAM tier: the tier file's highest-ranked rows, 0 for none.
    std::uint64_t engram_ram_bytes = std::uint64_t{4} << 30;
    // Lanes 0 .. lanes - 1 (1..kMaxLanes); decode graphs are captured for every batch 1 .. lanes.
    std::int32_t lanes = 1;
    // Physical pages in the shared pool and logical positions in one lane's context.
    std::int32_t kv_capacity_pages = 2048;
    std::int32_t max_context       = 131072;
    // Columns of one prefill forward (1..4096); at least lanes * max_verify_width.
    std::int32_t prefill_chunk = 4096;
    // Prompt tokens one prefill_step appends at most, the unit at which the Engine may run other
    // lanes' decode rounds (valid_prefill_step).
    std::int32_t prefill_step = kMaxPrefillStep;
    // Columns one prefill head call produces (1..prefill_chunk): 1 serves the last position of
    // every prompt; more let all-logits appends and score() return many positions per call.
    std::int32_t head_columns = 1;
    // Columns per lane of one verify forward (1..128); verify graphs are captured per (batch,
    // width) on first use.
    std::int32_t max_verify_width = 1;
    DecodeExecution execution     = DecodeExecution::Graph;
    // How prefill_step runs a prompt (Program::prefill_step). DecoderReplay needs a prefill chunk
    // of at least 128.
    PrefillMode prefill_mode    = PrefillMode::Full;
    bool measure_prefill_phases = false;
    // Runs the DSpark drafter (the artifact must carry the companion): every committing forward
    // captures the drafter's features and maintains its rings, and speculate() is available.
    bool dspark = false;
    // Device memory left free after the expert slots are allocated.
    std::uint64_t device_reserve_bytes = std::uint64_t{1} << 30;
    // Normalized addresses in input order. A helper requires HIP and a verify width up to 8.
    // The role policy applies only to a pair.
    std::vector<std::string> expert_helper_pcis;
    std::optional<ExpertHelperRoles> expert_helper_roles;
    // Qualification selects the durable interleave with or without upload-seeded peer copies.
    ExpertPairPlacementMode pair_placement = ExpertPairPlacementMode::RankedBand;
    std::optional<DeepSeekExpertPairBudget> expert_pair_budget;
    // Bytes of each helper's record budget left unallocated (usable_bank_bytes).
    std::uint64_t helper_margin_bytes = std::uint64_t{kDefaultExpertHelperMarginMib} << 20;
    std::optional<ExpertPairAssignment> qualification_assignment;
    // Experimental: mirror helper records in wholly unreserved KV extents.
    bool expert_flex_mirrors       = false;
    MirrorDispatch mirror_dispatch = MirrorDispatch::UseCopies;
    // Pair residency uses a three-device timing policy; interim layouts adapt the host tail.
    runtime::expert_offload::ExpertResidencyMode expert_residency =
        runtime::expert_offload::ExpertResidencyMode::Static;
    runtime::expert_offload::ExpertMovementParams expert_movement = expert_movement_defaults();
    // Copies each DSpark round's selector laws to host memory (SpeculativeRound::proposal_q), for
    // the speculation log.
    bool proposal_telemetry = false;
    // --expert-route-profile: the stem beside which the Program reserves its per-start snapshot
    // directory (runtime::expert_offload::reserve_expert_route_profile); empty for none.
    std::filesystem::path expert_route_profile;
};

// A lane: one request's slot, in [0, lanes).
using Lane = std::int32_t;

// U32 words of one lane's eligibility bitset (bit v % 32 of word v / 32 marks token v eligible).
inline constexpr std::int32_t kAllowedTokenWords = (kVocab + 31) / 32;

// Ranked alternatives a sampled token reports when LaneSampling::top_logprobs is set.
inline constexpr std::int32_t kTopLogprobs = ops::kMaximumTopLogprobs;

/**
 * A lane's sampling of the tokens prefill_step and decode produce, applied by ops::sample over the
 * whole vocabulary with the Program's per-lane token counts (penalties count the tokens the lane
 * sampled at positive temperature since open_lane). temperature <= 0 is greedy (lowest id on
 * ties).
 */
struct LaneSampling {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    bool p_less             = false;
    std::uint64_t seed      = 0;
    // Tokens never sampled (at most ops::SamplingConfig::kMaximumSuppressedTokens).
    std::vector<std::int32_t> suppressed_tokens;
    // Cycle-exit continuation excluded from the typical set, or -1.
    std::int32_t typical_exclude = -1;
    // Whether the sampled token reports its log probability and kTopLogprobs alternatives.
    bool top_logprobs = false;
};

/** A sampled token; the log probabilities are of the unmodified distribution (temperature 1, no
 *  truncation or mask) and are filled only when the lane's sampling sets top_logprobs. */
struct SampledToken {
    std::int32_t token = -1;
    float logprob      = 0.0F;
    // The kTopLogprobs most probable ids, descending (lower id on ties), and their log
    // probabilities.
    std::array<std::int32_t, kTopLogprobs> top_ids{};
    std::array<float, kTopLogprobs> top_logprobs{};
};

/**
 * Eligibility bitsets of the tokens a prefill_step or decode samples, built on the host while
 * the sampling forward runs (MaskExchange). masked[i] marks row i (the decode row, or the single
 * prefill row 0) as restricted; `fill` writes its kAllowedTokenWords-word bitset, intersected
 * with the lane's suppressed tokens by the sampler, on CUDA's callback thread (no CUDA calls).
 * A row whose fill throws samples unrestricted and reports the exception in mask_errors(); its
 * token must not be published. Log probabilities stay those of the unmodified distribution.
 */
struct RoundMasks {
    std::span<const std::uint8_t> masked;
    MaskExchange::Fill fill;
};

/**
 * One speculative round's results in host memory, rows in the call's order, valid until the next
 * Program call. Row b licensed counts[b] = accepted[b] + 1 tokens: its accepted drafts and the
 * correction or bonus token, tokens[b width .. b width + counts[b]).
 */
struct SpeculativeRound {
    std::int32_t width = 0; // drafts K + 1
    // Host time through proposal readback, measured only with proposal telemetry.
    double draft_seconds = 0.0;
    // Each row's drafted extent: the requested one, clamped to a constrained row's usable columns.
    std::span<const std::int32_t> extents;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> counts;
    std::span<const std::int32_t> accepted;
    // [B][K][8]: the accept Op's proposal calibration of each drafted hop (-1 elsewhere).
    std::span<const float> calibration;
    // [B][K]: the drafter's confidence logits c_i.
    std::span<const float> confidence;
    // [B][K][16] with ProgramOptions::proposal_telemetry (empty otherwise): the probabilities of
    // each drafted hop's 16 selector candidates, the proposal law the drafter sampled from.
    std::span<const float> proposal_q;
    // When a row's sampling sets top_logprobs (empty when no row's does): [B][width] the log
    // probability of each licensed token under its verify column's unmodified distribution
    // (temperature 1, no truncation or mask), and [B][width][kTopLogprobs] the column's most
    // probable ids, descending (lower id on ties), and their log probabilities. Only the first
    // counts[b] slots of a reporting row are written; every other slot is unspecified.
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids;
    std::span<const float> top_logprobs;
};

/**
 * Per-column eligibility of a speculative round's constrained rows. masked[i] marks row i;
 * `fill(i, chain, words)` receives the row's verify tokens chain = [anchor, d_0 .. d_{K-1}] and
 * writes one kAllowedTokenWords-word bitset per column into words (column j: the eligibility of
 * the token after chain[1..j]), on the calling thread after drafting, and returns how many leading
 * columns are usable (1..K + 1; the row's extent is clamped to one less). A throw propagates
 * out of speculate() before the verify forward and leaves no round pending (an Engine failure: the
 * caller settles each row's root eligibility before the round).
 */
struct ChainMasks {
    std::span<const std::uint8_t> masked;
    std::function<std::int32_t(std::size_t row, std::span<const std::int32_t> chain,
                               std::span<std::uint32_t> words)>
        fill;
};

/** Result of one prefill_step: the prompt tokens it appended, and the first sampled token once the
 *  whole prompt is in. */
struct PrefillStep {
    std::int32_t consumed = 0;
    bool complete         = false;
    SampledToken next; // valid when complete
    PrefillPhaseTimings timings{};
};

/** Whether a prefill_step that passes the prompt's turn frontier takes the lane's turn checkpoint
 *  there (Capture), leaves the lane's existing checkpoint in place (KeepExisting; a lane without
 *  one captures), or takes none and leaves the lane's checkpoint unchanged (Skip). A
 * generation-recovery splice that rewinds its lane to the turn checkpoint of the prompt it retries
 * keeps it, since the client's next turn extends it and no later turn shares the splice's own last
 * position. A disposable turn (cache_write false) suppresses future-reuse captures and skips it; so
 * does a caller that never resumes a lane. */
enum class TurnCheckpoint : std::uint8_t { Capture, KeepExisting, Skip };

/**
 * Owns the request state of `lanes` lanes, the forward workspace and graphs, the Engram feeder and
 * the expert placement, all on `device` (its stream runs every forward). Construction validates
 * the options (std::invalid_argument), opens the Engram tier (std::runtime_error on a mismatch),
 * allocates the state and workspace, places the experts, and, in Graph execution, captures the
 * decode graphs. Zero- and one-helper placements spill to the pinned host tail; the static pair
 * planner requires every expert to fit in one of the three VRAM banks. The model
 * must outlive the Program. Calls come from one thread; every call returns with its device work
 * complete, except adaptive residency's record copies, which run on their own stream across calls.
 *
 * Every helper partial is validated where the primary joins it. A non-finite or implausibly large
 * value makes the call that ran the round throw runtime::ExpertHelperDataFault before it returns
 * a token or advances a lane's position, and every later round throws it again.
 *
 * With adaptive residency, decode and verification forwards count their routed-set lookups on the
 * device, and the boundary after every decode round, committed verification and prefill step
 * services the movement executor (runtime::expert_offload::ExpertMovement): it polls copies,
 * commits completed moves into the tables, starts copies and plans exchanges from the epochs of
 * counted rounds. Commits happen only there, so every forward reads one fixed residency. A
 * movement failure (a checksum, pre-state or helper copy fault) propagates out of the call that
 * serviced it and leaves the Program unusable.
 */
class Program {
public:
    // One step rechecks one part of about 7,700 on each card, so a whole pass over the banks takes
    // about 32 minutes. A round that starts during a step waits for one checksum kernel, 0.7 ms on
    // average and at most 1.3 ms: under load at most 0.3% of the time on average.
    static constexpr std::chrono::milliseconds kRecheckInterval{250};
    // Logits of one position: FP32 [129280] in host memory (the BF16 head output, widened), valid
    // during the call.
    using LogitsSink = std::function<void(std::int64_t position, std::span<const float> logits)>;
    // Route ids of the forward's columns: I32 [40][tokens][6] (layer, column, route slot) in host
    // memory for positions first .. first + tokens - 1, valid during the call.
    using RouteSink = std::function<void(std::int64_t first, std::int32_t tokens,
                                         std::span<const std::int32_t> ids)>;

    // How a tooling append writes its positions: prefill sub-chunks through the window staging
    // transaction, or one single-lane decode forward per token.
    enum class AppendRoute : std::uint8_t { Prefill, Decode };

    struct Append {
        AppendRoute route = AppendRoute::Prefill;
        // Logits of every appended position when true, of the last one otherwise.
        bool all_logits          = false;
        const LogitsSink* logits = nullptr;
        const RouteSink* routes  = nullptr;
    };

    struct Memory {
        std::size_t workspace_bytes       = 0;
        std::size_t state_slot_bytes      = 0;
        std::size_t state_pool_bytes      = 0;
        std::size_t lane_bytes            = 0; // per-lane token counts
        std::uint64_t expert_device_bytes = 0;
        std::uint64_t expert_host_bytes   = 0;
        std::uint64_t expert_helper_bytes = 0;
        std::int64_t engram_resident_rows = 0;
        // The helper memory, summed across the static banks when running a pair.
        std::optional<ExpertHelperMemorySummary> expert_helper;
    };

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);

    // Reports adaptive movement statistics and any enabled round timing to stderr.
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return options_.lanes; }

    // Inspect on the Program's host thread.
    [[nodiscard]] const GraphActivity& graph_activity() const noexcept { return graph_activity_; }

    // Host time of the last decode or verification round's Engram gathers, after that round.
    [[nodiscard]] std::chrono::nanoseconds decode_gather_time() const noexcept {
        return feeder_->decode_gather_time();
    }

    [[nodiscard]] const ProgramOptions& options() const noexcept { return options_; }

    // Tooling: switches later decode and verify forwards between graph replay (graphs not yet
    // captured are captured on first use) and the same enqueue issued eagerly.
    void set_decode_execution(DecodeExecution execution) noexcept {
        options_.execution = execution;
    }

    // Tooling: borrows the plain decode graph for inspection for the lifetime of this Program.
    // Throws if the width is invalid or its graph is not yet captured.
    [[nodiscard]] cudaGraph_t plain_decode_graph(std::int32_t columns) const;

    // Pages the pool holds, and those no open lane reserves.
    [[nodiscard]] std::int32_t kv_capacity_pages() const noexcept;
    [[nodiscard]] std::int32_t kv_free_pages() const noexcept;

    // std::invalid_argument for sampling parameters open_lane and set_sampling reject.
    static void validate_sampling(const LaneSampling& sampling);

    // Whether open_lane(reserve_tokens) would succeed now: a free lane and enough free pages.
    [[nodiscard]] bool can_admit(std::int64_t reserve_tokens) const noexcept;

    // Opens a free lane at position 0 with pages for reserve_tokens positions (1..max_context),
    // or nullopt when can_admit is false. Throws std::invalid_argument for invalid sampling.
    [[nodiscard]] std::optional<Lane> open_lane(std::int64_t reserve_tokens,
                                                const LaneSampling& sampling);

    // Releases the lane and its pages; valid at any point after open_lane.
    void close_lane(Lane lane);

    // ---- Retention: a lane's complete state at its position, kept for a later continuation ----
    //
    // A lane's continuation state is its fixed slot (the 40 sliding-window rings and the ratio-2
    // compressor pending pairs), the pages holding its positions, its DSpark rings (with DSpark)
    // and its host control (position and Engram history). Penalty counts and sampling belong to
    // a request and are reset when a continuation is reopened or forked.

    // The fewest tokens an append to a lane that already holds positions may carry: the
    // continuation must produce the logits of a new last position. The full forward needs one.
    [[nodiscard]] static constexpr std::int64_t minimum_held_append() noexcept { return 1; }

    // Keeps the open lane's state and returns its pages beyond its position, so its reservation
    // becomes its position and no forward can append to it until reopen_lane. std::logic_error
    // while a verify or speculative round is pending or the lane is mid-replay (prefill_step).
    void retain_lane(Lane lane);

    // Whether reopen_lane(lane, image, reserve_tokens, ...) would succeed now (false for a Live
    // continuation of a lane mid-replay).
    [[nodiscard]] bool can_reopen(Lane lane, SlotImage image,
                                  std::int64_t reserve_tokens) const noexcept;

    // Continues a retained (or any open) lane for a new request, at its position (image Live) or
    // rewound to its turn checkpoint (image Checkpoint: its slot, DSpark rings, Engram history and
    // position become the checkpoint's): sets its reservation to reserve_tokens (resume position
    // + minimum_held_append() .. max_context), returning the pages beyond it and mapping any it
    // lacks, zeroes its penalty counts and replaces its sampling; a Checkpoint rewind ends a
    // bounded replay in progress. Returns false, changing nothing, when the pages are not free.
    // Throws std::invalid_argument for a closed lane, a missing checkpoint, an invalid
    // reservation or sampling; std::logic_error for a Live continuation of a lane mid-replay.
    [[nodiscard]] bool reopen_lane(Lane lane, SlotImage image, std::int64_t reserve_tokens,
                                   const LaneSampling& sampling);

    // Opens a free lane holding an independent copy of open lane `source`'s continuation state,
    // at its position (image Live) or at its turn checkpoint (image Checkpoint), with
    // reserve_tokens positions (as reopen_lane) and fresh penalty counts; its own turn checkpoint
    // comes from its first prompt completed under TurnCheckpoint::Capture. nullopt when
    // can_admit(reserve_tokens) is false. The source is unchanged. Returns with the copies
    // complete. Throws std::invalid_argument as reopen_lane, or for a Checkpoint fork of a lane
    // without one; std::logic_error for a Live fork of a lane mid-replay.
    [[nodiscard]] std::optional<Lane> fork_lane(Lane source, SlotImage image,
                                                std::int64_t reserve_tokens,
                                                const LaneSampling& sampling);

    // ---- Turn checkpoint ------------------------------------------------------------------------
    //
    // The prefill_step that completes a prompt with turn frontier F (PreparedPrompt::turn_frontier)
    // ends an append there and, under TurnCheckpoint::Capture, snapshots the lane's fixed slot and
    // DSpark rings at F into the lane's checkpoint image (about 5.8 MB of device copies, 5.4 MB
    // without DSpark), with the Engram history there. The pages need no copy: the pool is
    // append-only, and rows at positions F and later stay invisible until a forward at those
    // positions rewrites them. So a later request whose prompt shares only the first F tokens (the
    // conversation with another message in place of the reply, a re-rendered generation header, a
    // turn whose reasoning was dropped, a regenerated reply) resumes there exactly, at the state a
    // prefill that ends at F leaves. Without a turn frontier the lane keeps the checkpoint it has.
    // The checkpoint lasts until the next completed prompt that captures, checkpoint_position or
    // the lane's close.

    // The lane's turn checkpoint position, if any.
    [[nodiscard]] std::optional<std::int64_t> checkpoint(Lane lane) const;

    // Makes the open lane's current state (slot, DSpark rings, position and Engram history) its
    // turn checkpoint, replacing the earlier one, with the same device copies; the pages need none.
    // A continued lane takes it before its prompt's first step, so retain_at_checkpoint can return
    // a cancelled prompt's lane to the state it resumed. std::invalid_argument for a closed lane or
    // one at position 0; std::logic_error while a verify or speculative round is pending or the
    // lane is mid-replay.
    void checkpoint_position(Lane lane);

    // Rewinds the open lane to its turn checkpoint (its slot, DSpark rings, Engram history and
    // position become the checkpoint's) and retains it there: as retain_lane, its reservation
    // becomes that position and its pages beyond it return to the pool. Rows the abandoned
    // positions wrote stay invisible until a forward rewrites them (the pool is append-only). The
    // checkpoint is a complete state, so a rewind of a lane mid-replay ends its replay.
    // std::invalid_argument for a closed lane or one without a checkpoint; std::logic_error while
    // a verify or speculative round is pending.
    void retain_at_checkpoint(Lane lane);

    // ---- Lane images in host memory (the host KV tiers) -----------------------------------
    //
    // A lane image is a lane's device state at one frontier, its slot and (with DSpark) its
    // rings, as host bytes, with the host control that resumes it. The pages travel separately
    // (kv_pool, kv_pages). A checkpoint image stays valid beside the frontier's pages because the
    // pool is append-only: the pages up to the checkpoint are unchanged.

    struct ImageControl {
        std::int64_t position = 0;
        // The Engram history at `position`: its last min(position, 3) tokens, oldest first.
        std::vector<std::int32_t> history;
    };

    // Bytes of one lane image: State::lane_slot_bytes(), then Dspark::lane_ring_bytes() with
    // DSpark.
    [[nodiscard]] std::size_t lane_image_bytes() const noexcept;
    // Enqueues on `stream` the copy of open lane `lane`'s image `image` (its live state or its
    // turn checkpoint) into `host` (lane_image_bytes() bytes) and returns that image's control.
    // The caller orders `stream` after the device stream's last write of the lane and keeps the
    // lane unchanged and `host` alive until the copy completes. std::invalid_argument for a
    // closed lane or an absent checkpoint; std::logic_error for the Live image of a lane
    // mid-replay.
    [[nodiscard]] ImageControl save_lane_image(Lane lane, SlotImage image, void* host,
                                               cudaStream_t stream) const;
    // Copies `host` (a save_lane_image image) over open lane `lane`'s live state and makes
    // `control` its position and Engram history (ending a bounded replay in progress); the
    // reservation must exceed the position by minimum_held_append(). Returns with the copy
    // complete. std::invalid_argument for a closed
    // lane, a position beyond the reservation or a history other than the position's last
    // min(position, 3) tokens.
    void load_lane_image(Lane lane, const void* host, const ImageControl& control);

    // The shared page pool, which the tiers copy pages through.
    [[nodiscard]] PagedKVPool& kv_pool() noexcept { return state_->pool(); }

    // An open lane's allocation in the pool; std::invalid_argument for a closed lane.
    [[nodiscard]] PagedKVAllocation& kv_pages(Lane lane);

    // Replaces the lane's sampling from its next sampled token on; std::invalid_argument for
    // invalid parameters.
    void set_sampling(Lane lane, const LaneSampling& sampling);

    // Positions the lane holds (prompt and output so far), and its reservation.
    [[nodiscard]] std::int64_t position(Lane lane) const;
    [[nodiscard]] std::int64_t reserved(Lane lane) const;

    /**
     * Appends the first tokens of `remaining` (the prompt tokens not yet appended, non-empty) to
     * the lane in prefill sub-chunks that start at the lane's position: at most the options'
     * prefill_step, ending early at `boundary` when given (1..remaining.size(), the tokens before a
     * state boundary such as a system-prefix frontier, which a sequence of steps passes again until
     * one ends there). When that completes the prompt, samples the first output token, under
     * `masks` (one row) when given.
     *
     * `turn_frontier`, when given (the tokens before the prompt's turn frontier, after any
     * boundary and at most kMaxTurnTail before the end), ends an append there too. The step that
     * reaches it takes, keeps or skips the turn checkpoint as `turn_checkpoint` says and then
     * completes the prompt with a second append of the tokens behind it, in addition to its
     * prefill_step. A request that resumes at the checkpoint repeats that second append.
     *
     * Throws std::invalid_argument, before any append, for a closed lane, a boundary or turn
     * frontier outside its range, a token outside the vocabulary or an append beyond the
     * reservation.
     *
     * PrefillMode::Full leaves the lane's state exact at the end of every step.
     *
     * PrefillMode::DecoderReplay runs a prompt append (the tokens up to the boundary, the turn
     * frontier or the prompt's end, which one sequence of steps appends to the lane) as decoder
     * bounded replay
     * ([TR] Section 3.2.2): the encoder (layers 0..19) and layer 20's compressed KV and index keys
     * over every token, the decoder (layers 20..39) only over the append's last 128 tokens, every
     * decoder window truncated at the first of them. A first append of at most 128 tokens runs
     * the full forward, which then equals the replay. Encoder state and global KV equal the full
     * forward's; the decoder rings, the DSpark rings (both filled from the tail) and the sampled
     * distribution are the approximation. The tail reads no decoder state older than itself, so
     * a replayed append of 128 tokens or more to a lane that holds positions gives the result a
     * replay of the lane's whole sequence would (decode then reads the tail's rings, as after
     * any prefill). A shorter append to a lane that holds positions runs the full forward as an
     * ordinary continuation of the lane's decoder rings, since the lane keeps no encoder output of
     * the held positions a replay of it would read. An append that ends at the boundary or the turn
     * frontier completes its replay there without sampling, so the lane's state is the complete
     * replayed state a later continuation (or a restored image of it) resumes. A step that leaves
     * a replayed append incomplete appends fewer than prefill_step tokens when needed so that
     * the completing step holds the whole tail, and leaves the lane mid-replay: its decoder state
     * lags its position, so until the completing step every other operation that reads or copies
     * its live state throws std::logic_error (decode, verify, speculate, append, retain_lane,
     * checkpoint_position, and a Live reopen_lane, fork_lane or save_lane_image), as does a
     * completing step shorter than the tail. retain_at_checkpoint, a Checkpoint reopen_lane,
     * load_lane_image and close_lane replace the lane's live state and end the replay.
     */
    enum class PrefillCompletion { Accept, Revocable };
    [[nodiscard]] PrefillStep
    prefill_step(Lane lane, std::span<const std::int32_t> remaining, TurnCheckpoint turn_checkpoint,
                 const RoundMasks* masks                   = nullptr,
                 std::optional<std::int32_t> boundary      = std::nullopt,
                 PrefillCompletion completion              = PrefillCompletion::Accept,
                 std::optional<std::int32_t> turn_frontier = std::nullopt);

    // Revocable completion must be accepted, rewound or closed before another forward of the
    // lane. Acceptance promotes the staged turn checkpoint without resolving the sample
    // and returns the deferred device settlement in seconds (zero without a replacement).
    double accept_prefill(Lane lane);

    /**
     * One decode round: lanes[i] (distinct, open, below its reservation) appends tokens[i], and
     * next[i] receives the token sampled from the resulting distribution, under `masks` (one
     * row per lane) when given. 1 <= lanes.size() <= lanes(); one forward of lanes.size()
     * columns (a graph replay in Graph execution). A round with masked rows replays its batch's
     * grammar graph, which also forks the mask exchange; other rounds replay the plain graph.
     * Both are captured at construction in Graph execution.
     */
    void decode(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                std::span<SampledToken> next, const RoundMasks* masks = nullptr);

    // After a prefill_step or decode given masks: each row's mask error, or nullptr.
    [[nodiscard]] std::span<const std::exception_ptr> mask_errors() const noexcept {
        return mask_exchange_->errors();
    }

    /**
     * One verify forward: lane lanes[b] appends the `width` columns tokens[b width .. (b + 1)
     * width) at its next positions (1 <= width <= max_verify_width, every lane distinct, open,
     * with room for width positions). Leaves the logits of every column in the head buffer
     * (copy_logits) and commits nothing: the lanes' positions, Engram histories and compressor
     * pending pairs stay as they were until commit_verify(), which must follow before any other
     * forward or close_lane (std::logic_error otherwise). Verify samples nothing, so its tokens
     * do not enter the penalty counts.
     */
    void verify(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                std::int32_t width);

    // Commits the first accepted[b] columns (1..width) of lane b of the last verify() and, with
    // DSpark, projects their features into the drafter's rings.
    void commit_verify(std::span<const std::int32_t> accepted);

    [[nodiscard]] bool dspark() const noexcept { return dspark_ != nullptr; }

    // The Engram tier file's content identity (EngramFeeder::content_identity).
    [[nodiscard]] EngramStats engram_stats() const noexcept;

    // Each expert helper's rounds with damaged partials, hot first; empty without helpers. Callable
    // from any thread.
    [[nodiscard]] std::vector<ExpertHelperFaultStats> expert_helper_faults() const;
    // Whether damaged helper data poisoned execution. The state of the faulted round is damaged,
    // and nothing distinguishes a card's earlier finite but wrong results from good ones.
    [[nodiscard]] bool helper_data_faulted() const noexcept;

    [[nodiscard]] const std::string& engram_identity() const noexcept {
        return feeder_->content_identity();
    }

    /**
     * One DSpark chain round (options().dspark): row b (lane lanes[b], distinct and open, whose
     * last sampled token anchors[b] is not yet appended) drafts K = max(extents) hops from its
     * rings at its position P_b; the verify forward appends [anchors[b], drafts] at P_b ..
     * P_b + extents[b] (later columns are padding); speculative_accept_greedy_drafts licenses a
     * prefix by block verification of the recorded proposal law under the row's sampling (greedy
     * rows: longest argmax match), drawing the p-less rows' drafts at draft_temperatures[b]
     * (ignored otherwise). With `masks`, each constrained row's verify columns and acceptance
     * follow its per-column eligibility (ChainMasks). 1 <= K <= 5, 0 <= extents[b] <= K, P_b +
     * extents[b] + 1 <= reserved. The accept Op counts the licensed tokens of sampled rows in their
     * penalty counts. Commits nothing: resolve_speculation() must follow before any other forward
     * or close_lane.
     */
    [[nodiscard]] SpeculativeRound speculate(std::span<const Lane> lanes,
                                             std::span<const std::int32_t> anchors,
                                             std::span<const std::int32_t> extents,
                                             std::span<const float> draft_temperatures,
                                             const ChainMasks* masks = nullptr);


    /**
     * Resolves the last speculate(): row b published `published[b]` (0..counts[b]) of its licensed
     * tokens. Its first max(published[b], 1) verify columns are committed (the anchor and the
     * published drafts; the last published token is the lane's next input), and penalty counts of
     * licensed tokens beyond the published prefix are undone. A row published 0 commits only its
     * anchor and ends its request: the lane must be closed or retained (retain_lane).
     */
    void resolve_speculation(std::span<const std::int32_t> published);

    // Copies the first `columns` logits columns of the last head call (a decode round's lanes, a
    // verify's columns lane-major, a prefill's sampled or last head chunk) into `out` (FP32
    // [129280, columns]); `columns` at most that call's. Tooling.
    void copy_logits(std::int32_t columns, std::span<float> out);

    // Tooling: copy the last forward's router IDs in [route, column, layer] order. `columns`
    // must be that forward's column count, and `out` must have room for all IDs. Throws for
    // invalid extents or transfer failure.
    void copy_route_ids(std::int32_t columns, std::span<std::int32_t> out);

    // Teacher-forced log p(tokens[i] | tokens[0..i)) for i >= 1 (result[i - 1]), computed by the
    // full forward (in either prefill mode: every position's logits need every layer) on a free
    // lane that is closed again; std::runtime_error when no lane or pages are free.
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens);

    /**
     * Tooling: appends `tokens` to an open lane through `append.route` (teacher-forced decode
     * rounds of one column, or full-forward prefill sub-chunks in either prefill mode; std::
     * logic_error for a lane mid-replay, see prefill_step). Each forward's logits (all positions or
     * the last of the append) and route ids go to the sinks before the next forward starts. Throws
     * std::invalid_argument for a closed lane, an empty append, a token outside the vocabulary,
     * or an append beyond the reservation.
     */
    void append(Lane lane, std::span<const std::int32_t> tokens, const Append& append);

    [[nodiscard]] Memory memory() const noexcept;

    [[nodiscard]] const ExpertPlacement& experts() const noexcept { return *experts_; }

    // Adaptive residency's executor (null with static residency or without
    // NINFER_ENABLE_HIP_EXPERT_HELPER). Tooling may queue exchanges (ExpertMovement::request) and
    // read its statistics.
    [[nodiscard]] runtime::expert_offload::ExpertMovement* expert_movement() noexcept;

    // Qualification only: the expert helper set (null without a helper or without
    // NINFER_ENABLE_HIP_EXPERT_HELPER), through which the helper real tests inject round and x4
    // copy faults.
    [[nodiscard]] runtime::expert_offload::ExpertHelperSet* expert_helpers() noexcept;

    // Tooling: while held, boundaries do not service movement, so no move commits and the
    // residency stays fixed (copies already queued still run); counted rounds still count.
    void hold_expert_movement(bool hold) noexcept { movement_held_ = hold; }

    [[nodiscard]] std::uint64_t flex_slices_submitted() const noexcept;

    // Tooling: services movement until no exchange, fence or snapshot is outstanding (std::logic_
    // error while a verify or speculative round is pending or with static residency).
    void settle_expert_movement();

    // Poll at a settled idle boundary. True while queued copies or exchanges need more polls.
    // Throws on a failed move; the Engine poisons execution rather than retrying it.
    [[nodiscard]] bool poll_idle_expert_movement();

    // At a settled boundary, idle or between rounds: takes one step of the helpers' resident
    // recheck (ExpertHelperSet::recheck_records) when kRecheckInterval has passed since the last,
    // and returns the time until the next; nullopt when no helper bank can be rechecked. A damaged
    // record throws runtime::ExpertHelperDataFault and poisons execution.
    [[nodiscard]] std::optional<std::chrono::milliseconds> recheck_experts();

    [[nodiscard]] bool has_primary_flex() const noexcept {
        return experts_->primary_mirrors() != nullptr;
    }

    [[nodiscard]] bool has_decode_expert_refill() const noexcept {
        return has_primary_flex() || !experts_->pair_records().empty();
    }

    // Called only after a settled decode/verify round, with no pending or interrupted prefill.
    // Direct parity drivers can hold the startup membership by not servicing live refill.
    void poll_decode_expert_refill();
    // Qualification: exact table and payload validation at a settled boundary, returns copies.
    [[nodiscard]] std::size_t verify_primary_flex() const;

    // Qualification, at a settled boundary with movement idle (settle_expert_movement): checks
    // that the 5090's record table and local bitsets and the helper's bank table equal the
    // directory, and that every record's bytes at its location (and, for a bank record, as a
    // helper kernel reads them) match its startup checksum. Returns the records checked; throws
    // ExpertMoveError on a mismatch.
    std::int32_t verify_expert_residency();

private:
    struct LaneControl {
        bool open             = false;
        std::int64_t position = 0;
        std::int64_t reserved = 0;
        LaneSampling sampling;
        // The last three tokens (the Engram n-gram history), oldest first.
        std::vector<std::int32_t> history;
        // The turn checkpoint's position and its Engram history.
        std::optional<std::int64_t> checkpoint;
        std::vector<std::int32_t> checkpoint_history;
        // Mid bounded-replay append: the encoder has appended positions whose decoder tail has not
        // run yet, so the live decoder state lags the position and no forward but the append's
        // next prefill_step may read the lane.
        bool replay_pending    = false;
        bool prefill_revocable = false;
        // The turn checkpoint an unaccepted prompt took. If there is no published checkpoint, its
        // device image is already in place; otherwise only the pending pairs are staged.
        std::optional<ImageControl> staged_checkpoint;
    };

    struct GraphVersion {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };

    // The durable-only graph omits the layer partitions. Its workspace and addresses are shared
    // with the mirrored graph, and it is captured lazily if all mirrors are reclaimed.
    using Graph = std::array<GraphVersion, 2>;
    [[nodiscard]] GraphVersion& graph_version(Graph& graph) const noexcept;

    // The graphs of one GraphShape, resident and evicted together: a DSpark round runs `draft`
    // and then `forward`; a verify runs only `forward`.
    struct ShapeGraphs {
        GraphVersion draft;
        GraphVersion forward;
        bool evicted = false;
        // Set for the Program's lifetime when device memory could not hold the shape's graphs even
        // with every other shape evicted: its rounds run eagerly.
        bool eager = false;
    };

    // std::logic_error while a verify awaits commit_verify().
    void require_no_pending_verify() const;
    // The lane's control after checking that it is open; std::invalid_argument otherwise.
    [[nodiscard]] LaneControl& open_control(Lane lane);
    // Enqueues the zeroing of the lane's penalty counts on the device stream.
    // Reservation growth retires crossed flex loans before mapping. Trims and release return
    // whole extents; their refill writes follow the last KV accesses on either stream.
    [[nodiscard]] bool reserve_pages(Lane lane, std::int64_t positions);
    void lend_flex_extents();
    void reset_token_counts(Lane lane);
    // The position a continuation of the lane resumes at: its position (Live) or its turn
    // checkpoint (Checkpoint); nullopt for a closed lane or an absent checkpoint.
    [[nodiscard]] static std::optional<std::int64_t> resume_position(const LaneControl& l,
                                                                     SlotImage image) noexcept;
    // std::logic_error when the lane is mid bounded-replay append, whose live state lags its
    // position.
    static void require_live_state(const LaneControl& l);
    // open_control for an operation that reads or copies the lane's live state (a forward, a
    // retention, a Live continuation or image): also std::logic_error while the lane is mid-replay.
    [[nodiscard]] LaneControl& live_control(Lane lane);
    [[nodiscard]] ops::SamplingConfig sampling_config(Lane lane) const;
    // Decode and verify: hashes `segments` and uploads the inputs of their `t` columns; the
    // forward's transfer branch (enqueue_engram) gathers and uploads the Engram rows.
    void upload_columns(std::span<const EngramFeeder::Segment> segments, std::int32_t t);
    // Uploads the `t` columns of pinned input words filled by the caller.
    void upload_inputs(std::int32_t t);
    [[nodiscard]] EngramFeeder::Ready enqueue_engram(std::int32_t t, cudaStream_t s);
    // Uploads the configurations of the next sampling call's rows (the lanes, in row order), row
    // i restricted to the mask exchange's row i where masked[i] is set (masked empty: none), and
    // returns whether any row reports log probabilities.
    bool upload_sampling(std::span<const Lane> rows, std::span<const std::uint8_t> masked);
    // Copies the sampling outputs of `count` rows to host memory and synchronizes.
    void read_sampled(std::span<const Lane> rows, bool logprobs, std::span<SampledToken> out);
    // Binds the exchange to `masks` for a round of `rows` rows; false when no row is masked.
    [[nodiscard]] bool bind_masks(const RoundMasks* masks, std::size_t rows);
    // The decode forward of b columns with the mask exchange forked at its start and joined
    // before sampling: the body of the grammar graphs.
    void enqueue_grammar_decode(std::int32_t b, cudaStream_t s);
    // The current round's shape in graph_residency_, made most recently used. A shape without
    // graphs starts a build, which may evict another shape; finish_shape ends it once prepare has
    // run for each graph of the shape.
    [[nodiscard]] GraphShape begin_shape(GraphFamily family, std::int32_t batch,
                                         std::int32_t width);
    void finish_shape(const GraphShape& shape);
    // Captures, instantiates and uploads `version` unless it is ready, and returns how `launch`
    // must issue it. A caller prepares before a helper round begins, outside its layer deadlines.
    // `shape` is the version's cached shape, null for the permanent decode and grammar graphs.
    // When device memory runs out, the least recently used other shapes are evicted one at a time;
    // if none is left, a cached shape falls back to eager execution and a permanent graph throws.
    [[nodiscard]] DecodeExecution prepare(GraphVersion& version,
                                          const std::function<void()>& enqueue,
                                          const GraphShape* shape = nullptr);
    void launch(GraphVersion& version, DecodeExecution execution,
                const std::function<void()>& enqueue);
    // Instantiates and uploads the captured definition; false if device memory ran out with no
    // shape other than `shape` left to evict.
    [[nodiscard]] bool instantiate(GraphVersion& version, const GraphShape* shape);
    // Destroys the graphs of a shape that graph_residency_ gave up. Every earlier round has
    // settled, so none of them is in flight.
    void evict(const std::optional<GraphShape>& shape) noexcept;
    // Runs `forward`, the enqueue of one decode or verification forward of rows x width columns,
    // inside the helper's round (begin_round, then finish_round, which joins the stream); without
    // a helper it only enqueues. run_prefill_round does the same for the banks' independent
    // requests of one sub-chunk. On failure the set's rounds are cancelled and drained
    // before the exception propagates, so no result of the round is used.
    // `execution` is how `forward` issues its work.
    void run_round(std::int32_t rows, std::int32_t width, DecodeExecution execution,
                   const std::function<void()>& forward);
    void pause_prefill_copies();
    void run_prefill_round(LayerSpan span, const std::function<void()>& forward);
    [[nodiscard]] std::optional<ExpertHelperMemorySummary> helper_memory() const noexcept;
    // The SpecBuffers views of spec_device_ for `rows` rows of width `width`.
    struct SpecViews;
    [[nodiscard]] SpecViews spec_views(std::int32_t rows, std::int32_t width) const;
    // With DSpark, ring maintenance of the columns whose features the last layers() call of
    // `tokens` columns captured (forward columns feature_first(tokens) .. tokens - 1) at
    // `positions` (device I32 over those columns; -1 skips a column). A no-op without DSpark.
    void project_features(std::int32_t tokens, const Tensor& positions);
    // Fills and uploads the inputs of a Stage forward of `tokens` at the lane's position (token
    // ids, positions, lanes and Engram rows) and its commit column, the last one (the frontier the
    // sub-chunk leaves). The Engram rows arrive while the forward runs, at the returned events;
    // settle_prefill_rows() follows.
    [[nodiscard]] EngramFeeder::Ready stage_inputs(Lane lane, std::span<const std::int32_t> tokens);
    // Starts gathering the Engram rows of `next`, the sub-chunk after `tokens` in the same step
    // (empty: none), once the forward of `tokens` is enqueued. Skipped when `tokens` is shorter
    // than the history the hash reads; the next sub-chunk then gathers its own rows.
    void read_engram_ahead(std::span<const std::int32_t> tokens,
                           std::span<const std::int32_t> next);
    // Propagates a failed row gather of the sub-chunk whose forward has finished, before its lane
    // advances: the lane's live state is then invalid, as after any failed forward.
    void settle_prefill_rows();
    // Takes the lane's current state as the turn checkpoint that accept_prefill publishes (see
    // prefill_step). With no old checkpoint this enqueues the whole image. Otherwise it stages the
    // pending pairs and defers the rings, and so the old checkpoint's end, until acceptance.
    void stage_turn_checkpoint(Lane lane);
    void copy_turn_checkpoint_rings(Lane lane);
    // Whether an append with `end` tokens left runs as decoder bounded replay.
    [[nodiscard]] bool replays(const LaneControl& l, std::size_t end) const noexcept;
    // The tokens one step takes of an append with `end` tokens left. std::logic_error for a lane
    // mid-replay without its whole decoder tail left.
    [[nodiscard]] std::size_t append_step_tokens(const LaneControl& l, std::size_t end) const;
    // Runs the append_step_tokens `tokens` of an append with `end` tokens left, sampling after
    // the last one when `sample` is set. `next` is what the same step appends afterwards (empty:
    // nothing), whose first sub-chunk's Engram rows are read ahead; only an append that does not
    // sample may have one, because sampling checks the feeder's first slot.
    void prefill_append(Lane lane, std::span<const std::int32_t> tokens,
                        std::span<const std::int32_t> next, std::size_t end, SampledToken* sample,
                        const RoundMasks* masks);
    // Samples the lane's next token from forward column `column` of the last Stage forward's head
    // input (the mask exchange's row 0 when `masks_ready` is set), into `out`.
    void sample_prefill(Lane lane, std::int32_t column, bool masked, cudaEvent_t masks_ready,
                        SampledToken& out);
    // One full-forward prefill of `tokens` (at most prefill_chunk) of one lane, its routes and
    // all-position logits to the sinks; samples the next token when `sample` is set.
    void prefill_forward(Lane lane, std::span<const std::int32_t> tokens,
                         std::span<const std::int32_t> next, const Append& append, bool last_logits,
                         SampledToken* sample, const RoundMasks* masks = nullptr);
    // Decoder bounded replay: the encoder forward of `tokens` (at most prefill_chunk) of one lane,
    // keeping `keep` for the decoder tail; and the decoder forward of the last 128 positions, which
    // always projects DSpark features and samples the next token only when `sample` is set.
    void replay_encoder_forward(Lane lane, std::span<const std::int32_t> tokens,
                                std::span<const std::int32_t> next, const ReplayKeep& keep);
    void replay_decoder_forward(Lane lane, SampledToken* sample, const RoundMasks* masks);
    void advance(LaneControl& control, std::span<const std::int32_t> tokens);
    void emit_routes(std::int64_t first, std::int32_t t, const RouteSink& sink);
    void emit_logits(std::int64_t first, std::int32_t count, const LogitsSink& sink);
    // The settled boundary after a call's forwards: with adaptive residency, notes a counted
    // decode or verification round and services movement unless held, logging each completed
    // epoch to stderr.
    bool service_expert_movement(bool counted_round);
    // The settled boundary after a decode or committed verification round: counts the round for
    // the route profile, writes a snapshot when one is due, and services movement.
    void finish_counted_round();
    // With a route profile, publishes a cumulative snapshot: always when `force`, otherwise when
    // five minutes have passed since the last one. Requires a settled boundary.
    void write_route_profile(bool force);
    // Reads the lifetime route counts and attributes the lookups added since the last call to
    // where each record lives now, adding those of host-tail records to the profile's misses.
    // Runs at every snapshot and, with adaptive residency, at every completed movement epoch, so a
    // record that moves is attributed by its location when the epoch is serviced, after the
    // commits made by then; only the lookups around a move are misattributed. Requires a settled
    // boundary.
    [[nodiscard]] std::vector<std::int64_t> attribute_route_misses();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    [[nodiscard]] bool service_copy_refill(FlexRefillPhase phase);
#endif

    const LoadedModel& model_;
    ProgramOptions options_;
    const std::optional<ExpertHelperRoleAssignment> helper_roles_;
    DeviceContext& device_;
    std::unique_ptr<EngramFeeder> feeder_;
    // Sized for the configured lanes. The feeder consumes the active spans synchronously.
    std::vector<EngramFeeder::Segment> engram_segments_;
    std::unique_ptr<State> state_;
    // The placement owns the host pool, which the helper set registers with adaptive residency,
    // so it is declared first and destroyed after the set. The expert helper is constructed
    // before the placement (its panels take 5090 memory before the expert budget is measured)
    // and outlives the Forward and the graphs, which use its mailbox.
    std::unique_ptr<ExpertPlacement> experts_;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    std::unique_ptr<runtime::expert_offload::ExpertHelperSet> helpers_;
    StallHistogram helper_joins_;
    std::chrono::steady_clock::time_point next_recheck_;
    // Drained before teardown can release the shared staging or the destination KV pool.
    std::unique_ptr<PrimaryFlexCopy> flex_copy_;
    std::unique_ptr<PairExpertCopy> pair_copy_;
    std::uint64_t flex_rounds_ = 0, flex_snapshot_round_ = 0, next_copy_issue_round_ = 0;
    // Owns optional stamps borrowed by Forward and captured by the graphs.
    std::unique_ptr<DecodeRoundTiming> round_timing_;
#endif
    // Adaptive residency, primary flex or a route profile: lifetime decode/verification lookups
    // I64 [192, 40].
    DeviceBuffer route_counts_;
    // The route profile's per-start snapshot directory (empty: off), its next snapshot's
    // sequence, the decode and verification rounds counted since construction, and the times of
    // the Program's start and of its last snapshot.
    std::filesystem::path route_profile_directory_;
    std::uint64_t route_profile_sequence_ = 0;
    std::uint64_t route_profile_rounds_   = 0;
    std::chrono::steady_clock::time_point route_profile_started_;
    std::chrono::steady_clock::time_point route_profile_written_;
    // The lookups attributed so far, I64 [192, 40] on the host, and the misses and their record
    // bytes among them.
    std::vector<std::int64_t> route_profile_attributed_;
    std::uint64_t route_profile_misses_     = 0;
    std::uint64_t route_profile_miss_bytes_ = 0;
    std::unique_ptr<Forward> forward_;
    // Per-lane penalty counts, I32 [129280, lanes].
    DeviceBuffer token_counts_;
    // Pinned inputs (token ids, positions and lanes I32 [3, T]; commit columns), sampling
    // configurations and logprob row flags, the sampled block and widened logits.
    PinnedHostBuffer inputs_;
    PinnedHostBuffer configs_;
    PinnedHostBuffer sampled_;
    PinnedHostBuffer logits_;
    PinnedHostBuffer routes_;
    std::vector<LaneControl> lanes_;
    // Eligibility bitsets of up to `lanes` rows per sampling call, on the device's host stream.
    std::unique_ptr<MaskExchange> mask_exchange_;
    // Decode graphs per batch 1 .. lanes: plain, and with the mask exchange.
    std::vector<Graph> decode_graphs_;
    std::vector<Graph> grammar_graphs_;
    // The lazily captured graphs, resident as graph_residency_ decides. Entries outlive eviction.
    std::map<GraphShape, ShapeGraphs> shape_graphs_;
    GraphResidency graph_residency_;
    // DSpark: the drafter.
    std::unique_ptr<Dspark> dspark_;
    GraphActivity graph_activity_;
    // Round buffers use SpecLayout and SpecViews. The pinned staging holds the pending round's
    // extents and licensed counts until resolve_speculation() consumes them.
    DeviceBuffer spec_device_;
    DeviceBuffer accept_workspace_;
    PinnedHostBuffer spec_host_;
    // The constrained verify columns' bitsets, sized for the configured lanes at maximum
    // speculative width, and their pinned staging.
    DeviceBuffer spec_masks_;
    std::unique_ptr<PinnedHostBuffer> spec_mask_host_;
    bool spec_pending_ = false;
    // The last verify's lanes, width and tokens, until commit_verify().
    std::vector<Lane> verify_lanes_;
    std::vector<std::int32_t> verify_tokens_;
    std::int32_t verify_width_ = 0;
    // Logits columns the last head call left (copy_logits).
    std::int32_t last_head_columns_ = 0;
    PrefillPhaseTimings prefill_timings_{};
    // Adaptive residency's executor, destroyed first: its device drains the movement copies and
    // the helper's x4 copies before the Forward, the helper set and the placement go. The epochs
    // it has logged, and whether tooling holds it.
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    std::unique_ptr<runtime::expert_offload::ExpertMovement> movement_;
    std::int64_t movement_epochs_logged_ = 0;
#endif
    bool movement_held_ = false;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
