#pragma once

// The DeepSeek-V4.1-Flash lane Program (plans/deepseek-v4.1-flash.md Sections 4.1 to 4.4 and 7.4):
// 1..16 lanes over one paged KV pool, the Forward with its decode and verify CUDA Graphs, on-device
// sampling, the Engram feeder and the static RTX 5090 plus pinned host tail expert placement.
// Prefill is the full 40-layer forward of one lane in sub-chunks; decode appends one token to each
// lane of a compact batch per forward; verify appends W columns to each lane of a batch.

#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/dspark.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"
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
class ExpertMovement;
}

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
    // Columns one prefill head call produces (1..prefill_chunk): 1 serves the last position of
    // every prompt; more let all-logits appends and score() return many positions per call.
    std::int32_t head_columns = 1;
    // Columns per lane of one verify forward (1..128); verify graphs are captured per (batch,
    // width) on first use.
    std::int32_t max_verify_width = 1;
    DecodeExecution execution     = DecodeExecution::Graph;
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
    // Experimental: mirror helper records in wholly unreserved KV extents.
    bool expert_flex_mirrors       = false;
    MirrorDispatch mirror_dispatch = MirrorDispatch::UseCopies;
    // Pair residency uses a three-device timing policy; interim layouts adapt the host tail.
    runtime::expert_offload::ExpertResidencyMode expert_residency =
        runtime::expert_offload::ExpertResidencyMode::Static;
    runtime::expert_offload::ExpertMovementParams expert_movement = expert_movement_defaults();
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
    // Each row's drafted extent: the requested one, clamped to a constrained row's usable columns.
    std::span<const std::int32_t> extents;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> counts;
    std::span<const std::int32_t> accepted;
    // [B][K][8]: the accept Op's proposal calibration of each drafted hop (-1 elsewhere).
    std::span<const float> calibration;
    // [B][K]: the drafter's confidence logits c_i.
    std::span<const float> confidence;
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
};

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
    // Prompt tokens one prefill_step appends at most: the unit at which the Engine may run other
    // lanes' decode rounds between two steps of a long prompt.
    static constexpr std::int32_t kSuperChunkTokens = 16384;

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

    // Replaces the lane's sampling from its next sampled token on; std::invalid_argument for
    // invalid parameters.
    void set_sampling(Lane lane, const LaneSampling& sampling);

    // Positions the lane holds (prompt and output so far), and its reservation.
    [[nodiscard]] std::int64_t position(Lane lane) const;
    [[nodiscard]] std::int64_t reserved(Lane lane) const;

    /**
     * Appends the first min(remaining.size(), kSuperChunkTokens) tokens of `remaining` (the
     * prompt tokens not yet appended, non-empty) to the lane in prefill sub-chunks; when that
     * completes the prompt, samples the first output token, under `masks` (one row) when given.
     * Throws std::invalid_argument for a closed lane, a token outside the vocabulary or an append
     * beyond the reservation.
     */
    [[nodiscard]] PrefillStep prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                           const RoundMasks* masks = nullptr);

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
     * licensed tokens beyond the published prefix are undone. A row published 0 must be closed.
     */
    void resolve_speculation(std::span<const std::int32_t> published);

    // Copies the first `columns` logits columns of the last head call (a decode round's lanes, a
    // verify's columns lane-major, a prefill's sampled or last head chunk) into `out` (FP32
    // [129280, columns]); `columns` at most that call's. Tooling.
    void copy_logits(std::int32_t columns, std::span<float> out);

    // Teacher-forced log p(tokens[i] | tokens[0..i)) for i >= 1 (result[i - 1]), computed on a
    // free lane that is closed again; std::runtime_error when no lane or pages are free.
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens);

    /**
     * Tooling: appends `tokens` to an open lane through `append.route` (teacher-forced decode
     * rounds of one column, or prefill sub-chunks). Each forward's logits (all positions or the
     * last of the append) and route ids go to the sinks before the next forward starts. Throws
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
    };

    struct GraphVersion {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        // graph_clock_ at the version's latest prepare or launch: the eviction order.
        std::uint64_t last_use = 0;
    };

    // The durable-only graph omits the layer partitions. Its workspace and addresses are shared
    // with the mirrored graph, and it is captured lazily if all mirrors are reclaimed.
    using Graph = std::array<GraphVersion, 2>;
    [[nodiscard]] GraphVersion& graph_version(Graph& graph) const noexcept;

    // std::logic_error while a verify awaits commit_verify().
    void require_no_pending_verify() const;
    // The lane's control after checking that it is open; std::invalid_argument otherwise.
    [[nodiscard]] LaneControl& open_control(Lane lane);
    [[nodiscard]] ops::SamplingConfig sampling_config(Lane lane) const;
    // Hashes `segments` and uploads the `t` columns of pinned input words filled by the caller.
    // Stage also gathers and uploads the Engram rows; Append leaves that work to the forward's
    // transfer branch.
    void upload_columns(std::span<const EngramFeeder::Segment> segments, std::int32_t t,
                        WindowWrite window);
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
    // Runs `enqueue` as the graph `graph` (captured on first use) or eagerly; prepare does only
    // the first-use capture (nothing in Eager execution), so a caller can capture before a
    // helper round begins.
    void prepare(Graph& graph, const std::function<void()>& enqueue);
    void run(Graph& graph, const std::function<void()>& enqueue);
    // Instantiates and uploads `version`'s captured definition within the device reserve: the
    // speculative graph caches (verify, draft and round graphs per shape) are bounded by
    // memory, not by count. When instantiation or upload runs out of device memory, or leaves
    // less than kGraphFreeFloorBytes free, the least recently used speculative executable other
    // than `version` is destroyed (its definition is recaptured on its next use) and the step
    // retried. Throws the CudaGraphError when no executable is left to evict.
    void instantiate_within_reserve(GraphVersion& version);
    // Destroys the least recently used ready speculative executable other than `keep`; false
    // when there is none. A destroyed executable that is still in flight is released by CUDA on
    // completion.
    [[nodiscard]] bool evict_speculative_graph(const GraphVersion& keep) noexcept;
    // Runs `forward`, the enqueue of one decode or verification forward of rows x width columns,
    // inside the helper's round (begin_round, then finish_round, which joins the stream); without
    // a helper it only enqueues. run_prefill_round does the same for the banks' independent
    // requests of one sub-chunk. On failure the set's rounds are cancelled and drained
    // before the exception propagates, so no result of the round is used.
    void run_round(std::int32_t rows, std::int32_t width, const std::function<void()>& forward);
    void run_prefill_round(const std::function<void()>& forward);
    [[nodiscard]] std::optional<ExpertHelperMemorySummary> helper_memory() const noexcept;
    // The SpecBuffers views of spec_device_ for `rows` rows of width `width`.
    struct SpecViews;
    [[nodiscard]] SpecViews spec_views(std::int32_t rows, std::int32_t width) const;
    // With DSpark, ring maintenance of the columns whose features the last layers() call of
    // `tokens` columns captured (forward columns feature_first(tokens) .. tokens - 1) at
    // `positions` (device I32 over those columns; -1 skips a column). A no-op without DSpark.
    void project_features(std::int32_t tokens, const Tensor& positions);
    // One prefill forward of `tokens` (at most prefill_chunk) of one lane, its routes and
    // all-position logits to the sinks; samples the next token when `sample` is set.
    void prefill_forward(Lane lane, std::span<const std::int32_t> tokens, const Append& append,
                         bool last_logits, SampledToken* sample, const RoundMasks* masks = nullptr);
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
    std::map<std::pair<std::int32_t, std::int32_t>, Graph> verify_graphs_;
    // DSpark: the drafter and the draft and speculative round graphs per (batch, K).
    std::unique_ptr<Dspark> dspark_;
    std::map<std::pair<std::int32_t, std::int32_t>, Graph> draft_graphs_;
    std::map<std::pair<std::int32_t, std::int32_t>, Graph> speculative_graphs_;
    // Increments at every graph prepare and launch (GraphVersion::last_use).
    std::uint64_t graph_clock_ = 0;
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
