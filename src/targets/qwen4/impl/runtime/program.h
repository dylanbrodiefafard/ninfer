#pragma once

// The Qwen4-family Program of 1..12 concurrent lanes: the n-gram table, lane state over one
// shared paged QSA pool, row feeder, expert cache and Forward over the leaf's LoadedModel
// (NINFER_QWEN4_LEAF_MODEL, leaf.h), sized from the device at construction.

#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/ngram_table.h"
#include "targets/qwen4/impl/runtime/expert_movement_policy.h"
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "targets/qwen4/impl/runtime/expert_movement.h"
#endif
#include "targets/qwen4/impl/runtime/expert_residency.h"
#include "targets/qwen4/impl/runtime/forward.h"
#include "targets/qwen4/impl/runtime/round_timing.h"
#include "targets/qwen4/impl/runtime/flex_demand.h"
#include "targets/qwen4/impl/runtime/kv_extents.h"
#include "targets/qwen4/impl/runtime/ple_feeder.h"
#include "targets/qwen4/impl/runtime/dflash.h"
#include "ninfer/types.h"
#include "targets/qwen4/impl/runtime/state.h"
#include "runtime/engine/paged_program/program_types.h"
#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/adaptive_draft.h"
#include "runtime/generation/chain_log.h"

#include "core/device.h"
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "targets/qwen4/impl/runtime/expert_helper.h"
#endif

#include <cuda_runtime.h> // cudaStream_t

#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The --speculation-log writer: the adaptive chain controller's numeric trace on a
// resident-expert leaf, the online picker's trace otherwise.
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
using ProgramSpeculationLog = runtime::ChainLog;
#else
using ProgramSpeculationLog = SpeculationLog;
#endif

// The leaf's resident model, defined by its binder (NINFER_QWEN4_LEAF_MODEL).
class LoadedModel;

// What the startup record pass leaves: the pinned host store the 5090 reads through mapped memory
// and, with a helper, its fixed pools filled with P and the H mirrors filled in the KV pool.
// Without
// a helper `shared` is the model's shared full store (`tail` is empty); with one the Program owns
// `tail`, a store of only the tail records neither GPU holds, and `shared` is null.
struct ExpertRecords {
    std::optional<ExpertHostStore> tail;
    const ExpertHostStore* shared = nullptr;
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags> pinned_pools;
    std::vector<WarmFlexRecord> warm_flex;
    // Adaptive residency only: the RAM pool's slack slots, kExpertRamSlackSlots of each codec in
    // one pinned, CUDA-mapped chunk (F3 slots first), and every record's startup checksum
    // (expert_record_checksum), layer-major.
    std::optional<HostPinnedArena> slack;
    std::vector<std::uint64_t> checksums;

    // Keeps the store's and the slack's pinned chunks until process exit, after another device's
    // copies into them failed to drain.
    void release_on_teardown() noexcept;

    [[nodiscard]] ExpertHostStore& store() { return tail.value(); }

    [[nodiscard]] const ExpertHostStore& host() const { return tail ? *tail : *shared; }
};

struct ProgramOptions {
    std::filesystem::path ngram_table;
    // Host RAM (records plus index) of the table's scale-ranked resident tier
    // (NgramTable::load_resident); 0 for none. With an expert helper the tier is scanned on its own
    // thread during the routed-record pass, otherwise at the end of construction. Construction
    // throws std::runtime_error unless the tier, the Program's host regions not yet allocated when
    // the scan starts and kHostMemoryHeadroomBytes fit the host memory budget. The caller's host
    // regions are allocated before the Program.
    std::uint64_t ngram_ram_capacity_bytes = 0;
    std::filesystem::path expert_route_profile_path;
    std::filesystem::path speculation_log_path;
    // Longest context one request may reach (prompt plus output), in [1,
    // kQsa.native_capacity].
    std::int32_t context_tokens = 4096;
    // Concurrent requests, in [1, kMaxLanes]: lanes 0 .. lanes - 1, each with its own GDN, PLE and
    // n-gram history; decode graphs are captured for every batch size 1 .. lanes.
    std::int32_t lanes = 1;
    // Tokens of QSA state shared by all lanes (the --kv-capacity pool, rounded up to whole
    // 64-token pages; for example 500K tokens at 4 lanes or 600K at 6). nullopt sizes it
    // automatically to lanes * context_tokens, so every lane can reach the full context. The slot
    // cache's records take the device memory left after it, and its pool also lends the cache
    // whole extents of pages no lane reserves (KvExpertExtents). With resident experts the
    // automatic pool is at most the whole pages that fit beside every routed record and
    // everything else the Program allocates (automatic_pool_tokens in program.cpp), and at least
    // one lane's whole context; every whole free extent stays with the pool.
    std::optional<std::int64_t> kv_capacity_tokens;
    // Resident experts' automatic pool only: device bytes it leaves free besides the Program's own
    // kPostCaptureHeadroomBytes, for other users of the GPU (the Engine's --kv-capacity-headroom).
    std::size_t kv_capacity_headroom_bytes = 0;
    // Storage format of the QSA K/V planes; NVFP4G16 (about 11.4 KiB of QSA state per token over
    // the 12 QSA layers) or BF16 (about 28.6 KiB).
    ops::QsaKvFormat kv_format = ops::QsaKvFormat::NVFP4G16;
    // Forward options; the Program sets forward.expert_window_bytes from expert_window_layers.
    ForwardOptions forward;
    SpeculativeOptions speculative;
    // Each of the two streaming windows holds this fraction of the largest layer's routed-expert
    // records (rounded down to 256 bytes); 0 disables streaming. In [0, 1].
    double expert_window_layers = 1.0;
    // Device bytes of routed-expert records. The slot cache's fixed slots: auto subtracts
    // kDeviceReserveBytes after planning the primary-only Forward, or kPostCaptureHeadroomBytes
    // and the planned mapping of the tail store (registered after the pools) after uploading the
    // helper Forward's graphs; flex slots over idle QSA extents come on top. Resident experts:
    // the cap on the records kept in VRAM, measured like the helper's after the graph upload
    // (plan_resident_experts); the coldest records by the leaf's placement prior beyond it are
    // read from host memory. Host memory the caller registers must be registered before
    // construction, so its mappings are already outside the measured free bytes. An explicit
    // post-upload budget must fit beside the same reserve.
    std::optional<std::size_t> expert_cache_bytes;
    // Optional calibration routing count per expert, layer-major [layers, kMoeExperts], for the
    // slot cache's warm start (ExpertResidency). Construction rejects it with resident experts,
    // whose placement takes the compiled prior.
    std::span<const std::uint64_t> calib_counts;
    // Startup-fixed helper placement, forwarded by Engine or the target parity driver. OFF
    // builds reject a supplied PCI address before allocating lane state; nullopt preserves the
    // ordinary path.
    std::optional<std::string> expert_helper_pci;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // With a helper, whether decode and verification rounds the policy admits run as two
    // pipelined halves (helper_round_split.h). Disabled serves the unsplit comparison.
    HelperPipeline helper_pipeline = HelperPipeline::Enabled;
    // With a helper, the card that runs a decode or verification route whose record is mirrored
    // on the 5090, per round shape class (expert_side_table.h): startup-fixed, Primary everywhere
    // by default. A table with any helper class requires expert_helper_pci.
    ExpertSideTable expert_sides;
    // With a helper, whether records move between the 5090's fixed slots, the helper's bank and
    // host RAM while serving (--expert-residency; Static keeps the startup placement), and the
    // movement policy's startup parameters (Adaptive only).
    ExpertResidencyMode expert_residency = ExpertResidencyMode::Static;
    ExpertMovementParams expert_movement;
#endif
    // Receives the startup record pass's "experts" phase (record bytes delivered so far, total)
    // from the constructing thread; empty for none.
    std::function<void(std::string_view, std::uint64_t, std::uint64_t)> load_progress;
};

// Throws std::invalid_argument for unsupported backend, chain or proposal-head options.
void validate_speculative_options(const SpeculativeOptions& options);

// A lane: one admitted request's slot, in [0, lanes).
using Lane = std::int32_t;
// The paged-Program contract's vocabulary (runtime/engine/paged_program/program_types.h).
using runtime::paged_program::kTopLogprobs;
using runtime::paged_program::LaneSampling;
using runtime::paged_program::PrefillStep;
using runtime::paged_program::RestorePhase;

/** Where the last decode round's time went (tooling). */
struct RoundTiming {
    // Host n-gram row gather of the round's input tokens, in seconds.
    double gather_seconds = 0.0;
    // Elapsed stream time across the graph pair in milliseconds, including exposed gather waits.
    // The host gather overlaps this interval; the two fields are not additive.
    float replay_ms = 0.0F;
    // Per-card timing of the round (Forward::last_round_sides).
    RoundSides sides;
};

/** Device bytes of the Program's parts, for memory reporting. */
struct ProgramMemory {
    std::size_t state_bytes        = 0; // GDN, PLE and paged QSA state of every lane
    std::size_t activation_bytes   = 0;
    std::size_t workspace_bytes    = 0;
    std::size_t window_bytes       = 0; // cache bytes the prefill streaming windows borrow
    std::size_t expert_cache_bytes = 0; // the fixed slots' own allocations
    // Record bytes of the F3 flex slots: QSA pool pages (inside state_bytes) that the pool lends
    // to the cache while no lane reserves them.
    std::size_t flex_cache_bytes = 0;
    // Resident experts only (ResidentExperts): the records in fixed VRAM slots, and those of the
    // host tail read through mapped memory. Both zero for the slot cache, whose bytes are above.
    std::size_t resident_expert_bytes = 0;
    std::size_t tail_expert_bytes     = 0;
    // Device memory the decode graphs' capture and upload took (Forward::graph_memory), measured
    // only by a helper Program or a resident placement; zero, unmeasured, otherwise.
    std::size_t graph_bytes = 0;
    // The graph memory a resident placement planned before capture (Forward::graph_count times
    // kGraphAllowanceBytes); zero for the slot cache.
    std::size_t graph_allowance_bytes = 0;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    std::optional<ExpertHelperMemory> helper;
#endif
};

/**
 * Owns the parts of the Program and wires them in dependency order: the NgramTable (whose hash
 * constants must equal the artifact's), the State of every lane, the PleRowFeeder, the
 * KvExpertExtents over the State's QSA pool, the routed-expert records (ExpertRecords), the
 * ExpertResidency with those extents' flex slots, and the Forward with its decode graphs. A
 * helper Program allocates its link and flex-cache metadata before capture; only after upload
 * does it size P and place the immutable HIP bank. The artifact's records are read once, after the
 * placement is final, and each goes only to its destination: with a helper P into the 5090's
 * fixed slots, H into the helper's bank and T into the pinned host store, so the host holds no
 * copy of a record some device holds; without one, every record goes into the host store.
 * Every lane operation that maps QSA pages first takes
 * back the extents it needs (KvExpertExtents::make_room), and every one that releases pages lends
 * fully free extents back (give_back), so only pages no lane reserves hold expert records. The
 * model must outlive the Program; construction synchronizes the device stream while warming the
 * cache and capturing the graphs. Invalid options throw std::invalid_argument. Insufficient graph
 * or fixed-cache capacity in helper startup, and a tail-store registration that takes more device
 * memory than planned, throw StartupMemoryError; an n-gram resident tier that does not fit the
 * host memory budget throws std::runtime_error.
 */
class Program {
public:
    // Primary-only reserve for CUDA Graph instantiation and runtime slack.
    static constexpr std::size_t kDeviceReserveBytes = std::size_t{1} << 30;

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);
    ~Program();

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    // ---- Lanes: the request lifecycle the Engine adapter drives -------------------------------
    //
    // Calls come from one thread. A lane is open from open_lane until close_lane; between those,
    // its prompt is appended by prefill_step calls (one super-chunk each, the unit at which other
    // lanes' decode rounds may run) and then its tokens by decode rounds. Every call returns with
    // its device work complete enough for the host results it reports.

    [[nodiscard]] std::int32_t lanes() const noexcept;
    // Shared QSA pool size and the tokens not yet reserved by open lanes. Pages lent to the expert
    // cache count as unreserved: an admitted lane takes them back before mapping them.
    [[nodiscard]] std::int64_t kv_capacity_tokens() const noexcept;
    [[nodiscard]] std::int64_t kv_free_tokens() const noexcept;
    // Whether open_lane(reserve_tokens) would succeed now: a free lane and enough free pages.
    [[nodiscard]] bool can_admit(std::int64_t reserve_tokens) const noexcept;
    // Opens a lane at position 0 with pages reserved for reserve_tokens (prompt plus output
    // bound, at most context_tokens), or nullopt when can_admit is false.
    [[nodiscard]] std::optional<Lane> open_lane(std::int64_t reserve_tokens,
                                                const LaneSampling& sampling);
    // Releases the lane and its pages; valid at any point after open_lane (abort included).
    void close_lane(Lane lane);
    // Moves an open lane's exact frontier and page reservation at an execution boundary
    // (State::resize): growth maps pages now, shrinking unmaps the pages beyond the new
    // reservation. The caller restores recurrent and PLE state separately before executing from an
    // older frontier. Throws std::out_of_range for an invalid extent and std::bad_alloc when the
    // pool cannot fund the growth.
    void resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens);
    // Starts another request on an open retained lane at an exact complete-state frontier. If
    // image is non-null it supplies continuation_bytes() pinned bytes for that prefix; otherwise
    // the current continuation must already describe it. Resets request-local sampling counts
    // and masks, restores raw n-gram history from prefix, and reserves the incoming lifetime.
    void reuse_lane(Lane lane, std::int64_t reserve_tokens, std::span<const std::int32_t> prefix,
                    const LaneSampling& sampling, const void* image = nullptr,
                    RestorePhase phase = RestorePhase::Prompt);
    // Installs a host-tier image on a freshly opened, empty lane after its QSA transfer is
    // ordered before the compute stream. The pinned complete image must live through stream
    // completion; prefix supplies the exact raw n-gram history. The caller restores sampling
    // counts separately for a live decoding continuation, after this call resets them. Decoding
    // preserves calibration; cumulative_stats, when supplied for that phase, is copied from the
    // same logical request under this Program's startup options. Prompt resets calibration;
    // AppendTurn can retain discounted same-law evidence at the current committed frontier.
    void restore_lane(Lane lane, std::span<const std::int32_t> prefix, const LaneSampling& sampling,
                      const void* image, RestorePhase phase = RestorePhase::Prompt,
                      const SpeculativeStats* cumulative_stats = nullptr);
    // Replaces the lane's sampling; applies from the lane's next sampled token on. Throws
    // std::invalid_argument for invalid parameters.
    void set_sampling(Lane lane, const LaneSampling& sampling);
    // Arms a root mask (kAllowedTokenWords U32; bit v % 32 of word v / 32 marks token v eligible),
    // intersected with suppressed tokens. The words are copied and consumed by the next sampling
    // call; callers re-arm before each constrained prefill/ordinary decode/speculative round.
    // Logprobs remain unmodified. At least one eligible token must remain. An optional session
    // must describe the same root policy and supply exact masks after hypothetical prefixes in
    // chain verification. It must outlive the next synchronized sampling call and remain
    // unchanged during it. Without a session the row stays root-only.
    void set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                            const qwen3_6::OutputSession* output = nullptr);
    // Drops an armed mask that no token has consumed yet.
    void clear_allowed_tokens(Lane lane);
    // Tokens the lane holds (prompt and output so far).
    [[nodiscard]] std::int32_t committed(Lane lane) const;

    // Appends the first min(remaining.size(), super_chunk_tokens) tokens of `remaining` (the
    // prompt tokens not yet appended, non-empty) to the lane; when that completes the prompt,
    // samples the first output token. Requires the lane to be in its prompt phase and committed +
    // remaining <= reserved tokens. Other lanes' prefill_step and decode calls may run between
    // two steps of one lane. A positive token_limit cuts an internal checkpoint segment; tail
    // requests a saved distribution at that segment's end without sampling early. The adapter
    // keeps these segments inside one scheduling quantum. The next super-chunk's rows prefetch
    // while the step's device work runs and are discarded if the next step does not continue it.
    [[nodiscard]] PrefillStep prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                           std::int32_t token_limit = 0,
                                           PrefillTail tail         = PrefillTail::Skip);
    // Samples the first output token from retained tail logits, including an exact-prefix hit.
    [[nodiscard]] PrefillStep finish_prompt(Lane lane);

    // One decode round: lanes[i] (distinct, prompt complete, committed < reserved tokens)
    // appends tokens[i]; next[i] receives its sampled next token and, when next_logprob is not
    // empty, next_logprob[i] its log probability under the unmodified distribution. When top_ids
    // and top_logprobs are not empty (each lanes.size() * kTopLogprobs), row i's kTopLogprobs
    // entries [i * kTopLogprobs, (i + 1) * kTopLogprobs) receive the ranked alternatives as in
    // PrefillStep, for every row. A round with both empty skips the log-probability pass.
    // 1 <= lanes.size() <= lanes(); two graph replays of batch size lanes.size(), then the stream
    // is synchronized.
    void decode(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                std::span<std::int32_t> next, std::span<float> next_logprob = {},
                std::span<std::int32_t> top_ids = {}, std::span<float> top_logprobs = {});

    // Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed on a
    // free lane that is closed again before returning; throws std::runtime_error when no lane or
    // pages are free.
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens);

    [[nodiscard]] ProgramMemory memory() const noexcept;

    // ---- Tooling access (parity driver) ---------------------------------------------------

    [[nodiscard]] SpeculativeRows decode_round(
        std::span<const Lane> lanes, std::span<const std::int32_t> anchors,
        std::span<const std::uint32_t> output_limits, RoundLogprobs logprobs,
        runtime::AdaptiveTimingSample timing_sample = runtime::AdaptiveTimingSample::Clean);
    [[nodiscard]] bool uses_online_draft_picker() const noexcept;
    void resolve_round(std::span<const std::int32_t> counts,
                       std::span<const std::uint64_t> request_ids = {});

    [[nodiscard]] ProgramSpeculationLog* speculation_log() const noexcept {
        return speculation_log_.get();
    }

    void flush_context(std::span<const Lane> lanes);
    [[nodiscard]] SpeculativeStats speculative_stats(Lane lane) const;

    [[nodiscard]] bool pending_speculative() const noexcept { return pending_speculative_; }

    [[nodiscard]] Forward& forward() noexcept { return forward_; }

    [[nodiscard]] State& state() noexcept { return state_; }

    [[nodiscard]] NgramTable& ngram_table() noexcept { return table_; }

    [[nodiscard]] ExpertStorage& experts() noexcept { return residency_; }

#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Qualification only: at a settled boundary compare every resident mirror to its master.
    // Settles an outstanding refill as a forced join does (ExpertResidency::join_refill), then
    // returns the number of exact comparisons; throws on mismatch.
    [[nodiscard]] std::int32_t verify_helper_mirrors();

    // Adaptive residency's executor, null with static residency (scripted exchanges in
    // qualification go through ExpertMovement::request).
    [[nodiscard]] ExpertMovement* expert_movement() noexcept { return movement_.get(); }

    // Qualification only: the helper, null without one (fault injection).
    [[nodiscard]] ExpertHelper* expert_helper() noexcept { return helper_.get(); }

    // Qualification only, adaptive residency, at a settled boundary with no exchange in flight:
    // checks every record's device table entries (expert_table against its durable entry or its
    // own flex slot, host_table exactly), the local, eligible and mirror bitsets and the helper's
    // bank table against the directory, then the bytes of `records` (every record when empty) at
    // their durable locations against the startup checksums (a record in the bank both by DMA
    // readback and as a helper kernel reads it). Returns the number of records compared; throws
    // ExpertMoveError naming the first mismatch.
    [[nodiscard]] std::int32_t verify_expert_residency(std::span<const std::int32_t> records);
    // Qualification only, adaptive residency, at any settled boundary: compares each of `records`
    // that sits in the bank and belongs to no unfinished exchange, as a helper kernel reads it,
    // against its startup checksum (test 6). Returns the number compared; ExpertMoveError on a
    // mismatch.
    [[nodiscard]] std::int32_t verify_bank_records(std::span<const std::int32_t> records);
#endif

    [[nodiscard]] const KvExpertExtents& extents() const noexcept { return extents_; }

    // The expert cache's demand for flex slots, in the KV extents that would hold them. Static
    // for the Program: the admission domain of the F3 pool (ExpertResidency::admittable_f3_records,
    // which a helper placement narrows to its admitted tail) minus the fixed F3 slots admitted
    // records may occupy (ExpertResidency::admit_fixed_f3_slots, none with a pinned tier), over the
    // extent geometry. It is met when extents().lendable_extents() reaches flex_demand().extents.
    [[nodiscard]] const FlexDemand& flex_demand() const noexcept { return flex_demand_; }

    // Timing of the latest decode() or resolved decode_round() round.
    [[nodiscard]] const RoundTiming& last_round() const noexcept { return last_round_; }

    // Per-shape-class sums of every decode and speculative round's RoundSides since
    // construction; destruction writes its report to stderr.
    [[nodiscard]] const RoundTimingLedger& round_timing() const noexcept { return round_timing_; }

    // Qualification control: every later adaptive round runs `arm`, in [0, startup ceiling], in
    // place of the picker's choice and exploration, until called with nullopt. Its acceptance and
    // round time still train the picker, as measurements of that arm. Rows draft at most their
    // room, and the round narrows to K0 only when no row has room, as at a fixed arm. Throws
    // std::invalid_argument without adaptive DFlash2 or for an arm outside that range.
    void force_adaptive_arm(std::optional<std::int32_t> arm);

    // Settled round boundary only; no prefill window may be active when allow is true. Copies
    // also require zero local demand misses in the latest decode/verification round. Completed
    // copies can publish while issuance is gated. Captured addresses and model state stay fixed.
    // Returns the delay after which an idle caller services again while refill work remains:
    // 1 ms for a reservation or eligible work, and for an abandoned helper readback that is still
    // draining a delay that doubles per consecutive busy poll from 1 ms to 64 ms. A healthy drain
    // settles at the first poll; a hung helper is polled about 470 times before its 30 s
    // readback deadline poisons it, not once per millisecond.
    [[nodiscard]] std::optional<std::chrono::milliseconds> service_expert_refill(bool allow);

private:
    static constexpr std::chrono::milliseconds kRefillPoll{1}, kRefillDrainPollMax{64};
    // Runs only under exclusive Program ownership after the round transaction has settled.
    // Every write adds a snapshot file to the start's directory. Forced writes serve startup and
    // destruction; I/O and CUDA failures propagate.
    void write_route_profile(bool force = false);
#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    void log_settled_round(std::span<const std::int32_t> counts,
                           std::span<const std::uint64_t> request_ids) noexcept;
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Destruction diagnostic: lifetime decode lookups by tier and the share mirrors moved from
    // the helper to the 5090. Synchronizes the stream; CUDA failures propagate.
    void report_helper_routes();
#endif

    enum class LanePhase : std::uint8_t { Closed, Prompt, Decoding };

    struct LaneControl {
        LanePhase phase = LanePhase::Closed;
        LaneSampling sampling;
        // An eligibility mask is in the lane's State storage for its next sampled token.
        bool mask_armed                           = false;
        const qwen3_6::OutputSession* mask_output = nullptr;
        SpeculativeStats speculative;
    };

    // The lane's control after checking that it is open; throws std::out_of_range otherwise.
    [[nodiscard]] LaneControl& open_control(Lane lane);
    // The device sampling configuration of the lane's next token.
    [[nodiscard]] ops::SamplingConfig sampling_config(Lane lane);
    // Copies the staged eligibility masks of every lane to the device when any was staged since
    // the last upload; enqueued before the sampling call that reads them.
    void upload_masks();
    // Settles the slot cache's outstanding refill reservation on the compute stream without a host
    // wait (ExpertResidency::join_refill) before work that reads the expert tables.
    void settle_expert_refill();
    // Before a lane maps `pages` more pages, takes KV extents back from the slot cache's flex
    // slots; after a lane releases pages, lends fully free extents back (KvExpertExtents). Resident
    // experts have no refill or flex slots, so all three are no-ops for them.
    void reclaim_kv_pages(std::uint32_t pages);
    void lend_kv_pages();

    NgramTable table_;
    State state_;
    PleRowFeeder feeder_;
    std::unique_ptr<Dflash> dflash_;
    // Withholds the pool's extents before residency_ writes warm records into them.
    KvExpertExtents extents_;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    std::unique_ptr<ExpertHelper> helper_;
#endif
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    ExpertRecords records_;
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Adaptive residency's executor: destroyed after residency_ (whose commits it drove) and
    // before records_ and helper_, so it drains the x4 copies that touch the RAM pool first.
    std::unique_ptr<ExpertMovement> movement_;
#endif
    ExpertStorage residency_;
    FlexDemand flex_demand_;
    Forward forward_;
    cudaStream_t stream_;
    cudaStream_t copy_stream_;
    std::array<LaneControl, kMaxLanes> lanes_{};
    RoundTiming last_round_;
    RoundTimingLedger round_timing_;
    // Pinned U32 [lanes][State::kAllowedTokenWordStride], the host image of State's eligibility
    // bitsets (lane l's words at l * stride), and whether it changed since the last upload.
    PinnedHostBuffer mask_staging_;
    bool masks_staged_ = false;
    SpeculativeOptions speculative_options_;
    // The qualification arm of force_adaptive_arm, or nullopt for the picker.
    std::optional<std::int32_t> forced_adaptive_arm_;
    std::filesystem::path expert_route_profile_path_; // per-start snapshot directory
    std::uint64_t route_profile_sequence_ = 0;
    std::unique_ptr<ProgramSpeculationLog> speculation_log_;
    std::uint64_t logged_batch_                                  = 0;
    const std::chrono::steady_clock::time_point profile_started_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point profile_written_{};
    // service_expert_refill's next delay while a helper readback drain stays busy.
    std::chrono::milliseconds refill_drain_poll_ = kRefillPoll;

    std::array<Lane, kMaxLanes> pending_lanes_{};
    std::array<std::int32_t, kMaxLanes> pending_extents_{};
    std::array<ops::SamplingConfig, kMaxLanes> round_sampling_{};
    std::array<std::int32_t, kMaxLanes> ordinary_tokens_{}, ordinary_counts_{},
        ordinary_accepted_{};
    std::array<float, kMaxLanes> ordinary_logprobs_{};
    std::array<TokenId, kTopLogprobs * kMaxLanes> ordinary_top_ids_{};
    std::array<float, kTopLogprobs * kMaxLanes> ordinary_top_logprobs_{};
    SpeculativeRows pending_round_;
    std::int32_t pending_k_   = 0;
    bool pending_batch_       = false;
    bool pending_speculative_ = false;
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    // Adaptive DFlash2 width (runtime/generation/adaptive_chain.h): the chain controller's cells
    // and the bookkeeping of its pending round. membership_ advances on every lifecycle change
    // of a lane or request (open, reuse, restore, close, resize, prefill, prompt completion) and
    // when a round's ordered compact lanes differ from the previous round's; the controller ends
    // its timing block on a change.
    runtime::ChainController<kDflashMaxK> chain_;
    std::uint64_t membership_  = 0;
    std::size_t previous_rows_ = 0;     // the previous round's compact lanes, pending_lanes_ prefix
    bool pending_chain_        = false; // the pending round's arm came from chain_
    // Host steady clock at the start of decode_round: a round's service time runs from there to
    // the end of resolve_round's settlement.
    std::chrono::steady_clock::time_point round_started_{};
    runtime::AdaptiveTimingSample pending_timing_sample_ = runtime::AdaptiveTimingSample::Clean;
    // The pending round's decision inputs and, with the speculation log, each row's expected
    // published tokens at its extent and common first-hop estimate before the round's update.
    std::int64_t pending_frontier_   = 0;
    std::uint32_t pending_legal_max_ = 0;
    bool pending_exchange_           = false;
    std::array<std::uint32_t, kMaxLanes> pending_caps_{};
    std::array<double, kMaxLanes> pending_predicted_{}, pending_first_hop_{};
    // Writes the settled round's batch and row records; seconds is its service time.
    void log_chain_round(std::span<const std::int32_t> counts,
                         std::span<const std::uint64_t> request_ids, double seconds) noexcept;
#else
    // Adaptive DFlash2 width (runtime/generation/adaptive_draft.h): the Program-wide hop
    // hazards, and per compact batch size (index batch - 1) the round-time model and the live
    // arm. Every arm in [0, startup ceiling] is captured, so each is a candidate.
    static constexpr std::array<std::uint32_t, kDflashWidth> kAdaptiveArms = [] {
        std::array<std::uint32_t, kDflashWidth> arms{};
        for (std::uint32_t k = 0; k < arms.size(); ++k) { arms[k] = k; }
        return arms;
    }();
    // The picker's switch margin is zero: every arm has its own captured graphs, so changing arms
    // costs only the new arm's own round time. A fixed margin is a large share of this family's
    // short rounds: the Qwen3.6 family's 1 ms is about 15% of a C1 round.
    static constexpr float kAdaptiveSwitchSeconds = 0.0F;
    runtime::AdaptiveHopRates adaptive_hops_{};
    static_assert(static_cast<std::uint32_t>(kMaxLanes) <= kMaximumConcurrency,
                  "the round-time model holds one table per batch size up to kMaximumConcurrency");
    runtime::AdaptiveRoundTimeModel adaptive_time_{};
#    if NINFER_QWEN4_LEAF_EXPERT_HELPER
    std::array<runtime::AdaptiveTailTiming, kMaxLanes> adaptive_tail_{};
    bool pending_incumbent_ = false;
#    endif
    std::array<runtime::AdaptiveBatchKState, kMaxLanes> adaptive_batch_{};
    // The pending round's longest committed context (the round-time model's length), set by
    // decode_round on adaptive rounds; whether its arm was an exploration override, and the
    // source of its arm's round-time estimate when chosen (the speculation log's timing record).
    std::array<float, kMaxLanes> prior_hazard_exposure_{};
    runtime::AdaptiveTimingSample pending_timing_sample_ = runtime::AdaptiveTimingSample::Clean;
    std::int32_t pending_length_                         = 0;
    runtime::AdaptiveRoundRole pending_role_             = runtime::AdaptiveRoundRole::Selected;
    runtime::AdaptiveTimeSource pending_time_source_     = runtime::AdaptiveTimeSource::Unknown;
    // The adaptive arm of a round over `lanes`, whose rows may draft at most room[row] tokens;
    // decode_round has set pending_length_. Sets pending_role_ and pending_time_source_.
    [[nodiscard]] std::int32_t choose_arm(std::span<const Lane> lanes,
                                          std::span<const std::int64_t> room);
#endif
    [[nodiscard]] static runtime::AdaptiveDraftLaw draft_law(const LaneSampling& sampling) noexcept;
    // A lane or request lifecycle change: on a resident-expert leaf it advances membership_ and
    // ends the chain controller's timing block (at the next choice when a round is pending);
    // the online picker's rounds carry no timing block.
    void note_lifecycle();
    [[nodiscard]] bool helper_placement() const noexcept;
    void initialize_speculative(Lane lane, RestorePhase phase = RestorePhase::Prompt);
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
