#include <ninfer/targets/deepseek_v4_1_flash/package.h>

#include "targets/deepseek_v4_1_flash/impl/engine/continuation_image.h"
#include "targets/deepseek_v4_1_flash/impl/engine/expert_options.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/dspark_policy.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/qwen3_6/impl/runtime/score_index.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/cuda_event.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/paged_kv_cache.h"
#include "runtime/contract/typical_cycle.h"
#include "runtime/kv_tiers/host_tiers.h"
#include "runtime/kv_tiers/prefix_identity.h"
#include "runtime/speculation/chain_round.h"
#include "runtime/speculation/p_less_calibration.h"
#include "runtime/speculation/speculation_log.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

namespace tier = runtime::kv_tiers;

runtime::expert_offload::ExpertMovementParams
resolve_expert_movement(const ExpertResidencyOptions& residency) {
    auto movement = expert_movement_defaults();
    if (residency.half_life_lookups) {
        movement.half_life_lookups = *residency.half_life_lookups;
        movement.guard_lookups     = *residency.half_life_lookups / 4;
    }
    if (residency.hysteresis) { movement.hysteresis = *residency.hysteresis; }
    if (residency.gen5_starts) { movement.gen5_starts = *residency.gen5_starts; }
    if (residency.x4_starts) { movement.x4_starts = *residency.x4_starts; }
    try {
        movement.validate();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string(Package::model_id) + ": " + error.what());
    }
    return movement;
}

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::uint32_t dspark_ceiling(const EngineOptions& options) {
    const char* fixed_k0 = std::getenv("NINFER_DEEPSEEK_FIXED_K0");
    if (fixed_k0 != nullptr) {
        const auto& spec = options.speculative;
        if (std::string_view(fixed_k0) != "1" || spec.backend != SpeculativeBackend::DSpark ||
            spec.adaptive_draft || spec.draft_tokens != 0) {
            throw std::invalid_argument("NINFER_DEEPSEEK_FIXED_K0=1 requires DSpark without "
                                        "--draft-tokens or --adaptive-draft");
        }
        // Keep DSpark's allocations and the expert placement identical to the wider arms.
        return 0;
    }
    return options.speculative.draft_tokens == 0 ? kDsparkBlock : options.speculative.draft_tokens;
}

ExpertPairPlacementMode pair_placement_mode(const EngineOptions& options) {
    if (options.expert_helper_pcis.size() != kMaxExpertHelpers) {
        return ExpertPairPlacementMode::RankedBand;
    }
    if (options.expert_residency.mode == ninfer::ExpertResidency::Adaptive) {
        return ExpertPairPlacementMode::SymmetricMirrors;
    }
    return options.expert_pair_split == ExpertPairSplit::LayerBalanced
               ? ExpertPairPlacementMode::LayerBalanced
               : ExpertPairPlacementMode::RankedMirrors;
}

ProgramOptions program_options(const EngineOptions& options) {
    const bool adaptive = options.expert_residency.mode == ninfer::ExpertResidency::Adaptive;
    const std::uint64_t helper_margin_mib =
        options.expert_helper_margin_mib.value_or(kDefaultExpertHelperMarginMib);
    return ProgramOptions{
        .engram_tier = options.ngram_table_path,
        .engram_ram_bytes =
            options.ngram_ram_capacity_bytes.value_or(ProgramOptions{}.engram_ram_bytes),
        .lanes             = static_cast<std::int32_t>(options.max_concurrency),
        .kv_capacity_pages = static_cast<std::int32_t>(kv_capacity_pages(options)),
        .max_context       = static_cast<std::int32_t>(options.max_context),
        .prefill_chunk     = static_cast<std::int32_t>(options.prefill_chunk),
        .prefill_step      = static_cast<std::int32_t>(
            options.prefill_step.value_or(static_cast<std::uint32_t>(kMaxPrefillStep))),
        .head_columns           = 1,
        .max_verify_width       = 1,
        .execution              = DecodeExecution::Graph,
        .prefill_mode           = options.prefill_mode.value_or(PrefillMode::Full),
        .measure_prefill_phases = options.measure_prefill_phases,
        .dspark                 = options.speculative.backend == SpeculativeBackend::DSpark,
        .expert_helper_pcis     = options.expert_helper_pcis,
        .expert_helper_roles    = options.expert_helper_roles,
        .pair_placement         = pair_placement_mode(options),
        .expert_pair_budget     = options.deepseek_expert_pair_budget,
        .helper_margin_bytes    = helper_margin_mib << 20,
        .expert_flex_mirrors    = options.expert_flex_mirrors,
        .expert_residency       = adaptive ? runtime::expert_offload::ExpertResidencyMode::Adaptive
                                           : runtime::expert_offload::ExpertResidencyMode::Static,
        .expert_movement        = resolve_expert_movement(options.expert_residency),
        .proposal_telemetry     = !options.speculation_log_path.empty(),
        .expert_route_profile   = options.expert_route_profile_path,
    };
}

LaneSampling lane_sampling(const ResolvedSamplingParameters& sampling,
                           std::span<const TokenId> suppressed, bool token_logprobs) {
    LaneSampling out;
    out.temperature       = sampling.temperature;
    out.top_k             = sampling.top_k;
    out.top_p             = sampling.top_p;
    out.min_p             = sampling.min_p;
    out.presence_penalty  = sampling.presence_penalty;
    out.frequency_penalty = sampling.frequency_penalty;
    out.p_less            = sampling.p_less;
    out.seed              = sampling.seed;
    out.suppressed_tokens.assign(suppressed.begin(), suppressed.end());
    out.top_logprobs = token_logprobs;
    return out;
}

// The next token's eligibility under the output session's mask policy, with the sampler's
// suppressed tokens removed: an empty domain fails the request.
void fill_root_mask(const OutputSession& output, std::span<const TokenId> suppressed,
                    std::span<std::uint32_t> words) {
    constexpr std::array<TokenId, 1> kRoot{0};
    constexpr std::array<std::int32_t, 1> kRootParent{-1};
    output.fill_token_masks(kRoot, kRootParent, words);
    std::array<std::uint32_t, kAllowedTokenWords> eligible{};
    // Copied only to test the domain; the sampler applies the suppression itself.
    std::copy(words.begin(), words.end(), eligible.begin());
    for (const TokenId token : suppressed) {
        eligible[static_cast<std::size_t>(token) / 32] &=
            ~(std::uint32_t{1} << (static_cast<unsigned>(token) % 32));
    }
    // Bits past the vocabulary in the last word are not tokens.
    constexpr std::uint32_t kTailBits = kVocab % 32;
    if constexpr (kTailBits != 0) { eligible.back() &= (std::uint32_t{1} << kTailBits) - 1U; }
    if (std::all_of(eligible.begin(), eligible.end(), [](std::uint32_t w) { return w == 0; })) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                           "the output constraint leaves no eligible next token");
    }
}

// Whether `words` (one kAllowedTokenWords bitset) admits a token outside `suppressed`.
bool admits_token(std::span<const std::uint32_t> words, std::span<const TokenId> suppressed) {
    std::array<std::uint32_t, kAllowedTokenWords> eligible{};
    std::copy(words.begin(), words.end(), eligible.begin());
    for (const TokenId token : suppressed) {
        eligible[static_cast<std::size_t>(token) / 32] &=
            ~(std::uint32_t{1} << (static_cast<unsigned>(token) % 32));
    }
    constexpr std::uint32_t kTailBits = kVocab % 32;
    if constexpr (kTailBits != 0) { eligible.back() &= (std::uint32_t{1} << kTailBits) - 1U; }
    return std::any_of(eligible.begin(), eligible.end(), [](std::uint32_t w) { return w != 0; });
}

// Whether a prompt's first step of at most `step` tokens waits its turn while other requests
// decode, as every later step does (start_prefill_lane).
bool first_step_waits(std::uint32_t step) noexcept {
    return step < static_cast<std::uint32_t>(kMaxPrefillStep);
}

// Prefill steps, of at most `step` tokens each, of an append of `tokens` prompt tokens: at least
// one, since even an empty append is finalized by a step.
std::uint64_t append_steps(std::uint32_t tokens, std::uint32_t step) noexcept {
    return std::max<std::uint64_t>(1, (std::uint64_t{tokens} + step - 1) / step);
}

// The most prefill steps of a prompt of `prompt` tokens that reuses `reuse` of them: a step ends at
// the system frontier when the prefill starts before it (run_prefill_step), a user token always
// follows the frontier, and a first step that waits its turn counts as one without tokens.
std::uint64_t prefill_steps(std::uint32_t prompt, std::uint32_t reuse,
                            std::optional<std::uint32_t> system_frontier,
                            std::uint32_t step) noexcept {
    const std::uint64_t wait = first_step_waits(step) ? 1 : 0;
    if (system_frontier && *system_frontier > reuse) {
        return wait + append_steps(*system_frontier - reuse, step) +
               append_steps(prompt - *system_frontier, step);
    }
    return wait + append_steps(prompt - reuse, step);
}

// The slot image a VRAM reuse plan resumes from: the retained frontier, or the turn checkpoint.
SlotImage resume_image(const RequestPlan& plan) noexcept {
    return plan.summary().disk_reuse_path == PrefixReusePath::RestoreTurnCheckpoint
               ? SlotImage::Checkpoint
               : SlotImage::Live;
}

// Makes `summary` reuse `reuse_base` prompt tokens of a host tier entry through `path`, when the
// prompt extends them by Program::minimum_held_append() tokens at least; returns whether it does.
// The suffix's prefill steps replace the prompt's.
bool plan_host_reuse(runtime::RequestPlanSummary& summary,
                     std::optional<std::uint32_t> system_frontier, std::uint32_t prefill_step,
                     PrefixReuseSource source, std::uint32_t reuse_base,
                     PrefixReusePath path) noexcept {
    if (std::uint64_t{reuse_base} + Program::minimum_held_append() > summary.prompt_tokens) {
        return false;
    }
    summary.reuse_source           = source;
    summary.reusable_prompt_tokens = reuse_base;
    summary.disk_reuse_path        = path;
    summary.service_work_quanta -=
        prefill_steps(summary.prompt_tokens, 0, system_frontier, prefill_step);
    summary.service_work_quanta +=
        prefill_steps(summary.prompt_tokens, reuse_base, system_frontier, prefill_step);
    return true;
}

// The next input of a host tier entry restored at `frontier` through `path`: the entry ledger's
// token after its frontier (the published token the retained lane had not appended), or 0 for a
// restore at the entry's turn checkpoint, where the next ledger token is a prompt token.
TokenId restored_next_input(std::span<const TokenId> ledger, std::uint32_t frontier,
                            PrefixReusePath path) noexcept {
    return path == PrefixReusePath::AppendAtFrontier && ledger.size() > frontier ? ledger[frontier]
                                                                                 : TokenId{0};
}

// Whether a plan restores a host tier entry (RAM or disk) into an empty lane.
bool host_reuse(const RequestPlan& plan) noexcept {
    return plan.summary().reuse_source == PrefixReuseSource::HostRam ||
           plan.summary().reuse_source == PrefixReuseSource::HostDisk;
}

// Whether `error` holds a RequestError, which fails its request alone.
bool request_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError&) { return true; } catch (...) {
        return false;
    }
}

} // namespace

class EngineProgram::Impl {
public:
    enum class Phase : std::uint8_t {
        // No request: the executor lane is free and binds no Program lane.
        Idle,
        // Prompt tokens remain to append.
        Prefill,
        // The prompt completed, but its first sample and checkpoint are still revocable.
        PrefillSampled,
        // A decode or verification result awaits the executor's resolution.
        Sampled,
        // The last published token is the next decode input.
        Ready,
        // No request: the lane keeps its Program lane at the exact state of `tokens`, trimmed to
        // its position, for a later request whose prompt extends them.
        Retained,
        // No request yet: the lane holds an independent fork of a retained lane's state at
        // `tokens`, which its disposable request's first prefill step continues.
        Forked,
        // No request yet: the lane's pages for `tokens` and its tier image are being copied in
        // from a host tier entry; the request's first prefill step loads the image once the
        // executor has waited for the copies.
        Restored,
    };

    struct LaneRecord {
        Phase phase = Phase::Idle;
        std::optional<Lane> lane;
        std::vector<TokenId> prompt;
        std::size_t appended        = 0;
        const OutputSession* output = nullptr;
        LaneSampling sampling;
        std::uint32_t reserve_tokens = 0;
        bool token_logprobs          = false;
        // The request's reuse settings: whether its end state may be retained, and whether it
        // may consume a retained lane (false: a disposable turn, which forks one).
        bool allow_reuse = false;
        bool cache_write = true;
        // Whether the prompt's completing step takes the lane's turn checkpoint, and the prompt's
        // turn frontier (PreparedPrompt::turn_frontier), where it takes it. A prefill that starts
        // before the frontier splits there whatever the setting, so `cache_write` does not change
        // the computation.
        TurnCheckpoint turn_checkpoint = TurnCheckpoint::Capture;
        std::uint32_t turn_frontier    = 0;
        runtime::BeginSummary begin;
        // Published output tokens of the request; every one but the last is appended.
        std::vector<TokenId> generated;
        // Retained, Forked and Restored: exactly the tokens whose effects the lane's state holds.
        std::vector<TokenId> tokens;
        // Retained: the published token after `tokens` the lane has not appended (the next
        // decode input), or 0 when it appended every published token; a host tier entry's ledger
        // ends with it.
        TokenId next_input = 0;
        // The disk tier entry the lane's state was restored from or extends (0: none). A capture
        // names it, so the disk tier extends that entry instead of storing a second copy.
        std::uint64_t disk_entry_id = 0;
        // Prefill: the prompt's system-prefix frontier while the lane has not reached it. The step
        // that reaches it stops there, so every prompt of that system prefix splits its prefill
        // at the same position, and stores the prefix as a system-prompt entry unless the RAM
        // tier holds it (capture_system_prefix).
        std::optional<std::uint32_t> system_frontier;
        // Restored: the RAM entry was a system-prompt entry (the request's system cache hit).
        bool system_restored = false;
        // The request's opaque Engine id, for the speculation log (0 without the log).
        std::uint64_t request_id = 0;
        // Retained: the Engine-wide order of the lane's last use (larger is more recent).
        std::uint64_t use_tick = 0;
        // The sampled token and its log probabilities, until resolution; then the next input.
        SampledToken sampled;

        // Prefill of a cache-writing request that continues retained or restored state: the
        // frontier it resumed at, whose state the lane's turn checkpoint holds until the prompt
        // completes, and the retained next input there, so a cancelled prefill returns the lane to
        // retention at that state and tokens (revert_cancelled_prefill_lane).
        struct Revert {
            std::uint32_t frontier = 0;
            TokenId next_input     = 0;
            runtime::AdaptiveDraftState draft;
        };

        std::optional<Revert> revert;
        // The executor's cycle-exit gate: the request is in reasoning under generation recovery,
        // so each decode round excludes the continuation of a near-square suffix of its output.
        bool typical_cycle_reasoning = false;
        GenerationTimings timings;
        // Only hazard evidence survives exact-frontier reuse. Proposal calibration and
        // statistics belong to the current request.
        runtime::AdaptiveDraftState draft;
        runtime::speculation::PLessRequestCalibration calibration;
        SpeculativeStats stats;
        std::int32_t round_extent         = 0;
        std::int32_t round_planned_extent = 0;
        std::int32_t round_count          = 0;
        std::int32_t round_accepted       = 0;
        float round_draft_temperature     = 0.0F;
        std::array<TokenId, kDsparkBlock + 1> round_tokens{};
        std::array<float, std::size_t{kDsparkBlock} * runtime::speculation::kPLessCalibrationGrid>
            round_calibration{};
        // With the speculation log: each executed hop's largest selector probability.
        std::array<float, kDsparkBlock> round_top1{};
    };

    Impl(const LoadedModel& model, const EngineOptions& options, DeviceContext& device_context)
        : device(device_context), capacity(options.max_context),
          dspark(options.speculative.backend == SpeculativeBackend::DSpark),
          ceiling(dspark_ceiling(options)), system_prompt_limit(options.kv_ram_system_prompts),
          // Opened before the Program loads, so an unusable path fails fast.
          speculation_log(options.speculation_log_path.empty()
                              ? nullptr
                              : std::make_unique<runtime::speculation::SpeculationLog>(
                                    options.speculation_log_path)),
          program(model, program_options(options), device_context) {
        if (dspark && options.speculative.adaptive_draft) { picker.emplace(); }
        if (options.kv_ram_capacity_bytes != 0) { open_tiers(options, model); }
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        // The tiers' copies read the lanes' pages and images: they finish before the tiers stop.
        if (tiers) { device.synchronize_all(); }
        tiers.reset();
    }

    // Opens the RAM tier of options.kv_ram_capacity_bytes and, with a disk capacity, the SSD
    // tier behind it, with each lane's pinned continuation images. std::runtime_error when the
    // pinned regions would leave less than kHostMemoryHeadroomBytes of host memory available.
    void open_tiers(const EngineOptions& options, const LoadedModel& model) {
        const std::size_t image_bytes = continuation_image_bytes(program);
        const std::size_t slab_bytes  = 2 * static_cast<std::size_t>(program.lanes()) * image_bytes;
        const std::uint64_t host_bytes =
            std::uint64_t{slab_bytes} + std::uint64_t{options.kv_ram_capacity_bytes};
        if (const HostMemoryBudget budget = host_memory_budget();
            host_bytes > budget.bytes() || kHostMemoryHeadroomBytes > budget.bytes() - host_bytes) {
            constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
            throw std::runtime_error("deepseek-v4.1-flash KV RAM tier and images of " +
                                     std::to_string(host_bytes / kMiB) + " MiB must leave " +
                                     std::to_string(kHostMemoryHeadroomBytes / kMiB) +
                                     " MiB of the " + std::to_string(budget.bytes() / kMiB) +
                                     " MiB of host memory available");
        }
        tier_images = std::make_unique<HostPinnedArena>(slab_bytes);
        auto* base  = static_cast<std::byte*>(tier_images->base());
        tier_lanes  = std::vector<TierLane>(static_cast<std::size_t>(program.lanes()));
        for (std::size_t lane = 0; lane < tier_lanes.size(); ++lane) {
            tier_lanes[lane].live       = {base + 2 * lane * image_bytes, image_bytes};
            tier_lanes[lane].checkpoint = {base + (2 * lane + 1) * image_bytes, image_bytes};
        }
        std::optional<tier::DiskOpenConfig> disk;
        if (options.kv_disk_capacity_bytes != 0) {
            // Entries are keyed by the artifact's numerical content, the page geometry and the
            // continuation layout with the Engram tier it was computed from; DSpark is part of
            // the layout (continuation_state_descriptor), not a backend the tiers know.
            const artifact::Reader reader(options.artifact_path);
            tier::DiskFingerprint fingerprint = tier::make_disk_fingerprint(
                reader.identity().model_id, reader.identity().weights_id,
                model.continuation_content_identity(reader, dspark), options.kv_cache,
                SpeculativeBackend::None, program.kv_pool(), nullptr, nullptr, nullptr);
            fingerprint.continuation_bytes = image_bytes;
            fingerprint.target_state       = continuation_state_descriptor(program);
            disk.emplace();
            disk->location = options.kv_disk_location;
            if (model.expert_records().profiled()) {
                const auto& identity = fingerprint.artifact_tensor_identity;
                disk->location /= std::string(model.expert_records().profile) + "-" +
                                  identity.substr(identity.find(':') + 1);
            }
            disk->capacity_bytes     = options.kv_disk_capacity_bytes;
            disk->compress           = options.kv_disk_compress;
            disk->max_context        = options.max_context;
            disk->fingerprint        = std::move(fingerprint);
            disk->text_pool          = &program.kv_pool();
            disk->logical_page_bytes = paged_kv_logical_page_bytes(program.kv_pool());
        }
        tiers = std::make_unique<tier::HostTiers>(options.kv_ram_capacity_bytes,
                                                  options.kv_ram_system_prompts, std::move(disk));
    }

    // Opens empty record `entry`'s Program lane for a host restore, Restored, with the plan's
    // reservation and sampling.
    Lane open_restore_lane(LaneRecord& entry, std::uint32_t reserve_tokens,
                           const LaneSampling& sampling) {
        entry.lane = program.open_lane(reserve_tokens, sampling);
        if (!entry.lane) {
            throw std::logic_error(
                "deepseek-v4.1-flash admitted a restore the Program cannot open");
        }
        entry.phase = Phase::Restored;
        // The restore overwrites the live image.
        leave_retention(entry);
        return *entry.lane;
    }

    // Loads the restored lane image and its hazard evidence. The executor orders the entry's
    // page copies on the compute stream; this fence covers the tier's copy into the image.
    [[nodiscard]] runtime::AdaptiveDraftState load_restored_image(LaneRecord& entry) {
        TierLane& images = tier_lanes.at(entry_lane(entry));
        CUDA_CHECK(cudaEventSynchronize(images.fence.get()));
        return load_continuation_image(program, entry.lane.value(), images.live,
                                       static_cast<std::int64_t>(entry.tokens.size()));
    }

    enum class CaptureOutcome : std::uint8_t { Stored, Deferred, Dropped };

    /**
     * Stores retained record `entry` in the RAM tier: its pages for `tokens`, its ledger
     * (`tokens`, then next_input), its frontier image and, when its turn checkpoint lies inside
     * `tokens`, the checkpoint's image as the entry's rewrite checkpoint (TurnClosure). Sets *id
     * to the entry. A disposable lane and an entry larger than the tier are not stored (the
     * latter is a counted drop, as is a failed allocation). Making room evicts RAM entries
     * outside `keep` (tier::store_in_ram). Without `may_block` nothing waits: a capture whose
     * images a previous capture of another retention still reads, or whose room needs a pending
     * copy or disk spill, is deferred. The images of one retention are copied once (the lane is
     * immutable while retained), on the device stream, which orders the lane's later writes
     * after them.
     */
    [[nodiscard]] CaptureOutcome capture(LaneRecord& entry, std::uint64_t* id, bool may_block,
                                         std::span<const std::uint64_t> keep) {
        if (id != nullptr) { *id = 0; }
        if (!tiers || entry.phase != Phase::Retained || !entry.lane || !entry.cache_write) {
            return CaptureOutcome::Dropped;
        }
        TierLane& images = tier_lanes.at(entry_lane(entry));
        try {
            const Lane lane     = *entry.lane;
            const auto frontier = static_cast<std::uint32_t>(entry.tokens.size());
            const std::optional<std::int64_t> checkpoint = program.checkpoint(lane);
            const bool with_checkpoint = checkpoint && *checkpoint > 0 && *checkpoint < frontier;
            if (program.position(lane) != frontier) {
                throw std::logic_error("deepseek-v4.1-flash retained lane differs from its tokens");
            }
            if (!images.current) {
                if (may_block) {
                    CUDA_CHECK(cudaEventSynchronize(images.fence.get()));
                } else if (const cudaError_t status = cudaEventQuery(images.fence.get());
                           status == cudaErrorNotReady) {
                    return CaptureOutcome::Deferred;
                } else {
                    CUDA_CHECK(status);
                }
                // On the device stream: the lane's later writes follow the copies without
                // waiting for unrelated copy-stream work such as a disk restore's windows.
                save_continuation_image(program, lane, SlotImage::Live, entry.draft, images.live,
                                        device.stream);
                if (with_checkpoint) {
                    // The checkpoint predates this request's acceptance evidence.
                    save_continuation_image(program, lane, SlotImage::Checkpoint, {},
                                            images.checkpoint, device.stream);
                }
                CUDA_CHECK(cudaEventRecord(images.fence.get(), device.stream));
                images.current = true;
            }
            std::vector<TokenId> ledger(entry.tokens);
            ledger.push_back(entry.next_input);
            tier::RamCaptureSource source;
            source.execution_frontier        = frontier;
            source.ledger_frontier           = frontier + 1;
            source.text_kv_valid             = frontier;
            source.ledger                    = ledger;
            source.hash_f                    = tier::token_prefix_hash_at(ledger, frontier);
            source.text                      = &program.kv_pages(lane);
            source.text_pool                 = &program.kv_pool();
            source.text_pages                = static_cast<std::uint32_t>(pages_for(frontier));
            source.continuation              = images.live;
            source.current_state.copies_done = images.fence.get();
            if (with_checkpoint) {
                source.rewrite_valid    = true;
                source.rewrite_kind     = tier::RewriteCheckpointKind::TurnClosure;
                source.rewrite_frontier = static_cast<std::uint32_t>(*checkpoint);
                source.hash_c_valid     = true;
                source.hash_c = tier::token_prefix_hash_at(ledger, source.rewrite_frontier);
                source.rewrite_continuation = images.checkpoint;
            }
            source.disk_entry_id = entry.disk_entry_id;
            source.stream        = device.copy_stream;
            // The tier's page copies run on the copy stream after the lane's last write.
            device.order_copy_after_compute();
            const tier::RamStoreResult stored = tiers->store(source, may_block, keep);
            switch (stored.outcome) {
            case tier::RamStoreOutcome::Captured:
                if (id != nullptr) { *id = stored.entry_id; }
                return CaptureOutcome::Stored;
            case tier::RamStoreOutcome::Oversize:
                tiers->ram().record_drop();
                return CaptureOutcome::Dropped;
            case tier::RamStoreOutcome::Deferred:
                return CaptureOutcome::Deferred;
            case tier::RamStoreOutcome::Dropped:
                return CaptureOutcome::Dropped;
            }
            throw std::logic_error("deepseek-v4.1-flash RAM store outcome is invalid");
        } catch (const std::bad_alloc&) {
            tiers->ram().record_drop();
            return CaptureOutcome::Dropped;
        }
    }

    [[nodiscard]] runtime::AdaptiveTimingSample timing_sample() const {
        if (picker && tiers) {
            const cudaError_t status = cudaStreamQuery(device.copy_stream);
            if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
            return dspark_kv_timing_sample(tiers->pending_disk_ticket(),
                                           status == cudaErrorNotReady);
        }
        return runtime::AdaptiveTimingSample::Clean;
    }

    void note_decode_forward(double seconds, runtime::AdaptiveTimingSample sample,
                             const GraphActivity& graphs_before,
                             double draft_seconds = 0.0) noexcept {
        const GraphActivity& graphs = program.graph_activity();
        const auto prepared         = graphs.preparations - graphs_before.preparations;
        round_timing = {.forward_seconds    = seconds,
                        .draft_seconds      = draft_seconds,
                        .graph_preparations = prepared,
                        .graph_evictions    = graphs.evictions - graphs_before.evictions,
                        .graph_recaptures   = graphs.recaptures - graphs_before.recaptures,
                        .sample = prepared != 0 ? runtime::AdaptiveTimingSample::GraphPreparation
                                  : program.decode_gather_time() > kDsparkStalledGather
                                      ? runtime::AdaptiveTimingSample::DiskStall
                                      : sample};
    }

    [[nodiscard]] LaneRecord& record(std::uint32_t lane) {
        if (lane >= static_cast<std::uint32_t>(program.lanes())) {
            throw std::out_of_range("deepseek-v4.1-flash executor lane is out of range");
        }
        return records.at(lane);
    }

    [[nodiscard]] const LaneRecord& record(std::uint32_t lane) const {
        if (lane >= static_cast<std::uint32_t>(program.lanes())) {
            throw std::out_of_range("deepseek-v4.1-flash executor lane is out of range");
        }
        return records.at(lane);
    }

    void close(LaneRecord& entry) {
        const std::optional<Lane> lane = std::exchange(entry.lane, std::nullopt);
        entry.phase                    = Phase::Idle;
        entry.output                   = nullptr;
        entry.prompt.clear();
        entry.generated.clear();
        entry.tokens.clear();
        leave_retention(entry);
        entry.next_input      = 0;
        entry.disk_entry_id   = 0;
        entry.use_tick        = 0;
        entry.system_frontier = std::nullopt;
        entry.system_restored = false;
        entry.request_id      = 0;
        entry.revert.reset();
        entry.typical_cycle_reasoning = false;
        if (lane) { program.close_lane(*lane); }
    }

    // Ends the lane's request. A request that allows reuse and whose state is exact at a
    // published frontier keeps its Program lane, trimmed to that frontier, as a retained lane;
    // any other lane is closed. Valid once the request's last round is resolved (Sampled after
    // resolution bookkeeping, or Ready): its Program position is then the prompt plus every
    // published token but the last (the next input, never appended), or plus every published
    // token when a cancelled round appended that input and published nothing.
    bool retain(LaneRecord& entry) {
        if (entry.phase == Phase::Retained) { return true; }
        if (!entry.lane || !entry.allow_reuse || entry.generated.empty() ||
            (entry.phase != Phase::Sampled && entry.phase != Phase::Ready)) {
            close(entry);
            return false;
        }
        const Lane lane              = *entry.lane;
        const std::int64_t published = static_cast<std::int64_t>(entry.generated.size());
        const std::int64_t appended =
            program.position(lane) - static_cast<std::int64_t>(entry.prompt.size());
        if (entry.appended != entry.prompt.size() || appended < published - 1 ||
            appended > published) {
            throw std::logic_error("deepseek-v4.1-flash retained state differs from its ledger");
        }
        program.retain_lane(lane);
        entry.next_input = appended < published
                               ? entry.generated.at(static_cast<std::size_t>(appended))
                               : TokenId{0};
        entry.tokens     = std::move(entry.prompt);
        entry.tokens.insert(entry.tokens.end(), entry.generated.begin(),
                            entry.generated.begin() + appended);
        entry.prompt.clear();
        entry.generated.clear();
        entry.output   = nullptr;
        entry.phase    = Phase::Retained;
        entry.use_tick = ++use_clock;
        return true;
    }

    // Pages a retained record would return to the pool if released.
    [[nodiscard]] std::uint64_t retained_pages(const LaneRecord& entry) const {
        return entry.phase == Phase::Retained && entry.lane
                   ? pages_for(static_cast<std::uint64_t>(program.reserved(*entry.lane)))
                   : 0;
    }

    // Releases retained lanes, cheapest first (retained_precedes), each stored in the RAM tier
    // first, until the Program can open a lane of reserve_tokens positions or none is left.
    void release_retained_for(std::int64_t reserve_tokens) {
        while (!program.can_admit(reserve_tokens)) {
            LaneRecord* victim = nullptr;
            for (LaneRecord& entry : records) {
                if (entry.phase == Phase::Retained &&
                    (victim == nullptr || retained_precedes(entry, *victim))) {
                    victim = &entry;
                }
            }
            if (victim == nullptr) { return; }
            if (capture(*victim, nullptr, true, {}) == CaptureOutcome::Stored) {
                tiers->wait_ram_copies();
            }
            close(*victim);
        }
    }

    // Release order of retained lanes: disposable branches first, then least recently used.
    [[nodiscard]] static bool retained_precedes(const LaneRecord& left,
                                                const LaneRecord& right) noexcept {
        if (left.cache_write != right.cache_write) { return !left.cache_write; }
        return left.use_tick < right.use_tick;
    }

    // Whether the lane's next sampled token is restricted by its output session.
    [[nodiscard]] static bool masked(const LaneRecord& entry) noexcept {
        return entry.output != nullptr && entry.output->has_token_masks();
    }

    // Arms the cycle exit of the decode-ready lane's next sampled token and returns whether it
    // excludes one: a reasoning p-less row at positive temperature excludes the continuation of
    // the least near-square period of its output (runtime/contract/typical_cycle.h), unless that
    // token is one the session never lets the exclusion remove (the reasoning close).
    [[nodiscard]] bool arm_typical_exclude(LaneRecord& entry) {
        TokenId exclude = -1;
        if (entry.typical_cycle_reasoning && entry.output != nullptr) {
            exclude = runtime::typical_exclude_for_sample(
                true, entry.sampling.p_less, entry.sampling.temperature, entry.generated);
            if (exclude >= 0 && !entry.output->reasoning_cycle_exclusion_allowed(exclude)) {
                exclude = -1;
            }
        }
        if (exclude != entry.sampling.typical_exclude) {
            entry.sampling.typical_exclude = exclude;
            program.set_sampling(entry.lane.value(), entry.sampling);
        }
        return exclude >= 0;
    }

    // The mask fill of a round whose row r samples lane `rows[r]`'s next token. Runs on CUDA's
    // callback thread while the round's forward runs; the sessions and records stay unchanged
    // until the round returns.
    [[nodiscard]] MaskExchange::Fill mask_fill(std::span<const std::uint32_t> rows) {
        return [this, rows](std::size_t row, std::span<std::uint32_t> words) {
            const LaneRecord& entry = records.at(rows[row]);
            fill_root_mask(*entry.output, entry.sampling.suppressed_tokens, words);
        };
    }

    /**
     * A DSpark round of the decode-ready rows `lanes`, or nullopt when no row drafts (the caller
     * then runs a plain decode). A constrained row whose next token has no eligible candidate
     * fails alone (row_errors) before the round; the others run under per-column masks
     * (ChainMasks): a chain whose grammar path ends early verifies only its usable columns.
     */
    [[nodiscard]] std::optional<runtime::BatchedGeneratedRound>
    speculative_round(std::span<const std::uint32_t> lanes,
                      std::span<const runtime::RoundBudget> budgets) {
        const std::size_t batch = lanes.size();
        runtime::BatchedGeneratedRound round;
        std::array<const runtime::AdaptiveDraftState*, kMaxLanes> states{};
        std::array<std::uint32_t, kMaxLanes> limits{};
        std::size_t eligible    = 0;
        std::uint32_t max_limit = 0;
        round_length_tokens     = 0;
        // Settle constrained roots before pricing the compact verify rectangle. If the picker
        // selects plain decode, that path re-derives the row errors under its own masks.
        for (std::size_t row = 0; row < batch; ++row) {
            const LaneRecord& entry = records.at(lanes[row]);
            if (masked(entry)) {
                try {
                    fill_root_mask(*entry.output, entry.sampling.suppressed_tokens, root_words);
                } catch (const RequestError&) {
                    round.row_errors.at(row) = std::current_exception();
                    continue;
                }
            }
            const Lane lane     = entry.lane.value();
            const auto position = program.position(lane);
            const auto limit    = dspark_draft_limit(budgets[row].generated_tokens_remaining,
                                                     program.reserved(lane) - position);
            limits.at(eligible) = limit;
            max_limit           = std::max(max_limit, limit);
            if (picker) {
                states.at(eligible) = &entry.draft;
                round_length_tokens =
                    std::max(round_length_tokens, static_cast<std::uint32_t>(position));
            }
            ++eligible;
        }
        const auto row_limits = std::span<const std::uint32_t>(limits).first(eligible);
        round_choice =
            picker && eligible != 0
                ? picker->choose(std::span(states).first(eligible), row_limits, ceiling,
                                 round_length_tokens)
                : runtime::AdaptiveChainProbe{.arm  = std::min(ceiling, max_limit),
                                              .role = runtime::AdaptiveRoundRole::Selected};
        if (round_choice.arm == 0) { return std::nullopt; }
        std::size_t live = 0;
        for (std::size_t row = 0; row < batch; ++row) {
            LaneRecord& entry = records.at(lanes[row]);
            if (round.row_errors.at(row)) {
                close(entry);
                continue;
            }
            const auto extent =
                static_cast<std::int32_t>(std::min(round_choice.arm, row_limits[live]));
            entry.round_planned_extent = extent;
            spec_members.at(live)      = lanes[row];
            decode_lanes.at(live)      = entry.lane.value();
            decode_inputs.at(live)     = entry.sampled.token;
            spec_extents.at(live)      = extent;
            spec_masked.at(live)       = masked(entry) ? 1U : 0U;
            entry.round_draft_temperature =
                entry.sampling.p_less ? entry.calibration.draft_temperature : 0.0F;
            spec_temperatures.at(live) = entry.round_draft_temperature;
            ++live;
        }
        bool any_masked = false;
        for (std::size_t i = 0; i < live; ++i) {
            any_masked = any_masked || spec_masked.at(i) != 0;
        }
        const ChainMasks masks{
            .masked = std::span<const std::uint8_t>(spec_masked).first(live),
            .fill   = [this](std::size_t i, std::span<const std::int32_t> chain,
                             std::span<std::uint32_t> words) -> std::int32_t {
                const LaneRecord& entry = records.at(spec_members.at(i));
                const auto width        = static_cast<std::int32_t>(chain.size());
                std::array<std::int32_t, kDsparkBlock + 1> parents{};
                for (std::int32_t j = 0; j < width; ++j) {
                    parents.at(static_cast<std::size_t>(j)) = j - 1;
                }
                try {
                    entry.output->fill_token_masks(
                        chain, std::span<const std::int32_t>(parents).first(chain.size()), words);
                } catch (const RequestError&) {
                    // The reasoning budget's close conflicts with the grammar further down the
                    // chain: verify the root column alone (its domain was settled above).
                    fill_root_mask(*entry.output, entry.sampling.suppressed_tokens,
                                   words.first(kAllowedTokenWords));
                    return 1;
                }
                for (std::int32_t j = 0; j < width; ++j) {
                    if (!admits_token(
                            words.subspan(static_cast<std::size_t>(j) * kAllowedTokenWords,
                                          kAllowedTokenWords),
                            entry.sampling.suppressed_tokens)) {
                        return std::max(j, 1);
                    }
                }
                return width;
            }};
        const auto sample             = timing_sample();
        const auto graphs_before      = program.graph_activity();
        const auto started            = Clock::now();
        const SpeculativeRound result = program.speculate(
            std::span<const Lane>(decode_lanes).first(live),
            std::span<const TokenId>(decode_inputs).first(live),
            std::span<const std::int32_t>(spec_extents).first(live),
            std::span<const float>(spec_temperatures).first(live), any_masked ? &masks : nullptr);
        const double seconds       = seconds_since(started);
        const auto width           = static_cast<std::size_t>(result.width);
        const std::size_t k        = width - 1;
        const bool logprobs        = !result.logprobs.empty();
        constexpr std::size_t kTop = kMaximumTopLogprobs;
        std::size_t i              = 0;
        bool any_clamped           = false;
        for (std::size_t row = 0; row < batch; ++row) {
            if (round.row_errors.at(row)) {
                round_counts.at(row) = 0;
                continue;
            }
            LaneRecord& entry = records.at(lanes[row]);
            entry.timings.decode_seconds += seconds;
            entry.round_extent   = result.extents[i];
            any_clamped          = any_clamped || entry.round_extent != entry.round_planned_extent;
            entry.round_count    = result.counts[i];
            entry.round_accepted = result.accepted[i];
            std::copy_n(result.tokens.begin() + static_cast<std::ptrdiff_t>(i * width),
                        result.counts[i], entry.round_tokens.begin());
            std::fill(entry.round_calibration.begin(), entry.round_calibration.end(), -1.0F);
            constexpr std::size_t grid = runtime::speculation::kPLessCalibrationGrid;
            std::copy_n(result.calibration.begin() + static_cast<std::ptrdiff_t>(i * k * grid),
                        k * grid, entry.round_calibration.begin());
            std::copy_n(result.tokens.begin() + static_cast<std::ptrdiff_t>(i * width), width,
                        spec_tokens.begin() + static_cast<std::ptrdiff_t>(row * width));
            if (logprobs) {
                std::copy_n(result.logprobs.begin() + static_cast<std::ptrdiff_t>(i * width), width,
                            spec_logprobs.begin() + static_cast<std::ptrdiff_t>(row * width));
                const auto from = static_cast<std::ptrdiff_t>(i * width * kTop);
                const auto to   = static_cast<std::ptrdiff_t>(row * width * kTop);
                std::copy_n(result.top_ids.begin() + from, width * kTop, spec_top_ids.begin() + to);
                std::copy_n(result.top_logprobs.begin() + from, width * kTop,
                            spec_top_logprobs.begin() + to);
            }
            if (!result.proposal_q.empty()) {
                constexpr auto kCandidates = static_cast<std::size_t>(ops::kDsparkCandidates);
                for (std::size_t hop = 0; hop < k; ++hop) {
                    const auto q =
                        result.proposal_q.subspan((i * k + hop) * kCandidates, kCandidates);
                    entry.round_top1.at(hop) = *std::max_element(q.begin(), q.end());
                }
            }
            round_counts.at(row)  = result.counts[i];
            entry.phase           = Phase::Sampled;
            pending_members.at(i) = lanes[row];
            ++i;
        }
        note_decode_forward(seconds, any_clamped ? runtime::AdaptiveTimingSample::Clamped : sample,
                            graphs_before, result.draft_seconds);
        pending_size        = live;
        pending_speculative = true;
        spec_width          = result.width;
        round.tokens        = std::span<const TokenId>(spec_tokens).first(batch * width);
        round.row_counts    = std::span<const std::int32_t>(round_counts).first(batch);
        round.row_stride    = static_cast<std::uint32_t>(width);
        if (logprobs) {
            round.logprobs = runtime::RoundLogprobs{
                .token_logprobs = std::span<const float>(spec_logprobs).first(batch * width),
                .top_ids = std::span<const TokenId>(spec_top_ids).first(batch * width * kTop),
                .top_logprobs =
                    std::span<const float>(spec_top_logprobs).first(batch * width * kTop),
            };
        }
        return round;
    }

    // Settles one published DSpark row: its statistics, width policy and calibration, and its
    // next input.
    void settle_speculative(LaneRecord& entry, std::uint32_t published) {
        const auto extent   = static_cast<std::uint32_t>(entry.round_extent);
        const auto count    = static_cast<std::uint32_t>(entry.round_count);
        const auto accepted = static_cast<std::uint32_t>(entry.round_accepted);
        runtime::speculation::record_chain_round(entry.stats, extent, accepted);
        runtime::speculation::trim_chain_round_to_commit(entry.stats, extent, count, published);
        ++entry.stats.rounds_per_draft.at(extent);
        entry.stats.live_draft_tokens = extent;
        if (picker && entry.sampling.typical_exclude < 0) {
            picker->observe_row(entry.draft, round_choice,
                                static_cast<std::uint32_t>(entry.round_planned_extent), extent,
                                accepted, count, published);
        }
        if (published == count) {
            if (entry.sampling.p_less && extent > 0) {
                entry.calibration.observe(entry.round_calibration, extent);
                entry.stats.p_less_draft_temperature = entry.round_draft_temperature;
            }
        }
        entry.sampled       = SampledToken{};
        entry.sampled.token = entry.round_tokens.at(published - 1);
    }

    // Stores the lane's state at its system-prefix frontier F (its position now) as a system-prompt
    // RAM entry: the pages of positions [0, F), the ledger (the prompt's first F tokens and the
    // user token after them) and the live image with no draft evidence, which is exactly
    // the state a cold prefill of the prefix leaves (prefill splits at F either way). Nothing is
    // stored for a request that may not write the cache, for one that resumed a reused prefix
    // (its state at F is not a cold prefill's), or when the tier holds the prefix; a failed store
    // is a counted drop. The image is copied on the device stream before the lane's
    // next forward, and that forward also waits for the tier's page copies, since it writes the
    // last page's rows at F and later.
    void capture_system_prefix(LaneRecord& entry) {
        if (!entry.cache_write || !entry.allow_reuse || entry.begin.reused_prompt_tokens != 0) {
            return;
        }
        const Lane lane     = entry.lane.value();
        const auto frontier = static_cast<std::uint32_t>(entry.appended);
        const std::span<const TokenId> ledger =
            std::span<const TokenId>(entry.prompt).first(static_cast<std::size_t>(frontier) + 1);
        const tier::PrefixHash128 hash = tier::token_prefix_hash_at(ledger, frontier);
        if (tiers->ram().has_system_prompt(tier::PrefixQuery{.tokens = ledger}, frontier, hash)) {
            return;
        }
        TierLane& images = tier_lanes.at(entry_lane(entry));
        try {
            // The tier's host copy of the lane's previous image must be done before it is
            // overwritten.
            CUDA_CHECK(cudaEventSynchronize(images.fence.get()));
            save_continuation_image(program, lane, SlotImage::Live, {}, images.live, device.stream);
            CUDA_CHECK(cudaEventRecord(images.fence.get(), device.stream));
            tier::RamCaptureSource source;
            source.system_prompt             = true;
            source.execution_frontier        = frontier;
            source.ledger_frontier           = frontier + 1;
            source.text_kv_valid             = frontier;
            source.ledger                    = ledger;
            source.hash_f                    = hash;
            source.text                      = &program.kv_pages(lane);
            source.text_pool                 = &program.kv_pool();
            source.text_pages                = static_cast<std::uint32_t>(pages_for(frontier));
            source.continuation              = images.live;
            source.current_state.copies_done = images.fence.get();
            source.stream                    = device.copy_stream;
            device.order_copy_after_compute();
            const tier::RamStoreResult stored = tiers->store(source, true, {});
            if (stored.outcome == tier::RamStoreOutcome::Captured) {
                tiers->ram().wait_entry_copies_on_stream(stored.entry_id, device.stream);
            } else if (stored.outcome == tier::RamStoreOutcome::Oversize) {
                tiers->ram().record_drop();
            }
        } catch (const std::bad_alloc&) { tiers->ram().record_drop(); }
    }

    // Appends the next super-chunk of the lane's prompt (the Program's prefill_step), ending it
    // early at the system-prefix frontier F, a prefill boundary. Ending the step there, not only
    // splitting it, makes every later step start at F plus whole super-chunks, as the prefill of
    // a request restored from the system entry does, so both run the same sub-chunk and
    // super-chunk boundaries. With matched ownership a hit continues the same state as cold
    // prefill. Under bounded replay the prefix completes its own replay at F. The prompt's turn
    // frontier splits the append the same way, inside the completing step.
    [[nodiscard]] runtime::PrefillStepResult run_prefill_step(LaneRecord& entry) {
        if (entry.phase != Phase::Prefill || !entry.lane || entry.appended >= entry.prompt.size()) {
            throw std::logic_error("deepseek-v4.1-flash lane has no prompt left to prefill");
        }
        const auto started      = Clock::now();
        const std::size_t begin = entry.appended;
        // F lies past `begin` until the step that reaches it resets it, and within max_context.
        const std::optional<std::int32_t> boundary =
            entry.system_frontier ? std::optional<std::int32_t>(
                                        static_cast<std::int32_t>(*entry.system_frontier - begin))
                                  : std::nullopt;
        const std::optional<std::int32_t> turn_frontier =
            entry.turn_frontier > begin ? std::optional<std::int32_t>(static_cast<std::int32_t>(
                                              entry.turn_frontier - begin))
                                        : std::nullopt;
        // Only the step that completes the prompt samples, under the session's first mask.
        const std::uint8_t row_masked[] = {static_cast<std::uint8_t>(masked(entry) ? 1 : 0)};
        prefill_rows.at(0)              = entry_lane(entry);
        const RoundMasks masks{.masked = row_masked,
                               .fill   = mask_fill(std::span(prefill_rows).first(1))};
        const PrefillStep step =
            program.prefill_step(*entry.lane, std::span<const TokenId>(entry.prompt).subspan(begin),
                                 entry.turn_checkpoint, row_masked[0] != 0 ? &masks : nullptr,
                                 boundary, Program::PrefillCompletion::Revocable, turn_frontier);
        entry.appended += static_cast<std::size_t>(step.consumed);
        if (entry.system_frontier && entry.appended == *entry.system_frontier) {
            capture_system_prefix(entry);
            entry.system_frontier.reset();
        }
        if (step.complete && row_masked[0] != 0) {
            if (const std::exception_ptr error = program.mask_errors()[0]) {
                std::rethrow_exception(error);
            }
        }
        entry.timings.prefill_seconds += seconds_since(started);
        if (program.options().measure_prefill_phases) {
            entry.timings.prefill_phases += step.timings;
        }

        runtime::PrefillStepResult result;
        result.summary                 = entry.begin;
        result.processed_prompt_tokens = static_cast<std::uint32_t>(entry.appended - begin);
        // The prompt was copied when the lane opened; no host payload outlives it.
        result.host_input_consumed = true;
        result.complete            = step.complete;
        if (!step.complete) { return result; }
        entry.phase         = Phase::PrefillSampled;
        entry.sampled       = step.next;
        result.round.tokens = std::span<const TokenId>(&entry.sampled.token, 1);
        if (entry.token_logprobs) {
            result.round.logprobs = runtime::RoundLogprobs{
                .token_logprobs = std::span<const float>(&entry.sampled.logprob, 1),
                .top_ids        = entry.sampled.top_ids,
                .top_logprobs   = entry.sampled.top_logprobs,
            };
        }
        return result;
    }

    // The executor lane of a record.
    [[nodiscard]] std::uint32_t entry_lane(const LaneRecord& entry) const noexcept {
        return static_cast<std::uint32_t>(&entry - records.data());
    }

    // A lane's pinned continuation images of the host tiers: the live image (a capture's
    // frontier, a restore's destination) and the turn checkpoint's, and the fence after their
    // last device copy or tier host copy.
    struct TierLane {
        std::span<std::byte> live;
        std::span<std::byte> checkpoint;
        CudaEvent fence{cudaEventDisableTiming};
        // The images hold the lane's current retention (cleared when it leaves retention or a
        // restore overwrites the live image).
        bool current = false;
    };

    // Ends the record's retention for the images: a later capture copies them again.
    void leave_retention(LaneRecord& entry) noexcept {
        if (tiers) { tier_lanes[static_cast<std::size_t>(entry_lane(entry))].current = false; }
    }

    // Writes one settled round's records to the speculation log: a round record per row and the
    // batch's phase timings and policy role (DeepSeek measures no transfer counters). A plain
    // round of the DSpark Engine is a K0 round.
    void log_round(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> published,
                   bool speculative) noexcept {
        namespace spec = runtime::speculation;
        std::array<spec::SpeculationLogRecord, kMaxLanes + 1> logged;
        const std::uint64_t batch = ++logged_batch;
        const std::size_t k       = speculative ? static_cast<std::size_t>(spec_width) - 1 : 0;
        const bool helper         = !program.options().expert_helper_pcis.empty();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const LaneRecord& entry = records.at(lanes[row]);
            const auto count        = static_cast<std::int32_t>(published[row]);
            spec::LoggedSpeculationRound item{
                .request     = entry.request_id,
                .batch       = batch,
                .concurrency = lanes.size(),
                .helper      = helper,
                .k           = k,
                .extent      = speculative ? entry.round_extent : 0,
                .accepted    = speculative ? std::min(entry.round_accepted, count) : 0,
                .published   = count,
                .full_walk   = count == (speculative ? entry.round_count : 1),
                .sampler = spec::logged_sampler(entry.sampling.temperature, entry.sampling.p_less)};
            if (picker) { item.draft_hop0_exposure = entry.draft.hazard_exposure[0]; }
            std::copy_n(entry.round_top1.begin(), k, item.top1.begin());
            logged.at(row) = item;
        }
        const std::string_view role =
            round_choice.role == runtime::AdaptiveRoundRole::PoolProbe     ? "pool_probe"
            : round_choice.role == runtime::AdaptiveRoundRole::TimingProbe ? "timing_probe"
                                                                           : "selected";
        logged.at(lanes.size()) = spec::LoggedRoundTiming{
            .batch       = batch,
            .concurrency = lanes.size(),
            .k           = k,
            .helper      = helper,
            .replay_ms   = round_timing.settled_seconds() * 1e3,
            .transfers   = false,
            .draft = spec::LoggedDraftTiming{.draft_ms      = round_timing.draft_seconds * 1e3,
                                             .settlement_ms = round_timing.settlement_seconds * 1e3,
                                             .graph_preparations = round_timing.graph_preparations,
                                             .graph_evictions    = round_timing.graph_evictions,
                                             .graph_recaptures   = round_timing.graph_recaptures,
                                             .role               = role}};
        speculation_log->submit(std::span(logged).first(lanes.size() + 1));
    }

    DeviceContext& device;
    const std::uint32_t capacity;
    // The last use_tick handed out.
    std::uint64_t use_clock = 0;
    const bool dspark;
    const std::uint32_t ceiling;
    std::optional<DsparkDraftPicker> picker;
    // --kv-ram-system-prompts: the RAM tier's system-prompt entries at most (0: none).
    const std::uint32_t system_prompt_limit;
    // --speculation-log (null without it) and its batch counter.
    std::unique_ptr<runtime::speculation::SpeculationLog> speculation_log;
    std::uint64_t logged_batch = 0;
    DsparkRoundTiming round_timing;
    Program program;
    // The host KV tiers (kv_tiers_impl.h), with --kv-ram-capacity only. The images outlive the
    // tiers, whose copies read and write them; the disk tier reads the RAM tier.
    std::unique_ptr<HostPinnedArena> tier_images;
    std::vector<TierLane> tier_lanes;
    std::unique_ptr<tier::HostTiers> tiers;
    // The pending round is a DSpark round of verify width spec_width.
    bool pending_speculative = false;
    runtime::AdaptiveChainProbe round_choice{.arm  = 0,
                                             .role = runtime::AdaptiveRoundRole::Selected};
    std::uint32_t round_length_tokens = 0;
    std::int32_t spec_width           = 0;
    std::array<TokenId, std::size_t{kMaxLanes} * (kDsparkBlock + 1)> spec_tokens{};
    // The pending DSpark round's log probabilities, rows in the executor's order, when a row
    // reports them (RoundLogprobs: [B][width] and [B][width][kMaximumTopLogprobs]).
    std::array<float, std::size_t{kMaxLanes} * (kDsparkBlock + 1)> spec_logprobs{};
    std::array<TokenId, std::size_t{kMaxLanes} * (kDsparkBlock + 1) * kMaximumTopLogprobs>
        spec_top_ids{};
    std::array<float, std::size_t{kMaxLanes} * (kDsparkBlock + 1) * kMaximumTopLogprobs>
        spec_top_logprobs{};
    std::array<std::int32_t, kMaxLanes> spec_extents{};
    std::array<float, kMaxLanes> spec_temperatures{};
    std::array<std::uint8_t, kMaxLanes> spec_masked{};
    std::array<std::uint32_t, kMaxLanes> spec_members{};
    // Scratch of a constrained row's root eligibility check.
    std::array<std::uint32_t, kAllowedTokenWords> root_words{};
    std::array<LaneRecord, kMaxLanes> records{};
    // The executor lanes of a sampling call's rows, read by its mask fill.
    std::array<std::uint32_t, 1> prefill_rows{};
    std::array<std::uint8_t, kMaxLanes> decode_masked{};

    // The pending decode round, rows in the executor's membership order.
    std::size_t pending_size = 0;
    std::array<std::uint32_t, kMaxLanes> pending_members{};
    std::array<Lane, kMaxLanes> decode_lanes{};
    std::array<TokenId, kMaxLanes> decode_inputs{};
    std::array<SampledToken, kMaxLanes> decode_next{};
    std::array<TokenId, kMaxLanes> round_tokens{};
    std::array<std::int32_t, kMaxLanes> round_counts{};
    std::array<float, kMaxLanes> round_logprobs{};
    static constexpr std::size_t kTopSlots = std::size_t{kMaxLanes} * kMaximumTopLogprobs;
    std::array<TokenId, kTopSlots> round_top_ids{};
    std::array<float, kTopSlots> round_top_logprobs{};
};

EngineProgram::EngineProgram(const LoadedModel& model, const EngineOptions& options,
                             DeviceContext& device)
    : impl_(std::make_unique<Impl>(model, options, device)) {}

EngineProgram::~EngineProgram() = default;

bool EngineProgram::has_decode_expert_refill() const noexcept {
    return impl_->program.has_decode_expert_refill();
}

void EngineProgram::poll_decode_expert_refill() { impl_->program.poll_decode_expert_refill(); }

std::optional<std::chrono::milliseconds> EngineProgram::poll_idle_expert_movement() {
    if (!impl_->program.poll_idle_expert_movement()) { return std::nullopt; }
    return std::chrono::milliseconds(1);
}

std::optional<std::chrono::milliseconds> EngineProgram::recheck_experts() {
    return impl_->program.recheck_experts();
}

RequestBasePlan
EngineProgram::plan_request_base(const PreparedPrompt& prompt,
                                 const runtime::ResolvedExecutionOptions& options) const {
    const std::span<const TokenId> tokens = prompt.token_ids();
    if (tokens.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (tokens.size() > impl_->capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    if (options.capture_context_checkpoint) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder has no context checkpoints");
    }
    if (options.suppressed_token_count > ops::SamplingConfig::kMaximumSuppressedTokens) {
        throw std::invalid_argument("too many suppressed sampling tokens");
    }
    RequestBasePlan base;
    runtime::RequestPlanSummary& summary = base.summary_;
    summary.prompt_tokens                = static_cast<std::uint32_t>(tokens.size());
    summary.requested_output_tokens      = options.requested_output_tokens;
    const std::uint32_t capacity_output  = impl_->capacity - summary.prompt_tokens + 1U;
    summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                          ? FinishReason::OutputLimit
                                          : FinishReason::ContextCapacity;
    // Every output token but the last is appended to the lane.
    base.reserve_tokens_ =
        summary.prompt_tokens + std::max(summary.effective_output_tokens, 1U) - 1U;
    summary.lifetime_admission = runtime::AdmissionResources{
        .active_lanes     = 1,
        .main_kv_pages    = static_cast<std::uint32_t>(pages_for(base.reserve_tokens_)),
        .backend_kv_pages = 0,
    };
    summary.admission            = summary.lifetime_admission;
    summary.window_output_tokens = summary.effective_output_tokens;
    summary.transient_bytes      = 0;
    summary.transient_alignment  = 1;
    if (impl_->tiers && impl_->system_prompt_limit != 0) {
        base.system_frontier_ = prompt.system_prompt_frontier();
    }
    base.prefill_step_ = static_cast<std::uint32_t>(impl_->program.options().prefill_step);
    // One quantum per prefill step (super-chunk, ending early at the system frontier) and per
    // decoded token after the first. Each recovery retry can re-prefill and decode the full
    // original allowance; admission must not pledge that work to a protected head.
    summary.service_work_quanta =
        prefill_steps(summary.prompt_tokens, 0, base.system_frontier_, base.prefill_step_) +
        (summary.effective_output_tokens == 0 ? 0U : summary.effective_output_tokens - 1U);
    if (const auto recovery = prompt.generation_recovery_context()) {
        summary.service_work_quanta +=
            recovery->attempt_bound() *
            (prefill_steps(base.reserve_tokens_, 0, base.system_frontier_, base.prefill_step_) +
             2ULL + summary.effective_output_tokens);
    }

    base.sampling_ = options.sampling;
    base.suppressed_tokens_.reserve(options.suppressed_token_count);
    for (std::uint32_t i = 0; i < options.suppressed_token_count; ++i) {
        const TokenId token = options.suppressed_token_ids.at(i);
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument("suppressed sampling token is outside the vocabulary");
        }
        base.suppressed_tokens_.push_back(token);
    }
    base.token_logprobs_  = options.token_logprobs;
    base.retain_          = options.allow_prefix_reuse;
    base.reuse_           = options.allow_prefix_reuse && !options.force_cold_prefill;
    base.cache_write_     = options.cache_write;
    base.recovery_splice_ = prompt.recovery_splice();
    Program::validate_sampling(
        lane_sampling(base.sampling_, base.suppressed_tokens_, base.token_logprobs_));
    return base;
}

std::uint32_t EngineProgram::longest_kept_prefix(const PreparedPrompt& prompt) const {
    const std::span<const TokenId> tokens = prompt.token_ids();
    std::uint32_t longest = impl_->tiers ? impl_->tiers->ram().longest_shared_prefix(tokens) : 0;
    for (const Impl::LaneRecord& entry : impl_->records) {
        if (entry.phase != Impl::Phase::Retained) { continue; }
        const auto shared = std::ranges::mismatch(tokens, entry.tokens).in1 - tokens.begin();
        longest           = std::max(longest, static_cast<std::uint32_t>(shared));
    }
    return longest;
}

RequestPlan EngineProgram::plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                                 const RequestBasePlan& base) const {
    RequestPlan plan;
    plan.base_ = base;
    plan.lane_ = lane;
    if (lane >= static_cast<std::uint32_t>(impl_->program.lanes()) || !base.reuse_) { return plan; }
    const Impl::LaneRecord& entry = impl_->records.at(lane);
    if (entry.phase != Impl::Phase::Retained || !entry.lane) { return plan; }
    // Exact-prefix reuse at the retained frontier, or else at the lane's turn checkpoint (its
    // last prompt's turn frontier). The windows hold no other frontier. The append must produce
    // a new last position.
    const std::span<const TokenId> incoming = prompt.token_ids();
    const auto extends                      = [&](std::size_t frontier) {
        return frontier > 0 &&
               incoming.size() >=
                   frontier + static_cast<std::size_t>(Program::minimum_held_append()) &&
               std::equal(entry.tokens.begin(),
                          entry.tokens.begin() + static_cast<std::ptrdiff_t>(frontier),
                          incoming.begin());
    };
    std::size_t frontier       = entry.tokens.size();
    PrefixReusePath reuse_path = PrefixReusePath::AppendAtFrontier;
    const auto checkpoint      = impl_->program.checkpoint(*entry.lane);
    // Prefer the original turn checkpoint on a retry, even if the prompt also extends a
    // rejected batch at the live frontier. The branch must not replace that turn checkpoint.
    if ((base.recovery_splice_ || !extends(frontier)) && checkpoint &&
        extends(static_cast<std::size_t>(*checkpoint))) {
        frontier   = static_cast<std::size_t>(*checkpoint);
        reuse_path = PrefixReusePath::RestoreTurnCheckpoint;
    } else if (!extends(frontier)) {
        return plan;
    }
    // A disposable turn forks the retained lane into another lane, which needs a second lane and
    // room for the fork beside its source. Where the Engine can never provide both (one lane, or
    // a pool smaller than the source plus the fork), the turn runs cold, which may release the
    // retained state; with a RAM tier the release stores it there first.
    if (!base.cache_write_ &&
        (impl_->program.lanes() == 1 ||
         pages_for(base.reserve_tokens_) + impl_->retained_pages(entry) >
             static_cast<std::uint64_t>(impl_->program.kv_capacity_pages()))) {
        return plan;
    }
    runtime::RequestPlanSummary& summary = plan.base_.summary_;
    summary.reusable_prompt_tokens       = static_cast<std::uint32_t>(frontier);
    summary.reuse_source                 = PrefixReuseSource::VramResident;
    summary.disk_reuse_path              = reuse_path;
    // The suffix's prefill steps replace the prompt's; finalization is one step at least.
    summary.service_work_quanta -=
        prefill_steps(summary.prompt_tokens, 0, plan.base_.system_frontier_, base.prefill_step_);
    summary.service_work_quanta +=
        prefill_steps(summary.prompt_tokens, summary.reusable_prompt_tokens,
                      plan.base_.system_frontier_, base.prefill_step_);
    return plan;
}

bool EngineProgram::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= static_cast<std::uint32_t>(impl_->program.lanes())) { return false; }
    const Impl::LaneRecord& entry = impl_->records.at(lane);
    if (consumes_retained_lane(lane, plan)) {
        return entry.phase == Impl::Phase::Retained && entry.lane &&
               impl_->program.can_reopen(*entry.lane, resume_image(plan),
                                         plan.base_.reserve_tokens_);
    }
    return entry.phase == Impl::Phase::Idle && impl_->program.can_admit(plan.base_.reserve_tokens_);
}

bool EngineProgram::can_admit_lane_after_releasing(
    std::uint32_t lane, const RequestPlan& plan,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    const auto lanes = static_cast<std::uint32_t>(impl_->program.lanes());
    if (lane >= lanes) { return false; }
    const Impl::LaneRecord& entry = impl_->records.at(lane);
    if (entry.phase != Impl::Phase::Idle && entry.phase != Impl::Phase::Retained) { return false; }
    const bool fork = forks_retained_lane(plan);
    // A fork reads its source, so the source can be neither its destination nor released.
    if (fork && plan.lane_ == lane) { return false; }
    if (consumes_retained_lane(lane, plan) && entry.phase != Impl::Phase::Retained) {
        return false;
    }
    // A fork's source is never released.
    std::array<std::uint32_t, kMaxLanes> victims{};
    std::size_t count = 0;
    for (const std::uint32_t victim : release_lanes) {
        if (!(fork && victim == plan.lane_) && count < victims.size()) {
            victims.at(count++) = victim;
        }
    }
    return kv_fits_after_releasing(
        lane,
        {.active_lanes     = 1,
         .main_kv_pages    = static_cast<std::uint32_t>(pages_for(plan.base_.reserve_tokens_)),
         .backend_kv_pages = 0},
        std::span(victims).first(count));
}

bool EngineProgram::kv_fits_after_releasing(
    std::uint32_t lane, const runtime::AdmissionResources& resources,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    const auto lanes = static_cast<std::uint32_t>(impl_->program.lanes());
    if (lane >= lanes || resources.backend_kv_pages != 0) { return false; }
    // The lane's own pages count whatever its phase: a consumed or active continuation keeps
    // them and any other admission releases them first.
    const Impl::LaneRecord& entry = impl_->records.at(lane);
    std::uint64_t available =
        static_cast<std::uint64_t>(impl_->program.kv_free_pages()) +
        (entry.lane ? pages_for(static_cast<std::uint64_t>(impl_->program.reserved(*entry.lane)))
                    : 0);
    std::array<bool, kMaxLanes> counted{};
    counted.at(lane) = true;
    for (const std::uint32_t victim : release_lanes) {
        if (victim >= lanes || counted.at(victim)) { continue; }
        counted.at(victim) = true;
        available += impl_->retained_pages(impl_->records.at(victim));
    }
    return resources.main_kv_pages <= available;
}

bool EngineProgram::retained_lane_extended_by(std::uint32_t lane,
                                              const RequestPlan& plan) const noexcept {
    // plan_request_for_lane plans a VRAM reuse only at the lane's retained frontier or its turn
    // checkpoint (the last prompt's turn frontier), so a nonzero VRAM reuse of this lane always
    // extends its last prompt through the turn checkpoint.
    return has_retained_lane(lane) && plan.lane_ == lane &&
           plan.summary().reuse_source == PrefixReuseSource::VramResident &&
           plan.summary().reusable_prompt_tokens != 0;
}

bool EngineProgram::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                           const RequestPlan& plan) const noexcept {
    std::array<std::uint32_t, kMaxLanes> victims{};
    const auto count = static_cast<std::uint32_t>(impl_->program.lanes());
    for (std::uint32_t i = 0; i < count; ++i) { victims.at(i) = i; }
    return can_admit_lane_after_releasing(lane, plan, std::span(victims).first(count));
}

bool EngineProgram::consumes_retained_lane(std::uint32_t lane, const RequestPlan& plan) noexcept {
    return plan.base_.cache_write_ && plan.lane_ == lane &&
           plan.summary().reuse_source == PrefixReuseSource::VramResident;
}

bool EngineProgram::forks_retained_lane(const RequestPlan& plan) noexcept {
    return !plan.base_.cache_write_ &&
           plan.summary().reuse_source == PrefixReuseSource::VramResident;
}

runtime::AdmissionResources EngineProgram::admission_capacity() const noexcept {
    return runtime::AdmissionResources{
        .active_lanes     = static_cast<std::uint32_t>(impl_->program.lanes()),
        .main_kv_pages    = static_cast<std::uint32_t>(impl_->program.kv_capacity_pages()),
        .backend_kv_pages = 0,
    };
}

runtime::PrefillStepResult
EngineProgram::start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan&& plan,
                                  runtime::TransientRegion transient, runtime::PrefillPace pace,
                                  const OutputSession* output) {
    Impl::LaneRecord& entry = impl_->record(lane);
    const RequestPlan owned = std::move(plan);
    if (transient) {
        throw std::logic_error("deepseek-v4.1-flash prefill plan does not match its lane");
    }
    const PreparedPrompt owned_prompt     = std::move(prompt);
    const std::span<const TokenId> tokens = owned_prompt.token_ids();
    const RequestBasePlan& base           = owned.base_;
    if (tokens.size() != base.summary_.prompt_tokens) {
        throw std::logic_error("deepseek-v4.1-flash prefill prompt differs from its plan");
    }
    const std::uint32_t reuse = owned.summary().reusable_prompt_tokens;
    const bool at_checkpoint =
        owned.summary().disk_reuse_path == PrefixReusePath::RestoreTurnCheckpoint;
    // The continuation a reusing plan names must still be the lane's state: the retained lane it
    // consumes (at its frontier, or at its turn checkpoint), the fork fork_retained_lane made, or
    // the host tier entry restore_ram_entry or restore_disk_entry copied in.
    const auto holds_prefix = [&] {
        const bool frontier = at_checkpoint
                                  ? entry.lane && impl_->program.checkpoint(*entry.lane) ==
                                                      std::optional<std::int64_t>(reuse)
                                  : entry.tokens.size() == reuse;
        return frontier && entry.tokens.size() >= reuse &&
               std::equal(entry.tokens.begin(), entry.tokens.begin() + reuse, tokens.begin());
    };
    entry.sampling = lane_sampling(base.sampling_, base.suppressed_tokens_, base.token_logprobs_);
    // The published token after the resumed frontier that the lane's state did not append: a
    // retained lane's own at its frontier, a restored entry's (set by its restore), none at a
    // checkpoint.
    TokenId resumed_next_input = 0;
    if (reuse == 0) {
        if (entry.phase != Impl::Phase::Idle || entry.lane || owned.lane_ != lane) {
            throw std::logic_error("deepseek-v4.1-flash cold prefill lane is occupied");
        }
        entry.lane = impl_->program.open_lane(base.reserve_tokens_, entry.sampling);
        if (!entry.lane) {
            throw std::logic_error("deepseek-v4.1-flash admitted a lane the Program cannot open");
        }
    } else if (host_reuse(owned)) {
        if (entry.phase != Impl::Phase::Restored || !entry.lane || entry.tokens.size() != reuse ||
            !std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) {
            throw std::logic_error("deepseek-v4.1-flash host restore lost its winning plan");
        }
        try {
            entry.draft = impl_->load_restored_image(entry);
        } catch (...) {
            impl_->close(entry);
            throw;
        }
        resumed_next_input = entry.next_input;
    } else if (forks_retained_lane(owned)) {
        // A fork holds exactly its frontier's tokens at its live position.
        if (entry.phase != Impl::Phase::Forked || owned.lane_ == lane ||
            entry.tokens.size() != reuse ||
            !std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) {
            throw std::logic_error("deepseek-v4.1-flash fork plan does not match its lane");
        }
    } else {
        if (entry.phase != Impl::Phase::Retained || !entry.lane ||
            !consumes_retained_lane(lane, owned) || !holds_prefix()) {
            throw std::logic_error("deepseek-v4.1-flash retained plan lost its source");
        }
        impl_->leave_retention(entry);
        if (!at_checkpoint) { resumed_next_input = entry.next_input; }
        if (!impl_->program.reopen_lane(*entry.lane, resume_image(owned), base.reserve_tokens_,
                                        entry.sampling)) {
            throw std::logic_error("deepseek-v4.1-flash admitted a continuation without pages");
        }
    }
    // Preserve the resumed image's evidence for rollback, not the attenuated evidence of the
    // request that is about to append. Checkpoint rewinds have no frontier evidence.
    const auto path = owned.summary().disk_reuse_path;
    const runtime::AdaptiveDraftState resumed_draft =
        reuse != 0 && path == PrefixReusePath::AppendAtFrontier ? entry.draft
                                                                : runtime::AdaptiveDraftState{};
    const auto law = entry.sampling.temperature <= 0.0F ? runtime::AdaptiveDraftLaw::Greedy
                     : entry.sampling.p_less            ? runtime::AdaptiveDraftLaw::PLess
                                                        : runtime::AdaptiveDraftLaw::Sampled;
    entry.draft =
        impl_->picker ? dspark_turn_prior(resumed_draft, law, path) : runtime::AdaptiveDraftState{};
    entry.calibration = {};
    entry.prompt.assign(tokens.begin(), tokens.end());
    entry.tokens.clear();
    entry.generated.clear();
    entry.appended       = reuse;
    entry.output         = output;
    entry.reserve_tokens = base.reserve_tokens_;
    // A disposable turn suppresses future-reuse captures: its retained branch has no turn
    // checkpoint, so no later request resumes it below its frontier. A splice that rewinds its own
    // retained lane to the turn checkpoint keeps it: that checkpoint predates the request (the
    // retried prompt's), and the client's next turn extends it. A splice resumed anywhere else
    // takes its own, as any prompt does.
    entry.turn_checkpoint = !base.cache_write_ ? TurnCheckpoint::Skip
                            : base.recovery_splice_ && at_checkpoint &&
                                    owned.summary().reuse_source == PrefixReuseSource::VramResident
                                ? TurnCheckpoint::KeepExisting
                                : TurnCheckpoint::Capture;
    entry.turn_frontier   = owned_prompt.turn_frontier();
    entry.token_logprobs  = base.token_logprobs_;
    entry.allow_reuse     = base.retain_;
    entry.cache_write     = base.cache_write_;
    entry.revert.reset();
    entry.typical_cycle_reasoning = false;
    entry.timings                 = {};
    entry.stats                   = {};
    if (impl_->dspark) {
        entry.stats.backend      = SpeculativeBackend::DSpark;
        entry.stats.enabled      = true;
        entry.stats.draft_window = static_cast<std::uint32_t>(impl_->ceiling);
        entry.stats.accepted_per_position.assign(static_cast<std::size_t>(kDsparkBlock), 0);
        entry.stats.rounds_per_draft.assign(static_cast<std::size_t>(kDsparkBlock) + 1, 0);
    }
    entry.begin = runtime::BeginSummary{
        .prompt_tokens                  = base.summary_.prompt_tokens,
        .reused_prompt_tokens           = reuse,
        .prefix_reuse_path              = owned.summary().disk_reuse_path,
        .prefix_reuse_source            = owned.summary().reuse_source,
        .system_prompt_cache_hit_tokens = entry.system_restored ? reuse : 0U,
    };
    entry.system_restored = false;
    entry.system_frontier.reset();
    if (base.system_frontier_ && *base.system_frontier_ > reuse) {
        entry.system_frontier = base.system_frontier_;
    }
    entry.phase = Impl::Phase::Prefill;
    try {
        // A cache-writing continuation keeps the state it resumed as the lane's turn checkpoint
        // until its prompt completes, so a cancelled prefill can return the lane to it; a
        // checkpoint rewind already left it there. Disposable and cold requests have nothing to
        // return to.
        if (reuse != 0 && base.retain_ && base.cache_write_ && !forks_retained_lane(owned)) {
            const Lane continued = entry.lane.value();
            if (impl_->program.checkpoint(continued) != std::optional<std::int64_t>(reuse)) {
                impl_->program.checkpoint_position(continued);
            }
            entry.revert = Impl::LaneRecord::Revert{
                .frontier = reuse, .next_input = resumed_next_input, .draft = resumed_draft};
        }
        if (pace == runtime::PrefillPace::Shared && first_step_waits(base.prefill_step_)) {
            // The lane is ready; the executor runs decode rounds before advance_prefill_lane.
            runtime::PrefillStepResult waiting;
            waiting.summary             = entry.begin;
            waiting.host_input_consumed = true;
            return waiting;
        }
        return impl_->run_prefill_step(entry);
    } catch (...) {
        impl_->close(entry);
        throw;
    }
}

runtime::PrefillStepResult EngineProgram::advance_prefill_lane(std::uint32_t lane,
                                                               runtime::PrefillPace /*pace*/) {
    return impl_->run_prefill_step(impl_->record(lane));
}

runtime::BatchedGeneratedRound
EngineProgram::decode_batch(std::span<const std::uint32_t> lanes,
                            std::span<const runtime::RoundBudget> budgets,
                            std::span<const std::uint64_t> request_ids) {
    Impl& self = *impl_;
    if (lanes.empty() || lanes.size() > static_cast<std::size_t>(self.program.lanes()) ||
        budgets.size() != lanes.size() ||
        (!request_ids.empty() && request_ids.size() != lanes.size())) {
        throw std::invalid_argument("deepseek-v4.1-flash decode membership is invalid");
    }
    if (self.pending_size != 0) {
        throw std::logic_error("deepseek-v4.1-flash decode round is unresolved");
    }
    const std::size_t batch = lanes.size();
    bool logprobs           = false;
    bool any_masked         = false;
    // Rows whose first sampled token excludes a cycle continuation (cycle_exclusions).
    std::array<bool, kMaxLanes> excluded{};
    for (std::size_t row = 0; row < batch; ++row) {
        Impl::LaneRecord& entry = self.record(lanes[row]);
        if (std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row),
                      lanes[row]) != lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("deepseek-v4.1-flash decode repeats a lane");
        }
        if (entry.phase != Impl::Phase::Ready || !entry.lane ||
            budgets[row].generated_tokens_remaining == 0 ||
            self.program.position(*entry.lane) >= self.program.reserved(*entry.lane)) {
            throw std::logic_error("deepseek-v4.1-flash decode row is not decode-ready");
        }
        excluded.at(row)           = self.arm_typical_exclude(entry);
        self.decode_masked.at(row) = Impl::masked(entry) ? 1U : 0U;
        any_masked                 = any_masked || self.decode_masked.at(row) != 0;
        self.decode_lanes.at(row)  = *entry.lane;
        self.decode_inputs.at(row) = entry.sampled.token;
        logprobs                   = logprobs || entry.token_logprobs;
        entry.request_id           = request_ids.empty() ? 0 : request_ids[row];
    }
    // A DSpark round reports each licensed token's log probability from its verify column.
    if (self.dspark) {
        if (std::optional<runtime::BatchedGeneratedRound> round =
                self.speculative_round(lanes, budgets)) {
            // A failed row reports no exclusion: its token is never published.
            for (std::size_t row = 0; row < batch; ++row) {
                round->cycle_exclusions.at(row) = excluded.at(row) && !round->row_errors.at(row);
            }
            return *round;
        }
    }
    // Plain rounds skip the exchange; a round with any constrained row fills its masks on the
    // host while the forward runs.
    const RoundMasks masks{.masked = std::span<const std::uint8_t>(self.decode_masked).first(batch),
                           .fill   = self.mask_fill(lanes)};
    const auto sample        = self.timing_sample();
    const auto graphs_before = self.program.graph_activity();
    const auto started       = Clock::now();
    self.program.decode(std::span<const Lane>(self.decode_lanes).first(batch),
                        std::span<const TokenId>(self.decode_inputs).first(batch),
                        std::span<SampledToken>(self.decode_next).first(batch),
                        any_masked ? &masks : nullptr);
    const double seconds = seconds_since(started);
    runtime::BatchedGeneratedRound round;
    // A mask failure other than a RequestError is a broken invariant: it fails the Engine before
    // any record changes.
    const std::span<const std::exception_ptr> mask_errors =
        any_masked ? self.program.mask_errors().first(batch)
                   : std::span<const std::exception_ptr>{};
    for (const std::exception_ptr& error : mask_errors) {
        if (error && !request_error(error)) { std::rethrow_exception(error); }
    }
    std::size_t pending = 0;
    for (std::size_t row = 0; row < batch; ++row) {
        Impl::LaneRecord& entry = self.records.at(lanes[row]);
        entry.timings.decode_seconds += seconds;
        if (!mask_errors.empty() && mask_errors[row]) {
            // The row sampled unrestricted, so its token is discarded: it fails alone, holds no
            // pending round and its lane is released, as row_errors requires.
            round.row_errors.at(row) = mask_errors[row];
            excluded.at(row)         = false;
            self.close(entry);
            continue;
        }
        entry.sampled                    = self.decode_next.at(row);
        entry.phase                      = Impl::Phase::Sampled;
        self.pending_members.at(pending) = lanes[row];
        ++pending;
        self.round_tokens.at(row) = entry.sampled.token;
        self.round_counts.at(row) = 1;
        if (logprobs) {
            self.round_logprobs.at(row) = entry.sampled.logprob;
            std::copy(entry.sampled.top_ids.begin(), entry.sampled.top_ids.end(),
                      self.round_top_ids.begin() +
                          static_cast<std::ptrdiff_t>(row * kMaximumTopLogprobs));
            std::copy(entry.sampled.top_logprobs.begin(), entry.sampled.top_logprobs.end(),
                      self.round_top_logprobs.begin() +
                          static_cast<std::ptrdiff_t>(row * kMaximumTopLogprobs));
        }
    }
    self.note_decode_forward(
        seconds, pending != batch ? runtime::AdaptiveTimingSample::Clamped : sample, graphs_before);
    self.pending_size = pending;
    std::copy_n(excluded.begin(), batch, round.cycle_exclusions.begin());
    round.tokens     = std::span<const TokenId>(self.round_tokens).first(batch);
    round.row_counts = std::span<const std::int32_t>(self.round_counts).first(batch);
    round.row_stride = 1;
    if (logprobs) {
        round.logprobs = runtime::RoundLogprobs{
            .token_logprobs = std::span<const float>(self.round_logprobs).first(batch),
            .top_ids =
                std::span<const TokenId>(self.round_top_ids).first(batch * kMaximumTopLogprobs),
            .top_logprobs =
                std::span<const float>(self.round_top_logprobs).first(batch * kMaximumTopLogprobs),
        };
    }
    return round;
}

bool EngineProgram::speculation_logging() const noexcept {
    return impl_->speculation_log != nullptr;
}

void EngineProgram::log_request_completion(std::uint64_t request, std::uint32_t prompt_tokens,
                                           std::size_t output_tokens,
                                           const ResolvedSamplingParameters& sampling,
                                           std::optional<FinishReason> reason) noexcept {
    namespace spec = runtime::speculation;
    if (!impl_->speculation_log) { return; }
    const spec::SpeculationLogRecord record = spec::LoggedSpeculationRequest{
        .request       = request,
        .prompt_tokens = prompt_tokens,
        .output_tokens = output_tokens,
        .sampler       = spec::logged_sampler(sampling.temperature, sampling.p_less),
        .temperature   = sampling.temperature,
        .outcome       = !reason                              ? spec::LoggedOutcome::Failed
                         : *reason == FinishReason::Cancelled ? spec::LoggedOutcome::Cancelled
                                                              : spec::LoggedOutcome::Completed};
    impl_->speculation_log->submit(std::span(&record, 1));
}

std::uint32_t EngineProgram::prefill_remaining_tokens(std::uint32_t lane) const {
    const Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Prefill) { return 0; }
    return static_cast<std::uint32_t>(entry.prompt.size() - entry.appended);
}

bool EngineProgram::prefill_suspendable(std::uint32_t lane) const {
    return impl_->record(lane).phase == Impl::Phase::Prefill;
}

void EngineProgram::resume_prefill_lane(std::uint32_t lane) const {
    if (impl_->record(lane).phase != Impl::Phase::Prefill) {
        throw std::logic_error("deepseek-v4.1-flash resumed a lane that is not prefilling");
    }
}

void EngineProgram::set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled) {
    impl_->record(lane).typical_cycle_reasoning = enabled;
}

void EngineProgram::set_suppressed_tokens_lane(std::uint32_t lane,
                                               std::span<const TokenId> tokens) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if (!entry.lane) { throw std::logic_error("deepseek-v4.1-flash lane is not open"); }
    entry.sampling.suppressed_tokens.assign(tokens.begin(), tokens.end());
    impl_->program.set_sampling(*entry.lane, entry.sampling);
}

void EngineProgram::clear_suppressed_tokens_lane(std::uint32_t lane) {
    set_suppressed_tokens_lane(lane, {});
}

void EngineProgram::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::PrefillSampled || !entry.lane) {
        throw std::logic_error("deepseek-v4.1-flash prefill lane has no sampled token");
    }
    entry.timings.prefill_seconds += impl_->program.accept_prefill(*entry.lane);
    entry.revert.reset();
    entry.generated.push_back(entry.sampled.token);
    entry.phase = Impl::Phase::Ready;
    if (terminal) { (void)impl_->retain(entry); }
}

void EngineProgram::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                          std::span<const std::uint32_t> accepted_tokens,
                                          std::span<const std::uint8_t> terminal,
                                          std::span<const std::uint8_t> cancelled,
                                          std::span<const std::uint8_t> rejected) {
    Impl& self = *impl_;
    if (lanes.empty() || lanes.size() != self.pending_size ||
        accepted_tokens.size() != lanes.size() || terminal.size() != lanes.size() ||
        cancelled.size() != lanes.size() ||
        (!rejected.empty() && rejected.size() != lanes.size())) {
        throw std::invalid_argument("deepseek-v4.1-flash resolution differs from its round");
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const Impl::LaneRecord& entry = self.record(lanes[row]);
        const bool cancel             = cancelled[row] != 0;
        const std::uint32_t produced =
            self.pending_speculative ? static_cast<std::uint32_t>(entry.round_count) : 1U;
        if (lanes[row] != self.pending_members.at(row) || entry.phase != Impl::Phase::Sampled ||
            accepted_tokens[row] > produced || (!rejected.empty() && rejected[row] != 0) ||
            (cancel && (accepted_tokens[row] != 0 || terminal[row] == 0)) ||
            (!cancel && accepted_tokens[row] == 0 && terminal[row] != 0)) {
            throw std::logic_error("deepseek-v4.1-flash publication is not a valid round prefix");
        }
    }
    const bool speculative = std::exchange(self.pending_speculative, false);
    self.pending_size      = 0;
    if (speculative) {
        std::array<std::int32_t, kMaxLanes> published{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            published.at(row) = static_cast<std::int32_t>(accepted_tokens[row]);
        }
        const auto started = Clock::now();
        self.program.resolve_speculation(
            std::span<const std::int32_t>(published).first(lanes.size()));
        self.round_timing.settlement_seconds = seconds_since(started);
    }
    if (self.picker) {
        const auto arm = speculative ? static_cast<std::uint32_t>(self.spec_width - 1) : 0U;
        self.picker->observe_time(static_cast<std::uint32_t>(lanes.size()), arm,
                                  self.round_length_tokens, self.round_timing);
    }
    if (self.speculation_log) { self.log_round(lanes, accepted_tokens, speculative); }
    if (speculative) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            Impl::LaneRecord& entry = self.record(lanes[row]);
            entry.timings.decode_seconds += self.round_timing.settlement_seconds;
            if (accepted_tokens[row] != 0) {
                entry.generated.insert(entry.generated.end(), entry.round_tokens.begin(),
                                       entry.round_tokens.begin() + accepted_tokens[row]);
                self.settle_speculative(entry, accepted_tokens[row]);
            }
        }
    } else if (self.dspark) {
        // A plain round of a DSpark Engine drafted nothing.
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            Impl::LaneRecord& entry = self.record(lanes[row]);
            if (accepted_tokens[row] != 0) {
                runtime::speculation::record_chain_round(entry.stats, 0, 0);
                ++entry.stats.rounds_per_draft.at(0);
                entry.stats.live_draft_tokens = 0;
                if (self.picker) {
                    self.picker->observe_row(entry.draft, self.round_choice, 0, 0, 0, 1, 1);
                }
            }
        }
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        Impl::LaneRecord& entry = self.record(lanes[row]);
        if (!speculative && accepted_tokens[row] != 0) {
            entry.generated.push_back(entry.sampled.token);
        }
        // An aborted or cancelled row published nothing. Its round appended only the input
        // (the anchor in a speculative round), so its state ends at its last published token.
        if (terminal[row] != 0) {
            (void)self.retain(entry);
        } else {
            entry.phase = Impl::Phase::Ready;
        }
    }
}

ToolTokenSource EngineProgram::tool_token_source(std::uint32_t lane, std::uint32_t index,
                                                 std::uint32_t row_stride) const {
    if (row_stride == 1) { return ToolTokenSource::Decode; }
    const auto& entry = impl_->record(lane);
    if (entry.round_extent == 0) { return ToolTokenSource::Decode; }
    if (index < static_cast<std::uint32_t>(entry.round_accepted)) { return ToolTokenSource::Draft; }
    return entry.round_accepted == entry.round_extent ? ToolTokenSource::Bonus
                                                      : ToolTokenSource::Correction;
}

bool EngineProgram::retain_reusable_lane(std::uint32_t lane) {
    return impl_->retain(impl_->record(lane));
}

bool EngineProgram::copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                         std::vector<TokenId>& tokens,
                                         std::uint32_t& rewrite_frontier) const {
    tokens.clear();
    rewrite_frontier              = 0;
    const Impl::LaneRecord& entry = impl_->record(lane);
    const bool retained           = entry.phase == Impl::Phase::Retained;
    const bool active = entry.phase == Impl::Phase::Ready || entry.phase == Impl::Phase::Sampled;
    if ((!retained && !active) || !entry.lane || !entry.allow_reuse) { return false; }
    const auto& ledger = retained ? entry.tokens : entry.prompt;
    if (ledger.size() < prompt_tokens) { return false; }
    tokens.assign(ledger.begin(), ledger.begin() + prompt_tokens);
    if (const std::optional<std::int64_t> checkpoint = impl_->program.checkpoint(*entry.lane);
        checkpoint && *checkpoint <= prompt_tokens) {
        rewrite_frontier = static_cast<std::uint32_t>(*checkpoint);
    }
    return true;
}

bool EngineProgram::revert_cancelled_prefill_lane(std::uint32_t lane) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if ((entry.phase != Impl::Phase::Prefill && entry.phase != Impl::Phase::PrefillSampled) ||
        !entry.lane || !entry.revert) {
        return false;
    }
    const Impl::LaneRecord::Revert revert = *entry.revert;
    if (impl_->program.checkpoint(*entry.lane) != std::optional<std::int64_t>(revert.frontier) ||
        entry.prompt.size() < revert.frontier) {
        throw std::logic_error("deepseek-v4.1-flash cancelled prefill lost its resumed state");
    }
    impl_->program.retain_at_checkpoint(*entry.lane);
    entry.tokens.assign(entry.prompt.begin(), entry.prompt.begin() + revert.frontier);
    entry.next_input = revert.next_input;
    entry.draft      = revert.draft;
    entry.revert.reset();
    entry.prompt.clear();
    entry.generated.clear();
    entry.output   = nullptr;
    entry.phase    = Impl::Phase::Retained;
    entry.use_tick = ++impl_->use_clock;
    return true;
}

void EngineProgram::cancel_prefill_lane(std::uint32_t lane) {
    if (!revert_cancelled_prefill_lane(lane)) { abort_lane(lane); }
}

bool EngineProgram::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < static_cast<std::uint32_t>(impl_->program.lanes()) &&
           impl_->records.at(lane).phase == Impl::Phase::Retained;
}

bool EngineProgram::retained_lane_cache_writable(std::uint32_t lane) const noexcept {
    return has_retained_lane(lane) && impl_->records.at(lane).cache_write;
}

bool EngineProgram::retained_lane_precedes(std::uint32_t left, std::uint32_t right) const noexcept {
    const auto lanes = static_cast<std::uint32_t>(impl_->program.lanes());
    if (left >= lanes || right >= lanes) { return false; }
    return Impl::retained_precedes(impl_->records.at(left), impl_->records.at(right));
}

void EngineProgram::fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                                       const RequestPlan& plan) {
    Impl::LaneRecord& to         = impl_->record(destination);
    Impl::LaneRecord& from       = impl_->record(source);
    const std::uint32_t frontier = plan.summary().reusable_prompt_tokens;
    const SlotImage image        = resume_image(plan);
    if (destination == source || from.phase != Impl::Phase::Retained || !from.lane ||
        to.phase != Impl::Phase::Idle || to.lane || !forks_retained_lane(plan) ||
        plan.lane_ != source ||
        (image == SlotImage::Live
             ? frontier != from.tokens.size()
             : impl_->program.checkpoint(*from.lane) != std::optional<std::int64_t>(frontier))) {
        throw std::logic_error(
            "deepseek-v4.1-flash fork requires an idle destination and its retained source");
    }
    const RequestBasePlan& base = plan.base_;
    to.lane                     = impl_->program.fork_lane(
        *from.lane, image, base.reserve_tokens_,
        lane_sampling(base.sampling_, base.suppressed_tokens_, base.token_logprobs_));
    if (!to.lane) {
        throw std::logic_error("deepseek-v4.1-flash admitted fork cannot open its destination");
    }
    to.phase = Impl::Phase::Forked;
    to.tokens.assign(from.tokens.begin(), from.tokens.begin() + frontier);
    if (image == SlotImage::Live) { to.draft = from.draft; }
    from.use_tick = ++impl_->use_clock;
}

void EngineProgram::evict_retained_lane(std::uint32_t lane) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase == Impl::Phase::Retained) { impl_->close(entry); }
}

void EngineProgram::abort_lane(std::uint32_t lane) noexcept {
    if (lane >= kMaxLanes) { return; }
    Impl& self = *impl_;
    // The executor aborts only once an outcome is decided (cancellation, a failed request, or
    // fail_all after a device fault). Releasing the Program lane issues device work; if that
    // fails, the device error is sticky and the next Program call reports it, while the record
    // is already Idle.
    try {
        self.close(self.records.at(lane));
        // NOLINTNEXTLINE(bugprone-empty-catch): reported by the next device call; see above.
    } catch (...) {}
}

qwen3_6::detail::KvGpuSnapshot EngineProgram::kv_gpu_snapshot() const noexcept {
    const Program& program = impl_->program;
    const auto pages       = static_cast<std::uint32_t>(program.kv_capacity_pages());
    const auto free_pages  = static_cast<std::uint32_t>(program.kv_free_pages());
    qwen3_6::detail::KvGpuSnapshot snapshot;
    snapshot.main = qwen3_6::detail::KvGpuPoolSnapshot{
        .page_group_count = pages,
        .entitled_pages   = pages - free_pages,
        .mapped_pages     = pages - free_pages,
        .free_pages       = free_pages,
    };
    return snapshot;
}

void EngineProgram::synchronize_all() { impl_->device.synchronize_all(); }

EngramStats EngineProgram::engram_stats() const noexcept { return impl_->program.engram_stats(); }

std::vector<ExpertHelperFaultStats> EngineProgram::expert_helper_faults() const {
    return impl_->program.expert_helper_faults();
}

SpeculativeStats EngineProgram::speculative_stats_lane(std::uint32_t lane) const noexcept {
    if (lane >= kMaxLanes) { return {}; }
    try {
        return impl_->records.at(lane).stats;
    } catch (...) {
        // Copying the per-position vectors can only fail on allocation.
        return {};
    }
}

GenerationTimings EngineProgram::generation_timings_lane(std::uint32_t lane) const noexcept {
    if (lane >= kMaxLanes) { return {}; }
    return impl_->records.at(lane).timings;
}

Program& EngineProgram::program() noexcept { return impl_->program; }

MemorySummary EngineProgram::memory_summary() const noexcept {
    const Program::Memory memory = impl_->program.memory();
    MemorySummary out;
    out.device      = impl_->device.device;
    out.max_context = impl_->capacity;
    out.kv_capacity =
        static_cast<std::uint32_t>(impl_->program.kv_capacity_pages() * ops::kCompressedPageTokens);
    const auto state = memory.state_slot_bytes + memory.state_pool_bytes + memory.lane_bytes;
    out.sequence     = ArenaMemorySummary{state, state, state};
    out.workspace =
        ArenaMemorySummary{memory.workspace_bytes, memory.workspace_bytes, memory.workspace_bytes};
    out.kv_payload_bytes   = memory.state_pool_bytes;
    out.expert_cache_bytes = memory.expert_device_bytes;
    out.expert_helper      = memory.expert_helper;
    return out;
}

ScoreResult EngineProgram::score(PreparedPrompt&& prompt, RequestPlan&& plan,
                                 runtime::TransientRegion transient, ScoreOptions options) {
    const RequestPlan owned = std::move(plan);
    if (transient) { throw std::logic_error("deepseek-v4.1-flash score has no transient region"); }
    if (options.schedule != ScoreSchedule::Prefill) {
        throw std::invalid_argument("deepseek-v4.1-flash scores only with the prefill schedule");
    }
    const auto started                    = Clock::now();
    const PreparedPrompt owned_prompt     = std::move(prompt);
    const std::span<const TokenId> tokens = owned_prompt.token_ids();
    const auto prompt_tokens              = static_cast<std::uint32_t>(tokens.size());
    if (prompt_tokens != owned.summary().prompt_tokens) {
        throw std::logic_error("deepseek-v4.1-flash score prompt differs from its plan");
    }
    const std::uint32_t skip = resolve_score_skip(prompt_tokens, options.skip_tokens);
    ScoreResult result;
    result.schedule      = options.schedule;
    result.prompt_tokens = prompt_tokens;
    result.skip_tokens   = skip;
    // logprobs[i - 1] = log p(token i | tokens [0, i)); position p scores token p + 1. The Engine
    // is idle (the executor scores only with no request outstanding), so only retained lanes can
    // hold the lane and pages the score needs, and no request holds a plan of a lane released
    // here.
    if (tokens.size() < 2) {
        throw std::invalid_argument("deepseek-v4.1-flash score needs at least two tokens");
    }
    impl_->release_retained_for(static_cast<std::int64_t>(tokens.size()));
    const std::vector<float> logprobs = impl_->program.score(tokens);
    result.token_nlls.reserve(prompt_tokens - skip - 1U);
    for (std::uint32_t position = skip; position + 1 < prompt_tokens; ++position) {
        record_score_nll(result, -static_cast<double>(logprobs.at(position)));
    }
    result.score_seconds = seconds_since(started);
    if (result.tokens_scored > 0) {
        result.mean_nll   = result.sum_nll / static_cast<double>(result.tokens_scored);
        result.perplexity = std::exp(result.mean_nll);
    }
    return result;
}

#include "targets/deepseek_v4_1_flash/impl/engine/kv_tiers_impl.h"

} // namespace ninfer::targets::deepseek_v4_1_flash
