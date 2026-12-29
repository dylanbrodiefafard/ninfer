#pragma once

// Definitions of the paged-Program EngineProgram declared by engine_program_surface.inc: its Impl,
// which owns the leaf's family Program, and every member. Each leaf's engine_program.cpp includes
// this file once, after its program adapter header, compiled as that leaf.
//
// The program adapter header (targets/qwen4/impl/engine/program_adapter.h for the Qwen4 family,
// targets/mistral5/impl/engine/program_adapter.h for the Mistral 5 family)
// defines NINFER_PAGED_PROGRAM_LEAF_NS, the leaf namespace that holds the leaf's package, its
// EngineProgram surface and its family types, and declares there the Program contract this file
// relies on by unqualified name:
//
//   types       Package (model_id), LoadedModel (materialization_stats), Program, State (with
//               State::HazardEvidence), Lane, ProgramOptions (kv_capacity_tokens,
//               kv_capacity_headroom_bytes), ProgramMemory, and the contract vocabulary of
//               program_types.h (LaneSampling, PrefillStep, PrefillTail, RestorePhase,
//               RoundLogprobs, kTopLogprobs);
//   constants   kMaxLanes (at most kMaximumConcurrency), kVocabRows, kTokenDomain,
//               kAllowedTokenWords, kRoundWidth (the widest per-lane decode round: the draft chain
//               plus one) and kPageTokens (tokens of one KV page);
//   hooks       make_program_options(EngineOptions), prefill_step_tokens(ProgramOptions) (the
//               tokens of one prefill_step, the prefill interruption unit),
//               continuation_bytes(EngineOptions) (the continuation image size before the State
//               exists), log_program_startup,
//               complete_disk_fingerprint (target-owned disk-tier identity),
//               complete_memory_summary (target-owned memory report fields),
//               routed_expert_stats(Program) (the routed-expert residency's statistics, or none
//               for a target without one), and
//               program_speculation_logging(Program) and log_program_request (whether the Program
//               writes a speculation log, and the request-completion record it writes there).
//
// decode_round returns the round's packet: width (columns per row), tokens and counts (row-major,
// width per row), row_errors (empty, or one per row), and logprobs, top_ids and top_logprobs,
// read when the round reports them.
//
// The Program owns the paged pool and per-lane continuation state behind open/close/reuse/
// restore/resize_lane, prefill_step/finish_prompt (and, if it can run decode rounds beside a
// prefill step, overlaps_prefill and the halves start_prefill_step, prefill_step_finished,
// finish_prefill_step and drop_prefill_step), decode_round/resolve_round, set_sampling,
// set_allowed_tokens, flush_context, score and memory. State packs and unpacks the continuation
// image, copies a lane's prefix, settles deferred recurrent state (settle_recurrent) and exposes
// the pool and the per-lane sampling counts. extents() orders tier copies against KV pages lent
// to an expert cache, and flex_demand() states that cache's demand for them (zero for a target
// that lends none).

#ifndef NINFER_PAGED_PROGRAM_LEAF_NS
#    error "include the leaf's program adapter header, which defines NINFER_PAGED_PROGRAM_LEAF_NS"
#endif

#include "runtime/engine/idle_lane_policy.h"
#include "runtime/engine/prefill_control.h"
#include "runtime/engine/paged_program/kv_idle_log.h"
#include "targets/startup_options.h"

#include "core/cuda_handles.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup_phase.h"
#include "artifact/reader.h"
#include "targets/qwen3_6/impl/runtime/kv_ram_cache.h"
#include "targets/qwen3_6/impl/runtime/kv_disk_cache.h"
#include "runtime/contract/typical_cycle.h"
#include "targets/qwen3_6/impl/runtime/score_index.h"
#include <ninfer/targets/qwen3_6/generation_recovery.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unordered_map>

namespace ninfer::targets::NINFER_PAGED_PROGRAM_LEAF_NS {
namespace {

using Clock    = std::chrono::steady_clock;
namespace tier = qwen3_6::detail;

// Error text prefixed with the leaf's model identity.
[[nodiscard]] std::string leaf_message(std::string_view text) {
    return std::string(Package::model_id) + ' ' + std::string(text);
}

// Expiry polls a deferred capture (a direct disk spill of a few gigabytes, a RAM reclaim, a busy
// direct-spill slot) at this interval instead of every millisecond.
constexpr std::chrono::milliseconds kDiskSpillPoll{10};

// A prefill reports its throughput over its trailing steps covering at least this much time.
constexpr double kPrefillTailWindowSeconds = 1.0;

[[nodiscard]] double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

[[nodiscard]] std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    constexpr auto kPage = static_cast<std::uint32_t>(kPageTokens);
    return tokens / kPage + (tokens % kPage != 0 ? 1U : 0U);
}

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
}

// Continuation images per lane in the checkpoint slab: the rewrite and rollback images, plus the
// tier image a RAM tier stages through.
[[nodiscard]] std::uint32_t checkpoint_images_per_lane(const EngineOptions& options) noexcept {
    return options.kv_ram_capacity_bytes == 0 ? 2U : 3U;
}

// A Program that can run decode rounds beside a prefill step splits prefill_step in two halves
// (mistral5 Program::start_prefill_step). The others run the whole step in the first half.
template <class P>
concept OverlapsPrefill = requires(const P& program) { program.overlaps_prefill(); };

template <class P>
[[nodiscard]] bool program_overlaps_prefill(const P& program) noexcept {
    if constexpr (OverlapsPrefill<P>) { return program.overlaps_prefill(); }
    return false;
}

template <class P>
void start_program_prefill(P& program, Lane lane, std::span<const TokenId> remaining,
                           std::int32_t token_limit, PrefillTail tail, PrefillStep& result) {
    if constexpr (OverlapsPrefill<P>) {
        program.start_prefill_step(lane, remaining, token_limit, tail);
    } else {
        result = program.prefill_step(lane, remaining, token_limit, tail);
    }
}

template <class P>
[[nodiscard]] bool program_prefill_finished(const P& program) {
    if constexpr (OverlapsPrefill<P>) { return program.prefill_step_finished(); }
    return true;
}

template <class P>
void finish_program_prefill(P& program, PrefillStep& result) {
    if constexpr (OverlapsPrefill<P>) { result = program.finish_prefill_step(); }
}

template <class P>
void drop_program_prefill(P& program) {
    if constexpr (OverlapsPrefill<P>) { program.drop_prefill_step(); }
}

[[noreturn]] void unsupported(const char* operation) {
    throw std::logic_error(leaf_message("has no ") + operation);
}

} // namespace

class EngineProgram::Impl {
public:
    struct LaneFence {
        CudaEvent event{cudaEventDisableTiming};
    };

    Impl(const LoadedModel& model, const EngineOptions& options, DeviceContext& context,
         std::future<EngineProgram::HostArenas> arenas)
        : device(context), capacity(options.max_context), kv_cache(options.kv_cache),
          weights_bytes(model.materialization_stats().device_capacity_bytes),
          program_options(make_program_options(options)),
          observe_serving(options.observe_serving &&
                          runtime::kSupportsServingPrefillControl<Package>),
          image_slots(checkpoint_images_per_lane(options)),
          host(timed_startup_phase("host-arenas-wait", [&] { return arenas.get(); })),
          program(model, program_options, context),
          idle_rule(resolve_kv_idle_rule(options, Package::model_id)),
          idle_lanes(runtime::IdleTimes{.text      = std::chrono::seconds(idle_rule.text_seconds),
                                        .tool_call = std::chrono::seconds(idle_rule.tool_seconds),
                                        .below_floor =
                                            std::chrono::seconds(idle_rule.below_floor_seconds)}),
          idle_headroom_tokens(resolve_kv_idle_headroom(
              options.kv_idle_headroom, options.kv_idle_timeout, options.kv_ram_capacity_bytes,
              Package::model_id, !options.expert_helper_pci.empty())),
          idle_headroom_extents(0) {
        if (observe_serving &&
            !runtime::valid_prefill_chunk(super_chunk_tokens(), super_chunk_tokens())) {
            throw std::invalid_argument(leaf_message("invalid startup prefill chunk for serving"));
        }
        if (program.lanes() != static_cast<std::int32_t>(options.max_concurrency)) {
            throw std::logic_error(leaf_message("Program lanes differ from the Engine's"));
        }
        const std::int64_t extent_tokens =
            std::int64_t{program.extents().extent_pages()} * kPageTokens;
        idle_headroom_extents = (idle_headroom_tokens + extent_tokens - 1) / extent_tokens;
        // A pool smaller than the floor meets it when every extent is lendable.
        expert_floor_extents =
            std::min<std::int64_t>((idle_rule.floor_tokens + extent_tokens - 1) / extent_tokens,
                                   program.extents().extents());
        log_program_startup(program, program_options, idle_lanes.enabled(), idle_headroom_tokens,
                            idle_headroom_extents);
        if (expert_floor_extents > 0) {
            std::clog << "idle chats leave after " << idle_rule.text_seconds << " s, after "
                      << idle_rule.tool_seconds << " s when they wait for a tool, and after "
                      << idle_rule.below_floor_seconds << " s while fewer than "
                      << expert_floor_extents << " KV extents are left to the expert cache\n";
        }
        const std::size_t image_bytes = program.state().continuation_bytes();
        // start_host_arenas sized the slab from the static image size before the State existed.
        if (host.checkpoint_slab == nullptr ||
            host.checkpoint_slab->capacity() !=
                std::size_t{image_slots} * options.max_concurrency * image_bytes ||
            (host.kv_ram != nullptr) != (options.kv_ram_capacity_bytes != 0)) {
            throw std::logic_error(leaf_message("host arenas differ from the Program's state"));
        }
        for (std::uint32_t lane = 0; lane < options.max_concurrency; ++lane) {
            bind_images(records.at(lane), lane);
        }
        suspended.reserve(kMaxLanes);
        system_prompt_limit = options.kv_ram_system_prompts;
        if (host.kv_ram) {
            ram = std::make_unique<tier::KVRamCache>(std::move(*host.kv_ram), system_prompt_limit);
            host.kv_ram.reset();
        }
        if (options.kv_disk_capacity_bytes != 0) {
            const artifact::Reader reader(options.artifact_path);
            std::vector<artifact::TensorContentSelection> tensors;
            for (const auto& object : reader.objects()) {
                if (const auto* tensor = std::get_if<artifact::TensorDescriptor>(&object)) {
                    tensors.push_back({tensor->name, std::nullopt});
                }
            }
            auto fingerprint = tier::make_disk_fingerprint(
                reader.identity().model_id, reader.identity().weights_id,
                reader.tensor_content_identity(tensors), options.kv_cache,
                options.speculative.backend, program.state().pool(), nullptr, nullptr, nullptr);
            fingerprint.flash_next_state_bytes = image_bytes;
            complete_disk_fingerprint(fingerprint, options, program_options);
            tier::DiskOpenConfig config;
            config.location           = options.kv_disk_location;
            config.capacity_bytes     = options.kv_disk_capacity_bytes;
            config.compress           = options.kv_disk_compress;
            config.max_context        = options.max_context;
            config.ram                = ram.get();
            config.fingerprint        = std::move(fingerprint);
            config.text_pool          = &program.state().pool();
            config.logical_page_bytes = paged_kv_logical_page_bytes(program.state().pool());
            disk                      = std::make_unique<tier::KVDiskCache>(std::move(config));
        }
        if (!options.kv_idle_log_path.empty()) {
            const runtime::KvIdleLog::Settings settings{
                .times = {.text        = std::chrono::seconds(idle_rule.text_seconds),
                          .tool_call   = std::chrono::seconds(idle_rule.tool_seconds),
                          .below_floor = std::chrono::seconds(idle_rule.below_floor_seconds)},
                .floor_extents    = expert_floor_extents,
                .headroom_extents = idle_headroom_extents,
                .extent_tokens    = extent_tokens,
                .extents          = program.extents().extents(),
                .page_tokens      = kPageTokens,
                .pool_pages       = program.kv_capacity_tokens() / kPageTokens,
                .page_bytes =
                    static_cast<std::int64_t>(paged_kv_logical_page_bytes(program.state().pool())),
                .state_bytes = static_cast<std::int64_t>(image_bytes),
                .lanes       = static_cast<std::int64_t>(options.max_concurrency),
                .ram_bytes   = static_cast<std::int64_t>(options.kv_ram_capacity_bytes),
                .disk_bytes  = static_cast<std::int64_t>(options.kv_disk_capacity_bytes)};
            try {
                idle_log = std::make_unique<runtime::KvIdleLog>(options.kv_idle_log_path, settings,
                                                                log_moment());
            } catch (const std::exception& error) {
                if (options.kv_idle_log_required) { throw; }
                std::cerr << "warning: running without the idle log: " << error.what() << '\n';
            }
        }
    }

    ~Impl() {
        device.synchronize_all();
        disk.reset();
        ram.reset();
    }

    // Where an executor lane's request is in its lifecycle.
    enum class Phase : std::uint8_t {
        Idle,     // no Program lane
        Prefill,  // prompt tokens remain to be appended
        Sampled,  // a sampled token awaits the executor's resolution
        Ready,    // the last committed token is the next decode round's input
        Retained, // an idle lane with exact continuation state and no growth reservation
    };

    using DiskPersistence = runtime::DiskPersistence;

    struct LaneRecord {
        Phase phase = Phase::Idle;
        std::optional<Lane> lane;
        std::uint32_t reserve_tokens = 0;
        std::vector<TokenId> prompt;
        std::size_t appended = 0;
        // Exactly the tokens whose effects are present in every model-state component.
        std::vector<TokenId> tokens;
        runtime::BeginSummary begin;
        bool allow_reuse   = false;
        bool cache_write   = true;
        bool turn_closed   = false;
        bool tier_restored = false;
        // The lane holds pages for a request whose start the idle log has not recorded.
        bool start_unlogged = false;
        // tier_restored from an entry of the RAM tier's shared system prompts.
        bool system_restored = false;
        std::optional<Clock::time_point> restore_started;
        tier::ResidentPrefixIdentity identity;
        std::optional<std::uint32_t> system_capture;
        std::uint64_t disk_entry_id = 0;
        // Retention-scoped direct disk persistence (leave_retention resets it): the pending
        // spill's ticket, which reads the pages and images until it settles, its outcome, and
        // whether tier_image holds this retained continuation.
        std::uint64_t disk_spill          = 0;
        std::uint32_t disk_spill_frontier = 0;
        DiskPersistence persistence       = DiskPersistence::None;
        // Execution frontier of the durable entry while persistence is Durable.
        std::uint32_t persisted_frontier = 0;
        bool tier_image_current          = false;
        void* tier_image                 = nullptr;
        // Covers copy-stream tier transfers and pinned-image callbacks in either direction.
        // A pending disk ticket separately owns scatter on the disk cache's streams.
        cudaEvent_t capture_done              = nullptr;
        std::uint32_t window_output_tokens    = 0;
        std::uint32_t effective_output_tokens = 0;
        // Impl::idle_tick when the phase last became Retained (mark_retained); 0 in any lane
        // that close() left idle.
        std::uint64_t idle_tick = 0;
        std::optional<qwen3_6::RewriteCheckpointSpec> rewrite;
        std::optional<qwen3_6::RewriteCheckpointSpec> capture_rewrite;
        std::uint32_t rollback_frontier = 0;
        void* rewrite_image             = nullptr;
        void* rollback_image            = nullptr;
        // The session that owns this request's output policy; it outlives the lane.
        const OutputSession* output = nullptr;
        LaneSampling sampling;
        bool token_logprobs          = false;
        bool typical_cycle_reasoning = false;
        // Committed output tokens; the last one is the next decode round's input while Ready.
        std::vector<TokenId> generated;
        std::array<TokenId, kRoundWidth> sampled_tokens{};
        std::uint32_t sampled_count = 0;
        TokenId pending_input       = -1;
        bool pending_deferred       = false;
        SpeculativeStats speculative;
        // The sampled token awaiting resolution and its records (RoundLogprobs storage).
        TokenId sampled = -1;
        std::array<float, 1> sampled_logprob{};
        std::array<TokenId, kMaximumTopLogprobs> top_ids{};
        std::array<float, kMaximumTopLogprobs> top_logprobs{};
        GenerationTimings timings;
        // (tokens, seconds) of each prefill step of the current attempt, for the tail rate.
        std::vector<std::pair<std::uint32_t, double>> prefill_steps;
    };

    // The one open prefill step.
    struct PrefillStepProgress {
        std::uint32_t chunk_tokens   = 0;
        double route_id_wait_seconds = 0.0;
        double helper_join_seconds   = 0.0;
        LaneRecord* entry            = nullptr;
        std::size_t begin            = 0; // of the prompt: the step's range
        std::size_t end              = 0;
        std::size_t stop             = 0; // the end of the started segment
        PrefillStep result;               // of the latest settled segment
        Clock::time_point started;
    };

    struct Suspended {
        enum class Phase : std::uint8_t { Saving, Parked, Loading };
        Phase phase = Phase::Saving;
        LaneRecord request;
        std::uint32_t physical_lane = 0;
        std::uint64_t image_id      = 0;
        // Credit growth preserves existing byte offsets even when its arena block relocates.
        std::size_t sampling_counts_offset = 0;
    };

    static constexpr std::size_t kSamplingCountsBytes =
        std::size_t{kVocabRows} * sizeof(std::int32_t);

    void bind_images(LaneRecord& entry, std::uint32_t lane) {
        const auto count     = program.state().continuation_bytes();
        auto* base           = static_cast<std::byte*>(host.checkpoint_slab->base()) +
                               std::size_t{image_slots} * lane * count;
        entry.rewrite_image  = base;
        entry.rollback_image = base + count;
        entry.tier_image     = image_slots == 3 ? base + 2U * count : nullptr;
        entry.capture_done   = lane_fences.at(lane).event.get();
    }

    [[nodiscard]] runtime::ExecutionWindow execution_window(std::uint32_t prompt_tokens,
                                                            std::uint32_t output_tokens,
                                                            std::uint32_t minimum_frontier = 0) {
        const auto frontier = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(capacity, std::uint64_t{prompt_tokens} +
                                                  (output_tokens == 0 ? 0U : output_tokens - 1U)));
        const auto extent = std::max(frontier, minimum_frontier);
        runtime::ExecutionWindow result;
        result.admission     = {1, pages_for_tokens(extent), 0};
        result.output_tokens = output_tokens;
        if (ram) {
            result.suspension_bytes =
                tier::KVRamCache::live_image_budget(
                    program.state().pool(), nullptr, result.admission.main_kv_pages, 0,
                    std::size_t{extent} + 1U, 64U + 13U * (std::size_t{extent} + 1U), 0, 0, 0, 0, 1,
                    program.state().continuation_bytes()) +
                kSamplingCountsBytes;
        }
        return result;
    }

    [[nodiscard]] LaneRecord& record(std::uint32_t lane) {
        if (lane >= static_cast<std::uint32_t>(program.lanes())) {
            throw std::invalid_argument(leaf_message("lane is out of range"));
        }
        return records.at(lane);
    }

    [[nodiscard]] const LaneRecord& record(std::uint32_t lane) const {
        if (lane >= static_cast<std::uint32_t>(program.lanes())) {
            throw std::invalid_argument(leaf_message("lane is out of range"));
        }
        return records.at(lane);
    }

    [[nodiscard]] std::uint32_t super_chunk_tokens() const noexcept {
        return static_cast<std::uint32_t>(prefill_step_tokens(program_options));
    }

    [[nodiscard]] std::uint32_t effective_prefill_chunk() const noexcept {
        const auto selected = runtime_prefill_chunk.load(std::memory_order_relaxed);
        return selected != 0 ? selected : super_chunk_tokens();
    }

    [[nodiscard]] std::uint64_t service_work_scale() const noexcept {
        return observe_serving ? runtime::prefill_work_scale(super_chunk_tokens()) : 1;
    }

    [[nodiscard]] std::uint64_t prefill_work(std::uint32_t tokens) const noexcept {
        if (observe_serving) { return runtime::planned_prefill_work(tokens, super_chunk_tokens()); }
        const std::uint64_t step = super_chunk_tokens();
        return (tokens + step - 1) / step;
    }

    // Arms the committed-root mask for prefill/ordinary sampling and binds the session for
    // exact per-prefix masks in chain verification. Throws RequestError (InvalidOutputConstraint)
    // when the root policy, after suppressed tokens, admits no token; the caller fails only
    // that request. Forward licenses safe prefixes and returns callback root errors per row.
    void arm_token_mask(LaneRecord& entry) {
        if (entry.output == nullptr || !entry.output->has_token_masks()) { return; }
        const std::array<TokenId, 1> root{0};
        const std::array<std::int32_t, 1> parent{-1};
        entry.output->fill_token_masks(root, parent, mask_words);
        bool eligible = false;
        for (std::size_t word = 0; word < mask_words.size() && !eligible; ++word) {
            std::uint32_t bits = mask_words.at(word);
            if (word + 1 == mask_words.size() && kTokenDomain % 32 != 0) {
                bits &= (std::uint32_t{1} << (kTokenDomain % 32)) - 1U;
            }
            for (const TokenId token : entry.sampling.suppressed_tokens) {
                if (static_cast<std::size_t>(token) / 32 == word) {
                    bits &= ~(std::uint32_t{1} << (static_cast<std::uint32_t>(token) % 32));
                }
            }
            eligible = bits != 0;
        }
        if (!eligible) {
            throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                               "the output constraint leaves no eligible token");
        }
        program.set_allowed_tokens(entry.lane.value(), mask_words, entry.output);
    }

    // The cycle-exit continuation for the lane's next sampled token: thinking-phase p-less rows at
    // positive temperature exclude the continuation of a near-square suffix of their output.
    void arm_typical_exclude(LaneRecord& entry) {
        TokenId exclude = -1;
        if (entry.typical_cycle_reasoning) {
            exclude = runtime::typical_exclude_for_sample(
                true, entry.sampling.p_less, entry.sampling.temperature, entry.generated);
            if (entry.output != nullptr &&
                !entry.output->reasoning_cycle_exclusion_allowed(exclude)) {
                exclude = -1;
            }
        }
        if (exclude != entry.sampling.typical_exclude) {
            entry.sampling.typical_exclude = exclude;
            program.set_sampling(entry.lane.value(), entry.sampling);
        }
    }

    [[nodiscard]] runtime::ExpertFloor expert_floor() const {
        return runtime::expert_floor(program.extents().lendable_extents(), expert_floor_extents);
    }

    // Abandon only the expiry decision, not the completed original's optional RAM image.
    void lane_activity(std::uint32_t lane) {
        auto& captured = idle_capture_ids.at(lane);
        if (captured != 0) {
            ram->release(captured);
            captured = 0;
        }
        idle_lanes.activity(lane);
    }

    // --- Idle log ---------------------------------------------------------------------------

    // The pool as the log's records explain it: pages of a request whose start is not yet recorded
    // count as free.
    [[nodiscard]] runtime::KvIdleLog::Moment log_moment() const {
        std::int64_t free_pages = program.kv_free_tokens() / kPageTokens;
        for (const LaneRecord& entry : records) {
            if (entry.start_unlogged) { free_pages += pages_for_tokens(entry.reserve_tokens); }
        }
        return {.time = Clock::now(),
                .pool = {.free_extents   = program.extents().lendable_extents(),
                         .cache_extents  = program.extents().held_extents(),
                         .demand_extents = program.flex_demand().extents,
                         .free_pages     = free_pages}};
    }

    [[nodiscard]] runtime::SavedPrefixes held_prefixes() const {
        runtime::SavedPrefixes held;
        const auto add = [&](const auto& prefixes) {
            for (const auto& [tokens, hash] : prefixes) { held.insert({tokens, hash.lo, hash.hi}); }
        };
        // RAM first: an entry that moves to the disk meanwhile is in at least one of the lists.
        if (ram) { add(ram->held_prefixes()); }
        if (disk) { add(disk->held_prefixes()); }
        return held;
    }

    // The states of an idle chat by which a copy of it can be found once its lane is released.
    [[nodiscard]] std::vector<runtime::SavedState> departure(const LaneRecord& entry) const {
        std::vector<runtime::SavedState> result;
        if (!entry.cache_write || entry.tokens.empty()) { return result; }
        auto identity = entry.identity;
        if (identity.size() < entry.tokens.size()) {
            identity.append_generated(entry.tokens.size() - identity.size(), 0);
        }
        tier::ResidentPrefixHashes hashes;
        const auto in_ram  = ram ? ram->held_prefixes() : decltype(ram->held_prefixes()){};
        const auto on_disk = disk ? disk->held_prefixes() : decltype(disk->held_prefixes()){};
        const auto add     = [&](std::size_t tokens) {
            if (tokens == 0 || tokens > entry.tokens.size()) { return; }
            const std::pair prefix{static_cast<std::uint32_t>(tokens),
                                   hashes.at(entry.tokens, identity, tokens)};
            std::optional<runtime::MoveTarget> tier;
            if (std::ranges::find(in_ram, prefix) != in_ram.end()) {
                tier = runtime::MoveTarget::Ram;
            } else if (std::ranges::find(on_disk, prefix) != on_disk.end()) {
                tier = runtime::MoveTarget::Ssd;
            }
            result.push_back({{prefix.first, prefix.second.lo, prefix.second.hi}, tier});
        };
        add(entry.tokens.size());
        if (entry.rewrite) { add(entry.rewrite->frontier); }
        add(entry.rollback_frontier);
        return result;
    }

    // Joins only this lane's tier uses before releasing pages. A pending disk destination is
    // cancelled here, so page safety does not depend on the executor draining scatter first.
    // The host-side reset precedes Program release and completes even if that release throws.
    // `reason` is why an idle chat leaves, unless its timed expiry decided it.
    void close(LaneRecord& entry, runtime::MoveReason reason = runtime::MoveReason::Lane) {
        drop_prefill_step(entry);
        const auto index   = record_index(entry);
        const bool logged  = idle_log && index && entry.lane && !entry.start_unlogged;
        const bool resting = entry.phase == Phase::Retained;
        const auto leaving =
            logged && resting ? departure(entry) : std::vector<runtime::SavedState>{};
        if (index) { lane_activity(*index); }
        leave_retention(entry);
        const std::optional<Lane> lane = entry.lane;
        if (pending_disk_owner == &entry) {
            disk->cancel_restore();
            disk->release_restore_ticket(pending_disk_ticket);
            pending_disk_ticket = 0;
            pending_disk_owner  = nullptr;
        }
        program.extents().wait_tier_copy(entry.capture_done);
        entry.lane.reset();
        entry.phase  = Phase::Idle;
        entry.output = nullptr;
        std::vector<TokenId>().swap(entry.prompt);
        entry.tokens.clear();
        entry.rewrite.reset();
        entry.capture_rewrite.reset();
        entry.rollback_frontier = 0;
        entry.appended          = 0;
        entry.idle_tick         = 0;
        entry.cache_write       = true;
        entry.allow_reuse       = false;
        entry.tier_restored     = false;
        entry.start_unlogged    = false;
        entry.system_restored   = false;
        entry.restore_started.reset();
        entry.turn_closed = false;
        entry.system_capture.reset();
        entry.disk_entry_id = 0;
        entry.identity.clear();
        entry.reserve_tokens = 0;
        if (lane) { program.close_lane(*lane); }
        if (logged && resting) {
            idle_log->moved(log_moment(), *index, reason, leaving);
        } else if (logged) {
            idle_log->end(log_moment(), *index);
        }
    }

    void snapshot(LaneRecord& entry, void* image,
                  State::HazardEvidence hazards = State::HazardEvidence::Preserve) {
        CUDA_CHECK(cudaEventSynchronize(entry.capture_done));
        program.state().pack_continuation(entry.lane.value(), image, device.stream, hazards);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }

    [[nodiscard]] std::optional<std::uint32_t> record_index(const LaneRecord& entry) const {
        // Suspended request records do not own a retained-idle timer.
        for (std::uint32_t lane = 0; lane < records.size(); ++lane) {
            if (&records.at(lane) == &entry) { return lane; }
        }
        return std::nullopt;
    }

    // The only transition to Retained: a finished or cancelled request, shutdown retention and a
    // landed host restore all stamp the order that runtime::retained_lane_precedes releases in.
    void mark_retained(LaneRecord& entry) noexcept {
        entry.phase     = Phase::Retained;
        entry.idle_tick = ++idle_tick;
    }

    bool retain(LaneRecord& entry) {
        if (entry.phase == Phase::Retained) { return true; }
        if (!entry.lane || entry.tokens.empty() || !entry.allow_reuse) {
            close(entry);
            return false;
        }
        program.extents().wait_tier_copy(entry.capture_done);
        const std::array lanes{*entry.lane};
        program.flush_context(lanes);
        program.resize_lane(*entry.lane, static_cast<std::int32_t>(entry.tokens.size()),
                            static_cast<std::int64_t>(entry.tokens.size()));
        mark_retained(entry);
        entry.output         = nullptr;
        entry.reserve_tokens = static_cast<std::uint32_t>(entry.tokens.size());
        if (const auto index = record_index(entry)) {
            idle_lanes.idle(*index, !entry.cache_write, Clock::now());
            if (idle_log) {
                idle_log->idle(log_moment(), *index,
                               {.tokens     = static_cast<std::int64_t>(entry.tokens.size()),
                                .pages      = pages_for_tokens(entry.reserve_tokens),
                                .idle_tick  = static_cast<std::int64_t>(entry.idle_tick),
                                .disposable = !entry.cache_write});
            }
        }
        return true;
    }

    [[nodiscard]] std::span<std::byte> image(void* data) {
        return {static_cast<std::byte*>(data), program.state().continuation_bytes()};
    }

    enum class CaptureSnapshot : std::uint8_t { ComputeStream, CopyStream };

    enum class CaptureOutcome : std::uint8_t {
        Ram,      // stored in the RAM tier under *id
        Disk,     // durable on disk only, because its complete entry exceeds the RAM tier
        Deferred, // a fence, RAM reclaim or direct disk spill is still in flight; retry later
        Dropped,  // nothing new was stored
    };

    // What a capture does when the RAM tier reports its complete entry Oversize.
    enum class OversizeRoute : std::uint8_t {
        Drop, // record a RAM drop
        Disk, // persist the retained continuation straight from the device to the disk tier
    };

    // Polls the lane's direct disk spill, or waits for it when `may_block`. A settled spill
    // releases its ticket; a durable one records the entry and frontier now on disk and a failed
    // one marks the retention, while a yielded one leaves a new spill to the caller.
    tier::DeviceSpillState settle_disk_spill(LaneRecord& entry, bool may_block) {
        const auto log_persistence = [&] {
            const auto index = record_index(entry);
            if (idle_log && index && entry.phase == Phase::Retained) {
                idle_log->saved(log_moment(), *index, entry.persistence);
            }
        };
        const auto result = may_block ? disk->wait_device_spill(entry.disk_spill)
                                      : disk->device_spill_state(entry.disk_spill);
        if (result.state == tier::DeviceSpillState::Pending) { return result.state; }
        disk->end_device_spill(std::exchange(entry.disk_spill, 0));
        switch (result.state) {
        case tier::DeviceSpillState::Durable:
            entry.disk_entry_id      = result.disk_entry_id;
            entry.persistence        = DiskPersistence::Durable;
            entry.persisted_frontier = entry.disk_spill_frontier;
            log_persistence();
            break;
        case tier::DeviceSpillState::Failed:
            entry.persistence = DiskPersistence::Failed;
            log_persistence();
            break;
        case tier::DeviceSpillState::Pending:
        case tier::DeviceSpillState::Yielded:
            break;
        }
        return result.state;
    }

    // A blocking caller re-plans a yielded direct spill (a claimed parent becomes a Branch) this
    // many times before it gives the state up.
    static constexpr int kYieldedSpillAttempts = 3;

    // Starts the direct disk spill of a retained continuation the RAM tier cannot hold, ending
    // at `frontier`. One direct spill runs at a time: without `may_block` a lane that finds the
    // slot taken, or whose spill yielded, retries at a later boundary.
    CaptureOutcome persist_on_disk(LaneRecord& entry, const tier::RamCaptureSource& source,
                                   std::uint32_t frontier, bool may_block) {
        for (int attempt = 1;; ++attempt) {
            std::uint64_t ticket = disk->begin_device_spill(source);
            if (ticket == 0) {
                if (!may_block) { return CaptureOutcome::Deferred; }
                disk->wait_device_spill_idle();
                ticket = disk->begin_device_spill(source);
                if (ticket == 0) {
                    throw std::logic_error(leaf_message("direct disk spill slot stayed busy"));
                }
            }
            entry.disk_spill          = ticket;
            entry.disk_spill_frontier = frontier;
            switch (settle_disk_spill(entry, may_block)) {
            case tier::DeviceSpillState::Pending:
                return CaptureOutcome::Deferred;
            case tier::DeviceSpillState::Durable:
                return CaptureOutcome::Disk;
            case tier::DeviceSpillState::Failed:
                return CaptureOutcome::Dropped;
            case tier::DeviceSpillState::Yielded:
                if (!may_block) { return CaptureOutcome::Deferred; }
                if (attempt == kYieldedSpillAttempts) {
                    entry.persistence = DiskPersistence::Failed;
                    if (const auto index = record_index(entry); idle_log && index) {
                        idle_log->saved(log_moment(), *index, entry.persistence);
                    }
                    return CaptureOutcome::Dropped;
                }
                break;
            }
        }
    }

    // Ends this lane's retention-scoped persistence before its pages or images change: a
    // pending direct disk spill is cancelled and returns only once the disk worker stops
    // reading them.
    void leave_retention(LaneRecord& entry) {
        if (entry.disk_spill != 0) { disk->end_device_spill(std::exchange(entry.disk_spill, 0)); }
        entry.persistence        = DiskPersistence::None;
        entry.persisted_frontier = 0;
        entry.tier_image_current = false;
    }

    CaptureOutcome capture(LaneRecord& entry, std::uint64_t* id, bool may_block,
                           std::span<const std::uint64_t> keep, bool system = false,
                           bool complete_original = false, std::uint64_t live_owner = 0,
                           CaptureSnapshot snapshot_mode = CaptureSnapshot::ComputeStream,
                           OversizeRoute oversize        = OversizeRoute::Drop) {
        if (id != nullptr) { *id = 0; }
        if (!ram || !entry.lane ||
            (live_owner == 0 && (!entry.cache_write || !entry.allow_reuse))) {
            return CaptureOutcome::Dropped;
        }
        const bool disk_route = oversize == OversizeRoute::Disk && disk && live_owner == 0 &&
                                !system && entry.phase == Phase::Retained;
        const bool cut = live_owner == 0 && !system && !complete_original && entry.turn_closed &&
                         entry.rewrite &&
                         entry.rewrite->kind == qwen3_6::RewriteCheckpointKind::TurnClosure &&
                         entry.rewrite->generation_opener;
        const auto frontier =
            cut ? entry.rewrite->frontier : static_cast<std::uint32_t>(entry.tokens.size());
        if (disk_route && entry.disk_spill != 0) {
            switch (settle_disk_spill(entry, may_block)) {
            case tier::DeviceSpillState::Pending:
                return CaptureOutcome::Deferred;
            case tier::DeviceSpillState::Failed:
                return CaptureOutcome::Dropped;
            case tier::DeviceSpillState::Durable:
            case tier::DeviceSpillState::Yielded:
                break;
            }
        }
        // A retained state already on disk needs no capture while its entry stays plannable and
        // covers this frontier; a complete original also carries the rewrite cut's image.
        if (disk_route && entry.persistence == DiskPersistence::Durable &&
            entry.persisted_frontier >= frontier && disk->entry_available(entry.disk_entry_id)) {
            return CaptureOutcome::Disk;
        }
        try {
            if (!may_block) {
                const auto status = cudaEventQuery(entry.capture_done);
                if (status == cudaErrorNotReady) { return CaptureOutcome::Deferred; }
                CUDA_CHECK(status);
            } else {
                CUDA_CHECK(cudaEventSynchronize(entry.capture_done));
            }
            std::vector<TokenId> ledger(entry.tokens.begin(), entry.tokens.begin() + frontier);
            ledger.push_back(frontier < entry.prompt.size() ? entry.prompt[frontier]
                                                            : std::max(entry.sampled, 0));
            auto identity = entry.identity;
            if (identity.size() < ledger.size()) {
                identity.append_generated(ledger.size() - identity.size(), 0);
            } else {
                identity.truncate(ledger.size());
            }
            // Retained state is immutable, so its packed continuation stays current until the
            // lane leaves retention; a direct disk spill may still be reading it.
            if (!cut && !(entry.phase == Phase::Retained && entry.tier_image_current)) {
                const auto hazards =
                    system ? State::HazardEvidence::Checkpoint : State::HazardEvidence::Preserve;
                if (snapshot_mode == CaptureSnapshot::CopyStream) {
                    // Snapshot and page D2H can share the copy stream without making any
                    // subsequent decode wait on either transfer. A deferred recurrent prefix is
                    // settled on the compute stream first, so the copy stream records no recurrent
                    // write that later compute would wait for.
                    const std::int32_t lane = *entry.lane;
                    program.state().settle_recurrent(std::span<const std::int32_t>(&lane, 1),
                                                     device.stream);
                    device.order_copy_after_compute();
                    program.state().pack_continuation(*entry.lane, entry.tier_image,
                                                      device.copy_stream, hazards);
                    program.extents().record_tier_copy(entry.capture_done);
                } else {
                    snapshot(entry, entry.tier_image, hazards);
                }
                entry.tier_image_current = entry.phase == Phase::Retained;
            }
            tier::RamCaptureSource source;
            source.system_prompt             = system;
            source.live_owner                = live_owner;
            source.live_reserved_tail_bytes  = live_owner == 0 ? 0 : kSamplingCountsBytes;
            source.execution_frontier        = frontier;
            source.ledger_frontier           = frontier + 1;
            source.text_kv_valid             = frontier;
            source.tail_hidden_valid         = true;
            source.ledger                    = ledger;
            source.identity                  = &identity;
            source.hash_f                    = tier::prefix_hash_at(ledger, identity, frontier);
            source.text                      = &program.state().pages(*entry.lane);
            source.text_pool                 = &program.state().pool();
            source.text_pages                = pages_for_tokens(frontier);
            source.flash_next_state          = image(cut ? entry.rewrite_image : entry.tier_image);
            source.current_state.copies_done = entry.capture_done;
            if (!system && !cut && entry.rewrite) {
                source.rewrite_valid    = true;
                source.rewrite_kind     = entry.rewrite->kind;
                source.rewrite_frontier = entry.rewrite->frontier;
                source.hash_c_valid     = true;
                source.hash_c = tier::prefix_hash_at(ledger, identity, source.rewrite_frontier);
                source.flash_next_rewrite = image(entry.rewrite_image);
            }
            if (!system && entry.rollback_frontier != 0 && entry.rollback_frontier <= frontier) {
                tier::RamLadderHead head;
                head.frontier         = entry.rollback_frontier;
                head.hash             = tier::prefix_hash_at(ledger, identity, head.frontier);
                head.kind             = tier::ContextCheckpointKind::TurnRollback;
                head.flash_next_state = image(entry.rollback_image);
                head.copies_done      = entry.capture_done;
                source.ladder_heads.push_back(head);
            }
            source.disk_entry_id = entry.disk_entry_id;
            source.stream        = device.copy_stream;
            device.order_copy_after_compute();
            for (;;) {
                const auto result = ram->capture(source);
                if (result.status == tier::RamCaptureStatus::Captured) {
                    if (live_owner != 0) {
                        const auto [block, count] = ram->live_credit_view(live_owner);
                        auto* counts =
                            static_cast<std::byte*>(block) + count - kSamplingCountsBytes;
                        CUDA_CHECK(cudaMemcpyAsync(
                            counts, program.state().token_counts(*entry.lane), kSamplingCountsBytes,
                            cudaMemcpyDeviceToHost, device.copy_stream));
                    }
                    program.extents().record_tier_copy(entry.capture_done);
                    if (id != nullptr) { *id = result.entry_id; }
                    if (disk && !system && live_owner == 0) {
                        disk->note_ram_resident(result.entry_id, source.disk_entry_id);
                        if (!tiers_shutdown) { disk->request_idle_spill(); }
                    }
                    return CaptureOutcome::Ram;
                }
                if (result.status == tier::RamCaptureStatus::Oversize) {
                    if (disk_route) { return persist_on_disk(entry, source, frontier, may_block); }
                    ram->record_drop();
                    return CaptureOutcome::Dropped;
                }
                if (result.status == tier::RamCaptureStatus::Dropped) {
                    return CaptureOutcome::Dropped;
                }
                if (disk) {
                    const auto reclaimed = disk->reclaim_ram_entry(may_block, keep);
                    if (reclaimed == tier::RamReclaim::Evicted ||
                        reclaimed == tier::RamReclaim::Retry) {
                        continue;
                    }
                    if (reclaimed == tier::RamReclaim::Pending) { return CaptureOutcome::Deferred; }
                    ram->record_drop();
                    return CaptureOutcome::Dropped;
                }
                if (ram->retired_fence_pending()) {
                    if (!may_block) { return CaptureOutcome::Deferred; }
                    if (ram->wait_retired_copies()) { continue; }
                }
                const auto victims = ram->unpinned_ids();
                const auto victim =
                    std::find_if(victims.begin(), victims.end(), [&](auto candidate) {
                        return std::find(keep.begin(), keep.end(), candidate) == keep.end();
                    });
                if (victim == victims.end()) {
                    if (system && ram->evict_system_prompt()) { continue; }
                    ram->record_drop();
                    return CaptureOutcome::Dropped;
                }
                if (!may_block && !ram->copies_ready(*victim)) { return CaptureOutcome::Deferred; }
                ram->wait_entry_copies(*victim);
                (void)ram->evict_one_unpinned(*victim);
            }
        } catch (const std::bad_alloc&) {
            ram->record_drop();
            return CaptureOutcome::Dropped;
        }
    }

    [[nodiscard]] runtime::PrefillStepResult advance(LaneRecord& entry, runtime::PrefillPace pace,
                                                     runtime::PrefillStepLatch latch) {
        // An exact hit has nothing to run beside rounds.
        const bool overlap = pace == runtime::PrefillPace::Shared &&
                             program_overlaps_prefill(program) &&
                             (prefill_step || entry.appended < entry.prompt.size());
        return overlap ? overlap_prefill_step(entry, latch) : run_prefill_step(entry, latch);
    }

    // Runs a whole step, or finishes the open one, waiting for it.
    [[nodiscard]] runtime::PrefillStepResult run_prefill_step(LaneRecord& entry,
                                                              runtime::PrefillStepLatch latch) {
        if (!prefill_step) { open_prefill_step(entry, latch); }
        while (!settle_segment(entry, SegmentWait::Block)) {}
        return finish_prefill_step(entry);
    }

    // Starts a step or looks after the open one, without waiting for the device. The result is
    // in_progress until the call that finds the step finished.
    [[nodiscard]] runtime::PrefillStepResult overlap_prefill_step(LaneRecord& entry,
                                                                  runtime::PrefillStepLatch latch) {
        if (!prefill_step) {
            open_prefill_step(entry, latch);
        } else if (settle_segment(entry, SegmentWait::Poll)) {
            return finish_prefill_step(entry);
        }
        runtime::PrefillStepResult result;
        result.in_progress = true;
        return result;
    }

    void open_prefill_step(LaneRecord& entry, runtime::PrefillStepLatch latch) {
        if (entry.phase != Phase::Prefill || !entry.lane || entry.appended > entry.prompt.size()) {
            throw std::logic_error(leaf_message("lane has no prompt left to prefill"));
        }
        const auto remaining = static_cast<std::uint32_t>(entry.prompt.size() - entry.appended);
        const auto chunk     = remaining != 0 && latch.read_width ? latch.read_width(latch.context)
                                                                  : effective_prefill_chunk();
        prefill_step         = PrefillStepProgress{
            .chunk_tokens = chunk,
            .entry        = &entry,
            .begin        = entry.appended,
            .end          = entry.appended + runtime::prefill_dispatch_tokens(remaining, chunk),
            .result       = {},
            .started      = Clock::now()};
        try {
            start_segment(entry);
        } catch (...) {
            drop_prefill_step(entry);
            throw;
        }
    }

    // Checkpoint boundaries are internal numerical boundaries, never scheduling boundaries: a step
    // runs one Program step per segment between them.
    void start_segment(LaneRecord& entry) {
        // Pass the complete remaining suffix, so a Program that reads ahead (the Qwen4 n-gram
        // lookahead) sees it across checkpoint boundaries.
        const auto remaining = std::span<const TokenId>(entry.prompt).subspan(entry.appended);
        std::size_t stop     = prefill_step->end;
        const auto split_at  = [&](std::uint32_t frontier) {
            if (frontier > entry.appended) { stop = std::min(stop, std::size_t{frontier}); }
        };
        if (entry.capture_rewrite) { split_at(entry.capture_rewrite->frontier); }
        if (entry.system_capture) { split_at(*entry.system_capture); }
        prefill_step->stop = stop;
        if (stop == entry.prompt.size()) { arm_token_mask(entry); }
        // An exact hit only samples from its retained logits, when the segment settles.
        if (remaining.empty()) { return; }
        const bool capture_tail =
            (entry.capture_rewrite && stop == entry.capture_rewrite->frontier) ||
            (entry.system_capture && stop == *entry.system_capture);
        start_program_prefill(
            program, *entry.lane, remaining, static_cast<std::int32_t>(stop - entry.appended),
            capture_tail ? PrefillTail::Capture : PrefillTail::Skip, prefill_step->result);
    }

    enum class SegmentWait : std::uint8_t { Poll, Block };

    // Commits the started segment and starts the next one. Returns whether the step is complete;
    // with Poll also false while the segment still runs.
    [[nodiscard]] bool settle_segment(LaneRecord& entry, SegmentWait wait) {
        if (!prefill_step || prefill_step->entry != &entry) {
            throw std::logic_error(leaf_message("the open prefill step belongs to another lane"));
        }
        const auto remaining = std::span<const TokenId>(entry.prompt).subspan(entry.appended);
        PrefillStep& step    = prefill_step->result;
        if (remaining.empty()) {
            step = program.finish_prompt(*entry.lane);
        } else {
            if (wait == SegmentWait::Poll && !program_prefill_finished(program)) { return false; }
            finish_program_prefill(program, step);
        }
        prefill_step->route_id_wait_seconds += step.route_id_wait_seconds;
        prefill_step->helper_join_seconds += step.helper_join_seconds;
        entry.tokens.insert(entry.tokens.end(), remaining.begin(),
                            remaining.begin() + step.consumed);
        entry.appended += static_cast<std::size_t>(step.consumed);
        if (entry.system_capture && entry.appended == *entry.system_capture) {
            (void)this->capture(entry, nullptr, true, {}, true);
            // A partial final KV page may be written by the next segment.
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, entry.capture_done, 0));
            entry.system_capture.reset();
        }
        if (entry.capture_rewrite && prefill_step->stop == entry.capture_rewrite->frontier) {
            snapshot(entry, entry.rewrite_image, State::HazardEvidence::Checkpoint);
            entry.rewrite = entry.capture_rewrite;
            entry.capture_rewrite.reset();
        }
        if (entry.appended >= prefill_step->end) { return true; }
        start_segment(entry);
        return false;
    }

    // Waits for a step that `entry` has open and forgets it. The worker of an overlapping step
    // reads the entry's prompt, so this comes before anything that changes the entry.
    void drop_prefill_step(const LaneRecord& entry) {
        if (!prefill_step || prefill_step->entry != &entry) { return; }
        prefill_step.reset();
        drop_program_prefill(program);
    }

    [[nodiscard]] runtime::PrefillStepResult finish_prefill_step(LaneRecord& entry) {
        const PrefillStepProgress done = *std::exchange(prefill_step, std::nullopt);
        const PrefillStep& step        = done.result;
        const bool final               = entry.appended == entry.prompt.size();
        const auto processed           = static_cast<std::uint32_t>(entry.appended - done.begin);
        const double seconds           = seconds_since(done.started);
        entry.timings.prefill_seconds += seconds;
        entry.prefill_steps.emplace_back(processed, seconds);

        runtime::PrefillStepResult result;
        result.summary                 = entry.begin;
        result.processed_prompt_tokens = processed;
        if (observe_serving) {
            const auto reuse    = entry.begin.reused_prompt_tokens;
            result.service_work = runtime::prefill_dispatch_work(
                static_cast<std::uint32_t>(entry.prompt.size()) - reuse,
                static_cast<std::uint32_t>(done.begin) - reuse, processed, super_chunk_tokens());
            result.chunk_tokens              = done.chunk_tokens;
            result.context_tokens            = static_cast<std::uint32_t>(entry.appended);
            result.wall_seconds              = seconds;
            result.route_id_wait_seconds     = done.route_id_wait_seconds;
            result.helper_join_seconds       = done.helper_join_seconds;
            result.first_token_setup_seconds = step.first_token_setup_seconds;
        }
        // The prompt was copied when the lane opened; no host payload outlives it.
        result.host_input_consumed = true;
        result.complete            = final;
        if (!final) { return result; }

        if (step.next_token < 0 || step.next_token >= kTokenDomain) {
            throw std::logic_error(leaf_message("prefill sampled outside the token domain"));
        }
        entry.phase                 = Phase::Sampled;
        entry.sampled               = step.next_token;
        entry.sampled_logprob.at(0) = step.next_logprob;
        std::copy(step.top_ids.begin(), step.top_ids.end(), entry.top_ids.begin());
        std::copy(step.top_logprobs.begin(), step.top_logprobs.end(), entry.top_logprobs.begin());
        record_prefill_tail(entry);
        result.round.tokens = std::span<const TokenId>(&entry.sampled, 1);
        if (entry.token_logprobs) {
            result.round.logprobs = runtime::RoundLogprobs{
                .token_logprobs = entry.sampled_logprob,
                .top_ids        = entry.top_ids,
                .top_logprobs   = entry.top_logprobs,
            };
        }
        return result;
    }

    static void record_prefill_tail(LaneRecord& entry) {
        double seconds       = 0.0;
        std::uint64_t tokens = 0;
        for (auto step = entry.prefill_steps.rbegin(); step != entry.prefill_steps.rend(); ++step) {
            tokens += step->first;
            seconds += step->second;
            if (seconds >= kPrefillTailWindowSeconds) { break; }
        }
        entry.timings.prefill_tail_window_s = seconds;
        entry.timings.prefill_tail_tok_s =
            seconds > 0.0 ? static_cast<double>(tokens) / seconds : 0.0;
    }

    [[nodiscard]] bool cancel_copy_stream_ready() const {
        const auto status = cudaEventQuery(copy_cancel.get());
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    DeviceContext& device;
    const std::uint32_t capacity;
    const KvCacheStorage kv_cache;
    const std::uint64_t weights_bytes;
    const ProgramOptions program_options;
    const bool observe_serving;
    const std::uint32_t image_slots;
    // Outlives Program, whose Forward destructor drains any copy queued before a request failed.
    // The KV RAM arena moves into ram once the Program exists.
    EngineProgram::HostArenas host;
    Program program;
    std::unique_ptr<tier::KVRamCache> ram;
    std::unique_ptr<tier::KVDiskCache> disk;
    std::uint32_t system_prompt_limit = 0;
    std::uint64_t pending_disk_ticket = 0;
    // Points into records while the restore ticket owns a destination's pages.
    LaneRecord* pending_disk_owner = nullptr;
    bool tiers_shutdown            = false;
    CudaEvent copy_cancel{cudaEventDisableTiming};
    KvIdleRule idle_rule;
    runtime::IdleLanePolicy idle_lanes;
    // Idle expiry runs only while the extents the expert cache can hold are fewer than its flex
    // demand plus this headroom, the option's tokens rounded up to whole extents
    // (runtime::idle_eviction_needed).
    std::int64_t idle_headroom_tokens;
    std::int64_t idle_headroom_extents;
    std::unique_ptr<runtime::KvIdleLog> idle_log; // --kv-idle-log, or null
    // When the request about to start in a lane arrived and was admitted.
    std::array<std::pair<Clock::time_point, Clock::time_point>, kMaxLanes> request_times{};
    // Extents kept for the expert cache (runtime::expert_floor); 0 without a floor.
    std::int64_t expert_floor_extents = 0;
    // A two-phase expiry claims its complete RAM image until release or lane activity.
    std::array<std::uint64_t, kMaxLanes> idle_capture_ids{};
    // Counts the transitions of a lane to Retained (mark_retained).
    std::uint64_t idle_tick = 0;
    std::array<LaneFence, kMaxLanes> lane_fences{};
    std::array<LaneRecord, kMaxLanes> records{};
    std::optional<PrefillStepProgress> prefill_step;
    std::atomic<std::uint32_t> runtime_prefill_chunk{0};
    std::unordered_map<std::uint64_t, Suspended> suspended;
    std::vector<std::uint32_t> mask_words =
        std::vector<std::uint32_t>(static_cast<std::size_t>(kAllowedTokenWords));
    // The Program call of a decode round over its compacted rows.
    static constexpr std::size_t kRoundTokens     = std::size_t{kMaxLanes} * kRoundWidth;
    static constexpr std::size_t kRoundTopEntries = kRoundTokens * kMaximumTopLogprobs;
    std::array<Lane, kMaxLanes> decode_lanes{};
    std::array<TokenId, kMaxLanes> decode_inputs{};
    std::array<std::uint32_t, kMaxLanes> decode_limits{}, pending_members{};
    std::array<std::uint64_t, kMaxLanes> pending_request_ids{};
    bool pending_logged_round = false;
    std::size_t pending_size  = 0;
    // Successful executor rows map back into the full Program packet. Matcher root
    // errors resolve with zero publication before their lanes can be closed.
    std::array<std::size_t, kMaxLanes> pending_program_rows{};
    std::size_t pending_program_size = 0;
    // Storage of the last decode round by membership row, which the executor reads until the
    // next round.
    std::array<TokenId, kRoundTokens> round_tokens{};
    std::array<float, kRoundTokens> round_logprobs{};
    std::array<std::int32_t, kMaxLanes> round_counts{};
    std::array<TokenId, kRoundTopEntries> round_top_ids{};
    std::array<float, kRoundTopEntries> round_top_logprobs{};
};

static_assert(static_cast<std::uint32_t>(kTopLogprobs) == kMaximumTopLogprobs);
static_assert(kMaxLanes > 0 && static_cast<std::uint32_t>(kMaxLanes) <= kMaximumConcurrency);

std::future<EngineProgram::HostArenas>
EngineProgram::start_host_arenas(const EngineOptions& options, const DeviceContext& device) {
    const std::size_t slab_bytes   = std::size_t{checkpoint_images_per_lane(options)} *
                                     options.max_concurrency * continuation_bytes(options);
    const std::size_t ram_bytes    = options.kv_ram_capacity_bytes;
    const std::uint64_t host_bytes = std::uint64_t{slab_bytes} + ram_bytes;
    if (const HostMemoryBudget budget = host_memory_budget();
        host_bytes > budget.bytes() || kHostMemoryHeadroomBytes > budget.bytes() - host_bytes) {
        constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
        throw std::runtime_error(
            leaf_message("checkpoint and RAM arenas of ") + std::to_string(host_bytes / kMiB) +
            " MiB must leave " + std::to_string(kHostMemoryHeadroomBytes / kMiB) + " MiB of the " +
            std::to_string(budget.bytes() / kMiB) + " MiB of host memory available (MemAvailable " +
            std::to_string(budget.mem_available_bytes / kMiB) + " MiB, cgroup headroom " +
            (budget.cgroup_headroom_bytes
                 ? std::to_string(*budget.cgroup_headroom_bytes / kMiB) + " MiB"
                 : std::string("unlimited")) +
            ")");
    }
    return std::async(std::launch::async, [&device, slab_bytes, ram_bytes] {
        device.bind_to_current_thread();
        HostArenas arenas;
        arenas.checkpoint_slab = std::make_unique<HostPinnedArena>(slab_bytes);
        if (ram_bytes != 0) { arenas.kv_ram = std::make_unique<HostPinnedArena>(ram_bytes); }
        return arenas;
    });
}

EngineProgram::EngineProgram(const LoadedModel& model, const EngineOptions& options,
                             DeviceContext& device, std::future<HostArenas> arenas)
    : impl_(std::make_unique<Impl>(model, options, device, std::move(arenas))) {}

EngineProgram::~EngineProgram() = default;

RequestBasePlan EngineProgram::plan_request_base(const PreparedPrompt& prompt,
                                                 const runtime::ResolvedExecutionOptions& options) {
    const qwen3_6::PreparedPromptData& data = qwen3_6::PreparedPromptAccess::view(prompt);
    if (data.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (data.token_ids.size() > impl_->capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    if (data.has_media()) { throw std::invalid_argument(leaf_message("has no Vision")); }
    for (const TokenId id : data.token_ids) {
        if (id < 0 || id >= kTokenDomain) {
            throw std::invalid_argument("prompt contains a token outside the " +
                                        std::to_string(kTokenDomain) + "-token domain");
        }
    }
    validate_sampling(options.sampling);
    if (options.capture_context_checkpoint) {
        throw std::invalid_argument(leaf_message("has no context checkpoints"));
    }
    if (options.suppressed_token_count > ops::SamplingConfig::kMaximumSuppressedTokens) {
        throw std::invalid_argument("too many suppressed sampling tokens");
    }

    RequestBasePlan base;
    runtime::RequestPlanSummary& summary = base.summary_;
    summary.prompt_tokens                = static_cast<std::uint32_t>(data.token_ids.size());
    summary.requested_output_tokens      = options.requested_output_tokens;
    const std::uint32_t capacity_output  = impl_->capacity - summary.prompt_tokens + 1U;
    summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                          ? FinishReason::OutputLimit
                                          : FinishReason::ContextCapacity;
    // Every output token but the last is appended to the lane.
    const auto lifetime_tokens =
        summary.prompt_tokens + std::max(summary.effective_output_tokens, 1U) - 1U;
    summary.lifetime_admission = runtime::AdmissionResources{
        .active_lanes     = 1,
        .main_kv_pages    = pages_for_tokens(lifetime_tokens),
        .backend_kv_pages = 0,
    };
    if (impl_->ram && summary.effective_output_tokens != 0 &&
        options.reservation_window_tokens == 0) {
        throw std::invalid_argument(
            leaf_message("RAM-on admission needs a positive output window"));
    }
    const auto window_tokens =
        impl_->ram ? std::min(summary.effective_output_tokens, options.reservation_window_tokens)
                   : summary.effective_output_tokens;
    const auto window            = impl_->execution_window(summary.prompt_tokens, window_tokens);
    base.reserve_tokens_         = summary.prompt_tokens + std::max(window_tokens, 1U) - 1U;
    summary.admission            = window.admission;
    summary.suspension_bytes     = window.suspension_bytes;
    summary.window_output_tokens = window_tokens;
    summary.transient_bytes      = 0;
    summary.transient_alignment  = 1;
    // One service unit per startup-width prefill step and per decoded token. Serving represents
    // each unit with finer quanta so a chunk switch does not invalidate admission credits.
    // A retry re-prefills a prompt bounded by the reserved context.
    const std::uint64_t decoded_tokens =
        summary.effective_output_tokens == 0 ? 0U : summary.effective_output_tokens - 1U;
    const auto scale = impl_->service_work_scale();
    summary.service_work_quanta =
        impl_->prefill_work(summary.prompt_tokens) + decoded_tokens * scale;
    if (data.generation_recovery) {
        summary.service_work_quanta += qwen3_6::GenerationRecoveryContext::maximum_attempts *
                                       (impl_->prefill_work(lifetime_tokens) + 2U * scale);
    }

    base.sampling_ = options.sampling;
    base.suppressed_tokens_.reserve(options.suppressed_token_count);
    for (std::uint32_t i = 0; i < options.suppressed_token_count; ++i) {
        const TokenId token = options.suppressed_token_ids.at(i);
        if (token < 0 || token >= kTokenDomain) {
            throw std::invalid_argument("suppressed sampling token is outside the vocabulary");
        }
        base.suppressed_tokens_.push_back(token);
    }
    base.token_logprobs_ = options.token_logprobs;
    base.allow_reuse_    = options.allow_prefix_reuse && data.identity.reusable;
    base.force_cold_     = options.force_cold_prefill;
    base.cache_write_    = options.cache_write;
    if (options.cache_write && options.allow_prefix_reuse && data.identity.reusable) {
        base.rewrite_ = data.identity.rewrite_checkpoint;
    }
    return base;
}

RequestPlan EngineProgram::plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                                 const RequestBasePlan& base) {
    const auto& entry = impl_->record(lane);
    RequestPlan plan;
    plan.base_ = base;
    plan.lane_ = lane;
    if (!base.allow_reuse_ || base.force_cold_ || entry.phase != Impl::Phase::Retained) {
        return plan;
    }
    const auto& incoming = qwen3_6::PreparedPromptAccess::view(prompt).token_ids;
    auto matches         = [&](std::size_t frontier) {
        return frontier > 0 && frontier <= incoming.size() && frontier <= entry.tokens.size() &&
               std::equal(entry.tokens.begin(),
                          entry.tokens.begin() + static_cast<std::ptrdiff_t>(frontier),
                          incoming.begin());
    };
    auto& summary = plan.base_.summary_;
    if (matches(entry.tokens.size())) {
        summary.reusable_prompt_tokens = static_cast<std::uint32_t>(entry.tokens.size());
        summary.disk_reuse_path        = PrefixReusePath::AppendAtFrontier;
    } else {
        if (entry.rewrite && matches(entry.rewrite->frontier)) {
            summary.reusable_prompt_tokens = entry.rewrite->frontier;
            summary.disk_reuse_path =
                entry.rewrite->kind == qwen3_6::RewriteCheckpointKind::TurnClosure
                    ? PrefixReusePath::RestoreTurnCheckpoint
                    : PrefixReusePath::RestoreResponseCheckpoint;
        }
        if (entry.rollback_frontier > summary.reusable_prompt_tokens &&
            matches(entry.rollback_frontier)) {
            summary.reusable_prompt_tokens = entry.rollback_frontier;
            summary.disk_reuse_path        = PrefixReusePath::RestoreTurnRollback;
        }
    }
    if (summary.reusable_prompt_tokens != 0) {
        summary.reuse_source = PrefixReuseSource::VramResident;
        // Prefill finalization costs one startup-width service unit even when the suffix is empty.
        summary.service_work_quanta -= impl_->prefill_work(summary.prompt_tokens);
        summary.service_work_quanta += std::max<std::uint64_t>(
            1, impl_->prefill_work(summary.prompt_tokens - summary.reusable_prompt_tokens));
    }
    return plan;
}

RequestPlan EngineProgram::plan_ram_reuse(const PreparedPrompt& prompt,
                                          const RequestBasePlan& base) {
    RequestPlan plan;
    plan.base_ = base;
    if (!impl_->ram || !base.allow_reuse_ || base.force_cold_) { return plan; }
    const auto& data = qwen3_6::PreparedPromptAccess::view(prompt);
    const auto match = impl_->ram->plan_match(data, tier::prefix_hash_chain(data));
    if (!match) { return plan; }
    auto& summary                  = plan.base_.summary_;
    summary.reuse_source           = PrefixReuseSource::HostRam;
    summary.ram_entry_id           = match->entry_id;
    summary.reusable_prompt_tokens = match->reuse_base;
    summary.disk_reuse_path        = match->reuse;
    summary.service_work_quanta -= impl_->prefill_work(summary.prompt_tokens);
    summary.service_work_quanta +=
        std::max<std::uint64_t>(1, impl_->prefill_work(summary.prompt_tokens - match->reuse_base));
    return plan;
}

RequestPlan EngineProgram::plan_disk_reuse(const PreparedPrompt& prompt,
                                           const RequestBasePlan& base) {
    RequestPlan plan;
    plan.base_ = base;
    if (!impl_->disk || !base.allow_reuse_ || base.force_cold_) { return plan; }
    const auto& data = qwen3_6::PreparedPromptAccess::view(prompt);
    const auto match = impl_->disk->plan_match(data, tier::prefix_hash_chain(data));
    if (!match) { return plan; }
    auto& summary                     = plan.base_.summary_;
    summary.reuse_source              = PrefixReuseSource::HostDisk;
    summary.disk_entry_id             = match->entry_id;
    summary.reusable_prompt_tokens    = match->reuse_base;
    summary.disk_reuse_path           = match->reuse;
    summary.disk_execution_frontier   = match->execution_frontier;
    summary.disk_hash_f_lo            = match->hash_f.lo;
    summary.disk_hash_f_hi            = match->hash_f.hi;
    summary.disk_committed_generation = match->committed_generation;
    summary.service_work_quanta -= impl_->prefill_work(summary.prompt_tokens);
    summary.service_work_quanta +=
        std::max<std::uint64_t>(1, impl_->prefill_work(summary.prompt_tokens - match->reuse_base));
    return plan;
}

bool EngineProgram::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= static_cast<std::uint32_t>(impl_->program.lanes())) { return false; }
    const auto& entry    = impl_->records.at(lane);
    const bool consuming = plan.base_.cache_write_ && plan.lane_ == lane &&
                           plan.summary().reuse_source == PrefixReuseSource::VramResident;
    const bool empty     = entry.phase == Impl::Phase::Idle && !entry.lane;
    if (!empty && !(consuming && entry.phase == Impl::Phase::Retained)) { return false; }
    const std::int64_t credit = consuming ? pages_for_tokens(entry.reserve_tokens) : 0;
    return pages_for_tokens(plan.base_.reserve_tokens_) <=
           impl_->program.kv_free_tokens() / kPageTokens + credit;
}

bool EngineProgram::can_admit_lane_after_releasing(
    std::uint32_t lane, const RequestPlan& plan,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    if (lane >= static_cast<std::uint32_t>(impl_->program.lanes())) { return false; }
    const auto& entry = impl_->records.at(lane);
    if (entry.phase != Impl::Phase::Idle && entry.phase != Impl::Phase::Retained) { return false; }
    const bool fork =
        !plan.base_.cache_write_ && plan.summary().reuse_source == PrefixReuseSource::VramResident;
    if (fork && plan.lane_ == lane && has_retained_lane(lane) &&
        (!impl_->ram || !retained_lane_cache_writable(lane))) {
        // The executor secures a complete-original RAM image before releasing this source.
        return false;
    }
    // A disposable fork keeps its source.
    std::array<std::uint32_t, kMaxLanes> victims{};
    std::size_t count = 0;
    for (const auto victim : release_lanes) {
        if (!(fork && victim == plan.lane_) && count < victims.size()) {
            victims.at(count++) = victim;
        }
    }
    return kv_fits_after_releasing(
        lane, {.active_lanes = 1, .main_kv_pages = pages_for_tokens(plan.base_.reserve_tokens_)},
        std::span(victims).first(count));
}

bool EngineProgram::kv_fits_after_releasing(
    std::uint32_t lane, const runtime::AdmissionResources& resources,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    const auto lanes = static_cast<std::uint32_t>(impl_->program.lanes());
    if (lane >= lanes || resources.backend_kv_pages != 0) { return false; }
    const auto reserved = [this](std::uint32_t at) -> std::int64_t {
        const auto& record = impl_->records.at(at);
        return record.lane ? pages_for_tokens(record.reserve_tokens) : 0;
    };
    std::int64_t available = impl_->program.kv_free_tokens() / kPageTokens + reserved(lane);
    std::array<bool, kMaxLanes> counted{};
    counted.at(lane) = true;
    for (const auto victim : release_lanes) {
        if (victim >= lanes || counted.at(victim) || !has_retained_lane(victim)) { continue; }
        counted.at(victim) = true;
        available += reserved(victim);
    }
    return static_cast<std::int64_t>(resources.main_kv_pages) <= available;
}

bool EngineProgram::retained_lane_extended_by(std::uint32_t lane,
                                              const RequestPlan& plan) const noexcept {
    if (!has_retained_lane(lane) || plan.lane_ != lane ||
        plan.summary().reuse_source != PrefixReuseSource::VramResident) {
        return false;
    }
    const auto& entry = impl_->records.at(lane);
    // A preserve-off next turn rewrites the previous reasoning, so it extends the previous
    // prompt only through its turn-closure checkpoint. A loop continuation's prompt also holds
    // the kept tokens of its reply, and its checkpoint stays at the end of the admitted prompt.
    auto previous = static_cast<std::uint32_t>(entry.prompt.size());
    if (entry.rewrite) { previous = std::min(previous, entry.rewrite->frontier); }
    // A VRAM plan reuses a prefix of the lane's committed tokens, which begin with its prompt.
    return previous != 0 && plan.summary().reusable_prompt_tokens >= previous;
}

bool EngineProgram::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                           const RequestPlan& plan) const noexcept {
    std::array<std::uint32_t, kMaxLanes> victims{};
    const auto count = static_cast<std::uint32_t>(impl_->program.lanes());
    for (std::uint32_t i = 0; i < count; ++i) { victims.at(i) = i; }
    return can_admit_lane_after_releasing(lane, plan, std::span(victims).first(count));
}

runtime::AdmissionResources EngineProgram::admission_capacity() const noexcept {
    return runtime::AdmissionResources{
        .active_lanes = static_cast<std::uint32_t>(impl_->program.lanes()),
        .main_kv_pages =
            static_cast<std::uint32_t>(impl_->program.kv_capacity_tokens() / kPageTokens),
        .backend_kv_pages = 0,
    };
}

#include "runtime/engine/paged_program/execution_windows_impl.h"

runtime::PrefillStepResult
EngineProgram::start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan&& plan,
                                  runtime::TransientRegion transient, runtime::PrefillPace pace,
                                  const OutputSession* output, runtime::PrefillStepLatch latch) {
    const auto setup_started = impl_->observe_serving ? Clock::now() : Clock::time_point{};
    Impl::LaneRecord& entry  = impl_->record(lane);
    const RequestPlan owned  = std::move(plan);
    const auto reuse         = owned.summary().reusable_prompt_tokens;
    if (entry.phase != Impl::Phase::Idle && entry.phase != Impl::Phase::Retained) {
        throw std::logic_error(leaf_message("prefill lane is occupied"));
    }
    const bool host_reuse = owned.summary().reuse_source == PrefixReuseSource::HostRam ||
                            owned.summary().reuse_source == PrefixReuseSource::HostDisk;
    if ((!host_reuse && owned.base_.cache_write_ && owned.lane_ != lane) || transient) {
        throw std::logic_error(leaf_message("prefill plan does not match its lane"));
    }
    qwen3_6::PreparedPromptData data = qwen3_6::PreparedPromptAccess::take(std::move(prompt));
    const RequestBasePlan& base      = owned.base_;
    if (data.token_ids.size() != base.summary_.prompt_tokens) {
        throw std::logic_error(leaf_message("prefill prompt differs from its plan"));
    }

    LaneSampling sampling;
    sampling.temperature       = base.sampling_.temperature;
    sampling.top_k             = base.sampling_.top_k;
    sampling.top_p             = base.sampling_.top_p;
    sampling.min_p             = base.sampling_.min_p;
    sampling.presence_penalty  = base.sampling_.presence_penalty;
    sampling.frequency_penalty = base.sampling_.frequency_penalty;
    sampling.p_less            = base.sampling_.p_less;
    sampling.seed              = base.sampling_.seed;
    sampling.suppressed_tokens = base.suppressed_tokens_;
    sampling.top_logprobs      = base.token_logprobs_;

    // The idle log names the chat that a lane goes on with, or that gives the lane up.
    const bool restored_state = entry.tier_restored;
    const bool forked         = entry.start_unlogged && !restored_state;
    const bool replaced       = impl_->idle_log && reuse != 0 && !restored_state && !forked &&
                                entry.phase == Impl::Phase::Retained &&
                                !retained_lane_extended_by(lane, owned);
    const auto leaving = replaced ? impl_->departure(entry) : std::vector<runtime::SavedState>{};
    std::function<runtime::SavedPrefix(std::uint32_t)> prompt_prefix;
    if (impl_->idle_log && (reuse == 0 || restored_state)) {
        prompt_prefix = [hashes = tier::prefix_hash_chain(data)](std::uint32_t tokens) {
            const auto& hash = hashes.at(tokens);
            return runtime::SavedPrefix{tokens, hash.lo, hash.hi};
        };
    }

    // The request mutates the lane's pages and images, so a direct disk spill must stop reading
    // them first; a committed one stays the lane's disk_entry_id for later extension.
    impl_->leave_retention(entry);
    const void* image        = nullptr;
    const bool tier_restored = entry.tier_restored;
    if (tier_restored) {
        if (!host_reuse || reuse == 0 || !entry.lane) {
            throw std::logic_error(leaf_message("host restore lost its winning plan"));
        }
        wait_kv_ram_copies_on_compute();
        image = entry.tier_image;
    } else if (reuse != 0 && base.cache_write_) {
        if (!entry.lane || entry.phase != Impl::Phase::Retained) {
            throw std::logic_error(leaf_message("retained plan lost its source"));
        }
        if (owned.summary().disk_reuse_path == PrefixReusePath::RestoreTurnRollback) {
            image = entry.rollback_image;
        } else if (owned.summary().disk_reuse_path != PrefixReusePath::AppendAtFrontier) {
            image = entry.rewrite_image;
        }
    }
    if (reuse == 0 && entry.lane) { impl_->close(entry); }
    entry.generated.clear();
    entry.sampled_count = 0;
    entry.speculative   = {};
    entry.timings       = {};
    entry.prefill_steps.clear();
    entry.typical_cycle_reasoning = false;
    entry.token_logprobs          = base.token_logprobs_;
    entry.reserve_tokens          = base.reserve_tokens_;
    entry.window_output_tokens    = base.summary_.window_output_tokens;
    entry.effective_output_tokens = base.summary_.effective_output_tokens;
    entry.output                  = output;
    entry.identity.assign(data);
    entry.system_capture.reset();
    if (impl_->ram && impl_->system_prompt_limit != 0 && base.cache_write_ && base.allow_reuse_ &&
        data.system_prompt_frontier && *data.system_prompt_frontier > reuse) {
        const auto hashes = tier::prefix_hash_chain(data);
        if (!impl_->ram->has_system_prompt(data, hashes.at(*data.system_prompt_frontier))) {
            entry.system_capture = data.system_prompt_frontier;
        }
    }
    entry.prompt        = std::move(data.token_ids);
    entry.tier_restored = false;
    entry.turn_closed   = false;
    entry.appended      = reuse;
    entry.allow_reuse   = base.allow_reuse_;
    entry.cache_write   = base.cache_write_;
    entry.begin         = runtime::BeginSummary{
        .prompt_tokens                  = base.summary_.prompt_tokens,
        .reused_prompt_tokens           = reuse,
        .prefix_reuse_path              = owned.summary().disk_reuse_path,
        .prefix_reuse_source            = owned.summary().reuse_source,
        .system_prompt_cache_hit_tokens = entry.system_restored ? reuse : 0,
    };
    const auto prefix_started =
        impl_->observe_serving && reuse != 0 ? Clock::now() : Clock::time_point{};
    double resident_prefix = 0.0;
    if (reuse != 0) {
        impl_->program.extents().wait_tier_copy(entry.capture_done);
        // Only append may carry evidence. Shared checkpoint images contain none even if
        // promoted to the execution frontier of a host entry.
        const auto phase = owned.summary().disk_reuse_path == PrefixReusePath::AppendAtFrontier
                               ? RestorePhase::AppendTurn
                               : RestorePhase::Prompt;
        if (tier_restored) {
            impl_->program.restore_lane(entry.lane.value(), std::span(entry.prompt).first(reuse),
                                        sampling, image, phase);
        } else {
            impl_->program.reuse_lane(entry.lane.value(), entry.reserve_tokens,
                                      std::span(entry.prompt).first(reuse), sampling, image, phase);
        }
        entry.tokens.assign(entry.prompt.begin(), entry.prompt.begin() + reuse);
        if (impl_->observe_serving) { resident_prefix = seconds_since(prefix_started); }
    } else {
        entry.tokens.clear();
        entry.rewrite.reset();
        entry.lane = impl_->program.open_lane(entry.reserve_tokens, sampling);
    }
    // Never snapshot a disposable branch. A selected checkpoint may be kept only when its exact
    // prefix is still present; otherwise the requested checkpoint is captured while prefilling.
    if (base.cache_write_ && base.rewrite_ && entry.rewrite && entry.rewrite->frontier <= reuse) {
        if (entry.rewrite->frontier == base.rewrite_->frontier) { entry.rewrite = base.rewrite_; }
    } else {
        entry.rewrite.reset();
    }
    entry.capture_rewrite =
        base.rewrite_ && base.rewrite_->frontier > reuse ? base.rewrite_ : std::nullopt;
    entry.rollback_frontier = 0;
    if (reuse != 0 && base.cache_write_ && entry.prompt.size() > reuse) {
        impl_->snapshot(entry, entry.rollback_image, State::HazardEvidence::Checkpoint);
        entry.rollback_frontier = reuse;
    }
    if (!entry.lane) {
        impl_->close(entry);
        throw std::logic_error(leaf_message("admitted a lane the Program cannot open"));
    }
    entry.sampling = std::move(sampling);
    impl_->lane_activity(lane);
    entry.phase = Impl::Phase::Prefill;
    if (impl_->idle_log) {
        using Source = runtime::KvIdleLog::Source;
        if (replaced) {
            entry.start_unlogged = true;
            impl_->idle_log->moved(impl_->log_moment(), lane, runtime::MoveReason::Lane, leaving);
        }
        entry.start_unlogged = false;
        const auto restored  = entry.system_restored ? Source::SystemPrompt
                               : owned.summary().reuse_source == PrefixReuseSource::HostRam
                                   ? Source::Ram
                                   : Source::Ssd;
        const auto [arrived, admitted] = impl_->request_times.at(lane);
        impl_->idle_log->begin(impl_->log_moment(),
                               {.lane            = lane,
                                .source          = reuse == 0       ? Source::Cold
                                                   : restored_state ? restored
                                                   : forked         ? Source::Fork
                                                   : replaced       ? Source::Replace
                                                                    : Source::Lane,
                                .parent_lane     = owned.lane_,
                                .prompt_tokens   = static_cast<std::int64_t>(entry.prompt.size()),
                                .reused_tokens   = reuse,
                                .reserved_pages  = pages_for_tokens(entry.reserve_tokens),
                                .disposable      = !entry.cache_write,
                                .system_tokens   = data.system_prompt_frontier.value_or(0),
                                .prefix          = std::move(prompt_prefix),
                                .arrived         = arrived,
                                .admitted        = admitted,
                                .restore_started = entry.restore_started});
    }
    entry.restore_started.reset();
    entry.system_restored          = false;
    const double setup             = impl_->observe_serving ? seconds_since(setup_started) : 0.0;
    auto result                    = impl_->advance(entry, pace, latch);
    result.admission_setup_seconds = setup - resident_prefix;
    result.resident_prefix_setup_seconds = resident_prefix;
    return result;
}

PrefillChunkUpdate EngineProgram::set_prefill_chunk(std::uint32_t tokens) noexcept {
    if (!impl_->observe_serving) { return PrefillChunkUpdate::Unsupported; }
    if (!runtime::valid_prefill_chunk(tokens, impl_->super_chunk_tokens())) {
        return PrefillChunkUpdate::InvalidSize;
    }
    impl_->runtime_prefill_chunk.store(tokens, std::memory_order_relaxed);
    return PrefillChunkUpdate::Applied;
}

std::uint32_t EngineProgram::effective_prefill_chunk() const noexcept {
    return impl_->effective_prefill_chunk();
}

runtime::PrefillStepResult EngineProgram::advance_prefill_lane(std::uint32_t lane,
                                                               runtime::PrefillPace pace,
                                                               runtime::PrefillStepLatch latch) {
    return impl_->advance(impl_->record(lane), pace, latch);
}

runtime::BatchedGeneratedRound
EngineProgram::decode_batch(std::span<const std::uint32_t> lanes,
                            std::span<const runtime::RoundBudget> budgets,
                            std::span<const std::uint64_t> request_ids) {
    Impl& self = *impl_;
    if (lanes.empty() || lanes.size() > static_cast<std::size_t>(self.program.lanes()) ||
        budgets.size() != lanes.size() ||
        (!request_ids.empty() && request_ids.size() != lanes.size())) {
        throw std::invalid_argument(leaf_message("decode membership is invalid"));
    }
    if (self.pending_size != 0) {
        throw std::logic_error(leaf_message("decode packet is unresolved"));
    }
    runtime::BatchedGeneratedRound round;
    self.round_counts.fill(0);
    bool logprobs = false;
    // Rows that reach the Program, compacted; row_of maps them back to membership rows.
    std::array<std::size_t, kMaxLanes> row_of{};
    std::size_t sampled_rows = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        Impl::LaneRecord& entry = self.record(lanes[row]);
        if (std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row),
                      lanes[row]) != lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument(leaf_message("decode repeats a lane"));
        }
        if (entry.phase != Impl::Phase::Ready || !entry.lane || entry.generated.empty() ||
            budgets[row].generated_tokens_remaining == 0 ||
            self.program.committed(*entry.lane) >=
                static_cast<std::int32_t>(entry.reserve_tokens)) {
            throw std::logic_error(leaf_message("decode row is not decode-ready"));
        }
        self.arm_typical_exclude(entry);
        try {
            self.arm_token_mask(entry);
        } catch (const RequestError&) {
            // The request's output constraint admits no token: it fails alone and its lane
            // closes before the round (BatchedGeneratedRound::row_errors).
            round.row_errors.at(row) = std::current_exception();
            self.close(entry);
            continue;
        }
        round.cycle_exclusions.at(row)      = entry.sampling.typical_exclude >= 0;
        self.decode_lanes.at(sampled_rows)  = *entry.lane;
        self.decode_inputs.at(sampled_rows) = entry.generated.back();
        self.decode_limits.at(sampled_rows) = budgets[row].generated_tokens_remaining;
        if (!request_ids.empty()) { self.pending_request_ids.at(sampled_rows) = request_ids[row]; }
        row_of.at(sampled_rows++) = row;
        logprobs                  = logprobs || entry.token_logprobs;
    }

    const std::size_t batch = lanes.size();
    std::size_t width       = 1;
    if (sampled_rows != 0) {
        // Read the fences before submission. They may settle by the time the replay returns,
        // and the disk restore fence does not account for direct device-to-disk spills.
        const bool overlaps_kv_copy = self.program.uses_online_draft_picker() &&
                                      (self.ram || self.disk) &&
                                      (!kv_copies_ready() || !self.cancel_copy_stream_ready() ||
                                       (self.disk && self.disk->device_spill_pending()));
        const auto started          = Clock::now();
        const auto packet           = self.program.decode_round(
            std::span<const Lane>(self.decode_lanes).first(sampled_rows),
            std::span<const TokenId>(self.decode_inputs).first(sampled_rows),
            std::span<const std::uint32_t>(self.decode_limits).first(sampled_rows),
            logprobs ? RoundLogprobs::Report : RoundLogprobs::Skip,
            self.prefill_step  ? runtime::AdaptiveTimingSample::PrefillOverlap
            : overlaps_kv_copy ? runtime::AdaptiveTimingSample::KvCopyOverlap
                               : runtime::AdaptiveTimingSample::Clean);
        const double seconds      = seconds_since(started);
        width                     = static_cast<std::size_t>(packet.width);
        const bool deferred       = self.program.pending_speculative();
        self.pending_program_size = sampled_rows;
        self.pending_logged_round = !request_ids.empty();
        std::size_t pending_rows  = 0;
        for (std::size_t sampled = 0; sampled < sampled_rows; ++sampled) {
            const std::size_t row   = row_of.at(sampled);
            Impl::LaneRecord& entry = self.records.at(lanes[row]);
            const auto count        = packet.counts[sampled];
            if (!packet.row_errors.empty() && packet.row_errors[sampled]) {
                round.row_errors.at(row) = packet.row_errors[sampled];
                continue;
            }
            self.pending_members[pending_rows]        = lanes[row];
            self.pending_program_rows[pending_rows++] = sampled;
            if (count < 1 || count > packet.width) {
                throw std::logic_error(leaf_message("returned an invalid licensed packet extent"));
            }
            entry.pending_input    = self.decode_inputs[sampled];
            entry.pending_deferred = deferred;
            entry.sampled_count    = static_cast<std::uint32_t>(count);
            if (!deferred) { entry.tokens.push_back(entry.pending_input); }
            entry.phase = Impl::Phase::Sampled;
            entry.timings.decode_seconds += seconds;
            self.round_counts[row] = count;
            for (std::size_t column = 0; column < static_cast<std::size_t>(count); ++column) {
                const auto from     = sampled * width + column;
                const auto to       = row * width + column;
                const TokenId token = packet.tokens[from];
                if (token < 0 || token >= kTokenDomain) {
                    throw std::logic_error(leaf_message("sampled outside the token domain"));
                }
                entry.sampled_tokens[column] = token;
                self.round_tokens[to]        = token;
                if (logprobs) {
                    self.round_logprobs[to] = packet.logprobs[from];
                    std::copy_n(packet.top_ids.begin() +
                                    static_cast<std::ptrdiff_t>(from * kMaximumTopLogprobs),
                                kMaximumTopLogprobs,
                                self.round_top_ids.begin() +
                                    static_cast<std::ptrdiff_t>(to * kMaximumTopLogprobs));
                    std::copy_n(packet.top_logprobs.begin() +
                                    static_cast<std::ptrdiff_t>(from * kMaximumTopLogprobs),
                                kMaximumTopLogprobs,
                                self.round_top_logprobs.begin() +
                                    static_cast<std::ptrdiff_t>(to * kMaximumTopLogprobs));
                }
            }
            entry.sampled = entry.sampled_tokens[0];
        }
        self.pending_size = pending_rows;
        if (pending_rows == 0) {
            const std::array<std::int32_t, kMaxLanes> discard{};
            self.program.resolve_round(
                std::span(discard).first(self.pending_program_size),
                std::span(self.pending_request_ids).first(request_ids.empty() ? 0 : sampled_rows));
            self.pending_program_size = 0;
        }
    }
    round.tokens     = std::span<const TokenId>(self.round_tokens).first(batch * width);
    round.row_counts = std::span<const std::int32_t>(self.round_counts).first(batch);
    round.row_stride = static_cast<std::uint32_t>(width);
    if (logprobs) {
        round.logprobs = runtime::RoundLogprobs{
            .token_logprobs = std::span<const float>(self.round_logprobs).first(batch * width),
            .top_ids        = std::span<const TokenId>(self.round_top_ids)
                                  .first(batch * width * kMaximumTopLogprobs),
            .top_logprobs   = std::span<const float>(self.round_top_logprobs)
                                  .first(batch * width * kMaximumTopLogprobs),
        };
    }
    return round;
}

bool EngineProgram::speculation_logging() const noexcept {
    return program_speculation_logging(impl_->program);
}

void EngineProgram::log_request_completion(std::uint64_t request, std::uint32_t prompt_tokens,
                                           std::size_t output_tokens,
                                           const ResolvedSamplingParameters& sampling,
                                           std::optional<FinishReason> reason) noexcept {
    log_program_request(impl_->program, request, prompt_tokens, output_tokens, sampling, reason);
}

std::uint32_t EngineProgram::prefill_remaining_tokens(std::uint32_t lane) const {
    const Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Prefill) { return 0; }
    return static_cast<std::uint32_t>(entry.prompt.size() - entry.appended);
}

bool EngineProgram::prefill_suspendable(std::uint32_t lane) const {
    return impl_->record(lane).phase == Impl::Phase::Prefill;
}

bool EngineProgram::overlaps_prefill() const noexcept {
    return program_overlaps_prefill(impl_->program);
}

void EngineProgram::resume_prefill_lane(std::uint32_t lane) const {
    if (impl_->record(lane).phase != Impl::Phase::Prefill) {
        throw std::logic_error(leaf_message("resumed a lane that is not prefilling"));
    }
}

runtime::MixedGeneratedRound
EngineProgram::decode_batch_with_prefill(std::span<const std::uint32_t> /*lanes*/,
                                         std::span<const runtime::RoundBudget> /*budgets*/,
                                         std::uint32_t /*owner_lane*/) {
    unsupported("mixed prefill and decode forward");
}

void EngineProgram::set_suppressed_tokens_lane(std::uint32_t lane,
                                               std::span<const TokenId> tokens) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if (!entry.lane) { throw std::logic_error(leaf_message("lane is not open")); }
    if (tokens.size() > static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("too many suppressed sampling tokens");
    }
    for (const TokenId token : tokens) {
        if (token < 0 || token >= kTokenDomain) {
            throw std::invalid_argument("suppressed sampling token is outside the vocabulary");
        }
    }
    entry.sampling.suppressed_tokens.assign(tokens.begin(), tokens.end());
    impl_->program.set_sampling(*entry.lane, entry.sampling);
}

void EngineProgram::clear_suppressed_tokens_lane(std::uint32_t lane) {
    set_suppressed_tokens_lane(lane, {});
}

void EngineProgram::set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled) {
    impl_->record(lane).typical_cycle_reasoning = enabled;
}

void EngineProgram::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Sampled) {
        throw std::logic_error(leaf_message("prefill lane has no sampled token"));
    }
    entry.generated.push_back(entry.sampled);
    entry.speculative = impl_->program.speculative_stats(entry.lane.value());
    if (terminal) {
        (void)impl_->retain(entry);
        return;
    }
    entry.phase = Impl::Phase::Ready;
}

void EngineProgram::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                          std::span<const std::uint32_t> accepted_tokens,
                                          std::span<const std::uint8_t> terminal,
                                          std::span<const std::uint8_t> cancelled,
                                          std::span<const std::uint8_t> rejected) {
    if (lanes.empty() || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || cancelled.size() != lanes.size() ||
        (!rejected.empty() && rejected.size() != lanes.size())) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }
    Impl& self = *impl_;
    if (lanes.size() != self.pending_size) {
        throw std::logic_error(
            leaf_message("resolution differs from its compact pending membership"));
    }
    std::array<std::int32_t, kMaxLanes> counts{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const Impl::LaneRecord& entry = self.record(lanes[row]);
        const bool discard            = !rejected.empty() && rejected[row] != 0;
        const auto count              = accepted_tokens[row];
        if (lanes[row] != self.pending_members[row] || entry.phase != Impl::Phase::Sampled ||
            entry.pending_deferred != self.program.pending_speculative() ||
            count > entry.sampled_count || ((cancelled[row] != 0 || discard) && count != 0) ||
            (cancelled[row] != 0 && terminal[row] == 0) ||
            (discard && (!entry.pending_deferred || terminal[row] != 0 || cancelled[row] != 0)) ||
            (count == 0 && cancelled[row] == 0 && !discard)) {
            throw std::logic_error(leaf_message("publication is not a valid licensed prefix"));
        }
        counts[self.pending_program_rows[row]] = static_cast<std::int32_t>(count);
    }
    const auto started = Clock::now();
    self.program.resolve_round(
        std::span(counts).first(self.pending_program_size),
        std::span(self.pending_request_ids)
            .first(self.pending_logged_round ? self.pending_program_size : 0));
    self.pending_program_size = 0;
    const double seconds      = seconds_since(started);
    self.pending_size         = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        Impl::LaneRecord& entry = self.record(lanes[row]);
        const auto count        = accepted_tokens[row];
        entry.timings.decode_seconds += seconds;
        entry.speculative = self.program.speculative_stats(entry.lane.value());
        if (entry.pending_deferred && count != 0) {
            // n licensed outputs execute the old anchor followed by their first n-1 IDs.
            entry.tokens.push_back(entry.pending_input);
            entry.tokens.insert(entry.tokens.end(), entry.sampled_tokens.begin(),
                                entry.sampled_tokens.begin() +
                                    static_cast<std::ptrdiff_t>(count - 1));
        }
        if (count != 0) {
            entry.generated.insert(entry.generated.end(), entry.sampled_tokens.begin(),
                                   entry.sampled_tokens.begin() +
                                       static_cast<std::ptrdiff_t>(count));
            entry.sampled = entry.generated.back();
        } else if (entry.pending_deferred) {
            entry.sampled = entry.generated.back();
        }
        entry.sampled_count = 0;
        if (terminal[row] != 0) {
            (void)self.retain(entry);
        } else {
            entry.phase = Impl::Phase::Ready;
        }
    }
}

void EngineProgram::abort_lane(std::uint32_t lane) noexcept {
    if (lane >= kMaxLanes) { return; }
    // The executor aborts only once an outcome is decided (cancellation, a failed request, or
    // fail_all after a device fault). Releasing the Program lane issues device work; if that
    // fails, the device error is sticky and the next Program call reports it, while the record
    // is already Idle.
    try {
        impl_->close(impl_->records.at(lane));
        // NOLINTNEXTLINE(bugprone-empty-catch): reported by the next device call; see above.
    } catch (...) {}
}

bool EngineProgram::retain_reusable_lane(std::uint32_t lane) {
    return impl_->retain(impl_->record(lane));
}

bool EngineProgram::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < static_cast<std::uint32_t>(impl_->program.lanes()) &&
           impl_->records.at(lane).phase == Impl::Phase::Retained;
}

bool EngineProgram::retained_lane_cache_writable(std::uint32_t lane) const noexcept {
    return has_retained_lane(lane) && impl_->records.at(lane).cache_write;
}

bool EngineProgram::retained_lane_precedes(std::uint32_t left, std::uint32_t right) const noexcept {
    const auto candidate = [this](std::uint32_t lane) {
        const auto& record = impl_->records.at(lane);
        return runtime::RetainedLane{.disposable  = !record.cache_write,
                                     .tokens      = record.tokens.size(),
                                     .persistence = record.persistence,
                                     .idle_tick   = record.idle_tick,
                                     .lane        = lane};
    };
    return runtime::retained_lane_precedes(candidate(left), candidate(right));
}

void EngineProgram::evict_retained_lane(std::uint32_t lane, std::uint32_t for_lane) {
    if (!has_retained_lane(lane)) { return; }
    impl_->close(impl_->record(lane),
                 lane == for_lane ? runtime::MoveReason::Lane : runtime::MoveReason::Pages);
}

void EngineProgram::note_request_times(std::uint32_t lane, Clock::time_point arrived,
                                       Clock::time_point admitted) {
    impl_->request_times.at(lane) = {arrived, admitted};
}

std::optional<Clock::time_point> EngineProgram::service_idle_log(std::size_t waiting) {
    if (!impl_->idle_log) { return std::nullopt; }
    auto& log                = *impl_->idle_log;
    const auto floor         = impl_->expert_floor();
    const bool demand_missed = runtime::idle_eviction_needed(
        impl_->program.extents().lendable_extents(), impl_->program.flex_demand().extents,
        impl_->idle_headroom_extents);
    if (log.state_due(Clock::now(), floor, demand_missed)) {
        log.state(impl_->log_moment(), floor, demand_missed, static_cast<std::int64_t>(waiting),
                  impl_->held_prefixes());
    }
    return log.deadline();
}

void EngineProgram::mark_turn_closed(std::uint32_t lane) noexcept {
    impl_->records.at(lane).turn_closed = true;
}

void EngineProgram::set_reply_ending(std::uint32_t lane, runtime::ReplyEnding ending) {
    impl_->idle_lanes.set_ending(lane, ending);
    if (impl_->idle_log) { impl_->idle_log->ending(impl_->log_moment(), lane, ending); }
}

bool EngineProgram::copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                         std::vector<TokenId>& tokens,
                                         std::uint32_t& rewrite_frontier) const {
    tokens.clear();
    rewrite_frontier  = 0;
    const auto& entry = impl_->record(lane);
    if (!entry.lane || entry.tokens.size() < prompt_tokens) { return false; }
    tokens.assign(entry.tokens.begin(), entry.tokens.begin() + prompt_tokens);
    if (entry.rewrite) { rewrite_frontier = entry.rewrite->frontier; }
    return true;
}

bool EngineProgram::revert_cancelled_prefill_lane(std::uint32_t lane) {
    auto& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Prefill || !entry.allow_reuse || !entry.cache_write) {
        return false;
    }
    impl_->drop_prefill_step(entry);
    const auto frontier = entry.rollback_frontier != 0
                              ? entry.rollback_frontier
                              : (entry.rewrite ? entry.rewrite->frontier : 0U);
    if (frontier == 0) { return false; }
    const void* image = entry.rollback_frontier != 0 ? entry.rollback_image : entry.rewrite_image;
    impl_->program.reuse_lane(entry.lane.value(), frontier, std::span(entry.tokens).first(frontier),
                              entry.sampling, image);
    entry.tokens.resize(frontier);
    if (entry.rewrite && entry.rewrite->frontier > frontier) { entry.rewrite.reset(); }
    return impl_->retain(entry);
}

void EngineProgram::fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                                       const RequestPlan& plan) {
    auto& from          = impl_->record(source);
    auto& to            = impl_->record(destination);
    const auto frontier = plan.summary().reusable_prompt_tokens;
    if (destination == source || !has_retained_lane(source) || to.lane || plan.base_.cache_write_ ||
        frontier == 0 || plan.lane_ != source) {
        throw std::logic_error(
            leaf_message("fork requires an independent destination and retained source"));
    }
    // A fork only reads the immutable retained source, so an expiry capture already claimed for
    // it stays valid; releasing it would make the later expiry store a duplicate entry, which
    // the RAM tier does not deduplicate.
    const auto ending = impl_->idle_lanes.ending(source);
    impl_->idle_lanes.activity(source);
    try {
        to.lane = impl_->program.open_lane(plan.base_.reserve_tokens_, LaneSampling{});
        if (!to.lane) {
            throw std::logic_error(leaf_message("admitted fork cannot allocate its destination"));
        }
        to.reserve_tokens = plan.base_.reserve_tokens_;
        to.start_unlogged = true;
        impl_->program.state().copy_prefix(to.lane.value(), from.lane.value(),
                                           static_cast<std::int32_t>(frontier),
                                           impl_->device.stream);
        const auto path = plan.summary().disk_reuse_path;
        if (path != PrefixReusePath::AppendAtFrontier) {
            impl_->program.state().unpack_continuation(*to.lane,
                                                       path == PrefixReusePath::RestoreTurnRollback
                                                           ? from.rollback_image
                                                           : from.rewrite_image,
                                                       impl_->device.stream);
        }
        // Completion protects the original pages and checkpoint images before the executor can
        // admit another reader or recycle their lane.
        CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
    } catch (...) {
        impl_->idle_lanes.idle(source, !from.cache_write, Clock::now(), ending);
        throw;
    }
    impl_->idle_lanes.idle(source, !from.cache_write, Clock::now(), ending);
}

void EngineProgram::report_decode_publication() {
    const auto report = [](auto& program) {
        if constexpr (requires { program.report_decode_publication(); }) {
            program.report_decode_publication();
        }
    };
    report(impl_->program);
}

std::optional<std::chrono::milliseconds> EngineProgram::service_expert_refill(bool allow_refill) {
    return impl_->program.service_expert_refill(allow_refill);
}

void EngineProgram::allow_slow_expert_refill(bool allow) noexcept {
    const auto pass_on = [allow](auto& program) {
        if constexpr (requires { program.allow_slow_expert_refill(allow); }) {
            program.allow_slow_expert_refill(allow);
        }
    };
    pass_on(impl_->program);
}

std::optional<Clock::time_point> EngineProgram::idle_lane_deadline() const {
    return impl_->idle_lanes.deadline(impl_->expert_floor());
}

std::optional<std::uint32_t> EngineProgram::expire_idle_lane() {
    const auto now             = Clock::now();
    const bool eviction_needed = runtime::idle_eviction_needed(
        impl_->program.extents().lendable_extents(), impl_->program.flex_demand().extents,
        impl_->idle_headroom_extents);
    const auto expired = impl_->idle_lanes.due(now, eviction_needed, impl_->expert_floor());
    if (!expired) { return std::nullopt; }
    const auto lane = expired->lane;
    if (!has_retained_lane(lane)) {
        impl_->lane_activity(lane);
        return std::nullopt;
    }
    auto& entry = impl_->record(lane);
    if (impl_->idle_log) {
        impl_->idle_log->decide(now, lane,
                                impl_->expert_floor() == runtime::ExpertFloor::Below
                                    ? runtime::MoveReason::Floor
                                    : runtime::MoveReason::Normal);
    }
    const auto failed = [&](runtime::MoveTarget target) {
        impl_->idle_lanes.retry(lane, Clock::now());
        if (impl_->idle_log) { impl_->idle_log->move_failed(impl_->log_moment(), lane, target); }
    };
    if (!expired->disposable) {
        if (entry.disk_spill != 0) {
            // A direct disk spill, from this expiry or an admission, releases the lane only once
            // its entry is durable; a yielded one is re-planned below.
            switch (impl_->settle_disk_spill(entry, false)) {
            case tier::DeviceSpillState::Pending:
                impl_->idle_lanes.await_capture(lane, now, kDiskSpillPoll);
                return std::nullopt;
            case tier::DeviceSpillState::Failed:
                // Capacity failure never destroys optional idle state without admission
                // pressure, and never promotes the lane to the newest-idle exemption.
                failed(runtime::MoveTarget::Ssd);
                return std::nullopt;
            case tier::DeviceSpillState::Durable:
            case tier::DeviceSpillState::Yielded:
                break;
            }
        }
        if (impl_->idle_capture_ids.at(lane) != 0) {
            if (!impl_->idle_lanes.capturing(lane)) {
                // The claimed image from an earlier expiry attempt survived a fork of this lane.
                impl_->idle_lanes.await_capture(lane, now);
                return std::nullopt;
            }
            const auto status = cudaEventQuery(entry.capture_done);
            if (status == cudaErrorNotReady) {
                impl_->idle_lanes.await_capture(lane, now);
                return std::nullopt;
            }
            CUDA_CHECK(status);
        } else {
            // Capture the full original asynchronously, not preserve-off's rewrite cut. Both
            // continuation and page copies complete before a later boundary licenses release;
            // a continuation too large for RAM is written straight to disk instead.
            std::uint64_t id = 0;
            switch (impl_->capture(entry, &id, false, {}, false, true, 0,
                                   Impl::CaptureSnapshot::CopyStream, Impl::OversizeRoute::Disk)) {
            case Impl::CaptureOutcome::Ram:
                impl_->ram->claim(id);
                impl_->idle_capture_ids.at(lane) = id;
                impl_->idle_lanes.await_capture(lane, now);
                return std::nullopt;
            case Impl::CaptureOutcome::Disk:
                break;
            case Impl::CaptureOutcome::Deferred:
                // A fence, a RAM reclaim or the direct-spill slot is still busy: the expiry
                // keeps its decision and retries at the next poll.
                impl_->idle_lanes.await_capture(lane, now, kDiskSpillPoll);
                return std::nullopt;
            case Impl::CaptureOutcome::Dropped:
                failed(runtime::MoveTarget::Ram);
                return std::nullopt;
            }
        }
    }
    impl_->close(entry);
    return lane;
}

#include "runtime/engine/paged_program/kv_tiers_impl.h"

std::optional<RoutedExpertStats> EngineProgram::routed_expert_snapshot() const noexcept {
    return routed_expert_stats(impl_->program);
}

qwen3_6::detail::KvGpuSnapshot EngineProgram::kv_gpu_snapshot() const noexcept {
    const std::int64_t capacity = impl_->program.kv_capacity_tokens();
    const std::int64_t free     = impl_->program.kv_free_tokens();
    const auto pages            = [](std::int64_t tokens) {
        return static_cast<std::uint32_t>(tokens / kPageTokens);
    };
    qwen3_6::detail::KvGpuSnapshot out;
    out.main.page_group_count = pages(capacity);
    out.main.entitled_pages   = pages(capacity - free);
    out.main.mapped_pages     = out.main.entitled_pages;
    out.main.free_pages       = pages(free);
    return out;
}

void EngineProgram::synchronize_all() { impl_->device.synchronize_all(); }

SpeculativeStats EngineProgram::speculative_stats_lane(std::uint32_t lane) const {
    return impl_->record(lane).speculative;
}

GenerationTimings EngineProgram::generation_timings_lane(std::uint32_t lane) const noexcept {
    if (lane >= kMaxLanes) { return {}; }
    return impl_->records.at(lane).timings;
}

MemorySummary EngineProgram::memory_summary() const noexcept {
    const ProgramMemory memory = impl_->program.memory();
    MemorySummary out;
    out.device      = impl_->device.device;
    out.max_context = impl_->capacity;
    out.kv_capacity = static_cast<std::uint32_t>(impl_->program.kv_capacity_tokens());
    out.kv_cache    = impl_->kv_cache;
    out.weights =
        ArenaMemorySummary{impl_->weights_bytes, impl_->weights_bytes, impl_->weights_bytes};
    out.sequence = ArenaMemorySummary{memory.state_bytes, memory.state_bytes, memory.state_bytes};
    // The prefill streaming windows borrow expert-cache slots (ProgramMemory::window_bytes lies
    // inside expert_cache_bytes), so they are not workspace.
    const std::size_t workspace    = memory.activation_bytes + memory.workspace_bytes;
    out.workspace                  = ArenaMemorySummary{workspace, workspace, workspace};
    out.kv_payload_bytes           = memory.state_bytes;
    out.expert_cache_bytes         = memory.expert_cache_bytes;
    out.expert_cache_flex_bytes    = memory.flex_cache_bytes;
    out.expert_resident_bytes      = memory.resident_expert_bytes;
    out.expert_tail_bytes          = memory.tail_expert_bytes;
    out.cuda_graph_observed_bytes  = memory.graph_bytes;
    out.cuda_graph_allowance_bytes = memory.graph_allowance_bytes;
    // The automatic ceiling, every lane's whole context; an explicit pool is its own ceiling.
    const std::uint64_t lane_pages =
        (std::uint64_t{impl_->capacity} + kPageTokens - 1) / kPageTokens;
    out.kv_capacity_max_page_groups =
        impl_->program_options.kv_capacity_tokens.has_value()
            ? out.kv_capacity / static_cast<std::uint32_t>(kPageTokens)
            : static_cast<std::uint32_t>(lane_pages *
                                         static_cast<std::uint64_t>(impl_->program.lanes()));
    out.kv_capacity_headroom_bytes = impl_->program_options.kv_capacity_headroom_bytes;
    out.expert_flex_region_extents = static_cast<std::uint32_t>(impl_->program.extents().extents());
    out.expert_flex_demand_extents =
        static_cast<std::uint32_t>(impl_->program.flex_demand().extents);
    complete_memory_summary(memory, out);
    out.checkpoint_image_host_bytes = impl_->host.checkpoint_slab->capacity();
    const tier::KvRamSnapshot ram   = impl_->ram ? impl_->ram->snapshot() : tier::KvRamSnapshot{};
    out.kv_ram_capacity_bytes       = ram.capacity_bytes;
    out.kv_ram_used_bytes           = ram.used_bytes;
    out.kv_ram_entry_count          = ram.entry_count;
    const tier::KvDiskSnapshot disk =
        impl_->disk ? impl_->disk->snapshot() : tier::KvDiskSnapshot{};
    out.kv_disk_capacity_bytes = disk.capacity_bytes;
    out.kv_disk_used_bytes     = disk.used_bytes;
    out.kv_disk_entry_count    = disk.entry_count;
    return out;
}

ScoreResult EngineProgram::score(PreparedPrompt&& prompt, RequestPlan&& plan,
                                 runtime::TransientRegion transient, ScoreOptions options) {
    const RequestPlan owned = std::move(plan);
    if (transient) { throw std::logic_error(leaf_message("score has no transient region")); }
    if (options.schedule != ScoreSchedule::Prefill) {
        throw std::invalid_argument(leaf_message("scores only with the prefill schedule"));
    }
    const auto started                     = Clock::now();
    const qwen3_6::PreparedPromptData data = qwen3_6::PreparedPromptAccess::take(std::move(prompt));
    const auto prompt_tokens               = static_cast<std::uint32_t>(data.token_ids.size());
    if (prompt_tokens != owned.summary().prompt_tokens) {
        throw std::logic_error(leaf_message("score prompt differs from its plan"));
    }
    const std::uint32_t skip = resolve_score_skip(prompt_tokens, options.skip_tokens);

    ScoreResult result;
    result.schedule      = options.schedule;
    result.prompt_tokens = prompt_tokens;
    result.skip_tokens   = skip;
    // logprobs[i - 1] = log p(token i | tokens [0, i)); position p scores token p + 1.
    const std::vector<float> logprobs = impl_->program.score(data.token_ids);
    if (logprobs.size() + 1 != data.token_ids.size()) {
        throw std::logic_error(leaf_message("score returned the wrong number of positions"));
    }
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

} // namespace ninfer::targets::NINFER_PAGED_PROGRAM_LEAF_NS
