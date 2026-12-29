#include "targets/qwen4/impl/runtime/program.h"

#include NINFER_QWEN4_LEAF_MODEL
#include "targets/qwen4/impl/runtime/graph_memory.h"

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/expert_record_checksum.h"
#include "core/host_memory.h"
#include "core/startup_phase.h"
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "core/anonymous_pinned_memory.h"
#    include "targets/qwen4/impl/runtime/expert_helper_profile.h"
#    include "targets/qwen4/impl/runtime/expert_movement_cuda_hip.h"
#endif

#include <cuda_runtime.h>
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "ninfer/ops/moe_helper_contract.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string_view>
#include <stop_token>
#include <optional>
#include <functional>
#include <exception>
#include <future>
#include <iostream>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if NINFER_QWEN4_LEAF_EXPERT_HELPER
#    include "targets/qwen3_8_flash_next/impl/picker_prior.h"
#endif

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

void validate_speculative_options(const SpeculativeOptions& options) {
    validate_speculative_backend(options.backend);
    if (options.backend == SpeculativeBackend::Mtp) {
        throw std::invalid_argument("qwen4 MTP execution is disabled; use --spec dflash or none");
    }
    if (options.backend == SpeculativeBackend::None) {
        if (options.draft_tokens != 0 || options.adaptive_draft ||
            options.proposal_head != ProposalHead::Full || options.dflash_verify_width != 0 ||
            options.dflash_p_less_draft_temperature || options.forced_draft_tokens) {
            throw std::invalid_argument("qwen4 speculation options require --spec dflash");
        }
        return;
    }
    if (options.draft_tokens > kDflashMaxK) {
        throw std::invalid_argument("qwen4 --draft-tokens must be in [0,7]");
    }
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    if (options.forced_draft_tokens &&
        (!options.adaptive_draft || *options.forced_draft_tokens > options.draft_tokens)) {
        throw std::invalid_argument(
            "qwen4 --qualify-draft-tokens requires --adaptive-draft and K in [0, ceiling]");
    }
#else
    // The qualification override drives the chain controller only; the helper's capture plan
    // can hold fewer widths than the ceiling.
    if (options.forced_draft_tokens) {
        throw std::invalid_argument("--qualify-draft-tokens is unsupported on qwen3.8-flash-next");
    }
#endif
    if (options.proposal_head != ProposalHead::Full || options.dflash_verify_width != 0) {
        throw std::invalid_argument(
            "qwen4 uses the full shared proposal head and automatic "
            "chain width; --lm-head-draft and --dflash-verify-width are unsupported");
    }
    if (options.dflash_p_less_draft_temperature &&
        (!std::isfinite(*options.dflash_p_less_draft_temperature) ||
         *options.dflash_p_less_draft_temperature < 0.0F ||
         *options.dflash_p_less_draft_temperature > 2.0F)) {
        throw std::invalid_argument("qwen4 draft temperature must be finite and in [0,2]");
    }
}

static_assert(kTopLogprobs == kReportedAlternatives,
              "the Program reports every alternative the Forward ranks");

namespace {

bool speculative_enabled(const ProgramOptions& options) {
    return options.speculative.backend == SpeculativeBackend::DFlash;
}

// Packed columns per request of the widest round: the chain width K + 1 of the startup draft
// ceiling, or 1 without speculation. Verification records, chain graphs, drafter proposal
// capacity and the helper mailbox are sized for it; pending features stay kDflashWidth wide.
std::int32_t round_width(const ProgramOptions& options) {
    return speculative_enabled(options)
               ? static_cast<std::int32_t>(options.speculative.draft_tokens) + 1
               : 1;
}

// Returns the lane count after checking the opened table against the artifact and the lane
// options, so the checks run before any device state is allocated.
std::int32_t checked_lanes(const NgramTable& table, const LoadedModel& model,
                           const ProgramOptions& options) {
#ifndef NINFER_QWEN4_EXPERT_HELPER
    if (options.expert_helper_pci) {
        throw std::invalid_argument(
            "expert helper requires a target with the helper trait in a build with "
            "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
    }
#else
    if (!options.expert_helper_pci && options.expert_sides.helper_classes() > 0) {
        throw std::invalid_argument("an expert side table with helper classes requires an "
                                    "expert helper");
    }
#endif
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    // The slot cache's warm start; the resident placement ranks records by the compiled prior.
    if (!options.calib_counts.empty()) {
        throw std::invalid_argument("qwen4 Program: resident experts take no calibration counts");
    }
#endif
    const NgramHashConstants& stored          = table.constants();
    const NgramHashConstants& model_constants = model.ngram_constants();
    if (stored.multipliers != model_constants.multipliers ||
        stored.head_offsets != model_constants.head_offsets ||
        stored.head_sizes != model_constants.head_sizes) {
        throw std::runtime_error("the n-gram table's hash constants differ from the artifact's");
    }
    if (options.lanes < 1 || options.lanes > kMaxLanes) {
        throw std::invalid_argument("qwen4 Program: lanes must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    if (options.kv_capacity_tokens.has_value() && *options.kv_capacity_tokens < 1) {
        throw std::invalid_argument("qwen4 Program: kv_capacity_tokens must be "
                                    "positive");
    }
    validate_speculative_options(options.speculative);
    if (!options.speculation_log_path.empty() && !speculative_enabled(options)) {
        throw std::invalid_argument("--speculation-log requires DFlash2 speculation");
    }
    if (speculative_enabled(options) && !model.view().dflash) {
        throw std::invalid_argument("qwen4 speculation requires companion weights");
    }
    return options.lanes;
}

#ifdef NINFER_QWEN4_EXPERT_HELPER
// Token capacity of the helper's prefill link: the widest prefill sub-chunk, at least the grouped
// route's 49 tokens.
std::uint32_t helper_prefill_tokens(const ProgramOptions& options) {
    const std::int32_t chunk = options.forward.max_chunk_tokens;
    if (chunk < 1 || chunk > static_cast<std::int32_t>(kHelperPrefillMaxTokens)) {
        throw std::invalid_argument("qwen4 Program: an expert helper prefills "
                                    "sub-chunks of at most " +
                                    std::to_string(kHelperPrefillMaxTokens) + " tokens");
    }
    return static_cast<std::uint32_t>(std::max(chunk, ops::kMoeHelperPersistentMaxTokens + 1));
}
#endif

// The Forward options with the window size: expert_window_layers of the largest layer's record
// bytes, so a full window streams every non-resident record of any layer.
ForwardOptions forward_options(const LoadedModel& model, const ProgramOptions& options) {
    if (!(options.expert_window_layers >= 0.0 && options.expert_window_layers <= 1.0)) {
        throw std::invalid_argument("qwen4 Program: expert_window_layers must lie "
                                    "in [0, 1]");
    }
    const std::span<const ops::MoeExpertCodec> codecs = model.expert_records().codecs();
    std::size_t largest                               = 0;
    for (std::int32_t layer = 0; layer < model.expert_records().layers(); ++layer) {
        std::size_t bytes = 0;
        for (std::int32_t expert = 0; expert < kRoutedExperts; ++expert) {
            bytes += static_cast<std::size_t>(
                expert_record_bytes(codecs[static_cast<std::size_t>(layer) * kRoutedExperts +
                                           static_cast<std::size_t>(expert)]));
        }
        largest = std::max(largest, bytes);
    }
    constexpr auto kAlignment = static_cast<std::size_t>(ops::kMoeRecordAlignment);
    ForwardOptions forward    = options.forward;
    if (speculative_enabled(options)) {
        forward.max_verify_width = round_width(options);
        forward.dflash_features  = DflashExecution::Enabled;
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
        if (options.speculative.adaptive_draft && options.expert_helper_pci) {
            for (std::int32_t rows = 1; rows <= options.lanes; ++rows) {
                forward.verify_width_by_batch.at(static_cast<std::size_t>(rows - 1)) =
                    static_cast<std::int32_t>(picker_prior::batch_ceiling(
                        static_cast<std::uint32_t>(options.speculative.draft_tokens),
                        static_cast<std::uint32_t>(rows), true)) +
                    1;
            }
        }
#endif
        // Only Flash-Next's speculation log records proposal confidence; the chain log has no
        // use for it, so resident-expert leaves never stage it.
        forward.capture_proposal_confidence = !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS &&
                                              !options.speculation_log_path.empty() &&
                                              forward.max_verify_width > 1;
    }
    forward.expert_window_bytes =
        static_cast<std::size_t>(options.expert_window_layers * static_cast<double>(largest)) /
        kAlignment * kAlignment;
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    // Windows and staging fill cache slots; resident records need neither.
    forward.expert_window_bytes = 0;
    forward.expert_staging      = ExpertStaging::Disabled;
    forward.count_decode_routes = !options.expert_route_profile_path.empty();
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (options.expert_helper_pci) {
        // The fixed F3 slots are the pinned tier, which a streaming window must never borrow, and
        // flex slots are not contiguous. Helper mode therefore streams no windows: prefill reads
        // every record outside P and the resident tail through mapped host memory.
        forward.expert_window_bytes = 0;
    }
#endif
    return forward;
}

// The n-gram rows a super-chunk gathers, once the Forward options are known to be valid.
std::int32_t feeder_tokens(const LoadedModel& model, const ProgramOptions& options) {
    Forward::validate(forward_options(model, options));
    return options.forward.super_chunk_tokens;
}

// Whole QSA pages of `tokens` tokens.
std::int64_t qsa_pages(std::int64_t tokens) {
    return (tokens + ops::kQsaPageTokens - 1) / ops::kQsaPageTokens;
}

#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
// The automatic pool beside resident experts: every lane's whole context (lanes * lane pages),
// capped at the most whole pages whose State fits in the free device bytes now, less everything
// else the Program allocates before its records are placed and kept beside them: the Forward and
// drafter (planned exactly), every routed record, the planned graph memory, the record pass's read
// slots' mapping and both headrooms (kPostCaptureHeadroomBytes for the Program's own later
// allocations, kv_capacity_headroom_bytes for other users of the GPU). The dense weights and the
// caller's host regions are allocated before the Program, so the free bytes already exclude them.
// The graphs are measured after upload and the records placed against that measurement, so a
// graph allowance that falls short moves the coldest records to the host tail instead of failing.
// Throws StartupMemoryError when one lane's whole context does not fit, and std::invalid_argument
// with an expert_cache_bytes cap, whose host tail this plan does not model.
std::int64_t automatic_pool_tokens(const LoadedModel& model, const ProgramOptions& options) {
    if (options.expert_cache_bytes.has_value()) {
        throw std::invalid_argument("qwen4 Program: an expert_cache_bytes cap requires an explicit "
                                    "kv_capacity_tokens");
    }
    const ForwardOptions forward = forward_options(model, options);
    const DflashExecution dflash =
        speculative_enabled(options) ? DflashExecution::Enabled : DflashExecution::Disabled;
    const std::int64_t lane_pages = qsa_pages(options.context_tokens);
    const auto lane_capacity      = static_cast<std::int32_t>(lane_pages * ops::kQsaPageTokens);
    std::size_t record_bytes      = 0;
    for (const ops::MoeExpertCodec codec : model.expert_records().codecs()) {
        record_bytes += static_cast<std::size_t>(expert_record_bytes(codec));
    }
    const std::size_t graph_bytes =
        Forward::graph_count(forward, options.lanes) * kGraphAllowanceBytes;
    const std::size_t reserved =
        Forward::device_bytes(model.view(), forward, options.lanes, lane_capacity) +
        (dflash == DflashExecution::Enabled
             ? Dflash::device_bytes(model.view(), options.lanes, lane_capacity,
                                    round_width(options))
             : 0) +
        record_bytes + graph_bytes +
        host_registration_device_bytes(artifact::Reader::stream_slot_count *
                                       artifact::Reader::stream_slot_bytes) +
        kPostCaptureHeadroomBytes + options.kv_capacity_headroom_bytes;
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto state_bytes = [&](std::int64_t pages) {
        return State::device_bytes(options.lanes, options.context_tokens,
                                   pages * ops::kQsaPageTokens, options.kv_format, dflash);
    };
    const std::size_t budget = free_bytes > reserved ? free_bytes - reserved : 0;
    if (state_bytes(lane_pages) > budget) {
        throw StartupMemoryError(
            "qwen4 Program: " + std::to_string(free_bytes) +
            " free device bytes cannot hold one "
            "lane's " +
            std::to_string(lane_capacity) + "-token context beside " + std::to_string(reserved) +
            " bytes of experts, activations, graphs and headroom "
            "with every routed record resident; lower --max-context or --max-concurrency, or set "
            "--kv-capacity");
    }
    // The State's bytes grow with its pages, so the largest fitting page count is a binary search
    // between one lane's context, which fits, and every lane's.
    std::int64_t fits = lane_pages;
    std::int64_t over =
        std::min<std::int64_t>(std::int64_t{options.lanes} * lane_pages, ops::kQsaMaximumPages) + 1;
    while (over - fits > 1) {
        const std::int64_t middle                     = fits + (over - fits) / 2;
        (state_bytes(middle) <= budget ? fits : over) = middle;
    }
    return fits * ops::kQsaPageTokens;
}
#endif

// The shared QSA pool's tokens: the requested tokens, or the automatic pool.
std::int64_t pool_tokens(const LoadedModel& model, const ProgramOptions& options) {
    if (options.kv_capacity_tokens.has_value()) { return *options.kv_capacity_tokens; }
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    return automatic_pool_tokens(model, options);
#else
    static_cast<void>(model);
    return std::int64_t{options.lanes} * qsa_pages(options.context_tokens) * ops::kQsaPageTokens;
#endif
}

#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
// The primary-only path still budgets for a Forward that has yet to be allocated. Its host store
// and the caller's host regions are registered before this measurement, so their mappings are
// already outside the free bytes.
ExpertSlotPlan primary_only_slot_plan(const LoadedModel& model, const ProgramOptions& options,
                                      const State& state) {
    std::size_t budget = 0;
    if (options.expert_cache_bytes.has_value()) {
        budget = *options.expert_cache_bytes;
    } else {
        std::size_t free_bytes  = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t needed =
            Forward::device_bytes(model.view(), forward_options(model, options), state.lanes(),
                                  state.lane_capacity()) +
            Program::kDeviceReserveBytes;
        if (free_bytes <= needed) {
            throw std::runtime_error("qwen4 Program: " + std::to_string(free_bytes) +
                                     " free device bytes leave no expert cache");
        }
        budget = free_bytes - needed;
    }
    return plan_expert_slots(budget, model.expert_records().codec_counts());
}
#endif

#ifdef NINFER_QWEN4_EXPERT_HELPER
// T as U32 [48,16] bitsets: the records the 5090 computes (P union T) that are not pinned, which
// the tail store keeps.
std::vector<std::uint32_t> tail_records(const ExpertHelperPlacement& placement) {
    std::vector<std::uint32_t> tail(placement.local_eligibility.size());
    for (std::size_t word = 0; word < tail.size(); ++word) {
        tail[word] = placement.local_eligibility[word] & ~placement.primary_mask[word];
    }
    return tail;
}

// The planned device mapping of the tail store `placement` gives: host_registration_device_bytes
// of each of its pinned chunks, and of the slack chunk with adaptive residency.
std::size_t tail_store_mapping_bytes(const LoadedModel& model,
                                     const ExpertHelperPlacement& placement,
                                     ExpertResidencyMode residency) {
    std::size_t bytes = residency == ExpertResidencyMode::Adaptive
                            ? host_registration_device_bytes(kExpertRamSlackBytes)
                            : 0;
    for (const std::size_t chunk : ExpertHostStore::chunk_sizes(
             model.expert_records().codecs(), kExpertHostChunkBytes, tail_records(placement))) {
        bytes += host_registration_device_bytes(chunk);
    }
    return bytes;
}

// The helper's fixed pools from the free bytes after graph upload. Besides the runtime headroom
// they leave the mapping of the one host region registered after this measurement, the tail
// store's, whose chunks depend on the plan, since a smaller P leaves more records outside P and H
// (the caller's host regions are registered before the Program). Each pass plans with the tail
// mapping of the previous plan until that reserve covers its own plan's tail. The reserve strictly
// grows, in whole 2 MiB units, so the passes end: with a covered plan, or with StartupMemoryError
// once the reserve no longer fits free_bytes. An explicit budget keeps its plan and is checked
// against the covered reserve. The helper plans with primary_flex_slots, the 5090's F3 flex slots,
// as place() later does. Returns the plan and the tail mapping its reserve holds.
std::pair<ExpertSlotPlan, std::size_t> plan_helper_fixed_slots(const LoadedModel& model,
                                                               const ProgramOptions& options,
                                                               const ExpertHelper& helper,
                                                               std::size_t free_bytes,
                                                               std::size_t primary_flex_slots) {
    const auto codec_counts  = model.expert_records().codec_counts();
    std::size_t tail_mapping = 0;
    for (;;) {
        const auto fixed = plan_expert_slots(
            fixed_expert_budget(free_bytes, options.expert_cache_bytes, tail_mapping),
            codec_counts);
        const std::size_t needed = tail_store_mapping_bytes(
            model, helper.plan(model, fixed, primary_flex_slots), options.expert_residency);
        if (needed <= tail_mapping) { return {fixed, tail_mapping}; }
        tail_mapping = needed;
    }
}

// The slack slots of the adaptive RAM pool's chunk, F3 slots first, by codec tag.
std::array<std::vector<ExpertSlot>, kExpertCodecs> ram_slack_slots(const HostPinnedArena& chunk) {
    void* device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&device, chunk.base(), 0));
    std::array<std::vector<ExpertSlot>, kExpertCodecs> slots;
    std::size_t offset = 0;
    for (const auto codec : {ops::MoeExpertCodec::F3G32, ops::MoeExpertCodec::Nvfp4G16}) {
        const auto bytes = static_cast<std::size_t>(expert_record_bytes(codec));
        for (std::int32_t slot = 0; slot < kExpertRamSlackSlots; ++slot) {
            slots[static_cast<std::size_t>(codec)].push_back(
                {.address = reinterpret_cast<std::uint64_t>(device) + offset,
                 .host    = static_cast<std::byte*>(chunk.base()) + offset});
            offset += bytes;
        }
    }
    return slots;
}

// Every pinned chunk of the RAM pool: the store's and the slack chunk.
std::vector<std::span<std::byte>> ram_chunks(const ExpertRecords& records) {
    std::vector<std::span<std::byte>> chunks = records.tail.value().chunk_spans();
    if (records.slack) {
        chunks.emplace_back(static_cast<std::byte*>(records.slack->base()),
                            records.slack->capacity());
    }
    return chunks;
}

// Ends the helper's record upload when the record pass's scope ends (ExpertHelper::release_upload):
// nothing after finish_upload; otherwise it joins the upload and ends the registration of the read
// slots, which must outlive this guard.
class UploadRelease {
public:
    explicit UploadRelease(ExpertHelper& helper) noexcept : helper_(helper) {}

    UploadRelease(const UploadRelease&)            = delete;
    UploadRelease& operator=(const UploadRelease&) = delete;

    ~UploadRelease() { helper_.release_upload(); }

private:
    ExpertHelper& helper_;
};

// The tail store's host bytes for `placement`: the records outside P and H.
std::size_t tail_store_bytes(const LoadedModel& model, const ExpertHelperPlacement& placement) {
    const std::vector<std::size_t> chunks = ExpertHostStore::chunk_sizes(
        model.expert_records().codecs(), kExpertHostChunkBytes, tail_records(placement));
    return std::accumulate(chunks.begin(), chunks.end(), std::size_t{0});
}

// The helper variant of load_expert_records: stream the artifact once to P, H and T through the
// slots of `staging`, which place() registered with the helper as its upload source. The tail
// store's registration may take at most planned_tail_mapping_bytes of device memory
// (StartupMemoryError otherwise), the part of the reserve plan_helper_fixed_slots left for it.
ExpertRecords load_helper_expert_records(const LoadedModel& model, const ProgramOptions& options,
                                         const DeviceContext& device, ExpertHelper& helper,
                                         std::span<const std::uint64_t> flex_addresses,
                                         std::size_t planned_tail_mapping_bytes,
                                         artifact::PinnedReadBuffers& staging) {
    const artifact::LoadProgress progress{.callback = options.load_progress};
    const artifact::LoadProgress* const report = options.load_progress ? &progress : nullptr;
    const ExpertRecordSource& source           = model.expert_records();
    const ExpertHelperPlacement& placement     = helper.placement();
    const ExpertSlotPlan& fixed                = helper.primary_plan();
    placement.validate(source.codecs());
    const auto setup_start = std::chrono::steady_clock::now();
    const bool adaptive    = options.expert_residency == ExpertResidencyMode::Adaptive;
    ExpertRecords records;
    records.warm_flex =
        plan_warm_flex(placement.admission_mask, placement.mirror_mask, kExpertHelperCalibCounts,
                       flex_addresses.size(), options.lanes);
    if (adaptive) { records.checksums.assign(source.codecs().size(), 0); }
    std::vector<std::uint64_t> mirror_destination(source.codecs().size(), 0);
    std::size_t warm_mirrors = 0;
    for (const WarmFlexRecord& record : records.warm_flex) {
        if (!record.mirror) { continue; }
        mirror_destination[static_cast<std::size_t>(record.code)] =
            flex_addresses[record.flex_slot];
        ++warm_mirrors;
    }
    for (std::size_t tag = 0; tag < records.pinned_pools.size(); ++tag) {
        if (fixed.slots[tag] > 0) {
            records.pinned_pools[tag] = DeviceBuffer(static_cast<std::size_t>(fixed.slots[tag]) *
                                                     static_cast<std::size_t>(expert_record_bytes(
                                                         static_cast<ops::MoeExpertCodec>(tag))));
        }
    }
    // All device allocations except the tail/slack registrations are settled; the readers' side of
    // the free-memory invariant is stated at `deliver`.
    const auto tail_ready =
        std::async(std::launch::async, [&] {
            const StartupPhase phase("record-tail-registration");
            device.bind_to_current_thread();
            std::size_t free_before_bytes = 0;
            std::size_t free_after_bytes  = 0;
            std::size_t total_bytes       = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_before_bytes, &total_bytes));
            records.tail.emplace(source.codecs(), kExpertHostChunkBytes, tail_records(placement));
            if (adaptive) { records.slack.emplace(kExpertRamSlackBytes); }
            CUDA_CHECK(cudaMemGetInfo(&free_after_bytes, &total_bytes));
            check_host_registration(
                "the expert tail store",
                records.store().kept_bytes() + (adaptive ? kExpertRamSlackBytes : 0),
                free_before_bytes, free_after_bytes, planned_tail_mapping_bytes);
            // Only tail records have a host copy: mapped reads and cache admission both rely on it.
            for (std::size_t index = 0; index < source.codecs().size(); ++index) {
                const bool kept =
                    records.store().kept(static_cast<std::int32_t>(index / kRoutedExperts),
                                         static_cast<std::int32_t>(index % kRoutedExperts));
                if (kept != (placement.tier(index) == ExpertPlacementTier::Tail)) {
                    throw std::logic_error(
                        "expert helper host store keeps the wrong records at record " +
                        std::to_string(index));
                }
            }
        }).share();
    report_startup_phase("record-pass-setup", setup_start);
    std::atomic<std::size_t> pinned_written{0}, helper_written{0}, tail_written{0},
        mirror_written{0};
    // Chunks run concurrently on the reader's workers. P and mirror copies (CUDA, load stream) and
    // H uploads (HIP DMA) read straight from the chunk's slot, which stays borrowed until the
    // returned completion has waited for both; a failing chunk settles both itself. Workers only
    // copy into storage allocated before the tail registration started, and must not allocate
    // device memory or load device code: the registration measures free device memory.
    const auto deliver = [&](std::span<const ExpertRecordView> chunk,
                             std::size_t slot) -> artifact::Reader::Completion {
        device.bind_to_current_thread();
        bool copied           = false;
        bool uploaded         = false;
        ExpertHostStore* tail = nullptr;
        try {
            for (const ExpertRecordView& record : chunk) {
                const auto index = static_cast<std::size_t>(record.index);
                // Workers write distinct entries; the table is read only after the pass.
                switch (placement.tier(index)) {
                case ExpertPlacementTier::Primary: {
                    const auto tag = static_cast<std::size_t>(source.codecs()[index]);
                    const std::int32_t slot_index = placement.primary_slot[index];
                    if (slot_index < 0 || slot_index >= fixed.slots[tag]) {
                        throw std::logic_error("pinned record " + std::to_string(index) +
                                               " has fixed slot " + std::to_string(slot_index) +
                                               " outside its pool of " +
                                               std::to_string(fixed.slots[tag]));
                    }
                    if (adaptive) {
                        records.checksums[index] = expert_record_checksum(record.bytes);
                    }
                    auto* destination = static_cast<std::byte*>(records.pinned_pools[tag].p) +
                                        static_cast<std::size_t>(slot_index) * record.bytes.size();
                    CUDA_CHECK(cudaMemcpyAsync(destination, record.bytes.data(),
                                               record.bytes.size(), cudaMemcpyHostToDevice,
                                               device.load_stream));
                    copied = true;
                    pinned_written.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                case ExpertPlacementTier::Helper: {
                    uploaded                     = true;
                    const std::uint64_t checksum = helper.upload_record(record.index, record.bytes);
                    if (adaptive) { records.checksums[index] = checksum; }
                    helper_written.fetch_add(1, std::memory_order_relaxed);
                    if (mirror_destination[index] != 0) {
                        // NOLINTNEXTLINE(performance-no-int-to-ptr): a slot device address.
                        auto* destination = reinterpret_cast<void*>(mirror_destination[index]);
                        CUDA_CHECK(cudaMemcpyAsync(destination, record.bytes.data(),
                                                   record.bytes.size(), cudaMemcpyHostToDevice,
                                                   device.load_stream));
                        copied = true;
                        mirror_written.fetch_add(1, std::memory_order_relaxed);
                    }
                    break;
                }
                case ExpertPlacementTier::Tail:
                    if (tail == nullptr) {
                        // A copy per wait: concurrent get() calls on one shared_future object are
                        // unsynchronized. Also rethrows a registration failure on every waiter.
                        std::shared_future<void>(tail_ready).get();
                        tail = &records.store();
                    }
                    if (adaptive) {
                        records.checksums[index] = expert_record_checksum(record.bytes);
                    }
                    tail->write_record(record.index / kRoutedExperts, record.index % kRoutedExperts,
                                       record.bytes);
                    tail_written.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            artifact::Reader::Completion cuda =
                copied ? staging.release_after_copies(slot, device.load_stream)
                       : artifact::Reader::Completion{};
            std::function<void()> hip =
                uploaded ? helper.upload_fence(slot) : std::function<void()>{};
            if (!cuda && !hip) { return {}; }
            return [cuda = std::move(cuda), hip = std::move(hip)] {
                // A CUDA failure aborts the process (CUDA_CHECK), so the HIP wait always runs.
                if (cuda) { cuda(); }
                if (hip) { hip(); }
            };
        } catch (...) {
            // The failing call's error wins; both runtimes may still read the slot.
            if (copied) { static_cast<void>(cudaStreamSynchronize(device.load_stream)); }
            if (uploaded) { helper.settle_upload(); }
            throw;
        }
    };
    timed_startup_phase("record-pass-stream",
                        [&] { source.stream(deliver, report, staging.slots()); });
    const StartupPhase finish("record-pass-finish");
    tail_ready.get(); // Surface failure even if no chunk needed the tail store.
    const auto expect = [](const char* tier, std::size_t written, std::int32_t first,
                           std::int32_t second) {
        if (written != static_cast<std::size_t>(first) + static_cast<std::size_t>(second)) {
            throw std::runtime_error(std::string("the record pass delivered ") +
                                     std::to_string(written) + " " + tier + " records, not " +
                                     std::to_string(first + second));
        }
    };
    expect("pinned", pinned_written.load(), placement.primary_counts[0],
           placement.primary_counts[1]);
    expect("helper", helper_written.load(), placement.helper_counts[0], placement.helper_counts[1]);
    expect("tail", tail_written.load(), placement.tail_counts[0], placement.tail_counts[1]);
    if (mirror_written.load() != warm_mirrors) {
        throw std::runtime_error("the record pass did not write every warm mirror");
    }
    helper.finish_upload();
    return records;
}
#endif

#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
// A primary-only Program shares the model's complete host store.
ExpertRecords load_primary_expert_records(const LoadedModel& model, const ProgramOptions& options) {
    // Serialize the dense and routed reads and their progress callbacks.
    model.finish_dense_load();
    const artifact::LoadProgress progress{.callback = options.load_progress};
    return ExpertRecords{std::nullopt,
                         &model.full_expert_store(options.load_progress ? &progress : nullptr),
                         {},
                         {}};
}
#else
// Places the records once the decode graphs are uploaded (ResidentExperts): the record pass's read
// slots are registered first, so the measured free bytes exclude their mapping. Dense and routed
// reads are serialized, as for the host store.
void place_resident_experts(ResidentExperts& experts, const LoadedModel& model,
                            const ProgramOptions& options, DeviceContext& device) {
    model.finish_dense_load();
    artifact::PinnedReadBuffers staging;
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const ExpertRecordSource& source = model.expert_records();
    const ResidentExpertPlan plan = plan_resident_experts(source.codecs(), kExpertPlacementPrior,
                                                          free_bytes, options.expert_cache_bytes);
    const artifact::LoadProgress progress{.callback = options.load_progress};
    timed_startup_phase("expert-record-pass", [&] {
        experts.place(source, plan, staging, device, options.load_progress ? &progress : nullptr);
    });
    std::cerr << "qwen4 resident experts: " << plan.resident_bytes << " bytes in VRAM, "
              << plan.tail_records << " records (" << plan.tail_bytes
              << " bytes) read from host memory\n";
}
#endif

void validate_sampling(const LaneSampling& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("qwen4 Program: sampling parameters must be "
                                    "finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F || sampling.min_p < 0.0F ||
        sampling.min_p > 1.0F) {
        throw std::invalid_argument("qwen4 Program: top_p and min_p must be in "
                                    "[0, 1]");
    }
    if (sampling.suppressed_tokens.size() >
        static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("qwen4 Program: too many suppressed tokens");
    }
    for (const std::int32_t token : sampling.suppressed_tokens) {
        if (token < 0 || token >= kTokenDomain) {
            throw std::invalid_argument("qwen4 Program: a suppressed token is "
                                        "outside the token domain");
        }
    }
    if (sampling.typical_exclude < -1 || sampling.typical_exclude >= kTokenDomain) {
        throw std::invalid_argument("qwen4 Program: typical_exclude is outside the "
                                    "token domain");
    }
}

// Throws std::runtime_error unless the host memory budget covers `pending_bytes` more of `what`
// plus kHostMemoryHeadroomBytes.
void check_host_headroom(std::string_view what, std::uint64_t pending_bytes) {
    const HostMemoryBudget budget = host_memory_budget();
    if (pending_bytes <= budget.bytes() &&
        kHostMemoryHeadroomBytes <= budget.bytes() - pending_bytes) {
        return;
    }
    constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
    throw std::runtime_error(
        std::string(what) + ": " + std::to_string(pending_bytes / kMiB) + " MiB more and " +
        std::to_string(kHostMemoryHeadroomBytes / kMiB) + " MiB of headroom exceed the " +
        std::to_string(budget.bytes() / kMiB) + " MiB of host memory available (MemAvailable " +
        std::to_string(budget.mem_available_bytes / kMiB) + " MiB, cgroup headroom " +
        (budget.cgroup_headroom_bytes
             ? std::to_string(*budget.cgroup_headroom_bytes / kMiB) + " MiB"
             : std::string("unlimited")) +
        ")");
}

// The n-gram resident tier's scan (NgramTable::load_resident) on its own thread. start() checks,
// on the calling thread, that the host budget covers the tier plus the pending_bytes of other
// host regions the Program allocates while it runs, then starts the scan; finish() joins it,
// rethrows its failure and logs the tier. Destroying a started scan without finish() (an unwind)
// stops and joins it, and no tier is loaded. The table must outlive the object, and nothing else
// may use it until finish() returns.
class NgramScan {
public:
    NgramScan()                            = default;
    NgramScan(const NgramScan&)            = delete;
    NgramScan& operator=(const NgramScan&) = delete;
    ~NgramScan()                           = default;

    void start(NgramTable& table, std::uint64_t capacity_bytes, std::uint64_t pending_bytes) {
        check_host_headroom(
            "the Flash-Next n-gram resident tier and the Program's later host regions",
            capacity_bytes + pending_bytes);
        thread_ = std::jthread([this, &table, capacity_bytes](const std::stop_token& stop) {
            const auto begin = std::chrono::steady_clock::now();
            try {
                residency_ = table.load_resident(capacity_bytes, stop);
            } catch (...) { failure_ = std::current_exception(); }
            seconds_ =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        });
    }

    void finish(const NgramTable& table, std::uint64_t capacity_bytes) {
        thread_.join();
        if (failure_) { std::rethrow_exception(failure_); }
        const NgramResidency& residency = residency_.value();
        constexpr std::uint64_t kMiB    = std::uint64_t{1} << 20;
        std::clog << "n-gram resident tier: " << residency.bigram_rows << " bigram and "
                  << residency.trigram_rows << " trigram rows of " << table.rows() << " in "
                  << capacity_bytes / kMiB << " MiB, scale thresholds 0x" << std::hex
                  << residency.bigram_threshold << " / 0x" << residency.trigram_threshold
                  << std::dec << ", loaded in " << seconds_ << " s\n";
    }

private:
    std::optional<NgramResidency> residency_;
    std::exception_ptr failure_;
    double seconds_ = 0.0;
    // Last, so destruction stops and joins the scan before the results it writes go away.
    std::jthread thread_;
};

#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
// Whether a row's walk is an acceptance trial: it was published (published > 0), its device count
// is its depth plus the root, mask exchange left every column valid, and licensing and
// publication kept the whole count.
[[nodiscard]] bool complete_walk(const SpeculativeRows& round, std::size_t row,
                                 std::int32_t published) noexcept {
    const auto raw = round.raw_counts[row];
    return published > 0 && round.mask_valid[row] != 0 && raw == round.accepted[row] + 1 &&
           round.counts[row] == raw && published == raw;
}
#endif

} // namespace

void ExpertRecords::release_on_teardown() noexcept {
    if (tail) { tail->release_on_teardown(); }
    if (slack) {
        // Intentionally leaked with the store: another device may still copy into it.
        static_cast<void>(new (std::nothrow) HostPinnedArena(std::move(*slack)));
        slack.reset();
    }
}

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : table_(timed_startup_phase(
          "ngram-open",
          [&] { return NgramTable(NgramTable::Options{.path = options.ngram_table}); })),
      state_(timed_startup_phase("state",
                                 [&] {
                                     // Sizing the pool presumes validated options.
                                     const std::int32_t lanes =
                                         checked_lanes(table_, model, options);
                                     return State(lanes, options.context_tokens,
                                                  pool_tokens(model, options), options.kv_format,
                                                  speculative_enabled(options)
                                                      ? DflashExecution::Enabled
                                                      : DflashExecution::Disabled);
                                 })),
      feeder_(table_, feeder_tokens(model, options), options.lanes),
      dflash_(
          speculative_enabled(options)
              ? std::make_unique<Dflash>(model.view(), state_, round_width(options), device.stream)
              : nullptr),
      extents_(state_.pool(), options.kv_format, device.stream, device.copy_stream),
#ifdef NINFER_QWEN4_EXPERT_HELPER
      helper_(options.expert_helper_pci
                  ? timed_startup_phase("expert-helper-ctor",
                                        [&] {
                                            return std::make_unique<ExpertHelper>(
                                                model, *options.expert_helper_pci, options.lanes,
                                                round_width(options),
                                                helper_prefill_tokens(options),
                                                options.helper_pipeline, options.expert_sides,
                                                options.expert_residency, device.stream);
                                        })
                  : nullptr),
      records_(helper_ ? ExpertRecords{} : load_primary_expert_records(model, options)),
      residency_(helper_ ? ExpertResidency(*helper_, extents_.flex_addresses())
                         : ExpertResidency(
                               records_.host(), primary_only_slot_plan(model, options, state_),
                               extents_.flex_addresses(), options.calib_counts, device.stream)),
#elif defined(NINFER_QWEN4_RESIDENT_EXPERTS)
      residency_(model.expert_records().layers(), device.stream),
#else
      records_(load_primary_expert_records(model, options)),
      residency_(records_.host(), primary_only_slot_plan(model, options, state_),
                 extents_.flex_addresses(), options.calib_counts, device.stream),
#endif
      forward_(timed_startup_phase("forward-ctor",
                                   [&] {
                                       return Forward(model.view(), state_, feeder_, residency_,
                                                      forward_options(model, options),
                                                      device.stream, dflash_.get()
#ifdef NINFER_QWEN4_EXPERT_HELPER
                                                                         ,
                                                      helper_.get()
#endif
                                       );
                                   })),
      stream_(device.stream), copy_stream_(device.copy_stream),
      mask_staging_(static_cast<std::size_t>(options.lanes) * State::kAllowedTokenWordStride *
                    sizeof(std::uint32_t)),
      speculative_options_(options.speculative),
      expert_route_profile_path_(reserve_expert_route_profile(options.expert_route_profile_path)),
      speculation_log_(options.speculation_log_path.empty()
                           ? nullptr
                           : std::make_unique<ProgramSpeculationLog>(options.speculation_log_path,
                                                                     "speculation log"))
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
      ,
      chain_(static_cast<std::uint32_t>(options.lanes), options.context_tokens)
#endif
{
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    if (speculation_log_) {
        const runtime::ChainLogRecord start = runtime::ChainLogStart{
            .backend   = runtime::ChainLogBackend::DFlash,
            .selection = speculative_options_.adaptive_draft ? runtime::ChainLogSelection::Adaptive
                                                             : runtime::ChainLogSelection::Fixed,
            .ceiling   = static_cast<std::uint32_t>(speculative_options_.draft_tokens),
            .lanes     = static_cast<std::uint32_t>(options.lanes),
            .context_tokens = options.context_tokens};
        speculation_log_->submit(std::span(&start, 1));
    }
#endif
    bool ngram_loaded = false;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (helper_) {
        // DFlash and the helper constructor read descriptors and initialize their own buffers.
        // Forward captures and uploads graphs without replaying them. Place is the first dense
        // reader (matrix_scales D2H); release the dense staging before sampling free memory.
        // This join is correct only while no constructor above reads tensor contents (audited:
        // the n-gram open, State, PleRowFeeder, Dflash, KvExtents, ExpertHelper, ExpertResidency
        // and Forward touch addresses, descriptors and their own buffers); a constructor that
        // starts reading dense bytes must move this join before it.
        model.finish_dense_load();
        // Forward owns the uploaded graphs. Planning now cannot displace any captured storage;
        // the pinned record pools enter the graphs only as contents of the expert address table.
        std::size_t free_bytes  = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const auto [fixed, tail_mapping_bytes] =
            timed_startup_phase("helper-plan-fixed-slots", [&] {
                return plan_helper_fixed_slots(model, options, *helper_, free_bytes,
                                               extents_.flex_addresses().size());
            });
        if (!options.expert_cache_bytes && fixed.bytes() == 0) {
            throw StartupMemoryError(
                "qwen4 helper: no fixed expert slot fits after CUDA Graph capture");
        }
        const bool adaptive = options.expert_residency == ExpertResidencyMode::Adaptive;
        // The record pass's read slots are the helper's upload source: place() registers them
        // with HIP, and the guard ends that registration (after joining the upload) before the
        // slots are freed, including on unwinds.
        artifact::PinnedReadBuffers staging;
        const UploadRelease release_upload{*helper_};
        timed_startup_phase("helper-place", [&] {
            helper_->place(model, fixed, extents_.flex_addresses().size(), staging.block(),
                           staging.slots().size());
        });
        // The n-gram resident scan reads its own SSD while the record pass reads the artifact;
        // nothing else touches the table until construction ends. Declared after the guard, so an
        // unwind stops and joins the scan first.
        NgramScan scan;
        if (options.ngram_ram_capacity_bytes != 0) {
            const std::uint64_t pending_bytes = tail_store_bytes(model, helper_->placement()) +
                                                (adaptive ? kExpertRamSlackBytes : 0);
            scan.start(table_, options.ngram_ram_capacity_bytes, pending_bytes);
        }
        records_ = timed_startup_phase("expert-record-pass", [&] {
            return load_helper_expert_records(model, options, device, *helper_,
                                              extents_.flex_addresses(), tail_mapping_bytes,
                                              staging);
        });
        if (options.ngram_ram_capacity_bytes != 0) {
            scan.finish(table_, options.ngram_ram_capacity_bytes);
            ngram_loaded = true;
        }
        const auto& placement                           = helper_->placement();
        const std::vector<std::uint64_t> bank_addresses = helper_->bank_addresses();
        const auto slack_slots = records_.slack
                                     ? ram_slack_slots(*records_.slack)
                                     : std::array<std::vector<ExpertSlot>, kExpertCodecs>{};
        residency_.populate_tiers(records_.store(), fixed, kExpertHelperCalibCounts, device.stream,
                                  ExpertTiers{.primary_slots     = placement.primary_slot,
                                              .admit_eligibility = placement.admission_mask,
                                              .pinned_pools      = &records_.pinned_pools,
                                              .mirror_domain     = placement.mirror_mask,
                                              .warm_flex         = records_.warm_flex,
                                              .helper            = helper_.get(),
                                              .warm_rows         = options.lanes,
                                              .bank_addresses    = bank_addresses,
                                              .ram_slack         = {slack_slots[0], slack_slots[1]},
                                              .local             = placement.local_eligibility});
        if (adaptive) {
            residency_.set_refill_copy_delay(options.expert_movement.reader_delay_us);
            auto movement_device =
                std::make_unique<ExpertMovementCudaHip>(ExpertMovementCudaHip::Resources{
                    .residency    = &residency_,
                    .helper       = helper_.get(),
                    .ram_chunks   = ram_chunks(records_),
                    .release_ram  = [this] { records_.release_on_teardown(); },
                    .route_counts = forward_.decode_route_counts(),
                    .fill_stream  = forward_.fill_stream(),
                    .copy_stream  = copy_stream_,
                    .poison_freed = options.expert_movement.poison_freed});
            movement_ = std::make_unique<ExpertMovement>(
                options.expert_movement, kExpertHelperCalibCounts,
                ExpertMovement::Resources{.directory     = residency_.mutable_directory(),
                                          .device        = std::move(movement_device),
                                          .checksums     = std::move(records_.checksums),
                                          .record_epochs = !expert_route_profile_path_.empty()});
        }
        const auto& graphs             = forward_.graph_memory();
        std::size_t settled_free_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&settled_free_bytes, &total_bytes));
        std::cerr << "expert-helper primary-memory graphs=" << graphs.count
                  << " graph-bytes=" << graphs.bytes()
                  << " free-before-capture-bytes=" << graphs.free_before_bytes
                  << " free-after-capture-bytes=" << graphs.free_after_bytes
                  << " fixed-expert-bytes=" << fixed.bytes()
                  << " tail-mapping-bytes=" << tail_mapping_bytes
                  << " free-after-cache-bytes=" << settled_free_bytes << '\n';
        std::cerr << "expert-helper mirrors domain-F3=" << helper_->placement().mirror_count
                  << " warm=" << residency_.warm_mirrors() << " flex-F3=" << residency_.flex_slots()
                  << " tail-F3=" << residency_.admittable_f3_records() << '\n';
    }
#endif
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    place_resident_experts(residency_, model, options, device);
#else
    flex_demand_ =
        plan_flex_demand(residency_.admittable_f3_records(), residency_.admit_fixed_f3_slots(),
                         extents_.slots_per_extent(), extents_.extents(),
                         std::int64_t{extents_.extent_pages()} * ops::kQsaPageTokens);
    extents_.report_held(residency_);
#endif
    write_route_profile(true);
    if (options.ngram_ram_capacity_bytes != 0 && !ngram_loaded) {
        NgramScan scan;
        scan.start(table_, options.ngram_ram_capacity_bytes, 0);
        scan.finish(table_, options.ngram_ram_capacity_bytes);
    }
    // Every Program host region exists now, and the caller's were registered before the Program:
    // what is left must still cover the headroom.
    check_host_headroom("the Flash-Next Program's host regions", 0);
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
    if (uses_online_draft_picker()) {
        picker_prior::seed_helper(adaptive_time_, adaptive_hops_,
                                  static_cast<std::uint32_t>(state_.lanes()),
                                  speculative_options_.draft_tokens);
    }
#endif
    if (const auto forced = speculative_options_.forced_draft_tokens) {
        force_adaptive_arm(static_cast<std::int32_t>(*forced));
    }
}

#ifdef NINFER_QWEN4_EXPERT_HELPER
std::int32_t Program::verify_helper_mirrors() {
    if (!helper_ || pending_batch_ || pending_speculative_) {
        throw std::logic_error("mirror comparison requires an idle helper Program");
    }
    // The stream synchronization below also completes any mirror copy the join published, so
    // no readback overwrites staging a CUDA copy still reads.
    residency_.join_refill(stream_);
    const ExpertDirectory& directory = *residency_.directory();
    std::vector<std::uint64_t> addresses(static_cast<std::size_t>(directory.records()));
    CUDA_CHECK(cudaMemcpyAsync(addresses.data(), residency_.expert_table().data,
                               addresses.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    // This diagnostic may wait for a readback whose reservation the join released.
    static_cast<void>(helper_->settle_mirror_drain(MirrorReadback::Wait));
    std::vector<std::byte> copy(expert_record_bytes(ops::MoeExpertCodec::F3G32));
    std::int32_t compared = 0;
    for (std::size_t code = 0; code < addresses.size(); ++code) {
        const std::uint64_t address = addresses[code] & ~std::uint64_t{1};
        const auto record           = static_cast<std::int32_t>(code);
        if (address == 0 || !directory.mirror_record(record)) { continue; }
        if (!helper_->begin_mirror_readback(directory.slot(directory.slot_of(record)).address)) {
            throw std::logic_error("mirror comparison requires settled readback staging");
        }
        // NOLINTNEXTLINE(performance-no-int-to-ptr): the table holds tagged device addresses.
        CUDA_CHECK(cudaMemcpy(copy.data(), reinterpret_cast<const void*>(address), copy.size(),
                              cudaMemcpyDeviceToHost));
        if (std::memcmp(copy.data(), helper_->mirror_readback(MirrorReadback::Wait), copy.size()) !=
            0) {
            throw std::logic_error("mirror bytes differ from helper bank at record " +
                                   std::to_string(code));
        }
        ++compared;
    }
    return compared;
}

void Program::report_helper_routes() {
    // Decode/verification lookups (unique per layer call) by placement tier, whether resident or
    // not; mirror hits are H lookups computed on the 5090 from a mirror; local misses are the
    // admit counters' demand misses (P is pinned, so they are F3 records of T read from mapped
    // host memory) since the last diagnostic clear. The NVFP4 records of T are outside the
    // admission domain, so each of their lookups is a mapped read (T-NVFP4-mapped).
    const ExpertRouteProfile profile    = forward_.expert_route_profile();
    const Forward::MirrorCounts mirrors = forward_.expert_mirror_counts();
    const ExpertCacheCounts cache       = forward_.expert_cache_counts();
    // Lifetime lookups attributed to each record's location now (the startup placement unless
    // residency is adaptive).
    const ExpertDirectory& directory = *residency_.directory();
    std::array<std::uint64_t, 3> tiers{};
    std::uint64_t tail_f3_lookups = 0;
    for (std::size_t entry = 0; entry < profile.decode_lookups.size(); ++entry) {
        const auto lookups            = profile.decode_lookups[entry];
        const auto record             = static_cast<std::int32_t>(entry);
        const ExpertLocation location = directory.location(record);
        // P, H, T in the report's order.
        tiers[location == ExpertLocation::Primary  ? 0
              : location == ExpertLocation::Helper ? 1
                                                   : 2] += lookups;
        if (location == ExpertLocation::Ram &&
            directory.codec(record) == ops::MoeExpertCodec::F3G32) {
            tail_f3_lookups += lookups;
        }
    }
    // Only the F3 tail is in the local admission domain. Profile misses exclude prefill;
    // its per-codec lookup totals include P and H, so use the masked routed-set sum above.
    const auto tail_hits      = tail_f3_lookups - profile.misses[1];
    const std::uint64_t total = tiers[0] + tiers[1] + tiers[2];
    const auto share          = [](std::uint64_t part, std::uint64_t whole) {
        return whole == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
    };
    std::cerr << "expert-helper decode lookups P=" << tiers[0] << " H=" << tiers[1]
              << " T=" << tiers[2] << " H-F3=" << mirrors.lookups << " mirror-hits=" << mirrors.hits
              << " (" << share(mirrors.hits, tiers[1]) << "% of H, " << share(mirrors.hits, total)
              << "% of all moved H to P)"
              << " resident-mirrors=" << residency_.resident_mirrors(stream_)
              << " T-F3=" << tail_f3_lookups << " T-NVFP4-mapped=" << tiers[2] - tail_f3_lookups
              << " tail-hits=" << tail_hits << " local-misses=" << cache.misses[0] + cache.misses[1]
              << '\n';
    if (movement_) {
        const ExpertMovementStats& stats = movement_->stats();
        std::cerr << "expert-movement epochs=" << stats.epochs
                  << " completed P-RAM=" << stats.completed[0] << " H-RAM=" << stats.completed[1]
                  << " P-H=" << stats.completed[2] << " commits=" << stats.commits
                  << " dropped=" << stats.dropped << " cost-stops=" << stats.cost_stops
                  << " gate-closed-epochs=" << stats.gate_closed_epochs << '\n';
    }
}

std::int32_t Program::verify_bank_records(std::span<const std::int32_t> records) {
    if (!movement_ || pending_batch_ || pending_speculative_) {
        throw std::logic_error("bank verification requires a settled adaptive Program");
    }
    const ExpertDirectory& directory = *residency_.directory();
    std::int32_t compared            = 0;
    for (const std::int32_t record : records) {
        if (directory.location(record) != ExpertLocation::Helper || directory.busy(record)) {
            continue;
        }
        const auto bytes = static_cast<std::size_t>(expert_record_bytes(directory.codec(record)));
        if (helper_->bank_record_checksum(record, bytes) != movement_->checksum(record)) {
            throw ExpertMoveError("expert residency: record " + std::to_string(record) +
                                  " reads stale or wrong bytes in a helper kernel");
        }
        ++compared;
    }
    return compared;
}

std::int32_t Program::verify_expert_residency(std::span<const std::int32_t> records) {
    if (!movement_ || pending_batch_ || pending_speculative_ || !movement_->idle()) {
        throw std::logic_error("residency verification requires an idle adaptive Program");
    }
    const ExpertDirectory& directory = *residency_.directory();
    const auto entries               = static_cast<std::size_t>(directory.records());
    std::vector<std::uint64_t> expert(entries), host(entries);
    std::vector<std::int32_t> slot_index(entries);
    std::vector<std::uint32_t> local(entries / 32), eligible(entries / 32), mirror(entries / 32);
    // Copies a whole device tensor into `destination`, which must have the tensor's size.
    const auto fetch = [this](auto& destination, const Tensor& source, std::string_view name) {
        const std::size_t bytes = destination.size() * sizeof(destination[0]);
        if (source.bytes() != bytes) {
            throw std::logic_error("residency verification: " + std::string(name) + " holds " +
                                   std::to_string(source.bytes()) + " bytes, not " +
                                   std::to_string(bytes));
        }
        if (bytes == 0) { return; }
        CUDA_CHECK(cudaMemcpyAsync(destination.data(), source.data, bytes, cudaMemcpyDeviceToHost,
                                   stream_));
    };
    fetch(expert, residency_.expert_table(), "expert_table");
    fetch(host, residency_.host_table(), "host_table");
    fetch(slot_index, residency_.cache().slot_index, "slot_index");
    fetch(local, residency_.local_bits(), "local bits");
    fetch(eligible, residency_.admission_bits(), "eligible bits");
    fetch(mirror, residency_.mirror_state().domain, "mirror domain");
    std::array<std::vector<std::int32_t>, ops::kMoeCacheCodecTags> owners;
    for (std::size_t tag = 0; tag < owners.size(); ++tag) {
        // A pool without slots carries a placeholder tensor, not an I32 owner list.
        const Tensor& owner = residency_.cache().pools[tag].owner;
        if (owner.data == nullptr || owner.dtype != DType::I32) { continue; }
        owners[tag].resize(static_cast<std::size_t>(owner.ne[0]));
        fetch(owners[tag], owner, "owner");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::vector<std::uint32_t> want_local(local.size()), want_eligible(local.size()),
        want_mirror(local.size());
    directory.write_bitsets(want_local, want_eligible, want_mirror);
    if (local != want_local || eligible != want_eligible || mirror != want_mirror) {
        throw ExpertMoveError("expert residency: a device bitset differs from the directory");
    }
    const std::vector<std::uint64_t> bank = helper_->bank_table();
    for (std::size_t code = 0; code < entries; ++code) {
        const auto record = static_cast<std::int32_t>(code);
        // Pool slots [0, fixed) hold pinned P records; flex slots follow.
        const auto tag             = static_cast<std::size_t>(directory.codec(record));
        const Tensor& flex_address = residency_.cache().pools[tag].flex_address;
        const std::size_t flex_slots =
            flex_address.data == nullptr ? 0 : static_cast<std::size_t>(flex_address.ne[0]);
        const std::size_t fixed = owners[tag].size() - std::min(owners[tag].size(), flex_slots);
        const bool flex         = slot_index[code] >= 0 &&
                                  static_cast<std::size_t>(slot_index[code]) >= fixed &&
                                  static_cast<std::size_t>(slot_index[code]) < owners[tag].size();
        const bool in_bank      = directory.location(record) == ExpertLocation::Helper;
        const std::uint64_t bank_entry =
            in_bank ? directory.slot(directory.slot_of(record)).address |
                          static_cast<std::uint64_t>(directory.codec(record))
                    : 0;
        // A flex-held record's expert entry names its flex slot, which it must own.
        const bool flex_owned =
            flex && owners[tag][static_cast<std::size_t>(slot_index[code])] == record;
        if (host[code] != directory.host_entry(record) || (flex && !flex_owned) ||
            (!flex && expert[code] != directory.durable_expert_entry(record)) ||
            bank[code] != bank_entry) {
            throw ExpertMoveError("expert residency: record " + std::to_string(code) +
                                  " has table entries other than the directory's");
        }
    }
    std::vector<std::int32_t> all;
    if (records.empty()) {
        all.resize(entries);
        std::iota(all.begin(), all.end(), 0);
        records = all;
    }
    // Registered with the helper while its queues exist: private anonymous memory.
    const AnonymousPinnedMemory buffer(
        static_cast<std::size_t>(expert_record_bytes(ops::MoeExpertCodec::Nvfp4G16)),
        CudaHostAccess::Copies);
    const HipHostRegistration registration(buffer.data(), buffer.size());
    std::int32_t compared = 0;
    for (const std::int32_t record : records) {
        const ExpertSlotId id  = directory.slot_of(record);
        const ExpertSlot& slot = directory.slot(id);
        const auto bytes       = static_cast<std::size_t>(expert_record_bytes(id.codec));
        std::span<const std::byte> data;
        if (id.location == ExpertLocation::Ram) {
            data = {slot.host, bytes};
        } else if (id.location == ExpertLocation::Primary) {
            // NOLINTNEXTLINE(performance-no-int-to-ptr): directory slots hold device addresses.
            CUDA_CHECK(cudaMemcpy(buffer.data(), reinterpret_cast<const void*>(slot.address), bytes,
                                  cudaMemcpyDeviceToHost));
            data = {static_cast<const std::byte*>(buffer.data()), bytes};
        } else {
            const auto copy = helper_->begin_bank_copy(ExpertHelper::BankCopy::ToHost, slot.address,
                                                       buffer.data(), bytes);
            while (!helper_->bank_copy_done(copy)) { std::this_thread::yield(); }
            data = {static_cast<const std::byte*>(buffer.data()), bytes};
            // The R9700's compute path reads the bank through its caches, which the DMA readback
            // bypasses: a reused slot's previous occupant must not be visible to a kernel.
            if (helper_->bank_record_checksum(record, bytes) != movement_->checksum(record)) {
                throw ExpertMoveError("expert residency: record " + std::to_string(record) +
                                      " reads stale or wrong bytes in a helper kernel");
            }
        }
        if (expert_record_checksum(data) != movement_->checksum(record)) {
            throw ExpertMoveError("expert residency: record " + std::to_string(record) +
                                  " has wrong bytes at its location");
        }
        ++compared;
    }
    return compared;
}

#endif

Program::~Program() {
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // residency_'s pools die before movement_: no movement copy may still write into them.
    if (movement_) { movement_->synchronize(); }
#endif
    try {
        write_route_profile(true);
#ifdef NINFER_QWEN4_EXPERT_HELPER
        if (helper_) { report_helper_routes(); }
#endif
    } catch (const std::exception& error) {
        // Destruction cannot propagate; a failed final diagnostic is visible to the user.
        std::cerr << "expert route profile or helper report failed: " << error.what() << '\n';
    }
    try {
        round_timing_.write_report(std::cerr);
    } catch (const std::exception& error) {
        std::cerr << "round-timing report failed: " << error.what() << '\n';
    }
}

void Program::settle_expert_refill() {
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    residency_.join_refill(stream_);
#endif
}

void Program::reclaim_kv_pages([[maybe_unused]] std::uint32_t pages) {
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    extents_.make_room(pages, residency_);
#endif
}

void Program::lend_kv_pages() {
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    extents_.give_back(residency_);
#endif
}

std::optional<std::chrono::milliseconds> Program::service_expert_refill(bool allow) {
    if (pending_batch_ || pending_speculative_) {
        throw std::logic_error("expert refill requires a settled round");
    }
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    // Resident records never move: no boundary has a refill to run.
    static_cast<void>(allow);
    return std::nullopt;
#else
    // Each boundary consumes the demand state of the round that just ended, so a boundary that
    // ran no decode round (idle, prefill-only) never inherits an older round's misses. A settled
    // round's counted mirror lookups may rank a new mirror candidate.
    const Forward::RoundDemand demand = forward_.take_round_demand();
    if (demand.rows != 0) { residency_.note_decode_round(demand.rows); }
    // The refill select would otherwise queue behind the whole grid of a pending GDN replay fold,
    // and the next round's graph A, ordered after it, would lose its overlap with the fold.
    cudaStream_t priority                  = forward_.fork_priority_stream();
    ExpertResidency::RefillService service = ExpertResidency::RefillService::Idle;
    bool moving                            = false;
    try {
#    ifdef NINFER_QWEN4_EXPERT_HELPER
        // Movement commits come first: refill then selects against the committed residency.
        // Movement is not gated by `allow`: it needs only this settled boundary (§17.4).
        if (movement_) { moving = movement_->service(priority); }
#    endif
        service = residency_.service_refill(priority, copy_stream_, allow && !demand.misses);
    } catch (...) {
        forward_.join_priority_stream();
        throw;
    }
    forward_.join_priority_stream();
    if (service != ExpertResidency::RefillService::Draining) {
        refill_drain_poll_ = kRefillPoll;
        if (service == ExpertResidency::RefillService::Idle && !moving) { return std::nullopt; }
        return kRefillPoll;
    }
    const auto delay   = refill_drain_poll_;
    refill_drain_poll_ = std::min(2 * refill_drain_poll_, kRefillDrainPollMax);
    return delay;
#endif
}

void Program::write_route_profile(bool force) {
    if (expert_route_profile_path_.empty()) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - profile_written_ < std::chrono::minutes(5)) { return; }
    if (pending_batch_ || pending_speculative_) {
        throw std::logic_error("expert route profile requires a settled round");
    }
    ExpertRouteProfile profile = forward_.expert_route_profile();
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    residency_.attribute_lookups(profile);
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (movement_) { profile.movement = movement_->take_telemetry(); }
    try {
#endif
        write_expert_route_profile(expert_route_profile_path_, route_profile_sequence_, profile,
                                   std::chrono::duration<double>(now - profile_started_).count(),
                                   kModelId, kWeightsId);
#ifdef NINFER_QWEN4_EXPERT_HELPER
    } catch (...) {
        // The next snapshot carries the epochs this one could not.
        if (movement_) { movement_->restore_epochs(std::move(profile.movement->recent_epochs)); }
        throw;
    }
#endif
    ++route_profile_sequence_;
    profile_written_ = now;
}

std::int32_t Program::lanes() const noexcept { return state_.lanes(); }

std::int64_t Program::kv_capacity_tokens() const noexcept { return state_.pool_tokens(); }

std::int64_t Program::kv_free_tokens() const noexcept { return state_.free_tokens(); }

bool Program::can_admit(std::int64_t reserve_tokens) const noexcept {
    return state_.can_open(reserve_tokens);
}

Program::LaneControl& Program::open_control(Lane lane) {
    if (!state_.is_open(lane)) {
        throw std::out_of_range("qwen4 Program: lane " + std::to_string(lane) + " is not open");
    }
    return lanes_.at(static_cast<std::size_t>(lane));
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!state_.can_open(reserve_tokens)) { return std::nullopt; }
    // can_open bounds reserve_tokens by the lane capacity, which fits a page count.
    reclaim_kv_pages(pages_for_tokens(static_cast<std::uint32_t>(reserve_tokens)));
    const std::optional<std::int32_t> lane = state_.open(reserve_tokens, stream_);
    if (!lane.has_value()) { return std::nullopt; }
    feeder_.reset(*lane);
    lanes_.at(static_cast<std::size_t>(*lane)) =
        LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
    initialize_speculative(*lane);
    note_lifecycle();
    return lane;
}

void Program::close_lane(Lane lane) {
    LaneControl& control = open_control(lane);
    // Drops the lane's in-flight n-gram prefetch, if any.
    feeder_.reset(lane);
    state_.close(lane, stream_);
    control = LaneControl{};
    lend_kv_pages();
    note_lifecycle();
}

void Program::resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens) {
    static_cast<void>(open_control(lane));
    // State::resize keeps at most the pages of the new reservation and maps up to it. Extents are
    // taken back only for an extent it accepts; it throws for the others before any page moves.
    if (reserve_tokens >= 1 && reserve_tokens <= state_.lane_capacity() && frontier >= 0 &&
        frontier <= reserve_tokens && frontier <= state_.committed(lane)) {
        const std::uint32_t pages  = pages_for_tokens(static_cast<std::uint32_t>(reserve_tokens));
        const std::uint32_t mapped = state_.pages(lane).mapped_page_count();
        if (pages > mapped) { reclaim_kv_pages(pages - mapped); }
    }
    state_.resize(lane, frontier, reserve_tokens, stream_);
    lend_kv_pages();
    note_lifecycle();
}

void Program::reuse_lane(Lane lane, std::int64_t reserve_tokens,
                         std::span<const std::int32_t> prefix, const LaneSampling& sampling,
                         const void* image, RestorePhase phase) {
    auto& control = open_control(lane);
    validate_sampling(sampling);
    if (prefix.empty() || prefix.size() > static_cast<std::size_t>(state_.committed(lane)) ||
        (image == nullptr && prefix.size() != static_cast<std::size_t>(state_.committed(lane)))) {
        throw std::logic_error("qwen4 reuse requires an exact continuation image");
    }
    feeder_.restore_history(lane, prefix);
    resize_lane(lane, static_cast<std::int32_t>(prefix.size()), reserve_tokens);
    if (image != nullptr) { state_.unpack_continuation(lane, image, stream_); }
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
    initialize_speculative(lane, phase);
    note_lifecycle();
}

void Program::restore_lane(Lane lane, std::span<const std::int32_t> prefix,
                           const LaneSampling& sampling, const void* image, RestorePhase phase,
                           const SpeculativeStats* cumulative_stats) {
    auto& control = open_control(lane);
    validate_sampling(sampling);
    if ((cumulative_stats != nullptr && phase != RestorePhase::Decoding) ||
        control.phase != LanePhase::Prompt || state_.committed(lane) != 0 || image == nullptr ||
        prefix.empty() || prefix.size() > static_cast<std::size_t>(state_.reserved_tokens(lane))) {
        throw std::logic_error("qwen4 restore requires an empty lane and complete image");
    }
    feeder_.restore_history(lane, prefix);
    state_.unpack_continuation(lane, image, stream_);
    state_.advance(lane, static_cast<std::int32_t>(prefix.size()));
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase      = phase == RestorePhase::Decoding ? LanePhase::Decoding
                                                                        : LanePhase::Prompt,
                          .sampling   = sampling,
                          .mask_armed = false};
    initialize_speculative(lane, phase);
    if (cumulative_stats != nullptr) { control.speculative = *cumulative_stats; }
    note_lifecycle();
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    const auto law = draft_law(sampling);
    if (dflash_ && pending_batch_ && state_.dflash_lane(lane).adaptive.law != law) {
        throw std::logic_error("qwen4 cannot change the sampling law mid-round");
    }
    control.sampling = sampling;
    if (dflash_) {
        auto& calibration = state_.dflash_lane(lane);
        if (calibration.adaptive.law != law) {
            // A law change is a request-control operation, not part of a decode attempt.
            // Pending context features belong to the committed tokens, not the sampler.
            const auto pending       = calibration.pending;
            calibration              = {};
            calibration.pending      = pending;
            calibration.adaptive.law = law;
            note_lifecycle();
        }
    }
}

void Program::set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                                 const qwen3_6::OutputSession* output) {
    LaneControl& control = open_control(lane);
    if (words.size() != static_cast<std::size_t>(kAllowedTokenWords)) {
        throw std::invalid_argument("qwen4 Program: an eligibility mask holds " +
                                    std::to_string(kAllowedTokenWords) + " words");
    }
    // Bits past the token domain in the last word are ignored by the sampler.
    constexpr std::uint32_t kLastWordBits =
        kTokenDomain % 32 == 0 ? ~0U : (1U << (kTokenDomain % 32)) - 1U;
    const bool any =
        std::any_of(words.begin(), words.end() - 1, [](std::uint32_t word) { return word != 0; }) ||
        (words.back() & kLastWordBits) != 0;
    if (!any) {
        throw std::invalid_argument("qwen4 Program: an eligibility mask must allow "
                                    "a token");
    }
    // Staged on the host; upload_masks copies every lane's staging in one transfer before the
    // next sampling call. Sampling calls synchronize before returning, so no transfer out of the
    // staging is in flight here, except after a decode that threw before its replay: then the
    // staging is marked again and re-copied later in stream order, before any sampler reads it.
    std::ranges::copy(words, static_cast<std::uint32_t*>(mask_staging_.data()) +
                                 static_cast<std::size_t>(lane) * State::kAllowedTokenWordStride);
    control.mask_armed  = true;
    control.mask_output = output;
    masks_staged_       = true;
}

void Program::upload_masks() {
    if (!masks_staged_) { return; }
    CUDA_CHECK(cudaMemcpyAsync(state_.allowed_tokens(0), mask_staging_.data(), mask_staging_.size(),
                               cudaMemcpyHostToDevice, stream_));
    masks_staged_ = false;
}

void Program::clear_allowed_tokens(Lane lane) {
    auto& control       = open_control(lane);
    control.mask_armed  = false;
    control.mask_output = nullptr;
}

std::int32_t Program::committed(Lane lane) const { return state_.committed(lane); }

ops::SamplingConfig Program::sampling_config(Lane lane) {
    const LaneControl& control   = open_control(lane);
    const LaneSampling& sampling = control.sampling;
    ops::SamplingConfig config;
    config.temperature       = sampling.temperature;
    config.top_k             = sampling.top_k;
    config.top_p             = sampling.top_p;
    config.min_p             = sampling.min_p;
    config.presence_penalty  = sampling.presence_penalty;
    config.frequency_penalty = sampling.frequency_penalty;
    config.p_less            = sampling.p_less ? 1 : 0;
    config.seed              = sampling.seed;
    // Every positive-temperature token is counted, so a penalty enabled later by set_sampling
    // sees the lane's whole sampled history.
    config.token_counts           = state_.token_counts(lane);
    config.suppressed_token_count = static_cast<std::int32_t>(sampling.suppressed_tokens.size());
    std::ranges::copy(sampling.suppressed_tokens, config.suppressed_tokens);
    config.typical_exclude             = sampling.typical_exclude;
    config.allowed_token_words         = control.mask_armed ? state_.allowed_tokens(lane) : nullptr;
    config.allowed_token_column_stride = 0;
    return config;
}

PrefillStep Program::prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                  std::int32_t token_limit, PrefillTail tail) {
    LaneControl& control = open_control(lane);
    if (control.phase != LanePhase::Prompt) {
        throw std::logic_error("qwen4 Program: lane " + std::to_string(lane) +
                               " has completed its prompt");
    }
    if (remaining.empty() || static_cast<std::int64_t>(remaining.size()) >
                                 state_.reserved_tokens(lane) - state_.committed(lane)) {
        throw std::out_of_range("qwen4 Program: the remaining prompt is empty or "
                                "exceeds the lane's reservation");
    }
    note_lifecycle();
    if (dflash_) {
        const std::array lanes{lane};
        dflash_->flush(lanes);
    }
    // Settle the refill reservation without a host wait. An abandoned HIP readback owns only
    // its staging, so prefill can proceed without it.
    settle_expert_refill();
    PrefillStep step;
    step.consumed =
        forward_.prefill_step(lane, remaining, LogitsSink{}, nullptr, token_limit, tail);
    if (dflash_) { dflash_->append_prefill(lane, forward_.dflash_features()); }
    step.complete = static_cast<std::size_t>(step.consumed) == remaining.size();
    if (!step.complete) { return step; }
    PrefillStep result = finish_prompt(lane);
    result.consumed    = step.consumed;
    return result;
}

PrefillStep Program::finish_prompt(Lane lane) {
    auto& control = open_control(lane);
    if (control.phase != LanePhase::Prompt || state_.committed(lane) == 0) {
        throw std::logic_error("qwen4 finalization requires a complete prompt frontier");
    }
    settle_expert_refill();
    note_lifecycle();
    PrefillStep step;
    step.complete = true;
    upload_masks();
    const SampledRows rows = forward_.sample_retained(lane, sampling_config(lane));
    clear_allowed_tokens(lane);
    control.phase     = LanePhase::Decoding;
    step.next_token   = rows.tokens[0];
    step.next_logprob = rows.logprobs[0];
    const std::array fetch_lanes{lane};
    feeder_.prefetch_anchors(fetch_lanes, rows.tokens);
    if (control.sampling.top_logprobs) {
        std::copy_n(rows.top_ids.begin(), kTopLogprobs, step.top_ids.begin());
        std::copy_n(rows.top_logprobs.begin(), kTopLogprobs, step.top_logprobs.begin());
    }
    return step;
}

void Program::decode(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                     std::span<std::int32_t> next, std::span<float> next_logprob,
                     std::span<std::int32_t> top_ids, std::span<float> top_logprobs) {
    if (pending_batch_) { throw std::logic_error("qwen4 has an unresolved decode packet"); }
    const std::size_t rows   = lanes.size();
    const std::size_t ranked = rows * static_cast<std::size_t>(kTopLogprobs);
    if (next.size() != rows || (!next_logprob.empty() && next_logprob.size() != rows) ||
        top_ids.size() != top_logprobs.size() || (!top_ids.empty() && top_ids.size() != ranked)) {
        throw std::invalid_argument("qwen4 Program: decode output spans do not "
                                    "match the round's rows");
    }
    std::array<ops::SamplingConfig, kMaxLanes> configs{};
    if (rows > configs.size()) {
        throw std::invalid_argument("qwen4 Program: too many decode rows");
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (open_control(lanes[i]).phase != LanePhase::Decoding) {
            throw std::logic_error("qwen4 Program: lane " + std::to_string(lanes[i]) +
                                   " has not completed its prompt");
        }
        configs.at(i) = sampling_config(lanes[i]);
    }
    if (dflash_) { dflash_->flush(lanes); }
    upload_masks();
    const SampledRows sampled = forward_.decode(
        lanes, tokens, std::span<const ops::SamplingConfig>(configs.data(), rows),
        next_logprob.empty() && top_ids.empty() ? RoundLogprobs::Skip : RoundLogprobs::Report);
    for (std::size_t i = 0; i < rows; ++i) {
        clear_allowed_tokens(lanes[i]);
        next[i] = sampled.tokens[i];
        if (!next_logprob.empty()) { next_logprob[i] = sampled.logprobs[i]; }
    }
    if (dflash_) { dflash_->save_decode_features(lanes, forward_.dflash_features()); }
    if (!top_ids.empty()) {
        std::copy_n(sampled.top_ids.begin(), ranked, top_ids.begin());
        std::copy_n(sampled.top_logprobs.begin(), ranked, top_logprobs.begin());
    }
    last_round_ = RoundTiming{.gather_seconds = forward_.last_gather_seconds(),
                              .replay_ms      = forward_.last_replay_ms(),
                              .sides          = forward_.last_round_sides()};
    round_timing_.add(last_round_.sides);
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (movement_) { movement_->note_round(last_round_.sides); }
#endif
    write_route_profile();
}

std::vector<float> Program::score(std::span<const std::int32_t> tokens) {
    if (tokens.size() < 2) { return {}; }
    const auto reserve             = static_cast<std::int64_t>(tokens.size() - 1);
    const std::optional<Lane> lane = open_lane(reserve, LaneSampling{});
    if (!lane.has_value()) {
        throw std::runtime_error("qwen4 Program: no lane or pages are free to score " +
                                 std::to_string(tokens.size()) +
                                 " tokens, or they exceed one lane's context");
    }
    try {
        settle_expert_refill();
        std::vector<float> scores = forward_.score(*lane, tokens);
        close_lane(*lane);
        return scores;
    } catch (...) {
        close_lane(*lane);
        throw;
    }
}

ProgramMemory Program::memory() const noexcept {
    return ProgramMemory{
        .state_bytes      = state_.device_bytes(),
        .activation_bytes = forward_.activation_bytes()
#ifdef NINFER_QWEN4_EXPERT_HELPER
                            + (helper_ ? helper_->memory().cuda_device_bytes : 0)
#endif
            ,
        .workspace_bytes = forward_.workspace_bytes() + (dflash_ ? dflash_->workspace_bytes() : 0),
        .window_bytes    = forward_.window_bytes(),
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
        .resident_expert_bytes = residency_.resident_bytes(),
        .tail_expert_bytes     = residency_.tail_bytes(),
#else
        .expert_cache_bytes = residency_.plan().bytes(),
        .flex_cache_bytes =
            static_cast<std::size_t>(residency_.flex_slots()) *
            static_cast<std::size_t>(expert_record_bytes(ops::MoeExpertCodec::F3G32)),
#endif
        .graph_bytes = forward_.graph_memory().bytes(),
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
        .graph_allowance_bytes =
            Forward::graph_count(forward_.options(), state_.lanes()) * kGraphAllowanceBytes,
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
        .helper = helper_ ? std::optional<ExpertHelperMemory>(helper_->memory()) : std::nullopt,
#endif
    };
}

#include "targets/qwen4/impl/runtime/speculative_program_impl.h"

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
