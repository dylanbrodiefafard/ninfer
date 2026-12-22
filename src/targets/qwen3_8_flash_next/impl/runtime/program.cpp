#include "runtime/program.h"

#include "runtime/graph_memory.h"
#include "runtime/speculation/chain_round.h"

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup_phase.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_helper_profile.h"
#    include "runtime/expert_offload_names.h"
#    include "runtime/expert_offload/expert_movement_cuda_hip.h"
#endif

#include <cuda_runtime.h>
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "ninfer/ops/moe_helper_contract.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {

void validate_speculative_options(const SpeculativeOptions& options) {
    validate_speculative_backend(options.backend);
    if (options.backend == SpeculativeBackend::None) {
        if (options.draft_tokens != 0 || options.adaptive_draft ||
            options.proposal_head != ProposalHead::Full || options.dflash_verify_width != 0 ||
            options.dflash_p_less_draft_temperature) {
            throw std::invalid_argument("Flash-Next speculation options require --spec dflash");
        }
        return;
    }
    if (options.backend != SpeculativeBackend::DFlash) {
        throw std::invalid_argument("Flash-Next speculates only with --spec dflash");
    }
    if (options.draft_tokens > kDflashMaxK) {
        throw std::invalid_argument("Flash-Next --draft-tokens must be in [0,7]");
    }
    if (options.proposal_head != ProposalHead::Full || options.dflash_verify_width != 0) {
        throw std::invalid_argument(
            "Flash-Next uses the full shared proposal head and automatic "
            "chain width; --lm-head-draft and --dflash-verify-width are unsupported");
    }
    if (options.dflash_p_less_draft_temperature &&
        (!std::isfinite(*options.dflash_p_less_draft_temperature) ||
         *options.dflash_p_less_draft_temperature < 0.0F ||
         *options.dflash_p_less_draft_temperature > 2.0F)) {
        throw std::invalid_argument("Flash-Next draft temperature must be finite and in [0,2]");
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
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (!options.expert_helper_pcis.empty()) {
        throw std::invalid_argument(
            "expert helper requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
    }
#else
    if (options.expert_helper_pcis.empty() && options.expert_sides.helper_classes() > 0) {
        throw std::invalid_argument("an expert side table with helper classes requires an "
                                    "expert helper");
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
        throw std::invalid_argument("qwen3_8_flash_next Program: lanes must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    if (options.kv_capacity_tokens.has_value() && *options.kv_capacity_tokens < 1) {
        throw std::invalid_argument("qwen3_8_flash_next Program: kv_capacity_tokens must be "
                                    "positive");
    }
    validate_speculative_options(options.speculative);
    if (!options.speculation_log_path.empty() && !speculative_enabled(options)) {
        throw std::invalid_argument("--speculation-log requires Flash-Next DFlash2 speculation");
    }
    if ((speculative_enabled(options) && !model.view().dflash) ||
        (options.forced_adaptive_k &&
         (!options.speculative.adaptive_draft ||
          *options.forced_adaptive_k > options.speculative.draft_tokens))) {
        throw std::invalid_argument(
            "Flash-Next speculation requires companion weights and K in [0,7]");
    }
    return options.lanes;
}

// The shared QSA pool: the requested tokens, or every lane's whole (page-rounded) context.
std::int64_t pool_tokens(const ProgramOptions& options) {
    if (options.kv_capacity_tokens.has_value()) { return *options.kv_capacity_tokens; }
    const std::int64_t lane_pages =
        (static_cast<std::int64_t>(options.context_tokens) + ops::kQsaPageTokens - 1) /
        ops::kQsaPageTokens;
    return std::int64_t{options.lanes} * lane_pages * ops::kQsaPageTokens;
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// Token capacity of the helper's prefill link: the widest prefill sub-chunk, at least the grouped
// route's 49 tokens.
std::uint32_t helper_prefill_tokens(const ProgramOptions& options) {
    const std::int32_t chunk = options.forward.max_chunk_tokens;
    if (chunk < 1 || chunk > static_cast<std::int32_t>(kHelperPrefillMaxTokens)) {
        throw std::invalid_argument("qwen3_8_flash_next Program: an expert helper prefills "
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
        throw std::invalid_argument("qwen3_8_flash_next Program: expert_window_layers must lie "
                                    "in [0, 1]");
    }
    const std::span<const ops::MoeExpertCodec> codecs = model.expert_records().codecs();
    std::size_t largest                               = 0;
    for (std::int32_t layer = 0; layer < model.expert_records().layers(); ++layer) {
        std::size_t bytes = 0;
        for (std::int32_t expert = 0; expert < kRoutedExperts; ++expert) {
            bytes += static_cast<std::size_t>(ops::moe_expert_record_bytes(
                codecs[static_cast<std::size_t>(layer) * kRoutedExperts +
                       static_cast<std::size_t>(expert)]));
        }
        largest = std::max(largest, bytes);
    }
    constexpr auto kAlignment = static_cast<std::size_t>(ops::kMoeRecordAlignment);
    ForwardOptions forward    = options.forward;
    if (speculative_enabled(options)) {
        forward.max_verify_width = round_width(options);
        forward.dflash_features  = DflashExecution::Enabled;
        forward.capture_proposal_confidence =
            !options.speculation_log_path.empty() && forward.max_verify_width > 1;
    }
    forward.expert_window_bytes =
        static_cast<std::size_t>(options.expert_window_layers * static_cast<double>(largest)) /
        kAlignment * kAlignment;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (!options.expert_helper_pcis.empty()) {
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
            Forward::device_bytes(model.view(), forward_options(model, options), state) +
            Program::kDeviceReserveBytes;
        if (free_bytes <= needed) {
            throw std::runtime_error("qwen3_8_flash_next Program: " + std::to_string(free_bytes) +
                                     " free device bytes leave no expert cache");
        }
        budget = free_bytes - needed;
    }
    return plan_expert_slots(budget, model.expert_records().codec_counts());
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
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
                            ? host_registration_device_bytes(kMoeRamSlackBytes)
                            : 0;
    for (const std::size_t chunk : ExpertHostStore::chunk_sizes(
             model.expert_records().codecs(), kExpertHostChunkBytes, tail_records(placement))) {
        bytes += host_registration_device_bytes(chunk);
    }
    return bytes;
}

// The expert-offload view of the model's routed experts: their codecs and per-layer record
// metadata, with the compiled routing counts that place them (expert_helper_profile.h).
ExpertOffloadModel expert_offload_model(const LoadedModel& model) {
    MoeExpertRecords records{.codecs = model.expert_records().codecs(), .layers = {}};
    records.layers.reserve(model.view().layers.size());
    for (const auto& layer : model.view().layers) {
        records.layers.push_back(
            {.matrix_scales = static_cast<const float*>(layer.experts.matrix_scales.data),
             .f3_books      = layer.experts.f3_books});
    }
    return {.records = std::move(records), .placement_counts = kExpertHelperCalibCounts};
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
                                                               const ExpertHelperSet& helpers,
                                                               std::size_t free_bytes,
                                                               std::size_t primary_flex_slots) {
    const auto codec_counts  = model.expert_records().codec_counts();
    std::size_t tail_mapping = 0;
    for (;;) {
        const auto fixed = plan_expert_slots(
            helper_fixed_cache_budget(free_bytes, options.expert_cache_bytes, tail_mapping),
            codec_counts);
        const std::size_t needed = tail_store_mapping_bytes(
            model, helpers.plan(expert_offload_model(model), fixed, primary_flex_slots),
            options.expert_residency);
        if (needed <= tail_mapping) { return {fixed, tail_mapping}; }
        tail_mapping = needed;
    }
}

// The slack slots of the adaptive RAM pool's chunk, F3 slots first, by codec tag.
std::array<std::vector<ExpertSlot>, kMoeExpertClasses>
ram_slack_slots(const HostPinnedArena& chunk) {
    void* device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&device, chunk.base(), 0));
    std::array<std::vector<ExpertSlot>, kMoeExpertClasses> slots;
    std::size_t offset = 0;
    for (const auto codec : {ops::MoeExpertCodec::F3G32, ops::MoeExpertCodec::Nvfp4G16}) {
        const auto bytes = static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
        for (std::int32_t slot = 0; slot < kMoeRamSlackSlots; ++slot) {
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

// Ends the helpers' record upload when the record pass's scope ends
// (ExpertHelperSet::release_upload): nothing after finish_upload; otherwise it joins every upload
// and ends the registration of the read slots, which must outlive this guard.
class UploadRelease {
public:
    explicit UploadRelease(ExpertHelperSet& helpers) noexcept : helpers_(helpers) {}

    UploadRelease(const UploadRelease&)            = delete;
    UploadRelease& operator=(const UploadRelease&) = delete;

    ~UploadRelease() { helpers_.release_upload(); }

private:
    ExpertHelperSet& helpers_;
};

// The tail store's host bytes for `placement`: the records outside P and H.
std::size_t tail_store_bytes(const LoadedModel& model, const ExpertHelperPlacement& placement) {
    const std::vector<std::size_t> chunks = ExpertHostStore::chunk_sizes(
        model.expert_records().codecs(), kExpertHostChunkBytes, tail_records(placement));
    return std::accumulate(chunks.begin(), chunks.end(), std::size_t{0});
}

// The 5090's PCIe path under /sys (targets::read_pci_link_path) for the two-helper startup line.
// The line is a diagnostic, never an input: an unreadable sysfs file is reported in it and does
// not stop the startup.
class PrimaryLink {
public:
    PrimaryLink() : address_(cuda_address()) {
        try {
            path_ = targets::read_pci_link_path("/sys", address_);
        } catch (const std::runtime_error& error) { unreadable_ = error.what(); }
    }

    // The 5090's current link speed in tenths of GT/s, 0 when unreadable; thread-safe.
    [[nodiscard]] std::int32_t current_speed() const noexcept {
        try {
            return targets::read_pci_current_link_speed("/sys", address_);
        } catch (const std::exception&) { return 0; }
    }

    // The startup line: every device of the path with its maximum speed and trained width, the
    // path capacity, and `speed`, current_speed() while P streamed (0: unreadable or no P record).
    void report(std::int32_t speed) const {
        std::ostringstream out;
        out << "expert-helper primary-link pci=" << address_;
        if (path_) {
            out << " path=";
            for (const targets::PciPathDevice& device : path_->devices) {
                out << (device.address == address_ ? "" : ",") << device.address << '('
                    << gts(device.max_speed_dgts) << " x" << device.trained_width << ')';
            }
            out << " capacity=" << path_->capacity();
        } else {
            out << " path=unreadable (" << unreadable_ << ')';
        }
        out << " current-during-P=" << (speed > 0 ? gts(speed) : std::string("none"));
        std::cerr << out.str() << '\n';
    }

private:
    [[nodiscard]] static std::string cuda_address() {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        std::array<char, 16> text{};
        std::snprintf(text.data(), text.size(), "%04x:%02x:%02x.0",
                      static_cast<unsigned>(properties.pciDomainID),
                      static_cast<unsigned>(properties.pciBusID),
                      static_cast<unsigned>(properties.pciDeviceID));
        return text.data();
    }

    [[nodiscard]] static std::string gts(std::int32_t dgts) {
        return std::to_string(dgts / 10) + '.' + std::to_string(dgts % 10) + "GT/s";
    }

    std::string address_;
    std::optional<targets::PciLinkPath> path_;
    std::string unreadable_;
};

// The helper variant of load_expert_records: stream the artifact once to P, the helper banks and T
// through the slots of `staging`, which place() registered as every helper's upload source. The
// tail store's registration may take at most planned_tail_mapping_bytes of device memory
// (StartupMemoryError otherwise), the part of the reserve plan_helper_fixed_slots left for it.
ExpertRecords load_helper_expert_records(const LoadedModel& model, const ProgramOptions& options,
                                         const DeviceContext& device, ExpertHelperSet& helpers,
                                         std::span<const std::uint64_t> flex_addresses,
                                         std::size_t planned_tail_mapping_bytes,
                                         artifact::PinnedReadBuffers& staging) {
    const artifact::LoadProgress progress{.callback = options.load_progress};
    const artifact::LoadProgress* const report = options.load_progress ? &progress : nullptr;
    const ExpertRecordSource& source           = model.expert_records();
    const ExpertHelperPlacement& placement     = helpers.placement(); // validated by place()
    const ExpertSlotPlan& fixed                = helpers.primary_plan();
    const auto setup_start                     = std::chrono::steady_clock::now();
    const bool adaptive = options.expert_residency == ExpertResidencyMode::Adaptive;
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
            records.pinned_pools[tag] =
                DeviceBuffer(static_cast<std::size_t>(fixed.slots[tag]) *
                             static_cast<std::size_t>(ops::moe_expert_record_bytes(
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
            if (adaptive) { records.slack.emplace(kMoeRamSlackBytes); }
            CUDA_CHECK(cudaMemGetInfo(&free_after_bytes, &total_bytes));
            check_host_registration(
                "the expert tail store",
                records.store().kept_bytes() + (adaptive ? kMoeRamSlackBytes : 0),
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
    // Two helpers: the 5090's PCIe path as the role rule reads it, and its current link speed
    // sampled when half of P is queued, since the role rule's maximum speeds would not show a
    // bifurcation half that trained below them.
    std::optional<PrimaryLink> primary_link;
    if (helpers.size() == kMaxExpertHelpers) { primary_link.emplace(); }
    const std::size_t primary_half = (static_cast<std::size_t>(placement.primary_counts[0]) +
                                      static_cast<std::size_t>(placement.primary_counts[1])) /
                                     2;
    std::atomic<std::int32_t> primary_speed{0};
    report_startup_phase("record-pass-setup", setup_start);
    std::atomic<std::size_t> pinned_written{0}, tail_written{0}, mirror_written{0};
    std::array<std::atomic<std::size_t>, kMaxExpertHelpers> bank_written{};
    // Chunks run concurrently on the reader's workers. P and mirror copies (CUDA, load stream) and
    // bank uploads (HIP DMA, one stream per helper) read straight from the chunk's slot, which
    // stays borrowed until the returned completion has waited for every runtime and helper that
    // read it; a failing chunk settles them itself. Workers only
    // copy into storage allocated before the tail registration started, and must not allocate
    // device memory or load device code: the registration measures free device memory.
    const auto deliver = [&](std::span<const ExpertRecordView> chunk,
                             std::size_t slot) -> artifact::Reader::Completion {
        device.bind_to_current_thread();
        bool copied = false;
        // By role index: whether the chunk queued an upload to that helper's bank.
        std::array<bool, kMaxExpertHelpers> uploaded{};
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
                    if (pinned_written.fetch_add(1, std::memory_order_relaxed) == primary_half &&
                        primary_link) {
                        primary_speed.store(primary_link->current_speed(),
                                            std::memory_order_relaxed);
                    }
                    break;
                }
                case ExpertPlacementTier::Helper:
                case ExpertPlacementTier::ColdHelper: {
                    const bool hot         = placement.tier(index) == ExpertPlacementTier::Helper;
                    const std::size_t bank = hot ? 0 : 1;
                    uploaded[bank]         = true;
                    const std::uint64_t checksum =
                        helpers.helper(hot ? ExpertHelperRole::Hot : ExpertHelperRole::Cold)
                            .upload_record(record.index, 0, record.bytes);
                    if (adaptive) { records.checksums[index] = checksum; }
                    bank_written[bank].fetch_add(1, std::memory_order_relaxed);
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
            std::array<std::function<void()>, kMaxExpertHelpers> hip;
            for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
                if (uploaded[bank]) {
                    hip[bank] =
                        helpers.helper(bank == 0 ? ExpertHelperRole::Hot : ExpertHelperRole::Cold)
                            .upload_fence(slot);
                }
            }
            if (!cuda && !hip[0] && !hip[1]) { return {}; }
            return [cuda = std::move(cuda), hip = std::move(hip)] {
                // A CUDA failure aborts the process (CUDA_CHECK), so the HIP waits always run.
                if (cuda) { cuda(); }
                for (const auto& wait : hip) {
                    if (wait) { wait(); }
                }
            };
        } catch (...) {
            // The failing call's error wins; every runtime and helper may still read the slot.
            if (copied) { static_cast<void>(cudaStreamSynchronize(device.load_stream)); }
            for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
                if (uploaded[bank]) {
                    helpers.helper(bank == 0 ? ExpertHelperRole::Hot : ExpertHelperRole::Cold)
                        .settle_upload();
                }
            }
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
    expect("helper", bank_written[0].load(), placement.helper_counts[0],
           placement.helper_counts[1]);
    const std::array<std::int32_t, 2> cold =
        placement.cold ? placement.cold->counts : std::array<std::int32_t, 2>{};
    expect("cold helper", bank_written[1].load(), cold[0], cold[1]);
    expect("tail", tail_written.load(), placement.tail_counts[0], placement.tail_counts[1]);
    if (mirror_written.load() != warm_mirrors) {
        throw std::runtime_error("the record pass did not write every warm mirror");
    }
    if (primary_link) { primary_link->report(primary_speed.load()); }
    helpers.finish_upload();
    return records;
}

// The first F3 record of `helper`'s bank, as its bank address and record index.
std::pair<std::uint64_t, std::size_t> first_f3_bank_record(const LoadedModel& model,
                                                           const ExpertHelper& helper) {
    const std::vector<std::uint64_t> addresses = helper.bank_addresses();
    const auto codecs                          = model.expert_records().codecs();
    for (std::size_t record = 0; record < addresses.size(); ++record) {
        if (addresses[record] != 0 && codecs[record] == ops::MoeExpertCodec::F3G32) {
            return {addresses[record], record};
        }
    }
    throw std::runtime_error("expert helper two-instance check: a bank holds no F3 record");
}

// Qualification (SharedDeviceTest with adaptive residency, before the two-helper refusal): the
// instances' mirror readbacks are independent. A 300 ms copy-stream hold keeps the hot instance's
// readback in flight after the hot instance abandons it, so the hot instance refuses a new
// readback while its own drains and the cold instance reads a record back beside that drain; the
// hot drain then settles and a second hot readback completes. Whether the cold copy also
// overlaps the held one depends on how the HIP runtime maps the instances' streams onto hardware
// queues, so it is not asserted. Both records read back equal their startup checksums. Throws
// std::runtime_error when a step ends otherwise; HIP failures propagate.
void qualify_two_instance_readbacks(const LoadedModel& model, ExpertHelperSet& helpers,
                                    std::span<const std::uint64_t> checksums) {
    constexpr std::chrono::milliseconds kDrainHold{300};
    ExpertHelper& hot                      = helpers.helper(ExpertHelperRole::Hot);
    ExpertHelper& cold                     = helpers.helper(ExpertHelperRole::Cold);
    const auto [hot_address, hot_record]   = first_f3_bank_record(model, hot);
    const auto [cold_address, cold_record] = first_f3_bank_record(model, cold);
    const auto require                     = [](bool valid, const char* message) {
        if (!valid) {
            throw std::runtime_error(std::string("expert helper two-instance check: ") + message);
        }
    };
    const auto read_back = [&](ExpertHelper& helper, std::uint64_t address) {
        require(helper.begin_mirror_readback(address), "a readback did not start");
        const void* const bytes = helper.mirror_readback(MirrorReadback::Wait);
        require(bytes != nullptr, "a waited readback did not complete");
        return expert_record_checksum({static_cast<const std::byte*>(bytes),
                                       static_cast<std::size_t>(ops::kMoeF3RecordBytes)});
    };
    hot.inject_bulk_copy_fault(ExpertHelper::BulkCopyFault::Hold, kDrainHold);
    require(hot.begin_mirror_readback(hot_address), "a readback did not start");
    hot.abandon_mirror_readback();
    require(!hot.begin_mirror_readback(hot_address),
            "the hot instance began a readback while its abandoned one drained");
    const bool cold_exact = read_back(cold, cold_address) == checksums[cold_record];
    require(hot.settle_mirror_drain(MirrorReadback::Wait), "the abandoned readback did not settle");
    const bool hot_exact = read_back(hot, hot_address) == checksums[hot_record];
    require(cold_exact && hot_exact,
            cold_exact ? "the hot instance read back other bytes than its record"
                       : "the cold instance read back other bytes than its record");
    std::cerr << "expert-helper two-instance readbacks: hot abandoned and held beside cold, "
                 "both exact\n";
}

// Qualification (SharedDeviceTest, before the two-helper refusal): the set's round coordination
// over both instances. The 5090's side of a decode round is played by SKIP requests (no expert
// work) on every layer of both helpers' primary rings, each published, withheld or held as the
// case needs; a prefill round sends each helper one-token requests whose routes are all inactive,
// so every response is a zero row. Qualification holds on one instance order the instances'
// work: ExpertHelper::inject_round_hold (a held import or a held prefill response) and
// expert_mailbox_cuda_publish_held (a 5090 writer stalled mid-copy). The cases, in order:
//  - a clean round; a cancelled one; an injected cold start failure after the hot start and an
//    injected hot launch failure, each failing the round and draining both helpers reusably;
//  - held import: the cold round starts 100 ms late, after the hot round's requests were all
//    published, so its responses arrive after the hot helper's later layers; the round joins
//    cleanly (the hold's length is checked, the cross-helper order is the hold's intent);
//  - held response: in a prefill round of two requests per helper the 5090 collects the hot
//    helper's next-layer response before the cold helper's first, which a 100 ms response hold
//    delays; the round joins and the last collected row of each helper is zero;
//  - cancellation mid-wait: the hot requests are published and the cold ones withheld, and a
//    cancellation 50 ms later ends the cold imports' wait long before their 90 s request wait;
//    both helpers stay reusable;
//  - hot seal mid-copy, when the widest round (lanes x round_width) has kExpertMailboxDmaTokens
//    or more columns: the hot writer of layer 0 claims its guard and holds 300 ms before its
//    payload; a cancellation 100 ms in makes the hot import seal the slot and wait for that
//    writer, which the import's own stamps show (it ends at least 200 ms after it began), not
//    for its deadline; both drain reusably and a clean round of that width follows;
//  - `end`, which poisons: ColdLaunch, an injected cold launch failure after the round began,
//    leaves only the cold helper poisoned; ColdDeadline withholds the cold requests until the
//    cold import's request wait expires and poisons only the cold helper, while the hot round joins
//    cleanly; CrossAbort withholds them and injects a hot join fault, whose abort of the cold
//    round ends the cold waits before that deadline and poisons both. The set then reports the
//    poisoned helper and refuses every round.
// Throws std::runtime_error when a case ends otherwise; helper failures propagate.
void qualify_two_instance_rounds(ExpertHelperSet& helpers, std::int32_t lanes,
                                 std::int32_t round_width, ExpertHelperTwoInstanceEnd end,
                                 cudaStream_t stream) {
    using Clock = std::chrono::steady_clock;
    using Fault = ExpertHelperSet::RoundFault;
    using Hold  = ExpertHelper::RoundHold;
    constexpr std::chrono::milliseconds kHold{100}, kWait{50}, kWriterHold{300};
    ExpertHelper& hot  = helpers.helper(ExpertHelperRole::Hot);
    ExpertHelper& cold = helpers.helper(ExpertHelperRole::Cold);
    const std::array<ExpertRoundPanels, kMaxExpertHelpers> rings = {hot.cuda_view().rounds[0],
                                                                    cold.cuda_view().rounds[0]};
    // A zero compact count makes every request a SKIP packet.
    for (const ExpertRoundPanels& ring : rings) {
        CUDA_CHECK(cudaMemsetAsync(ring.compact_count, 0, sizeof(std::uint32_t), stream));
    }
    const auto publish = [&](const ExpertRoundPanels& ring, std::uint32_t first_layer,
                             std::uint32_t columns) {
        for (std::uint32_t layer = first_layer; layer < kMoeOffloadLayers; ++layer) {
            expert_mailbox_cuda_publish(ring.mailbox, layer, nullptr, nullptr, nullptr, nullptr,
                                        ring.compact_count, columns, stream);
        }
    };
    const auto seconds_since = [](Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    const auto require = [](bool valid, const char* message) {
        if (!valid) {
            throw std::runtime_error(std::string("expert helper two-instance rounds: ") + message);
        }
    };
    const auto clean = [](const ExpertHelper& helper) {
        try {
            helper.check_failure();
        } catch (const HipError&) { return false; }
        return true;
    };
    const auto failed_with = [](const ExpertHelper& helper, ExpertWireSide side,
                                ExpertWireError code) {
        const ExpertWireFailure failure = helper.wire_failure();
        return failure.side == side && failure.code == code;
    };
    // A round of `rows` x `width` columns, ordered as Forward orders one: the 5090's requests are
    // queued before the cold launch.
    const auto clean_round = [&](std::int32_t rows, std::int32_t width) {
        helpers.begin_round(rows, width, HelperRoundSplit::Whole);
        for (const ExpertRoundPanels& ring : rings) {
            publish(ring, 0, static_cast<std::uint32_t>(rows * width));
        }
        helpers.launch_cold_round();
        helpers.finish_round();
    };
    // The round fails with the injected fault's HipError; true when that is what it threw.
    const auto fails_injected = [&](ExpertHelperRole role, Fault fault, bool launch_cold) {
        helpers.inject_round_fault(role, fault);
        try {
            helpers.begin_round(1, 1, HelperRoundSplit::Whole);
            if (launch_cold) { helpers.launch_cold_round(); }
        } catch (const HipError& error) {
            helpers.cancel_and_drain();
            return std::string_view(error.what()).find("injected") != std::string_view::npos;
        }
        helpers.cancel_and_drain();
        return false;
    };
    // A one-column round whose cold requests are withheld; true when its finish failed.
    const auto withheld_cold_round_fails = [&] {
        helpers.begin_round(1, 1, HelperRoundSplit::Whole);
        publish(rings[0], 0, 1);
        helpers.launch_cold_round();
        try {
            helpers.finish_round();
        } catch (const HipError&) { return true; }
        return false;
    };

    clean_round(1, 1);
    helpers.begin_round(1, 1, HelperRoundSplit::Whole);
    helpers.launch_cold_round();
    helpers.cancel_and_drain();
    require(clean(hot) && clean(cold), "a cancelled round left a helper poisoned");
    clean_round(1, 1);
    require(fails_injected(ExpertHelperRole::Cold, Fault::Start, false),
            "a cold start failure did not fail the round");
    require(clean(hot) && clean(cold), "a cold start failure left a helper poisoned");
    clean_round(1, 1);
    require(fails_injected(ExpertHelperRole::Hot, Fault::Launch, false),
            "a hot launch failure did not fail the round");
    require(clean(hot) && clean(cold), "a hot launch failure left a helper poisoned");

    // Held import. The hold is queued on the cold execution stream ahead of the round's graph.
    auto start = Clock::now();
    cold.inject_round_hold(Hold::Import, kHold);
    clean_round(1, 1);
    require(seconds_since(start) >= std::chrono::duration<double>(kHold).count(),
            "a held cold import did not delay the round");

    // Held response.
    {
        const std::array<ExpertHelperCudaView, kMaxExpertHelpers> views = {hot.cuda_view(),
                                                                           cold.cuda_view()};
        static_assert(ops::kMoeHelperInactiveExpert == -1);
        // One A8 token: E4M3 codes [2560] with one FP32 row scale, ten routes, BF16 [2560] back.
        constexpr std::size_t kRouteBytes  = std::size_t{4} * ops::kMoeTopK;
        constexpr std::size_t kResultBytes = std::size_t{2} * kHidden;
        for (const ExpertHelperCudaView& view : views) {
            CUDA_CHECK(cudaMemsetAsync(view.prefill_codes, 0, kHidden, stream));
            CUDA_CHECK(cudaMemsetAsync(view.prefill_scales, 0, sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(view.prefill_ids, 0xff, kRouteBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(view.prefill_weights, 0, kRouteBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(view.prefill_remote, 0xff, kResultBytes, stream));
        }
        const auto shape = [](std::uint32_t request) {
            return ExpertPrefillShape{
                .request = request,
                .layer   = request,
                .tokens  = 1,
                .form    = {.activation_bytes = kHidden, .scale_bytes = sizeof(float)}};
        };
        const auto submit = [&](std::size_t index, std::uint32_t request) {
            ExpertHelper& helper = index == 0 ? hot : cold;
            helper.submit_prefill(shape(request), views[index].prefill_codes,
                                  views[index].prefill_scales, views[index].prefill_ids,
                                  views[index].prefill_weights);
        };
        const auto collect = [&](std::size_t index, std::uint32_t request) {
            (index == 0 ? hot : cold).collect_prefill(shape(request), views[index].prefill_remote);
        };
        start                                                    = Clock::now();
        const std::array<std::uint32_t, kMaxExpertHelpers> count = {2, 2};
        helpers.run_prefill_round(count, [&] {
            cold.inject_round_hold(Hold::Response, kHold);
            submit(0, 0);
            submit(1, 0);
            collect(0, 0);
            submit(0, 1);
            collect(0, 1);
            collect(1, 0);
            submit(1, 1);
            collect(1, 1);
        });
        require(seconds_since(start) >= std::chrono::duration<double>(kHold).count(),
                "a held cold response did not delay the prefill round");
        for (const ExpertHelperCudaView& view : views) {
            std::array<std::byte, kResultBytes> row{};
            CUDA_CHECK(cudaMemcpyAsync(row.data(), view.prefill_remote, row.size(),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            require(std::ranges::all_of(row, [](std::byte value) { return value == std::byte{0}; }),
                    "a prefill response of inactive routes was not a zero row");
        }
    }

    // Cancellation mid-wait.
    helpers.begin_round(1, 1, HelperRoundSplit::Whole);
    publish(rings[0], 0, 1);
    helpers.launch_cold_round();
    std::this_thread::sleep_for(kWait);
    start = Clock::now();
    helpers.cancel_and_drain();
    require(seconds_since(start) < 1.0, "a cancellation did not end the cold imports' wait");
    require(clean(hot) && clean(cold), "a cancellation mid-wait left a helper poisoned");
    clean_round(1, 1);

    // Hot seal mid-copy. The cold requests go first, so the held hot writer delays none of them.
    const auto columns = static_cast<std::uint32_t>(lanes * round_width);
    if (columns >= kExpertMailboxDmaTokens) {
        helpers.begin_round(lanes, round_width, HelperRoundSplit::Whole);
        publish(rings[1], 0, columns);
        start = Clock::now();
        expert_mailbox_cuda_publish_held(
            rings[0].mailbox, 0, nullptr, nullptr, nullptr, nullptr, rings[0].compact_count,
            columns, std::chrono::duration_cast<std::chrono::microseconds>(kWriterHold), stream);
        publish(rings[0], 1, columns);
        helpers.launch_cold_round();
        std::this_thread::sleep_for(kHold);
        helpers.cancel_and_drain();
        require(seconds_since(start) < 4.0, "a sealed hot slot waited for a deadline");
        require(clean(hot) && clean(cold), "a hot seal mid-copy left a helper poisoned");
        require(hot.import_wait(0) >= std::chrono::milliseconds{200},
                "a sealed hot slot did not wait for its held writer");
        clean_round(lanes, round_width);
    }

    switch (end) {
    case ExpertHelperTwoInstanceEnd::ColdLaunch:
        require(fails_injected(ExpertHelperRole::Cold, Fault::Launch, true),
                "a cold launch failure did not fail the round");
        require(clean(hot) && !clean(cold) && cold.round_poisoned(),
                "a cold launch failure did not poison the cold helper alone");
        break;
    case ExpertHelperTwoInstanceEnd::ColdDeadline: {
        start              = Clock::now();
        const bool failed  = withheld_cold_round_fails();
        const double taken = seconds_since(start);
        require(failed && clean(hot) && cold.round_poisoned() &&
                    failed_with(cold, ExpertWireSide::Hip, ExpertWireError::Deadline),
                "a cold-only deadline did not poison the cold helper alone");
        constexpr double kRequestWait = static_cast<double>(kExpertRequestWaitNs) * 1e-9;
        require(taken >= kRequestWait - 1.0 && taken < kRequestWait + 3.0,
                "a cold-only deadline did not end at its deadline");
        break;
    }
    case ExpertHelperTwoInstanceEnd::CrossAbort: {
        helpers.inject_round_fault(ExpertHelperRole::Hot, Fault::Join);
        start              = Clock::now();
        const bool failed  = withheld_cold_round_fails();
        const double taken = seconds_since(start);
        require(failed && hot.round_poisoned() && cold.round_poisoned() &&
                    failed_with(hot, ExpertWireSide::Host, ExpertWireError::Runtime) &&
                    failed_with(cold, ExpertWireSide::Host, ExpertWireError::OtherHelper),
                "a hot join fault did not abort the cold round");
        require(taken < 2.0, "a cross-abort did not end the cold waits before their deadline");
        break;
    }
    }
    const char* const poisoned =
        end == ExpertHelperTwoInstanceEnd::CrossAbort ? "hot expert helper" : "cold expert helper";
    bool refused = false;
    try {
        helpers.check_failure();
    } catch (const HipError& error) {
        refused = std::string_view(error.what()).starts_with(poisoned);
    }
    require(refused, "the set did not report the poisoned helper");
    refused = false;
    try {
        helpers.begin_round(1, 1, HelperRoundSplit::Whole);
    } catch (const HipError&) { refused = true; }
    require(refused && (end == ExpertHelperTwoInstanceEnd::CrossAbort || clean(hot)),
            "a round began on a set with a poisoned helper, or its refusal poisoned the hot one");
    std::cerr << "expert-helper two-instance rounds: clean, cancelled, cold start and hot launch "
                 "failures, held import, held prefill response, cancellation mid-wait, "
              << (columns >= kExpertMailboxDmaTokens
                      ? "hot seal mid-copy at " + std::to_string(columns) + " columns, "
                      : std::string("no hot seal (narrow rounds), "))
              << (end == ExpertHelperTwoInstanceEnd::ColdLaunch     ? "cold launch failure"
                  : end == ExpertHelperTwoInstanceEnd::ColdDeadline ? "cold-only deadline"
                                                                    : "hot join cross-abort")
              << "; both drained\n";
}

#endif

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

void validate_sampling(const LaneSampling& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("qwen3_8_flash_next Program: sampling parameters must be "
                                    "finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F || sampling.min_p < 0.0F ||
        sampling.min_p > 1.0F) {
        throw std::invalid_argument("qwen3_8_flash_next Program: top_p and min_p must be in "
                                    "[0, 1]");
    }
    if (sampling.suppressed_tokens.size() >
        static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("qwen3_8_flash_next Program: too many suppressed tokens");
    }
    for (const std::int32_t token : sampling.suppressed_tokens) {
        if (token < 0 || token >= kTokenDomain) {
            throw std::invalid_argument("qwen3_8_flash_next Program: a suppressed token is "
                                        "outside the token domain");
        }
    }
    if (sampling.typical_exclude < -1 || sampling.typical_exclude >= kTokenDomain) {
        throw std::invalid_argument("qwen3_8_flash_next Program: typical_exclude is outside the "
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
                                     return State(checked_lanes(table_, model, options),
                                                  options.context_tokens, pool_tokens(options),
                                                  options.kv_format,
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
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
      records_(options.expert_helper_pcis.empty() ? load_primary_expert_records(model, options)
                                                  : ExpertRecords{}),
      helpers_(
          !options.expert_helper_pcis.empty()
              ? timed_startup_phase("expert-helper-ctor",
                                    [&] {
                                        return std::make_unique<ExpertHelperSet>(
                                            expert_offload_model(model),
                                            ExpertHelperSetOptions{
                                                .pcis           = options.expert_helper_pcis,
                                                .roles          = options.expert_helper_roles,
                                                .instances      = options.expert_helper_instances,
                                                .lanes          = options.lanes,
                                                .round_width    = round_width(options),
                                                .prefill_tokens = helper_prefill_tokens(options),
                                                .pipeline       = options.helper_pipeline,
                                                .sides          = options.expert_sides,
                                                .residency      = options.expert_residency},
                                            device.stream);
                                    })
              : nullptr),
      residency_(helpers_ ? ExpertResidency(helpers_->hot(), extents_.flex_addresses())
                          : ExpertResidency(
                                records_.host(), primary_only_slot_plan(model, options, state_),
                                extents_.flex_addresses(), options.calib_counts, device.stream,
                                {.warm_primary_weight = flex_tail_weight(1)})),
#else
      records_(load_primary_expert_records(model, options)),
      residency_(records_.host(), primary_only_slot_plan(model, options, state_),
                 extents_.flex_addresses(), options.calib_counts, device.stream,
                 {.warm_primary_weight = flex_tail_weight(1)}),
#endif
      forward_(timed_startup_phase("forward-ctor",
                                   [&] {
                                       return Forward(model.view(), state_, feeder_, residency_,
                                                      forward_options(model, options),
                                                      device.stream, dflash_.get()
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                                                                         ,
                                                      helpers_.get()
#endif
                                       );
                                   })),
      stream_(device.stream), copy_stream_(device.copy_stream),
      mask_staging_(static_cast<std::size_t>(options.lanes) * State::kAllowedTokenWordStride *
                    sizeof(std::uint32_t)),
      speculative_options_(options.speculative), forced_adaptive_k_(options.forced_adaptive_k),
      expert_route_profile_path_(reserve_expert_route_profile(options.expert_route_profile_path)),
      speculation_log_(options.speculation_log_path.empty()
                           ? nullptr
                           : std::make_unique<SpeculationLog>(options.speculation_log_path)) {
    bool ngram_loaded = false;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        ExpertHelper& helper = helpers_->hot();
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
                return plan_helper_fixed_slots(model, options, *helpers_, free_bytes,
                                               extents_.flex_addresses().size());
            });
        if (!options.expert_cache_bytes && fixed.bytes() == 0) {
            throw StartupMemoryError(
                "Flash-Next helper: no fixed expert slot fits after CUDA Graph capture");
        }
        const bool adaptive = options.expert_residency == ExpertResidencyMode::Adaptive;
        // The record pass's read slots are every helper's upload source: place() registers them
        // with HIP, and the guard ends that registration (after joining the uploads) before the
        // slots are freed, including on unwinds.
        artifact::PinnedReadBuffers staging;
        const UploadRelease release_upload{*helpers_};
        timed_startup_phase("helper-place", [&] {
            helpers_->place(expert_offload_model(model), fixed, extents_.flex_addresses().size(),
                            staging.block(), staging.slots().size());
        });
        // The n-gram resident scan reads its own SSD while the record pass reads the artifact;
        // nothing else touches the table until construction ends. Declared after the guard, so an
        // unwind stops and joins the scan first.
        NgramScan scan;
        if (options.ngram_ram_capacity_bytes != 0) {
            const std::uint64_t pending_bytes =
                tail_store_bytes(model, helpers_->placement()) + (adaptive ? kMoeRamSlackBytes : 0);
            scan.start(table_, options.ngram_ram_capacity_bytes, pending_bytes);
        }
        records_ = timed_startup_phase("expert-record-pass", [&] {
            return load_helper_expert_records(model, options, device, *helpers_,
                                              extents_.flex_addresses(), tail_mapping_bytes,
                                              staging);
        });
        if (adaptive) {
            // The chunks are idle until populate_tiers below copies warm records out of them.
            helpers_->register_ram_pool(ram_chunks(records_),
                                        [this] { records_.release_on_teardown(); });
        }
        if (helpers_->size() == 2) {
            if (options.expert_helper_instances == ExpertHelperInstances::SharedDeviceTest) {
                if (adaptive) {
                    qualify_two_instance_readbacks(model, *helpers_, records_.checksums);
                }
                qualify_two_instance_rounds(*helpers_, options.lanes, round_width(options),
                                            options.expert_helper_two_instance_end, device.stream);
            }
            // Both banks are allocated and their uploads verified; rounds over two helpers do
            // not exist, so the start stops here.
            throw std::invalid_argument(helpers_->describe() +
                                        "; two-helper execution is not implemented");
        }
        if (options.ngram_ram_capacity_bytes != 0) {
            scan.finish(table_, options.ngram_ram_capacity_bytes);
            ngram_loaded = true;
        }
        const auto& placement                           = helpers_->placement();
        const std::vector<std::uint64_t> bank_addresses = helper.bank_addresses();
        const auto slack_slots = records_.slack
                                     ? ram_slack_slots(*records_.slack)
                                     : std::array<std::vector<ExpertSlot>, kMoeExpertClasses>{};
        residency_.populate_tiers(
            records_.store(), fixed, kExpertHelperCalibCounts, device.stream,
            ExpertTiers{.primary_slots       = placement.primary_slot,
                        .admit_eligibility   = placement.admission_mask,
                        .pinned_pools        = &records_.pinned_pools,
                        .mirror_domain       = placement.mirror_mask,
                        .warm_flex           = records_.warm_flex,
                        .helper              = &helper,
                        .warm_primary_weight = flex_tail_weight(options.lanes),
                        .bank_addresses      = bank_addresses,
                        .ram_slack           = {slack_slots[0], slack_slots[1]},
                        .local               = placement.local_eligibility});
        if (adaptive) {
            residency_.set_refill_copy_delay(options.expert_movement.reader_delay_us);
            auto movement_device =
                std::make_unique<ExpertMovementCudaHip>(ExpertMovementCudaHip::Resources{
                    .tables       = &residency_,
                    .helpers      = helpers_.get(),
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
        std::cerr << "expert-helper mirrors domain-F3=" << placement.mirror_count
                  << " warm=" << residency_.warm_mirrors() << " flex-F3=" << residency_.flex_slots()
                  << " tail-F3=" << residency_.admittable_f3_records() << '\n';
    }
#endif
    flex_demand_ =
        plan_flex_demand(residency_.admittable_f3_records(), residency_.admit_fixed_f3_slots(),
                         extents_.slots_per_extent(), extents_.extents(),
                         std::int64_t{extents_.extent_pages()} * ops::kQsaPageTokens);
    extents_.report_held(residency_);
    write_route_profile(true);
    if (options.ngram_ram_capacity_bytes != 0 && !ngram_loaded) {
        NgramScan scan;
        scan.start(table_, options.ngram_ram_capacity_bytes, 0);
        scan.finish(table_, options.ngram_ram_capacity_bytes);
    }
    // Every Program host region exists now, and the caller's were registered before the Program:
    // what is left must still cover the headroom.
    check_host_headroom("the Flash-Next Program's host regions", 0);
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
std::int32_t Program::verify_helper_mirrors() {
    if (!helpers_ || pending_batch_ || pending_speculative_) {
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
    static_cast<void>(helpers_->hot().settle_mirror_drain(MirrorReadback::Wait));
    std::vector<std::byte> copy(ops::kMoeF3RecordBytes);
    std::int32_t compared = 0;
    for (std::size_t code = 0; code < addresses.size(); ++code) {
        const std::uint64_t address = addresses[code] & ~std::uint64_t{1};
        const auto record           = static_cast<std::int32_t>(code);
        if (address == 0 || !moe_mirror_record(directory, record)) { continue; }
        if (!helpers_->hot().begin_mirror_readback(
                directory.slot(directory.slot_of(record)).address)) {
            throw std::logic_error("mirror comparison requires settled readback staging");
        }
        // NOLINTNEXTLINE(performance-no-int-to-ptr): the table holds tagged device addresses.
        CUDA_CHECK(cudaMemcpy(copy.data(), reinterpret_cast<const void*>(address), copy.size(),
                              cudaMemcpyDeviceToHost));
        if (std::memcmp(copy.data(), helpers_->hot().mirror_readback(MirrorReadback::Wait),
                        copy.size()) != 0) {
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
            moe_codec(directory.record_class(record)) == ops::MoeExpertCodec::F3G32) {
            tail_f3_lookups += lookups;
        }
    }
    // Only the F3 tail is in the local admission domain. Profile misses exclude prefill;
    // its per-codec lookup totals include P and H, so use the masked routed-set sum above.
    const auto tail_hits      = tail_f3_lookups - profile.codecs[1].misses;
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
        const auto bytes = directory.record_bytes(record);
        if (helpers_->hot().bank_record_checksum(record, bytes) != movement_->checksum(record)) {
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
    moe_write_bitsets(directory, want_local, want_eligible, want_mirror);
    if (local != want_local || eligible != want_eligible || mirror != want_mirror) {
        throw ExpertMoveError("expert residency: a device bitset differs from the directory");
    }
    const std::vector<std::uint64_t> bank = helpers_->hot().bank_table();
    for (std::size_t code = 0; code < entries; ++code) {
        const auto record = static_cast<std::int32_t>(code);
        // Pool slots [0, fixed) hold pinned P records; flex slots follow.
        const auto tag             = index_of(directory.record_class(record));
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
                          static_cast<std::uint64_t>(moe_codec(directory.record_class(record)))
                    : 0;
        // A flex-held record's expert entry names its flex slot, which it must own.
        const bool flex_owned =
            flex && owners[tag][static_cast<std::size_t>(slot_index[code])] == record;
        if (host[code] != moe_durable_host_entry(directory, record) || (flex && !flex_owned) ||
            (!flex && expert[code] != moe_durable_expert_entry(directory, record)) ||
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
    PinnedHostBuffer buffer(static_cast<std::size_t>(ops::kMoeNvfp4RecordBytes));
    // The registration takes the current device, which a drained helper round leaves unspecified.
    helpers_->hot().bind_device();
    const HipHostRegistration registration(buffer.data(), buffer.size());
    std::int32_t compared = 0;
    for (const std::int32_t record : records) {
        const ExpertSlotId id  = directory.slot_of(record);
        const ExpertSlot& slot = directory.slot(id);
        const auto bytes       = directory.class_bytes(id.record_class);
        std::span<const std::byte> data;
        if (id.location == ExpertLocation::Ram) {
            data = {slot.host, bytes};
        } else if (id.location == ExpertLocation::Primary) {
            // NOLINTNEXTLINE(performance-no-int-to-ptr): directory slots hold device addresses.
            CUDA_CHECK(cudaMemcpy(buffer.data(), reinterpret_cast<const void*>(slot.address), bytes,
                                  cudaMemcpyDeviceToHost));
            data = {static_cast<const std::byte*>(buffer.data()), bytes};
        } else {
            const auto copy = helpers_->hot().begin_bank_copy(ExpertHelper::BankCopy::ToHost,
                                                              slot.address, buffer.data(), bytes);
            while (!helpers_->hot().bank_copy_done(copy)) { std::this_thread::yield(); }
            data = {static_cast<const std::byte*>(buffer.data()), bytes};
            // The R9700's compute path reads the bank through its caches, which the DMA readback
            // bypasses: a reused slot's previous occupant must not be visible to a kernel.
            if (helpers_->hot().bank_record_checksum(record, bytes) !=
                movement_->checksum(record)) {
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
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // residency_'s pools die before movement_: no movement copy may still write into them.
    if (movement_) { movement_->synchronize(); }
#endif
    try {
        write_route_profile(true);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helpers_) { report_helper_routes(); }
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

std::optional<std::chrono::milliseconds> Program::service_expert_refill(bool allow) {
    if (pending_batch_ || pending_speculative_) {
        throw std::logic_error("expert refill requires a settled round");
    }
    // Each boundary consumes the demand state of the round that just ended, so a boundary that
    // ran no decode round (idle, prefill-only) never inherits an older round's misses. A settled
    // round's counted mirror lookups may rank a new mirror candidate.
    const Forward::RoundDemand demand = forward_.take_round_demand();
    if (demand.rows != 0) { residency_.note_decode_round(flex_tail_weight(demand.rows)); }
    // The refill select would otherwise queue behind the whole grid of a pending GDN replay fold,
    // and the next round's graph A, ordered after it, would lose its overlap with the fold.
    cudaStream_t priority                  = forward_.fork_priority_stream();
    ExpertResidency::RefillService service = ExpertResidency::RefillService::Idle;
    bool moving                            = false;
    try {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        // Movement commits come first: refill then selects against the committed residency.
        // Movement is not gated by `allow`: it needs only this settled boundary (§17.4).
        if (movement_) { moving = movement_->service(priority); }
#endif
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
}

void Program::write_route_profile(bool force) {
    if (expert_route_profile_path_.empty()) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - profile_written_ < std::chrono::minutes(5)) { return; }
    if (pending_batch_ || pending_speculative_) {
        throw std::logic_error("expert route profile requires a settled round");
    }
    ExpertRouteProfile profile = forward_.expert_route_profile();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (movement_) { profile.movement = movement_->take_telemetry(); }
    try {
#endif
        write_expert_route_profile(expert_route_profile_path_, route_profile_sequence_, profile,
                                   std::chrono::duration<double>(now - profile_started_).count());
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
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
        throw std::out_of_range("qwen3_8_flash_next Program: lane " + std::to_string(lane) +
                                " is not open");
    }
    return lanes_.at(static_cast<std::size_t>(lane));
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!state_.can_open(reserve_tokens)) { return std::nullopt; }
    // can_open bounds reserve_tokens by the lane capacity, which fits a page count.
    extents_.make_room(pages_for_tokens(static_cast<std::uint32_t>(reserve_tokens)), residency_);
    const std::optional<std::int32_t> lane = state_.open(reserve_tokens, stream_);
    if (!lane.has_value()) { return std::nullopt; }
    feeder_.reset(*lane);
    lanes_.at(static_cast<std::size_t>(*lane)) =
        LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
    initialize_speculative(*lane);
    return lane;
}

void Program::close_lane(Lane lane) {
    LaneControl& control = open_control(lane);
    // Drops the lane's in-flight n-gram prefetch, if any.
    feeder_.reset(lane);
    state_.close(lane, stream_);
    control = LaneControl{};
    extents_.give_back(residency_);
}

void Program::resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens) {
    static_cast<void>(open_control(lane));
    // State::resize keeps at most the pages of the new reservation and maps up to it. Extents are
    // taken back only for an extent it accepts; it throws for the others before any page moves.
    if (reserve_tokens >= 1 && reserve_tokens <= state_.lane_capacity() && frontier >= 0 &&
        frontier <= reserve_tokens && frontier <= state_.committed(lane)) {
        const std::uint32_t pages  = pages_for_tokens(static_cast<std::uint32_t>(reserve_tokens));
        const std::uint32_t mapped = state_.pages(lane).mapped_page_count();
        if (pages > mapped) { extents_.make_room(pages - mapped, residency_); }
    }
    state_.resize(lane, frontier, reserve_tokens, stream_);
    extents_.give_back(residency_);
}

void Program::reuse_lane(Lane lane, std::int64_t reserve_tokens,
                         std::span<const std::int32_t> prefix, const LaneSampling& sampling,
                         const void* image) {
    auto& control = open_control(lane);
    validate_sampling(sampling);
    if (prefix.empty() || prefix.size() > static_cast<std::size_t>(state_.committed(lane)) ||
        (image == nullptr && prefix.size() != static_cast<std::size_t>(state_.committed(lane)))) {
        throw std::logic_error("Flash-Next reuse requires an exact continuation image");
    }
    feeder_.restore_history(lane, prefix);
    resize_lane(lane, static_cast<std::int32_t>(prefix.size()), reserve_tokens);
    if (image != nullptr) { state_.unpack_continuation(lane, image, stream_); }
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
    initialize_speculative(lane);
}

void Program::restore_lane(Lane lane, std::span<const std::int32_t> prefix,
                           const LaneSampling& sampling, const void* image, RestorePhase phase,
                           const SpeculativeStats* cumulative_stats) {
    auto& control = open_control(lane);
    validate_sampling(sampling);
    if ((cumulative_stats != nullptr && phase != RestorePhase::Decoding) ||
        control.phase != LanePhase::Prompt || state_.committed(lane) != 0 || image == nullptr ||
        prefix.empty() || prefix.size() > static_cast<std::size_t>(state_.reserved_tokens(lane))) {
        throw std::logic_error("Flash-Next restore requires an empty lane and complete image");
    }
    feeder_.restore_history(lane, prefix);
    state_.unpack_continuation(lane, image, stream_);
    state_.advance(lane, static_cast<std::int32_t>(prefix.size()));
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase      = phase == RestorePhase::Prompt ? LanePhase::Prompt
                                                                      : LanePhase::Decoding,
                          .sampling   = sampling,
                          .mask_armed = false};
    initialize_speculative(lane, phase);
    if (cumulative_stats != nullptr) { control.speculative = *cumulative_stats; }
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    control.sampling = sampling;
}

void Program::set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                                 const qwen3_6::OutputSession* output) {
    LaneControl& control = open_control(lane);
    if (words.size() != static_cast<std::size_t>(kAllowedTokenWords)) {
        throw std::invalid_argument("qwen3_8_flash_next Program: an eligibility mask holds " +
                                    std::to_string(kAllowedTokenWords) + " words");
    }
    // Bits past the token domain in the last word are ignored by the sampler.
    constexpr std::uint32_t kLastWordBits =
        kTokenDomain % 32 == 0 ? ~0U : (1U << (kTokenDomain % 32)) - 1U;
    const bool any =
        std::any_of(words.begin(), words.end() - 1, [](std::uint32_t word) { return word != 0; }) ||
        (words.back() & kLastWordBits) != 0;
    if (!any) {
        throw std::invalid_argument("qwen3_8_flash_next Program: an eligibility mask must allow "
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
        throw std::logic_error("qwen3_8_flash_next Program: lane " + std::to_string(lane) +
                               " has completed its prompt");
    }
    if (remaining.empty() || static_cast<std::int64_t>(remaining.size()) >
                                 state_.reserved_tokens(lane) - state_.committed(lane)) {
        throw std::out_of_range("qwen3_8_flash_next Program: the remaining prompt is empty or "
                                "exceeds the lane's reservation");
    }
    if (dflash_) {
        const std::array lanes{lane};
        dflash_->flush(lanes);
    }
    // Settle the refill reservation without a host wait. An abandoned HIP readback owns only
    // its staging, so prefill can proceed without it.
    residency_.join_refill(stream_);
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
        throw std::logic_error("Flash-Next finalization requires a complete prompt frontier");
    }
    residency_.join_refill(stream_);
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
    if (pending_batch_) { throw std::logic_error("Flash-Next has an unresolved decode packet"); }
    const std::size_t rows   = lanes.size();
    const std::size_t ranked = rows * static_cast<std::size_t>(kTopLogprobs);
    if (next.size() != rows || (!next_logprob.empty() && next_logprob.size() != rows) ||
        top_ids.size() != top_logprobs.size() || (!top_ids.empty() && top_ids.size() != ranked)) {
        throw std::invalid_argument("qwen3_8_flash_next Program: decode output spans do not "
                                    "match the round's rows");
    }
    std::array<ops::SamplingConfig, kMaxLanes> configs{};
    if (rows > configs.size()) {
        throw std::invalid_argument("qwen3_8_flash_next Program: too many decode rows");
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (open_control(lanes[i]).phase != LanePhase::Decoding) {
            throw std::logic_error("qwen3_8_flash_next Program: lane " + std::to_string(lanes[i]) +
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
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (movement_) { movement_->note_round(last_round_.sides); }
#endif
    write_route_profile();
}

std::vector<float> Program::score(std::span<const std::int32_t> tokens) {
    if (tokens.size() < 2) { return {}; }
    const auto reserve             = static_cast<std::int64_t>(tokens.size() - 1);
    const std::optional<Lane> lane = open_lane(reserve, LaneSampling{});
    if (!lane.has_value()) {
        throw std::runtime_error("qwen3_8_flash_next Program: no lane or pages are free to score " +
                                 std::to_string(tokens.size()) +
                                 " tokens, or they exceed one lane's context");
    }
    try {
        residency_.join_refill(stream_);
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
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                            + (helpers_ ? helpers_->hot().memory().cuda_device_bytes : 0)
#endif
            ,
        .workspace_bytes = forward_.workspace_bytes() + (dflash_ ? dflash_->workspace_bytes() : 0),
        .window_bytes    = forward_.window_bytes(),
        .expert_cache_bytes = residency_.plan().bytes(),
        .flex_cache_bytes =
            static_cast<std::size_t>(residency_.flex_slots()) *
            static_cast<std::size_t>(ops::moe_expert_record_bytes(ops::MoeExpertCodec::F3G32)),
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        .helper =
            helpers_ ? std::optional<ExpertHelperMemory>(helpers_->hot().memory()) : std::nullopt,
#endif
    };
}

#include "runtime/speculative_program_impl.h"

} // namespace ninfer::targets::qwen3_8_flash_next
