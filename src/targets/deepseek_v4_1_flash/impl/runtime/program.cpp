#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include "targets/startup_options.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/expert_offload/expert_route_profile.h"
#include "runtime/speculation/chain_round.h"

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "targets/deepseek_v4_1_flash/impl/runtime/decode_round_timing.h"
#    include "targets/deepseek_v4_1_flash/impl/runtime/pair_expert_copy.h"
#    include "targets/deepseek_v4_1_flash/impl/runtime/primary_flex_copy.h"

#    include "core/hip_device.h"
#    include "runtime/expert_offload/expert_helper_placement.h"
#    include "runtime/expert_offload/expert_helper_set.h"
#    include "runtime/expert_offload/expert_model.h"
#    include "runtime/expert_offload/expert_movement.h"
#    include "runtime/expert_offload/expert_movement_cuda_hip.h"
#    include "runtime/expert_offload/expert_side_table.h"
#    include "runtime/expert_offload/round_geometry.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

// Input words per column: token id, position, lane.
constexpr std::int32_t kInputRows = 3;

// DSpark rounds: at most 5 drafts, so a speculative verify is at most 6 columns per lane.
constexpr std::int32_t kSpecMaxWidth = kDsparkBlock + 1;
// Free device memory below which the lazily captured graphs stop growing (GraphResidency). It keeps
// part of the startup reserve (ProgramOptions::device_reserve_bytes) for lazily loaded kernel
// modules and the runtime's own allocations.
constexpr std::size_t kGraphFreeFloorBytes = std::size_t{256} << 20;

[[nodiscard]] std::size_t free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

constexpr std::int32_t kCalibration = ops::kPLessProposalCalibrationTemperatureCount;
static_assert(kMaxLanes * kSpecMaxWidth <= kFeatureColumns && kMaxLanes <= ops::kDsparkMaxBatch);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// The helper's round width covers a DSpark verify round.
static_assert(kSpecMaxWidth <= runtime::expert_offload::kExpertRoundMaxWidth);
#endif

// Word offsets in the device block and pinned staging. Both blocks start with the ring
// positions for up to kFeatureColumns ordinary or speculative verify columns. Each following
// transfer group is packed for the graph's fixed (batch, width); storage is allocated once at
// the largest configured shape, and no other round uses it until the current one settles.
struct SpecLayout {
    constexpr SpecLayout(std::int32_t batch, std::int32_t width) noexcept
        : rows(static_cast<std::size_t>(batch)), columns(rows * static_cast<std::size_t>(width)),
          draft_columns(columns - rows) {}

    std::size_t rows;
    std::size_t columns;
    std::size_t draft_columns;
    // Device and host: accept inputs and outputs, then rollback inputs.
    static constexpr std::size_t extents = kFeatureColumns;
    std::size_t lengths                  = extents + rows;
    std::size_t anchors                  = lengths + rows;
    std::size_t licensed                 = anchors + rows;
    std::size_t counts                   = licensed + columns;
    std::size_t accepted                 = counts + rows;
    std::size_t calibration              = accepted + rows;
    std::size_t produced                 = calibration + kCalibration * draft_columns;
    std::size_t published                = produced + rows;
    std::size_t enabled                  = published + rows;
    std::size_t lanes                    = enabled + rows;
    // A logprob block, on the device after the targets and in the host staging after the
    // drafter's read-back, with one internal layout: the rows' report flags ([B]), then the
    // licensed slots' log probabilities ([B][W]) and their ranked alternatives' ids and log
    // probabilities ([B][W][kTopLogprobs] each), as ops::token_logprobs writes them.
    std::size_t logprob_block   = rows + columns * (1 + 2 * std::size_t{kTopLogprobs});
    std::size_t logprob_values  = rows;
    std::size_t logprob_top_ids = logprob_values + columns;
    std::size_t logprob_top     = logprob_top_ids + columns * std::size_t{kTopLogprobs};
    // Device only: the target argmax of each verify column.
    std::size_t targets         = lanes + rows;
    std::size_t device_logprobs = targets + columns;
    std::size_t device_end      = device_logprobs + logprob_block;
    // Host only: drafter inputs ([T, 4], [B, 2]), then drafts and confidence read back ([K, B]),
    // the logprob block and, with proposal telemetry, the drafted hops' selector laws ([B][K][16]).
    std::size_t draft_inputs  = lanes + rows;
    std::size_t draft_rows    = draft_inputs + 4 * kDsparkBlock * rows;
    std::size_t drafts        = draft_rows + 2 * rows;
    std::size_t confidence    = drafts + draft_columns;
    std::size_t host_logprobs = confidence + draft_columns;
    std::size_t proposal_q    = host_logprobs + logprob_block;
    std::size_t host_end      = proposal_q + std::size_t{ops::kDsparkCandidates} * draft_columns;
};

ProgramOptions validated(const ProgramOptions& options, const LoadedModel& model) {
    if (model.expert_records().expanded() &&
        (options.expert_helper_pcis.size() != kMaxExpertHelpers || options.expert_flex_mirrors ||
         options.expert_residency != runtime::expert_offload::ExpertResidencyMode::Static)) {
        throw std::invalid_argument(
            "DeepSeek " + std::string(model.expert_records().profile) +
            " expert profile requires two static helpers without flex mirrors");
    }
    if (options.lanes < 1 || options.lanes > kMaxLanes || options.prefill_chunk < 1 ||
        options.prefill_chunk > kMaxForwardTokens || options.head_columns < 1 ||
        options.head_columns > options.prefill_chunk || options.max_context < 1 ||
        options.max_context > kMaxContext || options.kv_capacity_pages < 1 ||
        static_cast<std::uint64_t>(options.kv_capacity_pages) <
            pages_for(static_cast<std::uint64_t>(options.max_context)) ||
        options.kv_capacity_pages > kMaxKvPages || options.max_verify_width < 1 ||
        options.max_verify_width > ops::kSparseMqaWindow ||
        std::int64_t{options.lanes} * options.max_verify_width > options.prefill_chunk) {
        throw std::invalid_argument(
            "DeepSeek program: lanes (1.." + std::to_string(kMaxLanes) + "), prefill chunk (1.." +
            std::to_string(kMaxForwardTokens) +
            ", at least lanes x verify width), head columns (1..prefill chunk), verify width (1.." +
            std::to_string(ops::kSparseMqaWindow) + "), max context (1.." +
            std::to_string(kMaxContext) + ") and a KV pool that holds max context in at most " +
            std::to_string(kMaxKvPages) + " pages are required");
    }
    if (options.expert_pair_budget && (options.expert_helper_pcis.size() != kMaxExpertHelpers ||
                                       options.expert_pair_budget->primary_bytes == 0 ||
                                       options.expert_pair_budget->hot_bytes == 0 ||
                                       options.expert_pair_budget->cold_bytes == 0)) {
        throw std::invalid_argument("DeepSeek program: fixed pair budgets require two helpers and "
                                    "three positive byte counts");
    }
    if (options.qualification_assignment && model.expert_records().profile != "decomp") {
        throw std::invalid_argument("DeepSeek program: a pinned qualification map requires decomp");
    }
    if (options.pair_placement != ExpertPairPlacementMode::RankedBand &&
        options.expert_helper_pcis.size() != kMaxExpertHelpers) {
        throw std::invalid_argument("DeepSeek program: pair placement requires two helpers");
    }
    if (stocks_ranked_mirrors(options.pair_placement) &&
        options.expert_residency == runtime::expert_offload::ExpertResidencyMode::Adaptive) {
        throw std::invalid_argument("DeepSeek program: ranked mirrors require static residency");
    }
    if (options.expert_flex_mirrors &&
        (options.expert_helper_pcis.empty() ||
         (options.expert_residency == runtime::expert_offload::ExpertResidencyMode::Adaptive &&
          options.expert_helper_pcis.size() != kMaxExpertHelpers))) {
        throw std::invalid_argument(
            "DeepSeek program: primary flex needs static helpers or an adaptive pair");
    }
    if (options.mirror_dispatch == MirrorDispatch::PartitionOnly &&
        options.expert_helper_pcis.size() == kMaxExpertHelpers) {
        throw std::invalid_argument("DeepSeek program: the helper pair's fused publication has "
                                    "no separate partition launch to price");
    }
    if (options.expert_flex_mirrors &&
        options.kv_capacity_pages < static_cast<std::int32_t>(kFlexExtentPages)) {
        throw std::invalid_argument("--expert-flex-mirrors requires at least 65536 KV tokens");
    }
    if (!options.expert_helper_pcis.empty()) {
        if (options.prefill_mode == PrefillMode::DecoderReplay &&
            options.expert_helper_pcis.size() != kMaxExpertHelpers) {
            throw std::invalid_argument(
                "DeepSeek program: decoder replay needs zero or two helpers");
        }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (options.max_verify_width > runtime::expert_offload::kExpertRoundMaxWidth) {
            throw std::invalid_argument(
                "DeepSeek program: with an expert helper the verify width is at most " +
                std::to_string(runtime::expert_offload::kExpertRoundMaxWidth));
        }
#else
        throw std::invalid_argument(
            "DeepSeek program: an expert helper requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
    }
    if (options.prefill_mode == PrefillMode::DecoderReplay &&
        options.prefill_chunk < kReplayTokens) {
        throw std::invalid_argument(
            "DeepSeek program: bounded-replay prefill needs a prefill chunk of at least " +
            std::to_string(kReplayTokens));
    }
    if (options.expert_residency == runtime::expert_offload::ExpertResidencyMode::Adaptive) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        options.expert_movement.validate();
#else
        throw std::invalid_argument(
            "DeepSeek program: adaptive residency requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
    }
    return options;
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
PciLinkPath primary_pair_path(const DeviceContext& device,
                              const ExpertHelperRoleAssignment& helpers) {
    std::array<char, 16> pci{};
    CUDA_CHECK(cudaDeviceGetPCIBusId(pci.data(), static_cast<int>(pci.size()), device.device));
    PciLinkPath primary = read_pci_link_path("/sys", normalize_helper_pci(pci.data()));
    constexpr std::int32_t kGen4Speed = 160;
    constexpr std::int32_t kLanes     = 8;
    const auto& root                  = primary.devices.back();
    if (root.max_speed_dgts < kGen4Speed || root.trained_width < kLanes ||
        primary.capacity() < kGen4Speed * kLanes || paths_share_uplink(primary, helpers.paths[0]) ||
        paths_share_uplink(primary, helpers.paths[1])) {
        throw std::invalid_argument(
            "DeepSeek two-helper placement needs an independent Gen4 x8 primary path: " +
            std::string(pci.data()));
    }
    return primary;
}
#endif

} // namespace

void Program::validate_sampling(const LaneSampling& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty) ||
        sampling.suppressed_tokens.size() >
            static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("DeepSeek program: invalid lane sampling");
    }
    for (const std::int32_t token : sampling.suppressed_tokens) {
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument(
                "DeepSeek program: suppressed token outside the vocabulary");
        }
    }
    if (sampling.typical_exclude < -1 || sampling.typical_exclude >= kVocab) {
        throw std::invalid_argument("DeepSeek program: typical exclusion outside the vocabulary");
    }
}

namespace {

void validate_tokens(std::span<const std::int32_t> tokens) {
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument("DeepSeek program: token id outside the vocabulary");
        }
    }
}

// BF16 bits to FP32 (exact).
float widen(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value              = 0.0F;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

} // namespace

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : model_(model), options_(validated(options, model)),
      helper_roles_(validate_expert_helper_option(
          options_.expert_helper_pcis, options_.expert_helper_roles, "deepseek-v4.1-flash")),
      device_(device), engram_segments_(static_cast<std::size_t>(options_.lanes)),
      token_counts_(static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(options_.lanes) *
                    sizeof(std::int32_t)),
      inputs_(
          (static_cast<std::size_t>(kInputRows) * static_cast<std::size_t>(options_.prefill_chunk) +
           static_cast<std::size_t>(options_.lanes) + 1) *
          sizeof(std::int32_t)),
      configs_(static_cast<std::size_t>(options_.prefill_chunk) *
               (sizeof(ops::SamplingConfig) + sizeof(std::int32_t))),
      sampled_(1), logits_(1),
      routes_(static_cast<std::size_t>(kLayers) * kRoutes *
              static_cast<std::size_t>(options_.prefill_chunk) * sizeof(std::int32_t)),
      lanes_(static_cast<std::size_t>(options_.lanes)), graph_residency_(kGraphFreeFloorBytes),
      spec_host_(1) {
    device_.bind_to_current_thread();
    verify_lanes_.reserve(lanes_.size());
    verify_tokens_.reserve(lanes_.size() *
                           static_cast<std::size_t>(std::max(options_.max_verify_width,
                                                             options_.dspark ? kSpecMaxWidth : 1)));
    feeder_ = std::make_unique<EngramFeeder>(options_.engram_tier, model.engram_binding(),
                                             model.checkpoint(), model.engram_hash(),
                                             options_.engram_ram_bytes, options_.prefill_chunk);
    state_  = std::make_unique<State>(
        options_.lanes, options_.kv_capacity_pages,
        static_cast<std::int32_t>(pages_for(static_cast<std::uint64_t>(options_.max_context))),
        options_.expert_flex_mirrors);
    if (options_.dspark && !model.view().dspark) {
        throw std::invalid_argument(
            "DeepSeek program: DSpark needs the artifact's dspark/ companion");
    }
    const FeatureCapture capture = options_.dspark ? FeatureCapture::Dspark : FeatureCapture::None;
    // The head and sampler cover the widest of a prefill head call, a verify of every lane and a
    // DSpark round of every lane.
    const std::int32_t head_columns =
        std::max({options_.head_columns, options_.lanes * options_.max_verify_width,
                  options_.dspark ? options_.lanes * kSpecMaxWidth : 1});
    if (head_columns > options_.prefill_chunk) {
        throw std::invalid_argument(
            "DeepSeek program: the prefill chunk must hold a DSpark round of every lane");
    }
    // Every committed verify column's features must reach the rings.
    if (options_.dspark && options_.lanes * options_.max_verify_width > ops::kSparseMqaWindow) {
        throw std::invalid_argument(
            "DeepSeek program: with DSpark a verify covers at most 128 columns");
    }
    const std::size_t accept_bytes =
        options_.dspark ? ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              kVocab, 1, kDsparkBlock, 1, options_.lanes)
                        : 0;
    const std::uint64_t dspark_bytes = options_.dspark
                                           ? ExpertPlacement::dspark_bytes(model.expert_records()) +
                                                 Dspark::device_bytes(options_.lanes) + accept_bytes
                                           : 0;

    namespace eo             = runtime::expert_offload;
    const bool adaptive      = options_.expert_residency == eo::ExpertResidencyMode::Adaptive;
    const bool flex          = options_.expert_flex_mirrors;
    route_profile_directory_ = eo::reserve_expert_route_profile(options_.expert_route_profile);
    const bool counted       = adaptive || flex || !route_profile_directory_.empty();
    const auto& last_layer   = model.expert_records().active.back();
    const auto active_records =
        static_cast<std::int32_t>(last_layer.records.size()) + last_layer.active_offset;
    if (counted) {
        route_counts_ =
            DeviceBuffer(static_cast<std::size_t>(active_records) * sizeof(std::int64_t));
        CUDA_CHECK(cudaMemset(route_counts_.p, 0, route_counts_.bytes));
    }
    const auto placement_counts  = model.expert_counts();
    eo::ExpertHelperSet* helpers = nullptr;
    std::optional<PairExpertPlacementModel> pair_model;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (!options_.expert_helper_pcis.empty()) {
        // The widest round: a verify of max_verify_width or a DSpark round of kSpecMaxWidth.
        const std::int32_t round_width =
            std::max(options_.max_verify_width, options_.dspark ? kSpecMaxWidth : 1);
        const auto model_view = expert_offload_model(placement_counts, &model.expert_records());
        if (helper_roles_) {
            pair_model = PairExpertPlacementModel::for_links(
                primary_pair_path(device_, *helper_roles_), *helper_roles_);
        }
        const eo::ExpertSideTable sides;
        helpers_ = std::make_unique<eo::ExpertHelperSet>(
            model_view,
            eo::ExpertHelperSetOptions{.pcis        = options_.expert_helper_pcis,
                                       .roles       = helper_roles_,
                                       .lanes       = options_.lanes,
                                       .round_width = round_width,
                                       .prefill_tokens =
                                           static_cast<std::uint32_t>(options_.prefill_chunk),
                                       .pipeline                = eo::HelperPipeline::Disabled,
                                       .sides                   = sides,
                                       .residency               = options_.expert_residency,
                                       .partial_magnitude_limit = kPartialMagnitudeLimit},
            device_.stream);
        helpers = helpers_.get();
        if (flex || (adaptive && pair_model)) {
            constexpr std::size_t alignment = 4096;
            std::size_t largest             = 0;
            for (const auto pair : kExpertClassPairs) {
                largest =
                    std::max(largest, static_cast<std::size_t>(ops::iq_expert_record_bytes(pair)));
            }
            helpers_->prepare_iq_readback((largest + alignment - 1) / alignment * alignment);
        }
    }
#endif

    // Measured after the helper's construction, which allocates its 5090 panels.
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    using Workspace      = Forward::ExpertWorkspace;
    const auto mixed     = model.expert_records().mixed_layers.has_value();
    const auto workspace = mixed        ? Workspace::MixedPair
                           : pair_model ? Workspace::Pair
                           : flex       ? Workspace::PrimaryMirrors
                                        : Workspace::Fixed;
    // Each expert address slice starts on a 16-byte boundary, including the companion.
    std::size_t table_slots = options_.dspark ? kDsparkStages * kDsparkExperts : 0;
    bool native_records     = false;
    for (std::size_t layer = 0; layer < model.expert_records().active.size(); ++layer) {
        const auto width = model.expert_records().active[layer].records.size();
        table_slots += (width + 1) / 2 * 2;
        for (std::size_t row = 0; !native_records && row < width; ++row) {
            native_records = model.expert_records().native_record(layer, row);
        }
    }
    const std::uint64_t other =
        Forward::workspace_bytes(model.view(), *state_, options_.prefill_chunk, head_columns,
                                 capture, workspace, options_.prefill_mode,
                                 options_.measure_prefill_phases && helpers != nullptr) +
        dspark_bytes + options_.device_reserve_bytes + table_slots * sizeof(std::uint64_t) +
        sizeof(ExpertOwnership::Masks) + (native_records ? sizeof(ExpertOwnership::Masks) : 0) +
        (counted && model.expert_records().expanded() ? (kLayers + 1) * sizeof(std::int32_t) : 0) +
        (pair_model ? kMaxExpertHelpers * sizeof(ExpertOwnership::Masks) : 0) +
        (pair_model || flex ? sizeof(ExpertOwnership::Eligibility) : 0) +
        (mixed ? ExpertPlacement::kMixedMetadataBytes : 0);
    const std::uint64_t budget = free_bytes > other ? free_bytes - other : 0;
    // Without DSpark the placement must not read the companion's records.
    ExpertRecordFiles records = model.expert_records();
    if (!options_.dspark) { records.dspark.reset(); }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_model) {
        experts_ = std::make_unique<ExpertPlacement>(
            records,
            ExpertHelperStartup{.primary_budget_bytes = budget,
                                .pair_model           = *pair_model,
                                .mode                 = options_.pair_placement,
                                .helper_margin_bytes  = options_.helper_margin_bytes,
                                .fixed_budget         = options_.expert_pair_budget,
                                .pinned               = options_.qualification_assignment
                                                            ? &*options_.qualification_assignment
                                                            : nullptr},
            device, options_.expert_residency, helpers, placement_counts, 0,
            flex ? state_.get() : nullptr);
    } else if (helpers != nullptr) {
        const auto& helper = helpers->hot();
        // With adaptive residency the RAM pool's registration takes helper VRAM, and a smaller
        // bank leaves a larger tail to register, so the bank and its registration reserve are a
        // fixed point; the reserve only grows, by a fraction of the bank it takes.
        std::size_t registration = 0;
        std::optional<ExpertPlacementPlan> plan;
        for (int iteration = 0; iteration < 32 && !plan; ++iteration) {
            const std::uint64_t helper_budget =
                usable_bank_bytes(flex ? helper.bank_budget_after_upload_registration()
                                       : helper.bank_budget(registration),
                                  options_.helper_margin_bytes);
            ExpertPlacementPlan candidate =
                plan_helper_expert_placement(placement_counts, budget, helper_budget);
            // One registration per nonempty allocation (ExpertPlacement::ram_chunks).
            const std::size_t needed =
                adaptive ? helper.registration_bytes(
                               static_cast<std::size_t>(candidate.host_bytes +
                                                        ExpertPlacement::slack_bytes()),
                               candidate.host_bytes != 0 ? 2 : 1)
                         : 0;
            if (needed <= registration) {
                plan = std::move(candidate);
            } else {
                registration = needed;
            }
        }
        if (!plan) {
            throw std::runtime_error("DeepSeek program: the expert helper cannot reserve the RAM "
                                     "pool's registration beside its bank");
        }
        // A helper without records would fail every round; the option asks for a split.
        if (plan->helper_bytes == 0) {
            throw std::runtime_error("DeepSeek program: the expert placement gives the helper no "
                                     "records");
        }
        experts_ = std::make_unique<ExpertPlacement>(
            records, *plan, device, options_.expert_residency, helpers_.get(), placement_counts,
            registration, flex ? state_.get() : nullptr);
    }
    if (experts_ && experts_->primary_mirrors()) {
        flex_copy_ = std::make_unique<PrimaryFlexCopy>(*experts_, *helpers_, device_);
    }
#endif
    if (!experts_) {
        experts_ = std::make_unique<ExpertPlacement>(
            records, plan_expert_placement(placement_counts, budget), device,
            options_.expert_residency);
    }
    const Tensor route_counts = !counted ? Tensor()
                                : model.expert_records().expanded()
                                    ? Tensor(route_counts_.p, DType::I64, {active_records})
                                    : Tensor(route_counts_.p, DType::I64, {kExperts, kLayers});
    forward_ = std::make_unique<Forward>(model.view(), *experts_, *state_, options_.prefill_chunk,
                                         head_columns, capture, options_.prefill_mode, helpers,
                                         route_counts, options_.mirror_dispatch,
                                         options_.measure_prefill_phases);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (adaptive && pair_model) {
        pair_copy_ = std::make_unique<PairExpertCopy>(
            *experts_, *helpers_, device_, placement_counts,
            options_.expert_movement.half_life_lookups,
            static_cast<std::uint64_t>(options_.expert_movement.epoch_rounds));
        forward_->set_round_stamps(pair_copy_->device_stamps());
    }
    if (helpers != nullptr) {
        const std::int32_t max_columns =
            options_.lanes *
            std::max(options_.max_verify_width, options_.dspark ? kSpecMaxWidth : 1);
        round_timing_ = DecodeRoundTiming::from_environment(device_, max_columns, helpers->size());
        if (round_timing_) {
            // The adaptive pair samples its balance from the same per-bank stamp slots.
            if (pair_copy_) {
                throw std::invalid_argument(
                    "DeepSeek round timing is unavailable with adaptive pair residency");
            }
            forward_->set_round_stamps(round_timing_->device_stamps());
        }
    }
    if (adaptive && !pair_copy_) {
        if (helpers_) {
            // The pool is idle: no round or residency copy has run.
            helpers_->register_ram_pool(experts_->ram_chunks(),
                                        [this] { experts_->release_on_teardown(); });
        }
        auto movement_device =
            std::make_unique<eo::ExpertMovementCudaHip>(eo::ExpertMovementCudaHip::Resources{
                .tables       = experts_.get(),
                .helpers      = helpers_.get(),
                .route_counts = route_counts,
                .poison_freed = options_.expert_movement.poison_freed});
        movement_ = std::make_unique<eo::ExpertMovement>(
            options_.expert_movement, placement_counts,
            eo::ExpertMovement::Resources{.directory     = experts_->directory(),
                                          .device        = std::move(movement_device),
                                          .checksums     = experts_->take_checksums(),
                                          .record_epochs = true});
    }
#endif
    if (options_.dspark) {
        const SpecLayout capacity(options_.lanes, kSpecMaxWidth);
        dspark_           = std::make_unique<Dspark>(model.view(), *experts_, options_.lanes);
        spec_device_      = DeviceBuffer(capacity.device_end * sizeof(std::int32_t));
        accept_workspace_ = DeviceBuffer(std::max<std::size_t>(accept_bytes, 256));
        spec_host_        = PinnedHostBuffer(capacity.host_end * sizeof(std::int32_t));
        const std::size_t mask_bytes =
            static_cast<std::size_t>(kAllowedTokenWords) * capacity.columns * sizeof(std::uint32_t);
        spec_masks_     = DeviceBuffer(mask_bytes);
        spec_mask_host_ = std::make_unique<PinnedHostBuffer>(mask_bytes);
    }
    sampled_ = PinnedHostBuffer(forward_->sampled_layout().bytes);
    logits_  = PinnedHostBuffer(static_cast<std::size_t>(kVocab) *
                                static_cast<std::size_t>(head_columns) * sizeof(std::uint16_t));

    mask_exchange_ = std::make_unique<MaskExchange>(static_cast<std::size_t>(options_.lanes),
                                                    static_cast<std::size_t>(kAllowedTokenWords),
                                                    device_.host_stream);
    decode_graphs_.resize(static_cast<std::size_t>(options_.lanes));
    grammar_graphs_.resize(static_cast<std::size_t>(options_.lanes));
    if (options_.execution == DecodeExecution::Graph) {
        // Capture reads no input contents: every shape is fixed by the batch, so lane 0 at
        // position 0 stands in for the batch's inputs, and the commit and sampling read only
        // their device lists and configurations.
        for (std::int32_t b = 1; b <= options_.lanes; ++b) {
            const auto prepare_width = [this, b](std::vector<Graph>& graphs,
                                                 const std::function<void()>& enqueue) {
                static_cast<void>(
                    prepare(graph_version(graphs[static_cast<std::size_t>(b - 1)]), enqueue));
            };
            prepare_width(decode_graphs_, [this, b] {
                const auto engram = enqueue_engram(b, device_.stream);
                forward_->layers(b, 0, 0, WindowWrite::Append, device_.stream, engram);
                forward_->commit(b, forward_->buffers().iota_columns, b, device_.stream);
                project_features(b, forward_->buffers().positions.slice(0, 0, b));
                forward_->head(0, b, device_.stream);
                forward_->sample(0, b, ops::kSamplePurposeDecode, device_.stream);
            });
            // The grammar graph forks the mask exchange; capture needs only its fixed addresses.
            prepare_width(grammar_graphs_,
                          [this, b] { enqueue_grammar_decode(b, device_.stream); });
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    }
    route_profile_started_ = std::chrono::steady_clock::now();
    write_route_profile(true);
}

cudaGraph_t Program::plain_decode_graph(std::int32_t columns) const {
    if (columns < 1 || columns > options_.lanes) {
        throw std::invalid_argument("DeepSeek decode graph: invalid column count");
    }
    // The variant the next decode of this width would launch (with or without active mirrors).
    const auto& definition =
        decode_graphs_[static_cast<std::size_t>(columns - 1)]
                      [static_cast<std::size_t>(experts_->has_active_mirrors())]
                          .definition;
    if (!definition.ready()) { throw std::logic_error("DeepSeek decode graph: not captured"); }
    return definition.inspection_handle();
}

std::int32_t Program::kv_capacity_pages() const noexcept { return options_.kv_capacity_pages; }

std::int32_t Program::kv_free_pages() const noexcept { return state_->free_pages(); }

bool Program::can_admit(std::int64_t reserve_tokens) const noexcept {
    if (reserve_tokens < 1 || reserve_tokens > options_.max_context) { return false; }
    const bool lane_free =
        std::any_of(lanes_.begin(), lanes_.end(), [](const LaneControl& l) { return !l.open; });
    return lane_free && pages_for(static_cast<std::uint64_t>(reserve_tokens)) <=
                            static_cast<std::uint64_t>(state_->free_pages());
}

bool Program::reserve_pages(Lane lane, std::int64_t positions) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (flex_copy_ && state_->pages_to_reserve(lane, positions) > 0) {
        experts_->primary_mirrors()->pause_for_prefill(*flex_copy_);
        return state_->reserve(lane, positions, device_.stream, [this](std::size_t extent) {
            experts_->primary_mirrors()->reclaim_through(extent, *flex_copy_);
        });
    }
#endif
    return state_->reserve(lane, positions, device_.stream, {});
}

void Program::lend_flex_extents() {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (!flex_copy_) { return; }
    bool ordered = false;
    state_->lend_flex([this, &ordered](std::size_t extent) {
        // Refill writes on the copy stream after its tier transfers and all prior KV work on
        // the compute stream. No forward can read pages of a withheld extent.
        if (!ordered) {
            device_.order_copy_after_compute();
            ordered = true;
        }
        experts_->primary_mirrors()->lend(extent);
    });
#endif
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!can_admit(reserve_tokens)) { return std::nullopt; }
    const auto it =
        std::find_if(lanes_.begin(), lanes_.end(), [](const LaneControl& l) { return !l.open; });
    const auto lane = static_cast<Lane>(it - lanes_.begin());
    require_no_pending_verify();
    if (!reserve_pages(lane, reserve_tokens)) { return std::nullopt; }
    reset_token_counts(lane);
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    *it = LaneControl{.open                      = true,
                      .position                  = 0,
                      .reserved                  = reserve_tokens,
                      .sampling                  = sampling,
                      .history                   = {},
                      .checkpoint                = std::nullopt,
                      .checkpoint_history        = {},
                      .replay_pending            = false,
                      .prefill_revocable         = false,
                      .staged_checkpoint_history = std::nullopt};
    return lane;
}

void Program::close_lane(Lane lane) {
    require_no_pending_verify();
    static_cast<void>(open_control(lane));
    state_->release(lane, device_.stream);
    lend_flex_extents();
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    lanes_[static_cast<std::size_t>(lane)] = LaneControl{};
}

void Program::reset_token_counts(Lane lane) {
    CUDA_CHECK(cudaMemsetAsync(
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::ptrdiff_t>(lane) * kVocab, 0,
        static_cast<std::size_t>(kVocab) * sizeof(std::int32_t), device_.stream));
}

void Program::retain_lane(Lane lane) {
    require_no_pending_verify();
    LaneControl& l = live_control(lane);
    // The table upload is staged before trim returns, and any later use of the freed pages is
    // ordered behind it on the same stream, so nothing waits here.
    state_->trim(lane, l.position, device_.stream);
    lend_flex_extents();
    l.reserved = l.position;
}

std::optional<std::int64_t> Program::resume_position(const LaneControl& l,
                                                     SlotImage image) noexcept {
    if (!l.open) { return std::nullopt; }
    return image == SlotImage::Live ? std::optional<std::int64_t>(l.position) : l.checkpoint;
}

bool Program::can_reopen(Lane lane, SlotImage image, std::int64_t reserve_tokens) const noexcept {
    if (lane < 0 || lane >= options_.lanes) { return false; }
    const LaneControl& l                       = lanes_[static_cast<std::size_t>(lane)];
    const std::optional<std::int64_t> frontier = resume_position(l, image);
    if (!frontier || *frontier < 1 || reserve_tokens < *frontier + minimum_held_append() ||
        reserve_tokens > options_.max_context ||
        (image == SlotImage::Live && (l.replay_pending || l.prefill_revocable))) {
        return false;
    }
    // A rewound lane first returns the pages past its reservation, so only the shortfall counts.
    const std::int64_t added = state_->pages_to_reserve(lane, reserve_tokens);
    return added >= 0 && added <= state_->free_pages();
}

bool Program::reopen_lane(Lane lane, SlotImage image, std::int64_t reserve_tokens,
                          const LaneSampling& sampling) {
    require_no_pending_verify();
    validate_sampling(sampling);
    LaneControl& l = image == SlotImage::Live ? live_control(lane) : open_control(lane);
    const std::optional<std::int64_t> frontier = resume_position(l, image);
    if (!frontier || *frontier < 1 || reserve_tokens < *frontier + minimum_held_append() ||
        reserve_tokens > options_.max_context) {
        throw std::invalid_argument(
            "DeepSeek program: a continuation must reserve room past its resume position");
    }
    if (!can_reopen(lane, image, reserve_tokens)) { return false; }
    // Every copy, table upload and the penalty-count reset precede the lane's next forward on
    // the device stream.
    cudaStream_t s = device_.stream;
    if (image == SlotImage::Checkpoint) {
        state_->copy_slot(SlotImage::Live, lane, SlotImage::Checkpoint, lane, SlotParts::All, s);
        if (dspark_) { dspark_->copy_rings(SlotImage::Live, lane, SlotImage::Checkpoint, lane, s); }
        l.position          = *frontier;
        l.history           = l.checkpoint_history;
        l.replay_pending    = false;
        l.prefill_revocable = false;
        l.staged_checkpoint_history.reset();
    }
    // A rewind drops the pages of the abandoned positions beyond the new reservation.
    state_->trim(lane, reserve_tokens, s);
    if (!reserve_pages(lane, reserve_tokens)) {
        throw std::logic_error("DeepSeek program: a checked continuation lost its pages");
    }
    lend_flex_extents();
    reset_token_counts(lane);
    l.reserved = reserve_tokens;
    l.sampling = sampling;
    return true;
}

std::optional<Lane> Program::fork_lane(Lane source, SlotImage image, std::int64_t reserve_tokens,
                                       const LaneSampling& sampling) {
    require_no_pending_verify();
    const LaneControl& from =
        image == SlotImage::Live ? live_control(source) : open_control(source);
    std::int64_t frontier = from.position;
    if (image == SlotImage::Checkpoint) {
        if (!from.checkpoint) {
            throw std::invalid_argument("DeepSeek program: the fork source has no turn checkpoint");
        }
        frontier = *from.checkpoint;
    }
    if (reserve_tokens < frontier + minimum_held_append() ||
        reserve_tokens > options_.max_context) {
        throw std::invalid_argument(
            "DeepSeek program: a continuation must reserve room past its position");
    }
    const std::optional<Lane> lane = open_lane(reserve_tokens, sampling);
    if (!lane) { return std::nullopt; }
    cudaStream_t s = device_.stream;
    try {
        state_->copy_pages(*lane, source, frontier, s);
        state_->copy_slot(SlotImage::Live, *lane, image, source, SlotParts::All, s);
        if (dspark_) { dspark_->copy_rings(SlotImage::Live, *lane, image, source, s); }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } catch (...) {
        close_lane(*lane);
        throw;
    }
    LaneControl& to = lanes_[static_cast<std::size_t>(*lane)];
    to.position     = frontier;
    to.history      = image == SlotImage::Live ? from.history : from.checkpoint_history;
    return lane;
}

std::optional<std::int64_t> Program::checkpoint(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).checkpoint;
}

void Program::checkpoint_position(Lane lane) {
    require_no_pending_verify();
    LaneControl& l = live_control(lane);
    if (l.position < 1) {
        throw std::invalid_argument("DeepSeek program: a lane at position 0 has no checkpoint");
    }
    // Later forwards on the device stream follow the copies, so nothing waits here.
    cudaStream_t s = device_.stream;
    state_->copy_slot(SlotImage::Checkpoint, lane, SlotImage::Live, lane, SlotParts::All, s);
    if (dspark_) { dspark_->copy_rings(SlotImage::Checkpoint, lane, SlotImage::Live, lane, s); }
    l.checkpoint         = l.position;
    l.checkpoint_history = l.history;
}

void Program::retain_at_checkpoint(Lane lane) {
    require_no_pending_verify();
    LaneControl& l = open_control(lane);
    if (!l.checkpoint) {
        throw std::invalid_argument("DeepSeek program: the lane has no turn checkpoint");
    }
    cudaStream_t s = device_.stream;
    state_->copy_slot(SlotImage::Live, lane, SlotImage::Checkpoint, lane, SlotParts::All, s);
    if (dspark_) { dspark_->copy_rings(SlotImage::Live, lane, SlotImage::Checkpoint, lane, s); }
    l.prefill_revocable = false;
    l.staged_checkpoint_history.reset();
    // The checkpoint is a complete state, so a rewind ends any bounded replay in progress.
    l.position       = *l.checkpoint;
    l.history        = l.checkpoint_history;
    l.replay_pending = false;
    state_->trim(lane, l.position, s);
    lend_flex_extents();
    l.reserved = l.position;
}

std::size_t Program::lane_image_bytes() const noexcept {
    return State::lane_slot_bytes() + (dspark_ ? Dspark::lane_ring_bytes() : 0);
}

Program::ImageControl Program::save_lane_image(Lane lane, SlotImage image, void* host,
                                               cudaStream_t stream) const {
    if (lane < 0 || lane >= options_.lanes || !lanes_[static_cast<std::size_t>(lane)].open) {
        throw std::invalid_argument("DeepSeek program: a lane image of a closed lane");
    }
    const LaneControl& l = lanes_[static_cast<std::size_t>(lane)];
    if (image == SlotImage::Live) { require_live_state(l); }
    const std::optional<std::int64_t> position = resume_position(l, image);
    if (!position) {
        throw std::invalid_argument("DeepSeek program: the lane has no turn checkpoint");
    }
    auto* out = static_cast<std::byte*>(host);
    state_->save_slot(image, lane, out, stream);
    if (dspark_) { dspark_->save_rings(image, lane, out + State::lane_slot_bytes(), stream); }
    return ImageControl{.position = *position,
                        .history  = image == SlotImage::Live ? l.history : l.checkpoint_history};
}

void Program::load_lane_image(Lane lane, const void* host, const ImageControl& control) {
    require_no_pending_verify();
    LaneControl& l = open_control(lane);
    const auto held_history =
        static_cast<std::size_t>(std::min<std::int64_t>(control.position, kEngramMaxNgram - 1));
    if (control.position < 1 || control.history.size() != held_history ||
        control.position + minimum_held_append() > l.reserved) {
        throw std::invalid_argument(
            "DeepSeek program: a lane image outside the lane's reservation or history");
    }
    cudaStream_t s = device_.stream;
    const auto* in = static_cast<const std::byte*>(host);
    state_->load_slot(SlotImage::Live, lane, in, s);
    if (dspark_) { dspark_->load_rings(SlotImage::Live, lane, in + State::lane_slot_bytes(), s); }
    CUDA_CHECK(cudaStreamSynchronize(s));
    l.prefill_revocable = false;
    l.staged_checkpoint_history.reset();
    // The image replaces the whole live state, ending any bounded replay in progress.
    l.position       = control.position;
    l.history        = control.history;
    l.replay_pending = false;
}

PagedKVAllocation& Program::kv_pages(Lane lane) {
    static_cast<void>(open_control(lane));
    return state_->pages(lane);
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    validate_sampling(sampling);
    open_control(lane).sampling = sampling;
}

std::int64_t Program::position(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).position;
}

std::int64_t Program::reserved(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).reserved;
}

void Program::require_no_pending_verify() const {
    if (verify_width_ != 0) {
        throw std::logic_error("DeepSeek program: a verify awaits commit_verify()");
    }
}

Program::LaneControl& Program::open_control(Lane lane) {
    if (lane < 0 || lane >= options_.lanes || !lanes_[static_cast<std::size_t>(lane)].open) {
        throw std::invalid_argument("DeepSeek program: the lane is not open");
    }
    return lanes_[static_cast<std::size_t>(lane)];
}

void Program::require_live_state(const LaneControl& l) {
    if (l.prefill_revocable) {
        throw std::logic_error("DeepSeek program: prefill completion is still revocable");
    }
    if (l.replay_pending) {
        throw std::logic_error("DeepSeek program: the lane is mid bounded-replay append; its live "
                               "state lags its position until the append's next prefill step");
    }
}

Program::LaneControl& Program::live_control(Lane lane) {
    LaneControl& l = open_control(lane);
    require_live_state(l);
    return l;
}

ops::SamplingConfig Program::sampling_config(Lane lane) const {
    const LaneSampling& s = lanes_[static_cast<std::size_t>(lane)].sampling;
    ops::SamplingConfig config{};
    config.temperature       = s.temperature;
    config.top_k             = s.top_k;
    config.top_p             = s.top_p;
    config.min_p             = s.min_p;
    config.presence_penalty  = s.presence_penalty;
    config.frequency_penalty = s.frequency_penalty;
    config.p_less            = s.p_less ? 1 : 0;
    config.seed              = s.seed;
    config.token_counts =
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::ptrdiff_t>(lane) * kVocab;
    config.suppressed_token_count = static_cast<std::int32_t>(s.suppressed_tokens.size());
    for (std::size_t i = 0; i < s.suppressed_tokens.size(); ++i) {
        config.suppressed_tokens[i] = s.suppressed_tokens[i];
    }
    config.typical_exclude = s.typical_exclude;
    return config;
}

void Program::upload_columns(std::span<const EngramFeeder::Segment> segments, std::int32_t t) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_) { pair_copy_->pause(PairResidency::Pause::Decode); }
#endif
    // Every caller has settled the previous forward, including the Engram branch.
    feeder_->prepare(segments, t);
    upload_inputs(t);
}

void Program::upload_inputs(std::int32_t t) {
    const auto max_tokens  = static_cast<std::size_t>(forward_->max_tokens());
    const auto column_size = static_cast<std::size_t>(t) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpy2DAsync(forward_->buffers().inputs.data, max_tokens * sizeof(std::int32_t),
                                 inputs_.data(), column_size, column_size, kInputRows,
                                 cudaMemcpyHostToDevice, device_.stream));
}

EngramFeeder::Ready Program::enqueue_engram(std::int32_t t, cudaStream_t s) {
    return feeder_->enqueue(forward_->buffers().engram_rows, t, s);
}

bool Program::upload_sampling(std::span<const Lane> rows, std::span<const std::uint8_t> masked) {
    ForwardBuffers& b = forward_->buffers();
    auto* configs     = static_cast<ops::SamplingConfig*>(configs_.data());
    auto* enabled     = reinterpret_cast<std::int32_t*>(configs + rows.size());
    bool any          = false;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        configs[i] = sampling_config(rows[i]);
        if (!masked.empty() && masked[i] != 0) {
            configs[i].allowed_token_words = mask_exchange_->device_row(i);
        }
        const bool report = lanes_[static_cast<std::size_t>(rows[i])].sampling.top_logprobs;
        enabled[i]        = report ? 1 : 0;
        any               = any || report;
    }
    CUDA_CHECK(cudaMemcpyAsync(b.sampling_configs.data, configs,
                               rows.size() * sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                               device_.stream));
    if (any) {
        CUDA_CHECK(cudaMemcpyAsync(b.logprob_rows.data, enabled, rows.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device_.stream));
    }
    return any;
}

void Program::read_sampled(std::span<const Lane> rows, bool logprobs, std::span<SampledToken> out) {
    const auto count             = static_cast<std::int32_t>(rows.size());
    const ForwardBuffers& b      = forward_->buffers();
    const SampledLayout& layout  = forward_->sampled_layout();
    const std::size_t copy_bytes = logprobs ? layout.bytes : count * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(sampled_.data(), b.sampled.data, copy_bytes, cudaMemcpyDeviceToHost,
                               device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    feeder_->check_failure();
    const auto* base   = static_cast<const std::byte*>(sampled_.data());
    const auto* tokens = reinterpret_cast<const std::int32_t*>(base);
    const auto* lp     = reinterpret_cast<const float*>(base + layout.logprob);
    const auto* ids    = reinterpret_cast<const std::int32_t*>(base + layout.top_ids);
    const auto* top    = reinterpret_cast<const float*>(base + layout.top_logprobs);
    for (std::int32_t j = 0; j < count; ++j) {
        SampledToken& token = out[static_cast<std::size_t>(j)];
        token               = SampledToken{};
        token.token         = tokens[j];
        if (logprobs) {
            token.logprob = lp[j];
            for (std::int32_t k = 0; k < kTopLogprobs; ++k) {
                const auto at = static_cast<std::size_t>(j) * kTopLogprobs + k;
                token.top_ids.at(static_cast<std::size_t>(k))      = ids[at];
                token.top_logprobs.at(static_cast<std::size_t>(k)) = top[at];
            }
        }
    }
}

Program::GraphVersion& Program::graph_version(Graph& graph) const noexcept {
    return graph[static_cast<std::size_t>(experts_->has_active_mirrors())];
}

GraphShape Program::begin_shape(GraphFamily family, std::int32_t batch, std::int32_t width) {
    const GraphShape shape{.family   = family,
                           .batch    = batch,
                           .width    = width,
                           .mirrored = experts_->has_active_mirrors()};
    ShapeGraphs& graphs = shape_graphs_[shape];
    if (options_.execution == DecodeExecution::Eager || graphs.eager) { return shape; }
    if (graph_residency_.use(shape)) {
        if (std::exchange(graphs.evicted, false)) { ++graph_activity_.recaptures; }
        evict(graph_residency_.begin_build(&shape, free_device_bytes()));
    }
    return shape;
}

void Program::finish_shape(const GraphShape& shape) {
    if (graph_residency_.building()) {
        evict(graph_residency_.finish_build(&shape, free_device_bytes()));
    }
}

DecodeExecution Program::prepare(GraphVersion& version, const std::function<void()>& enqueue,
                                 const GraphShape* shape) {
    if (options_.execution == DecodeExecution::Eager ||
        (shape != nullptr && shape_graphs_.at(*shape).eager)) {
        return DecodeExecution::Eager;
    }
    if (version.executable.ready()) { return DecodeExecution::Graph; }
    if (shape == nullptr) { evict(graph_residency_.begin_build(nullptr, free_device_bytes())); }
    ++graph_activity_.preparations;
    version.definition.capture(device_.stream, enqueue);
    if (!instantiate(version, shape)) {
        // The shape's draft has settled if its forward is the graph that did not fit.
        ShapeGraphs& graphs = shape_graphs_.at(*shape);
        graphs              = ShapeGraphs{};
        graphs.eager        = true;
        graph_residency_.forget(*shape);
        std::clog << "DeepSeek CUDA graph allocation failed with no other shape to evict; B="
                  << shape->batch << " W=" << shape->width << " runs without graphs\n";
        return DecodeExecution::Eager;
    }
    if (shape == nullptr) { evict(graph_residency_.finish_build(nullptr, free_device_bytes())); }
    return DecodeExecution::Graph;
}

void Program::launch(GraphVersion& version, DecodeExecution execution,
                     const std::function<void()>& enqueue) {
    if (execution == DecodeExecution::Eager) {
        enqueue();
        return;
    }
    version.executable.launch(device_.stream);
}

bool Program::instantiate(GraphVersion& version, const GraphShape* shape) {
    for (;;) {
        try {
            version.executable.instantiate(version.definition);
            version.executable.upload(device_.stream);
            return true;
        } catch (const CudaGraphError& error) {
            version.executable.reset();
            // The failed call's status is not sticky, but it stays the runtime's last error,
            // which a later launch check would otherwise report.
            static_cast<void>(cudaGetLastError());
            if (error.status() != cudaErrorMemoryAllocation) { throw; }
            const auto victim = graph_residency_.evict_oldest(shape);
            if (!victim) {
                if (shape == nullptr) { throw; }
                return false;
            }
            evict(victim);
            std::clog << "DeepSeek CUDA graph allocation failed; retrying after eviction\n";
        }
    }
}

void Program::evict(const std::optional<GraphShape>& shape) noexcept {
    if (!shape) { return; }
    ShapeGraphs& graphs = shape_graphs_.find(*shape)->second;
    graphs              = ShapeGraphs{};
    graphs.evicted      = true;
    if (graph_activity_.evictions++ == 0) {
        std::fprintf(stderr,
                     "DeepSeek graph cache is full with %zu shapes kept; new shapes replace the "
                     "least recently used\n",
                     graph_residency_.resident());
    }
}

bool Program::bind_masks(const RoundMasks* masks, std::size_t rows) {
    if (masks == nullptr) { return false; }
    if (masks->masked.size() != rows) {
        throw std::invalid_argument("DeepSeek program: one mask flag per sampled row");
    }
    if (std::none_of(masks->masked.begin(), masks->masked.end(),
                     [](std::uint8_t flag) { return flag != 0; })) {
        return false;
    }
    mask_exchange_->bind(masks->masked, masks->fill);
    return true;
}

namespace {

// An exceptional enqueue can exit before joining the host branches. Keep their staging and
// the mask callback's borrowed referents alive until both branches have drained.
class RoundDrain {
public:
    RoundDrain(cudaStream_t compute, EngramFeeder* engram, MaskExchange* masks = nullptr) noexcept
        : compute_(compute), engram_(engram), masks_(masks),
          exceptions_(std::uncaught_exceptions()) {}

    RoundDrain(const RoundDrain&)            = delete;
    RoundDrain& operator=(const RoundDrain&) = delete;

    ~RoundDrain() {
        if (std::uncaught_exceptions() <= exceptions_) { return; }
        if (engram_ != nullptr) { engram_->drain(compute_); }
        if (masks_ != nullptr) { masks_->drain(compute_); }
        if (engram_ == nullptr && masks_ == nullptr) {
            // No host branch fenced the compute stream. Keep the causal exception intact.
            static_cast<void>(cudaStreamSynchronize(compute_));
        }
    }

private:
    cudaStream_t compute_;
    EngramFeeder* engram_;
    MaskExchange* masks_;
    int exceptions_;
};

} // namespace

void Program::advance(LaneControl& control, std::span<const std::int32_t> tokens) {
    control.position += static_cast<std::int64_t>(tokens.size());
    control.history.insert(control.history.end(), tokens.begin(), tokens.end());
    constexpr auto kHistory = static_cast<std::size_t>(kEngramMaxNgram - 1);
    if (control.history.size() > kHistory) {
        control.history.erase(control.history.begin(),
                              control.history.end() - static_cast<std::ptrdiff_t>(kHistory));
    }
}

void Program::copy_route_ids(std::int32_t columns, std::span<std::int32_t> out) {
    if (columns <= 0 || columns > forward_->max_tokens() ||
        out.size() != std::size_t{kLayers} * kRoutes * static_cast<std::size_t>(columns)) {
        throw std::invalid_argument("DeepSeek program: invalid router ID copy extent");
    }
    // Layer L's IDs lie at element L * route_stride() of the route buffer.
    const std::size_t width =
        std::size_t{kRoutes} * static_cast<std::size_t>(columns) * sizeof(std::int32_t);
    CUDA_CHECK(
        cudaMemcpy2DAsync(out.data(), width, forward_->buffers().route_ids.data,
                          static_cast<std::size_t>(forward_->route_stride()) * sizeof(std::int32_t),
                          width, kLayers, cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
}

void Program::emit_routes(std::int64_t first, std::int32_t t, const RouteSink& sink) {
    const std::span ids(static_cast<std::int32_t*>(routes_.data()),
                        std::size_t{kLayers} * kRoutes * static_cast<std::size_t>(t));
    copy_route_ids(t, ids);
    sink(first, t, ids);
}

void Program::emit_logits(std::int64_t first, std::int32_t count, const LogitsSink& sink) {
    CUDA_CHECK(cudaMemcpyAsync(logits_.data(), forward_->buffers().logits.data,
                               static_cast<std::size_t>(kVocab) * count * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    const auto* bits = static_cast<const std::uint16_t*>(logits_.data());
    std::vector<float> row(static_cast<std::size_t>(kVocab));
    for (std::int32_t j = 0; j < count; ++j) {
        const std::uint16_t* column = bits + static_cast<std::size_t>(j) * kVocab;
        std::transform(column, column + kVocab, row.begin(), widen);
        sink(first + j, row);
    }
}

std::vector<ExpertHelperFaultStats> Program::expert_helper_faults() const {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) { return helpers_->data_faults(); }
#endif
    return {};
}

bool Program::helper_data_faulted() const noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    return helpers_ && helpers_->data_faulted();
#else
    return false;
#endif
}

EngramStats Program::engram_stats() const noexcept {
    auto stats = feeder_->metrics();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) { stats.round_helper_join = helper_joins_.snapshot(); }
#endif
    return stats;
}

void Program::run_round(std::int32_t rows, std::int32_t width, DecodeExecution execution,
                        const std::function<void()>& forward) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        if (flex_copy_) { experts_->primary_mirrors()->check_failure(); }
        helpers_->check_failure();
        try {
            namespace eo = runtime::expert_offload;
            // Eager submission can stall behind an already enqueued Cold acquire. A primary
            // graph needs only one launch, so its pre-layer work can overlap the Cold launch.
            using ColdLaunch = eo::ExpertHelperSet::ColdLaunch;
            const bool eager = execution == DecodeExecution::Eager;
            helpers_->begin_round(rows, width, eo::HelperRoundSplit::Whole,
                                  eager ? ColdLaunch::BeforePrimary : ColdLaunch::AfterPrimary);
            const bool measure     = round_timing_ && round_timing_->begin();
            const bool pair_sample = pair_copy_ && pair_copy_->sample_round();
            forward();
            if (pair_sample) { pair_copy_->enqueue_timing_readback(); }
            if (measure) {
                round_timing_->enqueue_readback(*forward_, rows * width, device_.stream);
            }
            if (!eager) { helpers_->launch_cold_round(); }
            std::chrono::nanoseconds join_elapsed{};
            helpers_->finish_round(&join_elapsed);
            helper_joins_.observe(join_elapsed);
            if (pair_copy_) { pair_copy_->note_round({.rows = rows, .width = width}, pair_sample); }
            if (measure) {
                round_timing_->settle(eo::RoundShape{.rows = rows, .width = width}, *helpers_,
                                      *experts_);
            }
        } catch (...) {
            helpers_->cancel_and_drain();
            throw;
        }
        return;
    }
#endif
    static_cast<void>(rows);
    static_cast<void>(width);
    static_cast<void>(execution);
    forward();
}

void Program::pause_prefill_copies() {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_) { pair_copy_->pause(PairResidency::Pause::Prefill); }
    if (flex_copy_) { experts_->primary_mirrors()->pause_for_prefill(*flex_copy_); }
#endif
}

void Program::run_prefill_round(LayerSpan span, const std::function<void()>& forward) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        const auto counts = experts_->prefill_request_counts(span);
        if (!options_.measure_prefill_phases ||
            std::ranges::none_of(counts, [](auto count) { return count != 0; })) {
            helpers_->run_prefill_round(counts, forward);
            return;
        }
        using Clock = std::chrono::steady_clock;
        Clock::time_point enqueued;
        helpers_->run_prefill_round(counts, [&] {
            forward();
            forward_->copy_prefill_waits(device_.stream);
            enqueued = Clock::now();
        });
        prefill_timings_.helper_settle_seconds +=
            std::chrono::duration<double>(Clock::now() - enqueued).count();
        prefill_timings_.helper_wait_seconds += forward_->prefill_wait_seconds(span);
        return;
    }
#endif
    static_cast<void>(span);
    forward();
}

void Program::prefill_forward(Lane lane, std::span<const std::int32_t> tokens,
                              std::span<const std::int32_t> next, const Append& append,
                              bool last_logits, SampledToken* sample,
                              TurnCheckpoint turn_checkpoint, const RoundMasks* masks) {
    pause_prefill_copies();
    LaneControl& l        = lanes_[static_cast<std::size_t>(lane)];
    const auto t          = static_cast<std::int32_t>(tokens.size());
    cudaStream_t s        = device_.stream;
    const std::int64_t p0 = l.position;
    const auto start      = static_cast<std::int32_t>(p0);
    const bool masked     = sample != nullptr && bind_masks(masks, 1);
    // A sampling sub-chunk completes a prompt of P positions and, under TurnCheckpoint::Capture,
    // takes the lane's turn checkpoint at P - 1. A one-token prompt has no earlier position to
    // resume at.
    const bool checkpoint =
        sample != nullptr && turn_checkpoint == TurnCheckpoint::Capture && p0 + t >= 2;
    const RoundDrain drain(s, nullptr, masked ? mask_exchange_.get() : nullptr);
    const EngramFeeder::Ready rows_ready = stage_inputs(lane, tokens);
    std::vector<std::int32_t> checkpoint_history;
    if (checkpoint) { checkpoint_history = begin_turn_checkpoint(lane, tokens); }
    ForwardBuffers& b = forward_->buffers();

    using Clock        = std::chrono::steady_clock;
    const auto started = options_.measure_prefill_phases ? Clock::now() : Clock::time_point{};
    // The mask of the sampled token is built while the sub-chunk's forward runs; the helper's
    // round joins only the compute stream, so the host branch keeps running past it.
    cudaEvent_t masks_ready = masked ? mask_exchange_->enqueue(s, 1) : nullptr;
    run_prefill_round(LayerSpan::All, [&] {
        forward_->layers(t, lane, start, WindowWrite::Stage, s, rows_ready);
        forward_->commit(t, b.commit_columns, 1, s);
        read_engram_ahead(tokens, next);
    });
    {
        const std::int32_t first = Forward::feature_first(t);
        project_features(t, b.positions.slice(0, first, t - first));
    }
    if (checkpoint) {
        commit_checkpoint_column(lane, t);
        if (!l.checkpoint) { copy_turn_checkpoint_rings(lane); }
    }

    if (append.routes != nullptr) { emit_routes(p0, t, *append.routes); }
    if (append.logits != nullptr && (append.all_logits || last_logits)) {
        const std::int32_t first = append.all_logits ? 0 : t - 1;
        for (std::int32_t c = first; c < t; c += options_.head_columns) {
            const std::int32_t count = std::min(options_.head_columns, t - c);
            forward_->head(c, count, s);
            last_head_columns_ = count;
            emit_logits(p0 + c, count, *append.logits);
        }
    }
    if (sample != nullptr) { sample_prefill(lane, t - 1, masked, masks_ready, *sample); }
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (options_.measure_prefill_phases) {
        prefill_timings_.full_forward_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
    }
    settle_prefill_rows();
    advance(l, tokens);
    if (checkpoint) { l.staged_checkpoint_history = std::move(checkpoint_history); }
}

EngramFeeder::Ready Program::stage_inputs(Lane lane, std::span<const std::int32_t> tokens) {
    const LaneControl& l = lanes_[static_cast<std::size_t>(lane)];
    const auto t         = static_cast<std::int32_t>(tokens.size());
    const auto start     = static_cast<std::int32_t>(l.position);
    auto* words          = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < t; ++i) {
        words[i]                         = tokens[static_cast<std::size_t>(i)];
        words[t + i]                     = start + i;
        words[std::ptrdiff_t{2} * t + i] = lane;
    }
    const EngramFeeder::Ready rows_ready = feeder_->enqueue_prefill(
        {l.history, tokens}, forward_->buffers().engram_rows, device_.stream);
    upload_inputs(t);
    // The commit column is the last one: the frontier the sub-chunk leaves. The second entry, the
    // column before, is a turn checkpoint's compressor commit (commit_checkpoint_column).
    std::int32_t* commit = words + std::ptrdiff_t{kInputRows} * t;
    commit[0]            = t - 1;
    commit[1]            = t - 2;
    CUDA_CHECK(cudaMemcpyAsync(forward_->buffers().commit_columns.data, commit,
                               (t >= 2 ? 2 : 1) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device_.stream));
    return rows_ready;
}

void Program::read_engram_ahead(std::span<const std::int32_t> tokens,
                                std::span<const std::int32_t> next) {
    // The hash reads this many tokens before `next`; a shorter sub-chunk alone cannot supply them.
    constexpr std::size_t kHistory = kEngramMaxNgram - 1;
    if (!next.empty() && tokens.size() >= kHistory) { feeder_->read_ahead({tokens, next}); }
}

void Program::settle_prefill_rows() {
    const std::chrono::duration<double> host = feeder_->settle_prefill();
    if (options_.measure_prefill_phases) { prefill_timings_.host_engram_seconds += host.count(); }
}

std::vector<std::int32_t> Program::begin_turn_checkpoint(Lane lane,
                                                         std::span<const std::int32_t> tokens) {
    // The checkpoint's pending pairs are those of P - 1. Before the sub-chunk they are the
    // lane's, which a one-column sub-chunk keeps; a longer one commits its column t - 2
    // (commit_checkpoint_column).
    const LaneControl& l = lanes_[static_cast<std::size_t>(lane)];
    if (l.checkpoint) {
        state_->stage_pending(lane, device_.stream);
    } else {
        // The unused image can be prepared on the normal prefill stream before acceptance.
        state_->copy_slot(SlotImage::Checkpoint, lane, SlotImage::Live, lane, SlotParts::Pending,
                          device_.stream);
    }
    std::vector<std::int32_t> history = l.history;
    history.insert(history.end(), tokens.begin(), tokens.end() - 1);
    constexpr auto kHistory = static_cast<std::size_t>(kEngramMaxNgram - 1);
    if (history.size() > kHistory) {
        history.erase(history.begin(), history.end() - static_cast<std::ptrdiff_t>(kHistory));
    }
    return history;
}

void Program::commit_checkpoint_column(Lane lane, std::int32_t tokens) {
    if (tokens < 2) { return; }
    const auto destination = lanes_[static_cast<std::size_t>(lane)].checkpoint
                                 ? Forward::PendingDestination::StagedCheckpoint
                                 : Forward::PendingDestination::Checkpoint;
    forward_->commit(tokens, forward_->buffers().commit_columns.slice(0, 1, 1), 1, device_.stream,
                     destination);
}

void Program::copy_turn_checkpoint_rings(Lane lane) {
    // The rings at P serve P - 1: a later append at P - 1 reads window rows [P - 128, P - 2], all
    // still present (after a decoder bounded replay, the decoder rings hold exactly the tail's
    // rows [P - 128, P - 1]), and rewrites slot P - 1 before any read of it; the DSpark rings hold
    // the same rows. Compressed rows and index keys need nothing: the pool is append-only and rows
    // at positions P - 1 and later stay invisible until rewritten.
    cudaStream_t s = device_.stream;
    state_->copy_slot(SlotImage::Checkpoint, lane, SlotImage::Live, lane, SlotParts::Rings, s);
    if (dspark_) { dspark_->copy_rings(SlotImage::Checkpoint, lane, SlotImage::Live, lane, s); }
}

double Program::accept_prefill(Lane lane) {
    LaneControl& l = open_control(lane);
    if (!l.prefill_revocable) {
        throw std::logic_error("DeepSeek program: no prefill completion to accept");
    }
    double settlement_seconds = 0.0;
    if (l.staged_checkpoint_history) {
        if (l.checkpoint) {
            // The caller has checked cancellation; the old image is no longer a rewind target.
            using Clock        = std::chrono::steady_clock;
            const auto started = Clock::now();
            cudaStream_t s     = device_.stream;
            const RoundDrain drain(s, nullptr);
            copy_turn_checkpoint_rings(lane);
            state_->promote_pending(lane, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            settlement_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        }
        l.checkpoint         = l.position - 1;
        l.checkpoint_history = std::move(*l.staged_checkpoint_history);
        l.staged_checkpoint_history.reset();
    }
    l.prefill_revocable = false;
    return settlement_seconds;
}

void Program::sample_prefill(Lane lane, std::int32_t column, bool masked, cudaEvent_t masks_ready,
                             SampledToken& out) {
    cudaStream_t s = device_.stream;
    forward_->head(column, 1, s);
    last_head_columns_              = 1;
    const Lane rows[]               = {lane};
    const std::uint8_t row_masked[] = {static_cast<std::uint8_t>(masked ? 1 : 0)};
    const bool report               = upload_sampling(rows, row_masked);
    if (masks_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(s, masks_ready, 0)); }
    forward_->sample(column, 1, ops::kSamplePurposePrefill, s);
    if (report) { forward_->logprobs(1, s); }
    read_sampled(rows, report, std::span(&out, 1));
}

void Program::replay_encoder_forward(Lane lane, std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> next, const ReplayKeep& keep,
                                     TurnCheckpoint turn_checkpoint) {
    LaneControl& l   = lanes_[static_cast<std::size_t>(lane)];
    const auto t     = static_cast<std::int32_t>(tokens.size());
    cudaStream_t s   = device_.stream;
    const auto start = static_cast<std::int32_t>(l.position);
    const RoundDrain drain(s, nullptr);
    const EngramFeeder::Ready rows_ready = stage_inputs(lane, tokens);
    // Every ratio-2 compressor lies in the encoder, so the encoder sub-chunk carries the
    // checkpoint's pending pairs; its rings follow the decoder tail (prefill_step).
    std::optional<std::vector<std::int32_t>> checkpoint_history;
    if (turn_checkpoint == TurnCheckpoint::Capture) {
        checkpoint_history = begin_turn_checkpoint(lane, tokens);
    }
    ForwardBuffers& b  = forward_->buffers();
    using Clock        = std::chrono::steady_clock;
    const auto started = options_.measure_prefill_phases ? Clock::now() : Clock::time_point{};
    run_prefill_round(LayerSpan::Encoder, [&] {
        forward_->encoder_layers(t, lane, start, keep, s, rows_ready);
        forward_->commit(t, b.commit_columns, 1, s);
        if (checkpoint_history) { commit_checkpoint_column(lane, t); }
        read_engram_ahead(tokens, next);
    });
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (options_.measure_prefill_phases) {
        prefill_timings_.encoder_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
    }
    settle_prefill_rows();
    advance(l, tokens);
    if (checkpoint_history) { l.staged_checkpoint_history = std::move(checkpoint_history); }
}

void Program::replay_decoder_forward(Lane lane, SampledToken* sample, const RoundMasks* masks) {
    const LaneControl& l     = lanes_[static_cast<std::size_t>(lane)];
    constexpr std::int32_t t = kReplayTokens;
    cudaStream_t s           = device_.stream;
    using Clock              = std::chrono::steady_clock;
    const auto started       = options_.measure_prefill_phases ? Clock::now() : Clock::time_point{};
    const auto start         = static_cast<std::int32_t>(l.position - t);
    const bool masked        = sample != nullptr && bind_masks(masks, 1);
    // Positions and lanes of the tail; its token ids and Engram rows are not read (the decoder
    // has no embedding or Engram layer), so the id row is zero.
    auto* words = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < t; ++i) {
        words[i]                         = 0;
        words[t + i]                     = start + i;
        words[std::ptrdiff_t{2} * t + i] = lane;
    }
    ForwardBuffers& b      = forward_->buffers();
    const auto max_tokens  = static_cast<std::size_t>(forward_->max_tokens());
    const auto column_size = static_cast<std::size_t>(t) * sizeof(std::int32_t);
    const RoundDrain drain(s, nullptr, masked ? mask_exchange_.get() : nullptr);
    CUDA_CHECK(cudaMemcpy2DAsync(b.inputs.data, max_tokens * sizeof(std::int32_t), words,
                                 column_size, column_size, kInputRows, cudaMemcpyHostToDevice, s));
    cudaEvent_t masks_ready = masked ? mask_exchange_->enqueue(s, 1) : nullptr;
    run_prefill_round(LayerSpan::Decoder, [&] { forward_->decoder_layers(t, lane, start, s); });
    // A system frontier is a complete continuation even though it has no sample.
    project_features(
        t, b.positions.slice(0, Forward::feature_first(t), t - Forward::feature_first(t)));
    if (l.staged_checkpoint_history && !l.checkpoint) { copy_turn_checkpoint_rings(lane); }
    if (sample != nullptr) { sample_prefill(lane, t - 1, masked, masks_ready, *sample); }
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (options_.measure_prefill_phases) {
        prefill_timings_.tail_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
    }
}

PrefillStep Program::prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                  TurnCheckpoint turn_checkpoint, const RoundMasks* masks,
                                  std::optional<std::int32_t> boundary,
                                  PrefillCompletion completion) {
    require_no_pending_verify();
    LaneControl& l = open_control(lane);
    if (l.prefill_revocable) {
        throw std::logic_error("DeepSeek program: previous prefill completion is still revocable");
    }
    if (remaining.empty()) {
        throw std::invalid_argument("DeepSeek program: prefill_step without prompt tokens");
    }
    if (boundary && (*boundary < 1 || static_cast<std::size_t>(*boundary) > remaining.size())) {
        throw std::invalid_argument(
            "DeepSeek program: a prefill boundary lies within the remaining prompt tokens");
    }
    constexpr auto kTail       = static_cast<std::size_t>(kReplayTokens);
    constexpr auto kSuperChunk = static_cast<std::size_t>(kSuperChunkTokens);
    // The append this step belongs to ends at the boundary or at the prompt's end.
    const std::size_t end = boundary ? static_cast<std::size_t>(*boundary) : remaining.size();
    // Bounded replay takes a first append longer than one window (a shorter one sees no position
    // before the tail, so its full forward is the replay) and an append of at least one window to
    // a lane that already holds positions; the decoder tail is the append's last 128 tokens. A
    // shorter append to a held lane runs the full forward as an ordinary continuation: the lane's
    // decoder rings, written by its decode rounds or by the decoder tail of its last append, are
    // valid for it, whereas replaying it would need the encoder outputs of held positions, which
    // the lane does not keep. A lane mid-replay continues its append, whose earlier steps left at
    // least the whole tail to the completing one.
    const bool replay = options_.prefill_mode == PrefillMode::DecoderReplay &&
                        (l.replay_pending || end > kTail || (l.position > 0 && end == kTail));
    if (l.replay_pending && end < kTail) {
        throw std::logic_error("DeepSeek program: the completing step of a bounded-replay append "
                               "must hold its 128-token decoder tail");
    }
    std::size_t n = std::min(end, kSuperChunk);
    if (replay && end > kSuperChunk && end - kSuperChunk < kTail) {
        // Leave the whole decoder tail to the completing step.
        n = end - kTail;
    }
    if (static_cast<std::int64_t>(n) > l.reserved - l.position) {
        throw std::invalid_argument("DeepSeek program: the prompt exceeds the lane's reservation");
    }
    validate_tokens(remaining.first(n));
    const TurnCheckpoint completing =
        turn_checkpoint == TurnCheckpoint::KeepExisting && !l.checkpoint ? TurnCheckpoint::Capture
                                                                         : turn_checkpoint;
    if (options_.measure_prefill_phases) { prefill_timings_ = {}; }
    PrefillStep step;
    step.consumed    = static_cast<std::int32_t>(n);
    step.complete    = n == remaining.size();
    const auto chunk = static_cast<std::size_t>(options_.prefill_chunk);
    // The sub-chunk after the one that ends at `last` within this step; empty after its last one.
    // Rows are never read ahead past the step, where a decode round may use the feeder.
    const auto following = [&](std::size_t last) {
        return remaining.subspan(last, std::min(chunk, n - last));
    };
    // The sub-chunks' own guards join the compute stream only; this one also ends a read-ahead.
    const RoundDrain drain(device_.stream, feeder_.get());
    if (!replay) {
        for (std::size_t first = 0; first < n; first += chunk) {
            const std::size_t count = std::min(chunk, n - first);
            const bool last         = first + count == n;
            prefill_forward(lane, remaining.subspan(first, count), following(first + count),
                            Append{}, false, last && step.complete ? &step.next : nullptr,
                            completing, masks);
        }
    } else {
        // The append completes with this step when it reaches the boundary or the prompt's end.
        const bool append_complete = n == end;
        // Step-relative first position of the decoder tail; n (nothing kept) when the step leaves
        // the append incomplete, whose completing step then holds the whole tail.
        const std::size_t tail = append_complete ? n - kTail : n;
        // Pending until the decoder tail completes, so a failure part-way leaves no lane that a
        // decode could read.
        pause_prefill_copies();
        l.replay_pending = true;
        for (std::size_t first = 0; first < n; first += chunk) {
            const std::size_t count = std::min(chunk, n - first);
            ReplayKeep keep;
            if (first + count > tail) {
                const std::size_t from = std::max(tail, first);
                keep = ReplayKeep{.column = static_cast<std::int32_t>(from - first),
                                  .slot   = static_cast<std::int32_t>(from - tail),
                                  .count  = static_cast<std::int32_t>(first + count - from)};
            }
            const bool last = first + count == n;
            replay_encoder_forward(lane, remaining.subspan(first, count), following(first + count),
                                   keep, last && step.complete ? completing : TurnCheckpoint::Skip);
        }
        if (append_complete) {
            // A step that ends at the boundary completes the replay there without sampling.
            replay_decoder_forward(lane, step.complete ? &step.next : nullptr, masks);
            l.replay_pending = false;
        }
    }
    if (step.complete) {
        l.prefill_revocable = true;
        if (completion == PrefillCompletion::Accept) { accept_prefill(lane); }
    }
    service_expert_movement(false);
    if (options_.measure_prefill_phases) { step.timings = prefill_timings_; }
    return step;
}

void Program::decode(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                     std::span<SampledToken> next, const RoundMasks* masks) {
    require_no_pending_verify();
    const auto b = static_cast<std::int32_t>(lanes.size());
    if (b < 1 || b > options_.lanes || tokens.size() != lanes.size() ||
        next.size() != lanes.size()) {
        throw std::invalid_argument(
            "DeepSeek program: decode of 1..lanes rows with one token each");
    }
    validate_tokens(tokens);
    const auto segments = std::span(engram_segments_).first(lanes.size());
    auto* words         = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        LaneControl& l  = live_control(lane);
        if (l.position >= l.reserved || std::count(lanes.begin(), lanes.begin() + i, lane) != 0) {
            throw std::invalid_argument(
                "DeepSeek program: decode rows must be distinct lanes below their reservation");
        }
        words[i]                         = tokens[static_cast<std::size_t>(i)];
        words[b + i]                     = static_cast<std::int32_t>(l.position);
        words[std::ptrdiff_t{2} * b + i] = lane;
        const auto row                   = static_cast<std::size_t>(i);
        segments[row]                    = {l.history, tokens.subspan(row, 1)};
    }
    upload_columns(segments, b);
    const bool masked = bind_masks(masks, lanes.size());
    const bool report =
        upload_sampling(lanes, masked ? masks->masked : std::span<const std::uint8_t>{});
    cudaStream_t s = device_.stream;
    const RoundDrain drain(s, feeder_.get(), masked ? mask_exchange_.get() : nullptr);
    // Capture the selected variant before starting the helper's round. The grammar graph's
    // mask exchange runs inside that round: sampling waits for masks, and finish waits for
    // sampling.
    GraphVersion& graph =
        graph_version((masked ? grammar_graphs_ : decode_graphs_)[static_cast<std::size_t>(b - 1)]);
    const auto enqueue = [this, b, s, masked] {
        if (masked) {
            enqueue_grammar_decode(b, s);
            return;
        }
        const auto engram = enqueue_engram(b, s);
        forward_->layers(b, 0, 0, WindowWrite::Append, s, engram);
        forward_->commit(b, forward_->buffers().iota_columns, b, s);
        project_features(b, forward_->buffers().positions.slice(0, 0, b));
        forward_->head(0, b, s);
        forward_->sample(0, b, ops::kSamplePurposeDecode, s);
    };
    const DecodeExecution execution = prepare(graph, enqueue);
    run_round(b, 1, execution, [&] { launch(graph, execution, enqueue); });
    last_head_columns_ = b;
    if (report) { forward_->logprobs(b, s); }
    read_sampled(lanes, report, next);
    feeder_->record_decode_gather();
    for (std::int32_t i = 0; i < b; ++i) {
        advance(lanes_[static_cast<std::size_t>(lanes[static_cast<std::size_t>(i)])],
                tokens.subspan(static_cast<std::size_t>(i), 1));
    }
    finish_counted_round();
}

void Program::enqueue_grammar_decode(std::int32_t b, cudaStream_t s) {
    // Fork Engram first: CUDA may serialize host callbacks, and layer 1 needs rows well before
    // sampling needs the grammar masks.
    const auto engram = enqueue_engram(b, s);
    cudaEvent_t ready = mask_exchange_->enqueue(s, static_cast<std::size_t>(b));
    forward_->layers(b, 0, 0, WindowWrite::Append, s, engram);
    forward_->commit(b, forward_->buffers().iota_columns, b, s);
    project_features(b, forward_->buffers().positions.slice(0, 0, b));
    forward_->head(0, b, s);
    CUDA_CHECK(cudaStreamWaitEvent(s, ready, 0));
    forward_->sample(0, b, ops::kSamplePurposeDecode, s);
}

void Program::verify(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                     std::int32_t width) {
    require_no_pending_verify();
    const auto b = static_cast<std::int32_t>(lanes.size());
    if (b < 1 || b > options_.lanes || width < 1 || width > options_.max_verify_width ||
        tokens.size() != lanes.size() * static_cast<std::size_t>(width)) {
        throw std::invalid_argument(
            "DeepSeek program: verify of 1..lanes rows of 1..max_verify_width tokens each");
    }
    validate_tokens(tokens);
    const std::int32_t t = b * width;
    const auto segments  = std::span(engram_segments_).first(lanes.size());
    auto* words          = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        LaneControl& l  = live_control(lane);
        if (l.position + width > l.reserved ||
            std::count(lanes.begin(), lanes.begin() + i, lane) != 0) {
            throw std::invalid_argument(
                "DeepSeek program: verify rows must be distinct lanes with room for the width");
        }
        const std::span<const std::int32_t> row =
            tokens.subspan(static_cast<std::size_t>(i) * width, static_cast<std::size_t>(width));
        for (std::int32_t j = 0; j < width; ++j) {
            const std::int32_t c             = i * width + j;
            words[c]                         = row[static_cast<std::size_t>(j)];
            words[t + c]                     = static_cast<std::int32_t>(l.position) + j;
            words[std::ptrdiff_t{2} * t + c] = lane;
        }
        segments[static_cast<std::size_t>(i)] = {l.history, row};
    }
    upload_columns(segments, t);
    cudaStream_t s = device_.stream;
    const RoundDrain drain(s, feeder_.get());
    const GraphShape shape              = begin_shape(GraphFamily::Verify, b, width);
    GraphVersion& graph                 = shape_graphs_.at(shape).forward;
    const std::function<void()> enqueue = [this, t, s] {
        const auto engram = enqueue_engram(t, s);
        forward_->layers(t, 0, 0, WindowWrite::Append, s, engram);
        forward_->head(0, t, s);
    };
    // A first-use capture runs before the helper's round starts, outside its layer deadlines.
    const DecodeExecution execution = prepare(graph, enqueue, &shape);
    finish_shape(shape);
    run_round(b, width, execution, [&] { launch(graph, execution, enqueue); });
    CUDA_CHECK(cudaStreamSynchronize(s));
    feeder_->check_failure();
    feeder_->record_decode_gather();
    last_head_columns_ = t;
    verify_lanes_.assign(lanes.begin(), lanes.end());
    verify_tokens_.assign(tokens.begin(), tokens.end());
    verify_width_ = width;
}

void Program::commit_verify(std::span<const std::int32_t> accepted) {
    if (spec_pending_) {
        throw std::logic_error("DeepSeek program: a speculative round resolves through "
                               "resolve_speculation()");
    }
    if (verify_width_ == 0 || accepted.size() != verify_lanes_.size()) {
        throw std::invalid_argument("DeepSeek program: commit_verify needs one count per row");
    }
    const auto b = static_cast<std::int32_t>(accepted.size());
    auto* list   = static_cast<std::int32_t*>(inputs_.data()) +
                   std::ptrdiff_t{kInputRows} * forward_->max_tokens();
    for (std::int32_t i = 0; i < b; ++i) {
        const std::int32_t a = accepted[static_cast<std::size_t>(i)];
        if (a < 1 || a > verify_width_) {
            throw std::invalid_argument("DeepSeek program: accepted columns outside 1..width");
        }
        list[i] = i * verify_width_ + a - 1;
    }
    cudaStream_t s = device_.stream;
    CUDA_CHECK(cudaMemcpyAsync(forward_->buffers().commit_columns.data, list,
                               static_cast<std::size_t>(b) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    const std::int32_t t = b * verify_width_;
    forward_->commit(t, forward_->buffers().commit_columns, b, s);
    if (dspark_) {
        // The committed columns' features enter the rings; the others are skipped.
        auto* ring = static_cast<std::int32_t*>(spec_host_.data());
        for (std::int32_t i = 0; i < b; ++i) {
            const std::int64_t base =
                lanes_[static_cast<std::size_t>(verify_lanes_[static_cast<std::size_t>(i)])]
                    .position;
            for (std::int32_t j = 0; j < verify_width_; ++j) {
                ring[i * verify_width_ + j] = j < accepted[static_cast<std::size_t>(i)]
                                                  ? static_cast<std::int32_t>(base + j)
                                                  : -1;
            }
        }
        Tensor positions(spec_device_.p, DType::I32, {t});
        CUDA_CHECK(cudaMemcpyAsync(positions.data, ring,
                                   static_cast<std::size_t>(t) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, s));
        project_features(t, positions);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (std::int32_t i = 0; i < b; ++i) {
        const auto row =
            std::span<const std::int32_t>(verify_tokens_)
                .subspan(static_cast<std::size_t>(i) * verify_width_,
                         static_cast<std::size_t>(accepted[static_cast<std::size_t>(i)]));
        advance(lanes_[static_cast<std::size_t>(verify_lanes_[static_cast<std::size_t>(i)])], row);
    }
    verify_width_ = 0;
    finish_counted_round();
}

void Program::project_features(std::int32_t tokens, const Tensor& positions) {
    if (!dspark_) { return; }
    const std::int32_t first = Forward::feature_first(tokens);
    const std::int32_t count = tokens - first;
    const ForwardBuffers& b  = forward_->buffers();
    dspark_->project(b.features.slice(1, 0, count), positions, b.lanes.slice(0, first, count),
                     device_.stream);
}

struct Program::SpecViews {
    Tensor extents, lengths, anchors;
    Tensor licensed, counts, accepted, calibration;
    Tensor produced, published, enabled, lanes;
    Tensor targets;
};

Program::SpecViews Program::spec_views(std::int32_t rows, std::int32_t width) const {
    const SpecLayout layout(rows, width);
    auto* w      = static_cast<std::int32_t*>(spec_device_.p);
    const auto r = [&](std::size_t offset) { return Tensor(w + offset, DType::I32, {rows}); };
    SpecViews v;
    v.extents     = r(SpecLayout::extents);
    v.lengths     = r(layout.lengths);
    v.anchors     = r(layout.anchors);
    v.licensed    = Tensor(w + layout.licensed, DType::I32, {width, rows});
    v.counts      = r(layout.counts);
    v.accepted    = r(layout.accepted);
    v.calibration = Tensor(w + layout.calibration, DType::FP32, {kCalibration, width - 1, rows});
    v.produced    = r(layout.produced);
    v.published   = r(layout.published);
    v.enabled     = r(layout.enabled);
    v.lanes       = r(layout.lanes);
    v.targets     = Tensor(w + layout.targets, DType::I32, {width * rows});
    return v;
}

SpeculativeRound Program::speculate(std::span<const Lane> lanes,
                                    std::span<const std::int32_t> anchors,
                                    std::span<const std::int32_t> extents,
                                    std::span<const float> draft_temperatures,
                                    const ChainMasks* masks) {
    using Clock            = std::chrono::steady_clock;
    const auto draft_start = options_.proposal_telemetry ? Clock::now() : Clock::time_point{};
    require_no_pending_verify();
    if (!dspark_) { throw std::logic_error("DeepSeek program: DSpark is not enabled"); }
    const auto b = static_cast<std::int32_t>(lanes.size());
    if (b < 1 || b > options_.lanes || anchors.size() != lanes.size() ||
        extents.size() != lanes.size() || draft_temperatures.size() != lanes.size()) {
        throw std::invalid_argument(
            "DeepSeek program: speculate needs 1..lanes rows with one anchor, extent and draft "
            "temperature each");
    }
    validate_tokens(anchors);
    const std::int32_t k = *std::max_element(extents.begin(), extents.end());
    if (k < 1 || k > kDsparkBlock ||
        std::any_of(extents.begin(), extents.end(), [](std::int32_t e) { return e < 0; })) {
        throw std::invalid_argument("DeepSeek program: speculative extents must be in 0..5 with "
                                    "at least one drafted row");
    }
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        LaneControl& l  = live_control(lane);
        if (l.position + extents[static_cast<std::size_t>(i)] + 1 > l.reserved ||
            std::count(lanes.begin(), lanes.begin() + i, lane) != 0) {
            throw std::invalid_argument(
                "DeepSeek program: speculative rows must be distinct lanes with room for the "
                "extent and the anchor");
        }
    }
    if (masks != nullptr && masks->masked.size() != lanes.size()) {
        throw std::invalid_argument("DeepSeek program: chain masks need one flag per row");
    }
    const std::int32_t width = k + 1;
    const std::int32_t t     = b * width;
    const SpecLayout layout(b, width);
    cudaStream_t s     = device_.stream;
    ForwardBuffers& fb = forward_->buffers();
    auto* host         = static_cast<std::int32_t*>(spec_host_.data());
    auto* device       = static_cast<std::int32_t*>(spec_device_.p);

    // The rows' sampling, with the round's draft temperatures (read by the drafter for p-less
    // rows and by nothing else).
    auto* configs = static_cast<ops::SamplingConfig*>(configs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        configs[i]                   = sampling_config(lanes[static_cast<std::size_t>(i)]);
        configs[i].draft_temperature = draft_temperatures[static_cast<std::size_t>(i)];
    }
    CUDA_CHECK(cudaMemcpyAsync(fb.sampling_configs.data, configs,
                               static_cast<std::size_t>(b) * sizeof(ops::SamplingConfig),
                               cudaMemcpyHostToDevice, s));
    const auto* device_configs = static_cast<const ops::SamplingConfig*>(fb.sampling_configs.data);

    // The draft block: row i at columns 5 i .. 5 i + 4, [x, noise x 4] at P .. P + 4.
    const std::int32_t block   = kDsparkBlock * b;
    std::int32_t* draft_inputs = host + layout.draft_inputs;
    std::int32_t* draft_rows   = host + layout.draft_rows;
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        const auto p = static_cast<std::int32_t>(lanes_[static_cast<std::size_t>(lane)].position);
        for (std::int32_t j = 0; j < kDsparkBlock; ++j) {
            const std::int32_t c = i * kDsparkBlock + j;
            draft_inputs[c] = j == 0 ? anchors[static_cast<std::size_t>(i)] : kDsparkNoiseToken;
            draft_inputs[block + c]     = p + j;
            draft_inputs[2 * block + c] = lane;
            draft_inputs[3 * block + c] = p + kDsparkBlock - 1;
        }
        draft_rows[i]     = anchors[static_cast<std::size_t>(i)];
        draft_rows[b + i] = p;
    }
    DsparkBuffers& db      = dspark_->buffers();
    const auto block_pitch = static_cast<std::size_t>(db.inputs.nb[1]);
    const auto row_pitch   = static_cast<std::size_t>(db.row_inputs.nb[1]);
    CUDA_CHECK(cudaMemcpy2DAsync(db.inputs.data, block_pitch, draft_inputs,
                                 static_cast<std::size_t>(block) * sizeof(std::int32_t),
                                 static_cast<std::size_t>(block) * sizeof(std::int32_t), 4,
                                 cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(db.row_inputs.data, row_pitch, draft_rows,
                                 static_cast<std::size_t>(b) * sizeof(std::int32_t),
                                 static_cast<std::size_t>(b) * sizeof(std::int32_t), 2,
                                 cudaMemcpyHostToDevice, s));
    const GraphShape shape                    = begin_shape(GraphFamily::Speculative, b, width);
    ShapeGraphs& graphs                       = shape_graphs_.at(shape);
    const std::function<void()> draft_enqueue = [this, b, k, device_configs, s] {
        dspark_->draft(b, k, device_configs, s);
    };
    launch(graphs.draft, prepare(graphs.draft, draft_enqueue, &shape), draft_enqueue);
    const std::size_t draft_bytes = layout.draft_columns * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(host + layout.drafts, db.drafts.data, draft_bytes,
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(host + layout.confidence, db.confidence.data, draft_bytes,
                               cudaMemcpyDeviceToHost, s));
    if (options_.proposal_telemetry) {
        // The draft graph's selector laws, FP32 [16, K, B] from the start of the buffer.
        CUDA_CHECK(cudaMemcpyAsync(host + layout.proposal_q, db.selector_q.data,
                                   std::size_t{ops::kDsparkCandidates} * draft_bytes,
                                   cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    const double draft_seconds =
        options_.proposal_telemetry
            ? std::chrono::duration<double>(Clock::now() - draft_start).count()
            : 0.0;
    // The verify columns [x, d_0 .. d_{K-1}] of each row; columns past its extent are padding.
    const std::int32_t* drafts = host + layout.drafts;
    const auto segments        = std::span(engram_segments_).first(layout.rows);
    auto* words                = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        for (std::int32_t j = 0; j < width; ++j) {
            words[i * width + j] =
                j == 0 ? anchors[static_cast<std::size_t>(i)] : drafts[(j - 1) + i * k];
        }
    }
    // Constrained rows: one bitset per verify column, the extent clamped to the usable columns.
    const std::span row_extents(host + SpecLayout::extents, layout.rows);
    std::copy(extents.begin(), extents.end(), row_extents.begin());
    if (masks != nullptr) {
        auto* bits           = static_cast<std::uint32_t*>(spec_mask_host_->data());
        const auto row_words = static_cast<std::size_t>(kAllowedTokenWords) * width;
        for (std::int32_t i = 0; i < b; ++i) {
            if (masks->masked[static_cast<std::size_t>(i)] == 0) { continue; }
            const std::span<std::uint32_t> row_bits(bits + static_cast<std::size_t>(i) * row_words,
                                                    row_words);
            const std::int32_t usable =
                masks->fill(static_cast<std::size_t>(i),
                            std::span<const std::int32_t>(words + std::ptrdiff_t{i} * width,
                                                          static_cast<std::size_t>(width)),
                            row_bits);
            if (usable < 1 || usable > width) {
                throw std::logic_error("DeepSeek program: chain mask fill returned no column");
            }
            auto& extent = row_extents[static_cast<std::size_t>(i)];
            extent       = std::min(extent, usable - 1);
            // Columns past the usable ones are never accepted; they stay unrestricted so every
            // column keeps an eligible token.
            std::fill(row_bits.begin() + static_cast<std::ptrdiff_t>(usable) * kAllowedTokenWords,
                      row_bits.end(), ~std::uint32_t{0});
            configs[i].allowed_token_words =
                static_cast<const std::uint32_t*>(spec_masks_.p) +
                static_cast<std::ptrdiff_t>(i) * static_cast<std::ptrdiff_t>(row_words);
            configs[i].allowed_token_column_stride = kAllowedTokenWords;
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_masks_.p, bits, row_words * b * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(fb.sampling_configs.data, configs,
                                   static_cast<std::size_t>(b) * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, s));
    }
    for (std::int32_t i = 0; i < b; ++i) {
        const auto row       = static_cast<std::size_t>(i);
        const Lane lane      = lanes[row];
        const LaneControl& l = lanes_[static_cast<std::size_t>(lane)];
        const std::int32_t e = row_extents[row];
        for (std::int32_t j = 0; j < width; ++j) {
            const std::int32_t c = i * width + j;
            words[t + c]         = j <= e ? static_cast<std::int32_t>(l.position) + j : -1;
            words[std::ptrdiff_t{2} * t + c] = lane;
        }
        segments[row] = {l.history, std::span<const std::int32_t>(words + std::ptrdiff_t{i} * width,
                                                                  static_cast<std::size_t>(width))};
        host[layout.lengths + row] = static_cast<std::int32_t>(l.position);
        host[layout.anchors + row] = anchors[row];
    }
    verify_tokens_.assign(words, words + t);
    const RoundDrain drain(s, feeder_.get());
    upload_columns(segments, t);
    CUDA_CHECK(cudaMemcpyAsync(device + SpecLayout::extents, row_extents.data(),
                               (layout.licensed - SpecLayout::extents) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    const std::function<void()> round_enqueue = [this, b, k, width, t, device_configs, s] {
        const auto engram = enqueue_engram(t, s);
        forward_->layers(t, 0, 0, WindowWrite::Append, s, engram);
        forward_->head(0, t, s);
        const SpecViews v   = spec_views(b, width);
        const Tensor logits = forward_->buffers().logits.slice(1, 0, t);
        Tensor targets      = v.targets;
        ops::argmax(logits, targets, kVocab, device_configs, width, s);
        DsparkBuffers& d = dspark_->buffers();
        const Tensor draft_ids(d.drafts.data, DType::I32, {k, b});
        const Tensor selector_ids(d.selector_ids.data, DType::I32, {ops::kDsparkCandidates, k, b});
        const Tensor selector_q(d.selector_q.data, DType::FP32, {ops::kDsparkCandidates, k, b});
        SpecViews out = v;
        DeviceArena workspace(DeviceSpan{accept_workspace_.p, accept_workspace_.bytes});
        ops::speculative_accept_greedy_drafts(
            targets.view({width, b}), logits.view({kVocab, width, b}), draft_ids, out.extents,
            out.lengths, out.anchors, out.licensed, out.counts, out.accepted, kVocab,
            device_configs, workspace, s, &selector_ids, &selector_q, &out.calibration);
    };
    // A first-use capture runs before the helper's round starts, outside its layer deadlines.
    const DecodeExecution execution = prepare(graphs.forward, round_enqueue, &shape);
    finish_shape(shape);
    run_round(b, width, execution, [&] { launch(graphs.forward, execution, round_enqueue); });
    // Rows that report log probabilities score their licensed tokens against the verify logits,
    // outside the graph so that rounds without them pay nothing.
    std::int32_t* const report = host + layout.host_logprobs;
    bool reporting             = false;
    for (std::int32_t i = 0; i < b; ++i) {
        const bool row = lanes_[static_cast<std::size_t>(lanes[static_cast<std::size_t>(i)])]
                             .sampling.top_logprobs;
        report[i]      = row ? 1 : 0;
        reporting      = reporting || row;
    }
    if (reporting) {
        std::int32_t* const scores = device + layout.device_logprobs;
        CUDA_CHECK(cudaMemcpyAsync(scores, report, layout.rows * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, s));
        const SpecViews v = spec_views(b, width);
        const Tensor enabled(scores, DType::I32, {b});
        Tensor token_logprob(scores + layout.logprob_values, DType::FP32, {width, b});
        Tensor top_ids(scores + layout.logprob_top_ids, DType::I32, {kTopLogprobs, width, b});
        Tensor top_logprobs(scores + layout.logprob_top, DType::FP32, {kTopLogprobs, width, b});
        ops::token_logprobs(forward_->buffers().logits.slice(1, 0, t).view({kVocab, width, b}),
                            v.licensed, enabled, &v.counts, nullptr, kVocab, token_logprob, top_ids,
                            top_logprobs, s);
        CUDA_CHECK(
            cudaMemcpyAsync(report + layout.logprob_values, scores + layout.logprob_values,
                            (layout.logprob_block - layout.logprob_values) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(host + layout.licensed, device + layout.licensed,
                               (layout.produced - layout.licensed) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    feeder_->check_failure();
    feeder_->record_decode_gather();
    last_head_columns_ = t;
    verify_lanes_.assign(lanes.begin(), lanes.end());
    verify_width_ = width;
    spec_pending_ = true;
    const std::span<const std::int32_t> counts(host + layout.counts, layout.rows);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        if (counts[row] < 1 || counts[row] > row_extents[row] + 1) {
            throw std::logic_error("DeepSeek program: the accept Op licensed an invalid prefix");
        }
    }
    return SpeculativeRound{
        .width         = width,
        .draft_seconds = draft_seconds,
        .extents       = row_extents,
        .tokens        = {host + layout.licensed, layout.columns},
        .counts        = counts,
        .accepted      = {host + layout.accepted, layout.rows},
        .calibration   = {reinterpret_cast<const float*>(host + layout.calibration),
                          layout.draft_columns * kCalibration},
        .confidence    = {reinterpret_cast<const float*>(host + layout.confidence),
                          layout.draft_columns},
        .proposal_q =
            options_.proposal_telemetry
                ? std::span<const float>(reinterpret_cast<const float*>(host + layout.proposal_q),
                                         std::size_t{ops::kDsparkCandidates} * layout.draft_columns)
                : std::span<const float>(),
        .logprobs = reporting ? std::span<const float>(
                                    reinterpret_cast<const float*>(report + layout.logprob_values),
                                    layout.columns)
                              : std::span<const float>(),
        .top_ids  = reporting
                        ? std::span<const std::int32_t>(report + layout.logprob_top_ids,
                                                        layout.columns * std::size_t{kTopLogprobs})
                        : std::span<const std::int32_t>(),
        .top_logprobs = reporting ? std::span<const float>(
                                        reinterpret_cast<const float*>(report + layout.logprob_top),
                                        layout.columns * std::size_t{kTopLogprobs})
                                  : std::span<const float>(),
    };
}

void Program::resolve_speculation(std::span<const std::int32_t> published) {
    if (!spec_pending_ || published.size() != verify_lanes_.size()) {
        throw std::invalid_argument(
            "DeepSeek program: resolve_speculation needs one count per row of the last round");
    }
    const auto b = static_cast<std::int32_t>(published.size());
    const SpecLayout layout(b, verify_width_);
    cudaStream_t s      = device_.stream;
    auto* host          = static_cast<std::int32_t*>(spec_host_.data());
    const auto* configs = static_cast<const ops::SamplingConfig*>(configs_.data());
    // The draft input transfer has joined; reuse the host-only row staging for commit counts.
    const std::span commit(host + layout.draft_rows, layout.rows);
    bool rollback = false;
    for (std::size_t row = 0; row < layout.rows; ++row) {
        const std::int32_t n     = published[row];
        const std::int32_t count = host[layout.counts + row];
        if (n < 0 || n > count) {
            throw std::invalid_argument("DeepSeek program: published beyond the licensed prefix");
        }
        const bool undo =
            n < count && runtime::speculation::sampling_counts_roll_back(configs[row]);
        host[layout.produced + row]  = count;
        host[layout.published + row] = n;
        host[layout.enabled + row]   = undo ? 1 : 0;
        host[layout.lanes + row]     = verify_lanes_[row];
        rollback                     = rollback || undo;
        commit[row]                  = std::max(n, 1);
    }
    if (rollback) {
        const SpecViews v = spec_views(b, verify_width_);
        CUDA_CHECK(cudaMemcpyAsync(v.produced.data, host + layout.produced,
                                   (layout.targets - layout.produced) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, s));
        Tensor counts(token_counts_.p, DType::I32, {kVocab, options_.lanes});
        ops::speculative_rollback_token_counts(v.licensed, v.produced, v.published, v.enabled,
                                               v.lanes, counts, s);
    }
    spec_pending_ = false;
    commit_verify(commit);
}

void Program::copy_logits(std::int32_t columns, std::span<float> out) {
    if (columns < 1 || columns > last_head_columns_ ||
        out.size() != static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(columns)) {
        throw std::invalid_argument("DeepSeek program: copy_logits outside the head buffer");
    }
    std::size_t at = 0;
    emit_logits(0, columns, [&](std::int64_t, std::span<const float> row) {
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(at));
        at += row.size();
    });
}

std::vector<float> Program::score(std::span<const std::int32_t> tokens) {
    if (tokens.size() < 2) {
        throw std::invalid_argument("DeepSeek program: score needs at least two tokens");
    }
    const auto reserve             = static_cast<std::int64_t>(tokens.size());
    const std::optional<Lane> lane = open_lane(reserve, LaneSampling{});
    if (!lane) { throw std::runtime_error("DeepSeek program: no lane or pages free to score"); }
    std::vector<float> result;
    result.reserve(tokens.size() - 1);
    const LogitsSink sink = [&](std::int64_t position, std::span<const float> logits) {
        const auto next = static_cast<std::size_t>(position) + 1;
        if (next >= tokens.size()) { return; }
        double peak = -std::numeric_limits<double>::infinity();
        for (const float z : logits) { peak = std::max(peak, static_cast<double>(z)); }
        double sum = 0.0;
        for (const float z : logits) { sum += std::exp(static_cast<double>(z) - peak); }
        result.push_back(
            static_cast<float>(static_cast<double>(logits[static_cast<std::size_t>(tokens[next])]) -
                               peak - std::log(sum)));
    };
    try {
        append(*lane, tokens.first(tokens.size() - 1),
               Append{.route = AppendRoute::Prefill, .all_logits = true, .logits = &sink});
    } catch (...) {
        close_lane(*lane);
        throw;
    }
    close_lane(*lane);
    return result;
}

void Program::append(Lane lane, std::span<const std::int32_t> tokens, const Append& append) {
    require_no_pending_verify();
    LaneControl& l = live_control(lane);
    if (tokens.empty() || static_cast<std::int64_t>(tokens.size()) > l.reserved - l.position) {
        throw std::invalid_argument(
            "DeepSeek program: the append is empty or exceeds the lane's reservation");
    }
    validate_tokens(tokens);
    if (append.route == AppendRoute::Prefill) {
        const auto chunk = static_cast<std::size_t>(options_.prefill_chunk);
        const RoundDrain drain(device_.stream, feeder_.get());
        for (std::size_t first = 0; first < tokens.size(); first += chunk) {
            const std::size_t count = std::min(chunk, tokens.size() - first);
            const auto rest         = tokens.subspan(first + count);
            prefill_forward(lane, tokens.subspan(first, count),
                            rest.first(std::min(chunk, rest.size())), append,
                            first + count == tokens.size(), nullptr, TurnCheckpoint::Skip);
        }
        return;
    }
    // Teacher-forced decode rounds: the sampled token is discarded.
    const Lane rows[] = {lane};
    SampledToken next[1];
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int64_t position = l.position;
        decode(rows, tokens.subspan(i, 1), next);
        if (append.routes != nullptr) { emit_routes(position, 1, *append.routes); }
        if (append.logits != nullptr && (append.all_logits || i + 1 == tokens.size())) {
            emit_logits(position, 1, *append.logits);
        }
    }
}

Program::~Program() {
    try {
        write_route_profile(true);
    } catch (const std::exception& error) {
        // Destruction cannot propagate; a failed final snapshot is visible to the user.
        std::fprintf(stderr, "expert route profile failed: %s\n", error.what());
    }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_) { pair_copy_->settle_for_teardown(); }
    if (flex_copy_ && !flex_copy_->settle_for_teardown()) {
        [[maybe_unused]] auto* const retained = state_.release();
    }
    if (round_timing_) {
        try {
            round_timing_->write_report(std::cerr);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "round-timing report failed: %s\n", error.what());
        }
    }
    if (movement_) {
        const runtime::expert_offload::ExpertMovementStats& stats = movement_->stats();
        std::fprintf(
            stderr,
            "expert-movement epochs=%lld completed P-RAM=%lld H-RAM=%lld commits=%lld "
            "dropped=%lld hysteresis-stops=%lld cost-stops=%lld guarded=%lld\n",
            static_cast<long long>(stats.epochs), static_cast<long long>(stats.completed[0]),
            static_cast<long long>(stats.completed[1]), static_cast<long long>(stats.commits),
            static_cast<long long>(stats.dropped), static_cast<long long>(stats.hysteresis_stops),
            static_cast<long long>(stats.cost_stops), static_cast<long long>(stats.guarded));
    }
#endif
}

runtime::expert_offload::ExpertMovement* Program::expert_movement() noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    return movement_.get();
#else
    return nullptr;
#endif
}

runtime::expert_offload::ExpertHelperSet* Program::expert_helpers() noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    return helpers_.get();
#else
    return nullptr;
#endif
}

bool Program::service_expert_movement(bool counted_round) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (counted_round && flex_copy_) { ++flex_rounds_; }
    if (!movement_) { return false; }
    // Legacy host-tail movement keeps its independent route-count policy.
    if (counted_round) { movement_->note_round(); }
    if (movement_held_) { return false; }
    const bool pending = movement_->service(device_.stream);
    if (movement_->stats().epochs == movement_epochs_logged_) { return pending; }
    if (!route_profile_directory_.empty()) { static_cast<void>(attribute_route_misses()); }
    // One line per completed epoch: its lookups by where each record sat at its end, and the
    // exchanges completed during it.
    const runtime::expert_offload::ExpertMovementTelemetry telemetry = movement_->take_telemetry();
    for (const runtime::expert_offload::ExpertMovementEpoch& epoch : telemetry.recent_epochs) {
        using runtime::expert_offload::ExpertServedFrom;
        const auto lookups = [&epoch](ExpertServedFrom from) {
            return static_cast<unsigned long long>(epoch.lookups[static_cast<std::size_t>(from)]);
        };
        std::fprintf(stderr,
                     "expert-movement epoch=%lld rounds=%llu lookups P=%llu H=%llu RAM=%llu "
                     "exchanges P-RAM=%lld H-RAM=%lld\n",
                     static_cast<long long>(++movement_epochs_logged_),
                     static_cast<unsigned long long>(epoch.rounds),
                     lookups(ExpertServedFrom::Primary), lookups(ExpertServedFrom::Helper),
                     lookups(ExpertServedFrom::Mapped), static_cast<long long>(epoch.exchanges[0]),
                     static_cast<long long>(epoch.exchanges[1]));
    }
    movement_epochs_logged_ = telemetry.epochs;
    return pending;
#else
    static_cast<void>(counted_round);
    return false;
#endif
}

void Program::finish_counted_round() {
    ++route_profile_rounds_;
    write_route_profile(false);
    service_expert_movement(true);
}

std::vector<std::int64_t> Program::attribute_route_misses() {
    std::vector<std::int64_t> counts(route_counts_.bytes / sizeof(std::int64_t));
    CUDA_CHECK(cudaMemcpyAsync(counts.data(), route_counts_.p, route_counts_.bytes,
                               cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    if (model_.expert_records().expanded()) { return counts; } // Admission guarantees no host tail.
    route_profile_attributed_.resize(counts.size());
    for (std::size_t record = 0; record < counts.size(); ++record) {
        const auto lookups =
            static_cast<std::uint64_t>(counts[record] - route_profile_attributed_[record]);
        route_profile_attributed_[record] = counts[record];
        if (lookups != 0 && experts_->host_resident(static_cast<std::int32_t>(record))) {
            route_profile_misses_ += lookups;
            route_profile_miss_bytes_ +=
                lookups * static_cast<std::uint64_t>(ops::iq_expert_record_bytes(
                              expert_codecs(static_cast<std::int32_t>(record / kExperts))));
        }
    }
    return counts;
}

void Program::write_route_profile(bool force) {
    if (route_profile_directory_.empty()) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - route_profile_written_ < std::chrono::minutes(5)) { return; }
    require_no_pending_verify();
    namespace eo                           = runtime::expert_offload;
    const std::vector<std::int64_t> counts = attribute_route_misses();
    eo::ExpertRouteProfile profile;
    profile.shape          = {.model_id   = kModelId,
                              .weights_id = kWeightsId,
                              .layers     = static_cast<std::size_t>(kLayers),
                              .experts    = static_cast<std::size_t>(kExperts)};
    const auto& inventory  = model_.expert_records();
    profile.checkpoint     = model_.checkpoint() == Checkpoint::V1214 ? "1214" : "1017";
    profile.expert_profile = inventory.profile;
    profile.source_ids.resize(inventory.active.size());
    for (std::size_t layer = 0; layer < inventory.active.size(); ++layer) {
        for (const auto& ref : inventory.active[layer].records) {
            profile.source_ids[layer].push_back(ref.source_id);
        }
    }
    if (inventory.profiled() && options_.expert_helper_pcis.size() == 2 &&
        options_.expert_residency == eo::ExpertResidencyMode::Static &&
        !options_.expert_flex_mirrors) {
        const auto& placement = experts_->plan();
        std::uint64_t digest  = 0xcbf29ce484222325ULL;
        for (std::size_t record = 0; record < placement.tiers.size(); ++record) {
            auto sides = static_cast<unsigned>(placement.tiers[record]);
            for (std::size_t bank = 0; bank < placement.mirrors.size(); ++bank) {
                const auto& mirrors = placement.mirrors[bank];
                if (!mirrors.empty() && mirrors[record]) { sides |= 4U << bank; }
            }
            digest = (digest ^ sides) * 0x100000001b3ULL;
        }
        profile.static_placement_digest = digest;
    }
    profile.rounds = route_profile_rounds_;
    profile.decode_lookups.assign(counts.begin(), counts.end());
    // One codec entry for all IQ records (each layer's codecs). A miss is a lookup of a record in
    // the pinned host tail: exact with static residency; with adaptive residency each epoch's
    // lookups are attributed by the record's location when the epoch is serviced.
    eo::ExpertCodecLookups iq{.name = "iq", .misses = route_profile_misses_};
    for (const std::int64_t lookups : counts) { iq.lookups += static_cast<std::uint64_t>(lookups); }
    profile.miss_bytes = route_profile_miss_bytes_;
    profile.codecs     = {iq};
    eo::write_expert_route_profile(
        route_profile_directory_, route_profile_sequence_, profile,
        std::chrono::duration<double>(now - route_profile_started_).count());
    ++route_profile_sequence_;
    route_profile_written_ = now;
}

bool Program::poll_idle_expert_movement() {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_ || flex_copy_) { return service_copy_refill(FlexRefillPhase::Idle); }
#endif
    return service_expert_movement(false);
}

std::optional<std::chrono::milliseconds> Program::recheck_experts() {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_recheck_) {
            return std::chrono::ceil<std::chrono::milliseconds>(next_recheck_ - now);
        }
        if (!helpers_->recheck_records()) { return std::nullopt; }
        next_recheck_ = now + kRecheckInterval;
        return kRecheckInterval;
    }
#endif
    return std::nullopt;
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
bool Program::service_copy_refill(FlexRefillPhase phase) {
    if (movement_held_) { return false; }
    constexpr std::uint64_t kSnapshotRounds = 64;
    // Pair moves and flex refills share the same live slice credit and staging record.
    constexpr std::uint64_t kSliceRounds = 8;
    const bool idle                      = phase == FlexRefillPhase::Idle;
    const auto rounds                    = pair_copy_ ? pair_copy_->rounds() : flex_rounds_;
    const bool credit                    = idle || rounds >= next_copy_issue_round_;
    if (pair_copy_) {
        const auto submitted = pair_copy_->submitted_slices();
        const auto boundary =
            idle ? PairResidency::Boundary::Idle : PairResidency::Boundary::Decode;
        const auto pending = pair_copy_->service(boundary, route_counts_, credit);
        if (pair_copy_->submitted_slices() != submitted) {
            next_copy_issue_round_ = rounds + kSliceRounds;
            return true;
        }
        if (pending) { return true; }
    }
    if (!flex_copy_) { return false; }
    const auto since_snapshot = rounds - flex_snapshot_round_;
    if (!pair_copy_ && (since_snapshot >= kSnapshotRounds || (idle && since_snapshot != 0))) {
        flex_copy_->observe(route_counts_);
        flex_snapshot_round_ = rounds;
    }
    const auto submitted = flex_copy_->submitted_slices();
    const bool pending   = experts_->primary_mirrors()->service(*flex_copy_, phase, credit);
    if (flex_copy_->submitted_slices() != submitted) {
        next_copy_issue_round_ = rounds + kSliceRounds;
    }
    return pending;
}
#endif

void Program::poll_decode_expert_refill() {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_ || flex_copy_) {
        static_cast<void>(service_copy_refill(FlexRefillPhase::Decode));
    }
#endif
}

std::uint64_t Program::flex_slices_submitted() const noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (flex_copy_) { return flex_copy_->submitted_slices(); }
#endif
    return 0;
}

std::size_t Program::verify_primary_flex() const {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (flex_copy_) { return flex_copy_->verify(); }
#endif
    throw std::logic_error("DeepSeek program: primary flex verification needs a mirror inventory");
}

void Program::settle_expert_movement() {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_) {
        while (poll_idle_expert_movement()) { std::this_thread::yield(); }
        return;
    }
    if (movement_) {
        // Copies complete on their own streams; each poll commits what finished and starts what
        // the queues still hold.
        while (movement_->service(device_.stream)) { std::this_thread::yield(); }
        return;
    }
#endif
    throw std::logic_error("DeepSeek program: movement needs adaptive residency");
}

std::int32_t Program::verify_expert_residency() {
    require_no_pending_verify();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pair_copy_) { return pair_copy_->verify(); }
    namespace eo = runtime::expert_offload;
    if (movement_ && movement_->idle()) {
        experts_->verify_tables(device_.stream);
        const eo::ExpertDirectory& directory = *experts_->directory();
        if (helpers_) {
            const std::vector<std::uint64_t> bank = helpers_->hot().bank_table();
            for (std::int32_t code = 0; code < directory.records(); ++code) {
                const eo::ExpertSlotId id = directory.slot_of(code);
                const std::uint64_t want =
                    id.location == eo::ExpertLocation::Helper ? directory.slot(id).address : 0;
                if (bank.at(static_cast<std::size_t>(code)) != want) {
                    throw eo::ExpertMoveError("expert residency: record " + std::to_string(code) +
                                              " has a bank entry other than the directory's");
                }
            }
        }
        std::size_t largest = 0;
        for (std::size_t c = 0; c < directory.classes(); ++c) {
            largest =
                std::max(largest, directory.class_bytes(static_cast<eo::ExpertRecordClass>(c)));
        }
        PinnedHostBuffer buffer(largest);
        std::optional<HipHostRegistration> registration;
        if (helpers_) {
            // The registration takes the current device, which a drained round leaves unspecified.
            helpers_->hot().bind_device();
            registration.emplace(buffer.data(), buffer.size());
        }
        for (std::int32_t code = 0; code < directory.records(); ++code) {
            const eo::ExpertSlotId id  = directory.slot_of(code);
            const eo::ExpertSlot& slot = directory.slot(id);
            const std::size_t bytes    = directory.record_bytes(code);
            std::span<const std::byte> data(static_cast<const std::byte*>(buffer.data()), bytes);
            switch (id.location) {
            case eo::ExpertLocation::Ram:
                data = {slot.host, bytes};
                break;
            case eo::ExpertLocation::Primary:
                // NOLINTNEXTLINE(performance-no-int-to-ptr): directory slots hold device addresses.
                CUDA_CHECK(cudaMemcpy(buffer.data(), reinterpret_cast<const void*>(slot.address),
                                      bytes, cudaMemcpyDeviceToHost));
                break;
            case eo::ExpertLocation::Helper: {
                eo::ExpertHelper& hot = helpers_->hot();
                const auto copy       = hot.begin_bank_copy(eo::ExpertHelper::BankCopy::ToHost,
                                                            slot.address, buffer.data(), bytes);
                while (!hot.bank_copy_done(copy)) { std::this_thread::yield(); }
                // The helper's kernels read the bank through its caches, which the DMA readback
                // bypasses: a reused slot's previous occupant must not be visible to a kernel.
                if (hot.bank_record_checksum(code, bytes) != movement_->checksum(code)) {
                    throw eo::ExpertMoveError("expert residency: record " + std::to_string(code) +
                                              " reads stale or wrong bytes in a helper kernel");
                }
                break;
            }
            }
            if (eo::expert_record_checksum(data) != movement_->checksum(code)) {
                throw eo::ExpertMoveError("expert residency: record " + std::to_string(code) +
                                          " has wrong bytes at its location");
            }
        }
        return directory.records();
    }
#endif
    throw std::logic_error("DeepSeek program: residency verification needs idle adaptive "
                           "residency");
}

std::optional<ExpertHelperMemorySummary> Program::helper_memory() const noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        ExpertHelperMemorySummary total;
        for (std::size_t i = 0; i < helpers_->size(); ++i) {
            const auto memory =
                helpers_->helper(static_cast<runtime::expert_offload::ExpertHelperRole>(i))
                    .memory();
            total.free_at_start_bytes += memory.free_at_start_bytes;
            total.reserve_bytes += memory.reserve_bytes;
            total.record_bytes += memory.record_bytes;
            total.nonrecord_device_bytes += memory.nonrecord_device_bytes;
            total.cuda_device_bytes += memory.cuda_device_bytes;
            total.mailbox_host_bytes += memory.mailbox_host_bytes;
        }
        return total;
    }
#endif
    return std::nullopt;
}

Program::Memory Program::memory() const noexcept {
    return Memory{
        .workspace_bytes      = forward_->workspace_bytes(),
        .state_slot_bytes     = state_->slot_bytes(),
        .state_pool_bytes     = state_->pool_bytes(),
        .lane_bytes           = token_counts_.bytes,
        .expert_device_bytes  = experts_->fixed_primary_bytes(),
        .expert_host_bytes    = experts_->plan().host_bytes,
        .expert_helper_bytes  = experts_->fixed_helper_bytes(),
        .engram_resident_rows = feeder_->resident_rows(),
        .expert_helper        = helper_memory(),
    };
}

} // namespace ninfer::targets::deepseek_v4_1_flash
