#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device_copy.h"
#include "core/host_memory.h"
#include "ninfer/ops/mxfp8_encode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr auto kPageTokens = static_cast<std::int64_t>(ops::kDsaPageTokens);
static_assert(ExpertCountsHistory::kBandLanes.back() >= kMaxLanes,
              "every round's decoding requests need a band of the expert counts history");

// Pages that hold `tokens` tokens; the caller bounds tokens by one lane's capacity.
std::uint32_t pages_for_tokens(std::int64_t tokens) {
    return static_cast<std::uint32_t>((tokens + kPageTokens - 1) / kPageTokens);
}

// The validated draft count; throws std::invalid_argument outside [0, kMaxDrafts], for an
// adaptive selection without drafts, or for a forced count without adaptive selection, above the
// draft count or too wide for a round of every lane.
std::int32_t draft_tokens(const ProgramOptions& options) {
    if (options.draft_tokens < 0 || options.draft_tokens > kMaxDrafts ||
        (options.draft_tokens == 0 && options.draft_selection == DraftSelection::Adaptive)) {
        throw std::invalid_argument("mistral5 Program: draft tokens must be in [0, " +
                                    std::to_string(kMaxDrafts) +
                                    "], and adaptive selection needs at least one");
    }
    if (options.forced_draft_tokens &&
        (options.draft_selection != DraftSelection::Adaptive || *options.forced_draft_tokens < 0 ||
         *options.forced_draft_tokens > options.draft_tokens)) {
        throw std::invalid_argument("mistral5 Program: a forced draft count requires adaptive "
                                    "selection and a count in [0, draft tokens]");
    }
    if (options.forced_draft_tokens && options.lanes >= 1 && options.lanes <= kMaxLanes &&
        *options.forced_draft_tokens > round_draft_limit(options.lanes)) {
        throw std::invalid_argument("mistral5 Program: a forced count of " +
                                    std::to_string(*options.forced_draft_tokens) + " drafts at " +
                                    std::to_string(options.lanes) + " lanes exceeds " +
                                    std::to_string(kMaxRoundColumns) + " packed columns");
    }
    if (!options.speculation_log_path.empty() && options.draft_tokens == 0) {
        throw std::invalid_argument("mistral5 Program: the speculation log requires the MTP "
                                    "drafter");
    }
    return options.draft_tokens;
}

// The pool's tokens: an explicit pool rounded up to whole pages and at least one lane's context,
// or every lane's context. Throws std::invalid_argument for invalid options.
std::int64_t pool_tokens(const ProgramOptions& options) {
    if (options.lanes < 1 || options.lanes > kMaxLanes) {
        throw std::invalid_argument("mistral5 Program: lanes must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    if (options.context_tokens < 1 || options.context_tokens > ops::kDsaMaximumCapacity) {
        throw std::invalid_argument("mistral5 Program: the context must be in [1, " +
                                    std::to_string(ops::kDsaMaximumCapacity) + "]");
    }
    if (options.prefill_chunk_tokens < 1 ||
        options.prefill_chunk_tokens > Forward::kMaxChunkTokens) {
        throw std::invalid_argument("mistral5 Program: the prefill chunk must be in [1, " +
                                    std::to_string(Forward::kMaxChunkTokens) + "]");
    }
    const std::int64_t lane_tokens =
        (options.context_tokens + kPageTokens - 1) / kPageTokens * kPageTokens;
    if (!options.kv_capacity_tokens.has_value()) { return lane_tokens * options.lanes; }
    const std::int64_t requested = *options.kv_capacity_tokens;
    if (requested < lane_tokens) {
        throw std::invalid_argument(
            "mistral5 Program: the KV pool of " + std::to_string(requested) +
            " tokens is smaller than one lane's context of " + std::to_string(lane_tokens));
    }
    return (requested + kPageTokens - 1) / kPageTokens * kPageTokens;
}

void validate_sampling(const LaneSampling& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("mistral5 Program: sampling parameters must be finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F || sampling.min_p < 0.0F ||
        sampling.min_p > 1.0F) {
        throw std::invalid_argument("mistral5 Program: top_p and min_p must be in [0, 1]");
    }
    if (sampling.suppressed_tokens.size() >
        static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("mistral5 Program: too many suppressed tokens");
    }
    for (const std::int32_t token : sampling.suppressed_tokens) {
        if (token < 0 || token >= kTokenDomain) {
            throw std::invalid_argument("mistral5 Program: a suppressed token is outside the "
                                        "token domain");
        }
    }
    if (sampling.typical_exclude < -1 || sampling.typical_exclude >= kTokenDomain) {
        throw std::invalid_argument("mistral5 Program: typical_exclude is outside the token "
                                    "domain");
    }
}

// The VRAM expert slots that leave kDeviceReserveBytes and the headroom of device memory free,
// measured after every other device allocation of the Program; capped at every record plus the
// spare promotion slots. Throws std::runtime_error when they would not exceed the spare slots.
std::int32_t measured_vram_slots(std::size_t headroom_bytes) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t reserve = Program::kDeviceReserveBytes + headroom_bytes;
    const std::size_t usable  = free_bytes > reserve ? free_bytes - reserve : 0;
    const auto slots          = static_cast<std::int64_t>(usable / ExpertResidency::kRecordBytes);
    if (slots <= ExpertResidency::kSpareSlots) {
        throw std::runtime_error(
            "mistral5 Program: " + std::to_string(usable >> 20) +
            " MiB of device memory remain for routed experts after the KV pool and the reserve, "
            "fewer than the " +
            std::to_string(ExpertResidency::kSpareSlots + 1) +
            " records it needs; lower --kv-capacity, the context or the concurrency");
    }
    return static_cast<std::int32_t>(
        std::min(slots, ExpertResidency::kRecords + ExpertResidency::kSpareSlots));
}

// The pinned host slots: the requested bytes, or every record the VRAM slots do not hold.
std::int32_t host_slots(const ProgramOptions& options, std::int32_t vram_slots) {
    const std::int64_t outside =
        ExpertResidency::kRecords - (vram_slots - ExpertResidency::kSpareSlots);
    const std::int64_t requested =
        options.expert_host_bytes.has_value()
            ? static_cast<std::int64_t>(*options.expert_host_bytes / ExpertResidency::kRecordBytes)
            : outside;
    // The residency requires a whole MoE block's experts even when VRAM holds every record.
    return static_cast<std::int32_t>(
        std::max<std::int64_t>(std::min(requested, outside), ExpertResidency::kExperts));
}

// The most rows times columns of a decode round.
std::int32_t round_width(const ProgramOptions& options) { return draft_tokens(options) + 1; }

// The trunk's matrix scales in layer order, read back from the resident model.
std::vector<float> trunk_matrix_scales(const ModelView& model) {
    std::vector<float> scales;
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        if (Geometry::ffn(block) != FfnKind::Moe) { continue; }
        const Tensor& layer = model.blocks.at(static_cast<std::size_t>(block)).moe.matrix_scales;
        const std::size_t first = scales.size();
        scales.resize(first + layer.bytes() / sizeof(float));
        CUDA_CHECK(
            cudaMemcpy(scales.data() + first, layer.data, layer.bytes(), cudaMemcpyDeviceToHost));
    }
    return scales;
}

std::unique_ptr<ExpertHelpers> start_helpers(const LoadedModel& model,
                                             const ProgramOptions& options, cudaStream_t stream) {
    if (options.expert_helper_pci.empty()) {
        if (!options.expert_counts_path.empty() || !options.expert_counts_history_path.empty()) {
            throw std::invalid_argument("mistral5 Program: expert counts are kept only with an "
                                        "expert helper");
        }
        if (options.mirror_any_expert) {
            throw std::invalid_argument("mistral5 Program: mirrors need an expert helper");
        }
        return nullptr;
    }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    const std::vector<float> scales = trunk_matrix_scales(model.view());
    return start_expert_helpers({.pci            = options.expert_helper_pci,
                                 .lanes          = options.lanes,
                                 .round_width    = round_width(options),
                                 .prefill_tokens = options.prefill_chunk_tokens,
                                 .matrix_scales  = scales,
                                 .prefill_yields = options.helper_prefill_yields,
                                 .bank_reads     = options.mirror_any_expert,
                                 .round_waits    = options.mirror_any_expert},
                                stream);
#else
    static_cast<void>(model);
    static_cast<void>(stream);
    throw std::invalid_argument("mistral5 Program: an expert helper requires a build with "
                                "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
}

bool has_prefill_forward(const ProgramOptions& options) {
    return options.overlap_prefill && !options.expert_helper_pci.empty();
}

// The rounds' compute stream, the device's own. Beside prefill steps the rounds go first.
cudaStream_t rounds_stream(const ProgramOptions& options, DeviceContext& device) {
    if (has_prefill_forward(options)) { device.raise_compute_priority(); }
    return device.stream;
}

// The storage of the MXFP8 output head, empty without it. Throws std::invalid_argument for the
// rescored head without the drafter, whose pending hidden column it samples from, and for a head
// that reads the BF16 matrix when the model left it in the artifact.
DeviceBuffer mxfp8_head_storage(const LoadedModel& model, const ProgramOptions& options) {
    if (options.output_head != OutputHead::Mxfp8 && model.view().head.data == nullptr) {
        throw std::invalid_argument("mistral5 Program: this output head reads the BF16 matrix, "
                                    "which the model was loaded without");
    }
    if (options.output_head == OutputHead::Bf16) { return {}; }
    if (options.output_head == OutputHead::Mxfp8Rescore && options.draft_tokens == 0) {
        throw std::invalid_argument("mistral5 Program: the rescored MXFP8 output head serves "
                                    "only the rounds of the MTP drafter");
    }
    return DeviceBuffer(ops::mxfp8_encoded_bytes(kVocabRows, Geometry::hidden));
}

// Reads the BF16 output head from the artifact into device memory at `destination`, with direct
// parallel reads through pinned slots. Returns after every copy has completed. Throws
// artifact::ArtifactError on a short or failed read and propagates CUDA failures.
void read_output_head(const OutputHeadFile& file, std::byte* destination,
                      const DeviceContext& device) {
    const artifact::Reader reader(file.path);
    const artifact::PinnedReadBuffers staging;
    const std::array ranges{artifact::StreamRange{.range = file.range}};
    // A chunk lies anywhere in the range. Each worker copies on its own per-thread default stream
    // and waits for the copy before its slot is read again.
    const auto consume = [&](artifact::StreamChunk chunk, std::size_t) {
        device.bind_to_current_thread();
        const auto offset =
            static_cast<std::size_t>(chunk.payload.absolute_offset - file.range.offset);
        CUDA_CHECK(cudaMemcpyAsync(destination + offset, chunk.payload.data.data(),
                                   chunk.payload.data.size(), cudaMemcpyHostToDevice,
                                   cudaStreamPerThread));
        return artifact::Reader::Completion{
            [] { CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread)); }};
    };
    static_cast<void>(reader.stream(ranges, staging.slots(), consume));
}

// The MXFP8 output head in `storage`, or nothing when the storage is empty. Mxfp8Rescore encodes
// the model's resident BF16 head. Mxfp8 encodes a device copy of the artifact's BF16 matrix that
// lives only in this call: 1.5 GiB beside the 792 MiB of the result, the head's peak, before the
// Program allocates anything else.
std::optional<Weight> encode_mxfp8_head(const LoadedModel& model, const ProgramOptions& options,
                                        const DeviceBuffer& storage, const DeviceContext& device) {
    if (storage.bytes == 0) { return std::nullopt; }
    const DeviceSpan encoded{.data = storage.p, .bytes = storage.bytes};
    if (options.output_head == OutputHead::Mxfp8Rescore) {
        return ops::mxfp8_encode(model.view().head, encoded, device.stream);
    }
    const OutputHeadFile& file = model.output_head_file();
    const std::size_t bytes = static_cast<std::size_t>(kVocabRows) *
                              static_cast<std::size_t>(Geometry::hidden) * dtype_size(DType::BF16);
    if (file.range.bytes != bytes) {
        throw std::logic_error("mistral5 Program: the artifact's output head is not BF16 "
                               "[vocab_rows,H]");
    }
    const DeviceBuffer bf16(bytes);
    read_output_head(file, static_cast<std::byte*>(bf16.p), device);
    // mxfp8_encode returns with its kernel complete, so the matrix may go.
    return ops::mxfp8_encode(Tensor(bf16.p, DType::BF16, {Geometry::hidden, kVocabRows}), encoded,
                             device.stream);
}

// Prefill steps at least this wide route enough to one tail record that a staged copy pays
// (plans/mistral5-nano-helper.md, Section 3.2).
constexpr std::size_t kStagingChunkTokens = 4096;
// How soon the idle Engine looks again at background copies in flight.
constexpr std::chrono::milliseconds kRefillPoll{1};
constexpr std::chrono::minutes kCountsSaveInterval{5};
constexpr std::chrono::minutes kCacheLogInterval{1};
// Background copies under way beside prefill work: about one per round, since a copy from the host
// takes until the next settlement and one from a helper's bank until the one after.
constexpr std::int32_t kSlowRefill     = 1;
constexpr std::int32_t kSlowBankRefill = 2;

} // namespace

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : stream_(rounds_stream(options, device)), draft_tokens_(draft_tokens(options)),
      draft_selection_(options.draft_selection),
      mxfp8_head_storage_(mxfp8_head_storage(model, options)),
      mxfp8_head_(encode_mxfp8_head(model, options, mxfp8_head_storage_, device)),
      state_(options.lanes, options.context_tokens, pool_tokens(options),
             draft_tokens_ > 0 ? MtpExecution::Enabled : MtpExecution::Disabled),
      helpers_(start_helpers(model, options, device.stream)),
      // Beside a Forward for prefill it runs only the rounds, whose columns every Forward has room
      // for.
      forward_(
          model.view(), state_, has_prefill_forward(options) ? 1 : options.prefill_chunk_tokens,
          device.stream, helpers_.get(), {},
          ForwardHead{.mode = options.output_head, .mxfp8 = mxfp8_head_ ? &*mxfp8_head_ : nullptr}),
      extents_(state_.pool(), device.stream, device.copy_stream),
      controls_(static_cast<std::size_t>(options.lanes)),
      mask_staging_(sizeof(std::uint32_t) *
                    static_cast<std::size_t>(State::kAllowedTokenWordStride) *
                    static_cast<std::size_t>(options.lanes)),
      chain_(static_cast<std::uint32_t>(options.lanes), options.context_tokens),
      forced_arm_(options.forced_draft_tokens),
      speculation_log_(options.speculation_log_path.empty()
                           ? nullptr
                           : std::make_unique<runtime::ChainLog>(options.speculation_log_path,
                                                                 "speculation log")) {
    if (has_prefill_forward(options)) {
        StreamSms sms;
        if (options.overlap_prefill_sms != 0) {
            prefill_sms_.emplace(options.overlap_prefill_sms);
            sms = {.partition = &*prefill_sms_, .side = SmPartition::Side::Limited};
        }
        prefill_stream_.emplace(StreamPriority::Lowest, sms);
        // A prompt's last column comes from the BF16 head unless the MXFP8 copy is the only head.
        prefill_forward_.emplace(
            model.view(), state_, options.prefill_chunk_tokens, prefill_stream_->get(),
            helpers_.get(), ForwardStreams{.side = StreamPriority::Lowest, .sms = sms},
            options.output_head == OutputHead::Mxfp8
                ? ForwardHead{.mode = OutputHead::Mxfp8, .mxfp8 = &*mxfp8_head_}
                : ForwardHead{});
        prefill_worker_.emplace(device.device);
    }
    place_experts(model, options);
    if (speculation_log_) {
        const runtime::ChainLogRecord start =
            runtime::ChainLogStart{.backend        = runtime::ChainLogBackend::Mtp,
                                   .selection      = draft_selection_ == DraftSelection::Adaptive
                                                         ? runtime::ChainLogSelection::Adaptive
                                                         : runtime::ChainLogSelection::Fixed,
                                   .ceiling        = static_cast<std::uint32_t>(draft_tokens_),
                                   .lanes          = static_cast<std::uint32_t>(options.lanes),
                                   .context_tokens = options.context_tokens};
        speculation_log_->submit(std::span(&start, 1));
    }
}

Program::~Program() {
    try {
        join_prefill_work();
    } catch (...) {
        // Only the wait itself can throw, on a broken lock: the step may still use every member.
        std::terminate();
    }
    forward_.drain();
    if (prefill_forward_) { prefill_forward_->drain(); }
    save_expert_counts();
    if (counts_history_) {
        try {
            counts_history_->finish(expert_use_totals(cache_->prefill_lookup_counts()),
                                    ExpertCountsHistory::Clock::now());
        } catch (const std::exception& error) {
            std::clog << "warning: expert counts history: " << error.what() << '\n';
        }
    }
}

void Program::place_experts(const LoadedModel& model, const ProgramOptions& options) {
    const std::int32_t slots = measured_vram_slots(options.kv_capacity_headroom_bytes);
    if (!helpers_) {
        residency_ = std::make_unique<ExpertResidency>(
            model.expert_records(), slots, host_slots(options, slots), state_.mtp(),
            extents_.slot_addresses(), extents_.slots_per_extent());
        store_       = residency_.get();
        flex_demand_ = plan_flex_demand(*residency_, extents_);
        return;
    }
    if (!options.expert_counts_path.empty()) { counts_file_.emplace(options.expert_counts_path); }
    const std::vector<std::uint64_t> compiled(Geometry::expert_placement_prior.begin(),
                                              Geometry::expert_placement_prior.end());
    const std::vector<double> use =
        counts_file_ ? blended_expert_use(compiled, counts_file_->stored()) : expert_use(compiled);

    ExpertCacheOptions cache;
    const std::int32_t fixed_part = cache.cache.fixed_slots;
    for (std::size_t h = 0; options.mirror_any_expert && h < helpers_->count(); ++h) {
        cache.bank_readers.push_back(helpers_->bank_reader(h));
        mirrors_any_ = true;
        // There are more candidates than slots, so what a mirror is worth decides.
        cache.cache.balance_layers = true;
    }
    const auto draft_head =
        static_cast<std::int32_t>(drafter_enabled() ? kRoutedRecords - kTrunkRecords : 0);
    if (slots < draft_head + fixed_part) {
        throw std::runtime_error(
            "mistral5 Program: device memory for " + std::to_string(slots) +
            " routed experts remains after the KV pool and the reserve, fewer than the " +
            std::to_string(draft_head + fixed_part) +
            " that the draft head and the expert cache need; lower --kv-capacity, the context or "
            "the concurrency");
    }
    std::vector<ExpertHelperShare> shares;
    for (std::size_t h = 0; h < helpers_->count(); ++h) {
        shares.push_back({.records = helpers_->bank_records(h), .work = 1.0});
    }
    placement_ = plan_expert_placement(
        {.use             = use,
         .mtp             = state_.mtp(),
         .primary_records = std::min<std::int64_t>(slots - fixed_part, kRoutedRecords),
         .helpers         = shares,
         .host_copies =
             static_cast<std::int64_t>(options.expert_host_bytes.value_or(kDefaultHelperCopyBytes) /
                                       ExpertResidency::kRecordBytes)});
    primary_slots_ = slots;

    const std::uint64_t pinned = ExpertCacheResidency::host_pool_bytes(placement_, state_.mtp());
    if (const HostMemoryBudget budget = host_memory_budget();
        pinned > budget.bytes() || kHelperHostReserveBytes > budget.bytes() - pinned) {
        throw std::runtime_error(
            "mistral5 Program: the routed experts' " + std::to_string(pinned >> 20) +
            " MiB of pinned host memory must leave " +
            std::to_string(kHelperHostReserveBytes >> 20) + " MiB of the " +
            std::to_string(budget.bytes() >> 20) + " MiB still available after " +
            std::to_string(options.pinned_chat_bytes >> 20) +
            " MiB were pinned for chats; lower --expert-ram-capacity or --kv-ram-capacity");
    }
    helpers_->load(model.expert_records(), placement_);
    forward_.place_experts(placement_);
    prefill_forward().place_experts(placement_);
    cache.primary_slots = slots;
    cache_ = std::make_unique<ExpertCacheResidency>(model.expert_records(), placement_, use, cache,
                                                    state_.mtp(), extents_.slot_addresses(),
                                                    extents_.slots_per_extent(), stream_);
    store_ = cache_.get();
    if (!options.expert_counts_history_path.empty()) {
        counts_history_.emplace(options.expert_counts_history_path,
                                ExpertCountsHistory::Clock::now());
        history_cut_ = std::chrono::steady_clock::now();
    }
}

const ExpertResidency& Program::experts() const {
    if (!residency_) {
        throw std::logic_error("mistral5 Program: the experts are placed over a helper");
    }
    return *residency_;
}

ExpertResidencyStats Program::expert_stats() const noexcept {
    if (!cache_) { return residency_->stats(); }
    const auto lookups = [this](ExpertTraffic traffic) {
        const ExpertCacheUses& uses = cache_->uses(traffic);
        return ExpertLookupStats{.vram_hits    = uses.homes,
                                 .copy_hits    = uses.tail_copies + uses.mirrors,
                                 .promotions   = uses.demand_copies,
                                 .mapped_reads = uses.mapped_reads};
    };
    ExpertResidencyStats out;
    out.decode  = lookups(ExpertTraffic::Decode);
    out.prefill = lookups(ExpertTraffic::Prefill);
    return out;
}

FlexDemand Program::flex_demand() const noexcept {
    if (!cache_) { return flex_demand_; }
    return {.extents = std::min(cache_->demand_extents(), extents_.extents())};
}

void Program::publish_experts() {
    if (!cache_) { return; }
    cache_->publish(stream_);
    std::array<std::span<const std::uint32_t>, kMaxExpertHelpers> masks;
    for (std::size_t h = 0; h < helpers_->count(); ++h) {
        masks.at(h) = cache_->helper_mask(helper_home(h));
    }
    forward_.publish_split_masks(std::span(masks).first(helpers_->count()));
}

void Program::log_cache_uses() {
    const auto now = std::chrono::steady_clock::now();
    // The first report covers the first minute with rounds.
    if (next_cache_log_ == std::chrono::steady_clock::time_point{}) {
        next_cache_log_ = now + kCacheLogInterval;
    }
    if (now < next_cache_log_) { return; }
    next_cache_log_                          = now + kCacheLogInterval;
    const ExpertCacheUses uses               = cache_->uses(ExpertTraffic::Decode);
    const mistral5::ExpertCachePolicy& cache = cache_->policy();
    const ExpertCacheUses before             = std::exchange(uses_logged_, uses);
    const std::uint64_t fills                = cache.stats().fills;
    std::int32_t shares                      = 0;
    for (std::int32_t layer = 0; layer < Geometry::moe_blocks; ++layer) {
        shares += cache.mirror_share(layer);
    }
    const RoundWaits waits = std::exchange(waits_, {});
    std::clog << "mistral5 expert uses since the last report: " << uses.homes - before.homes
              << " at home on the primary (draft head included), " << uses.mirrors - before.mirrors
              << " mirrors, " << uses.helper - before.helper << " on the helper, "
              << uses.tail_copies - before.tail_copies << " cached tail, "
              << uses.demand_copies - before.demand_copies << " copied on demand, "
              << uses.mapped_reads - before.mapped_reads << " read from host RAM; "
              << fills - std::exchange(fills_logged_, fills) << " background copies, "
              << cache.held_slots() << " slots";
    if (waits.rounds != 0) {
        const auto rounds = static_cast<double>(waits.rounds);
        std::clog << "; the primary waited for the helper in "
                  << 100.0 * static_cast<double>(waits.layers) / (rounds * Geometry::moe_blocks)
                  << " % of the layers, " << waits.us / rounds << " us per round, and computes "
                  << 100 * shares /
                         (Geometry::moe_blocks * mistral5::ExpertCachePolicy::kMirrorShares)
                  << " % of the mirrors";
    }
    std::clog << '\n';
}

void Program::release_staging(Lane lane) {
    if (staging_lane_ != lane) { return; }
    staging_      = ExpertStaging{};
    staging_lane_ = std::nullopt;
}

void Program::save_expert_counts() noexcept {
    if (!counts_file_ || !cache_) { return; }
    try {
        counts_file_->save(cache_->lookup_counts());
    } catch (const std::exception& error) {
        // Placement advice for the next start: losing it must not end the server.
        std::clog << "warning: " << error.what() << '\n';
    }
    counts_saved_ = std::chrono::steady_clock::now();
}

ExpertUseTotals Program::expert_use_totals(std::span<const std::uint64_t> prefill) const {
    return {.draft_routes   = cache_->draft_lookup_counts(),
            .draft_uses     = cache_->draft_use_counts(),
            .prefill_routes = prefill};
}

void Program::cut_expert_history() {
    if (!counts_history_) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (now - history_cut_ < kHistoryInterval) { return; }
    history_cut_ = now;
    counts_history_->cut(expert_use_totals(cache_->prefill_lookup_counts()),
                         ExpertCountsHistory::Clock::now());
}

void Program::note_lifecycle() {
    ++membership_;
    if (!chain_.pending()) { chain_.interrupt(); }
}

void Program::force_adaptive_arm(std::optional<std::int32_t> arm) {
    if (!uses_online_draft_picker() ||
        (arm && (*arm < 0 || *arm > draft_tokens_ || *arm > round_draft_limit(state_.lanes())))) {
        throw std::invalid_argument("mistral5 forced adaptive arm requires adaptive MTP and K in "
                                    "[0, draft tokens] within the round's packed columns");
    }
    forced_arm_ = arm;
    note_lifecycle();
}

Program::LaneControl& Program::open_control(Lane lane) {
    if (!state_.is_open(lane)) {
        throw std::out_of_range("mistral5 Program: lane " + std::to_string(lane) + " is not open");
    }
    return controls_.at(static_cast<std::size_t>(lane));
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!state_.can_open(reserve_tokens)) { return std::nullopt; }
    join_prefill_work();
    // can_open bounds reserve_tokens by the lane capacity, which fits a page count.
    extents_.make_room(pages_for_tokens(reserve_tokens), *store_);
    const std::optional<Lane> lane = state_.open(reserve_tokens, stream_);
    if (!lane.has_value()) { return std::nullopt; }
    controls_.at(static_cast<std::size_t>(*lane)) = LaneControl{
        .phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false, .speculative = {}};
    initialize_speculative(*lane, RestorePhase::Prompt, nullptr);
    note_lifecycle();
    return lane;
}

void Program::initialize_speculative(Lane lane, RestorePhase phase,
                                     const SpeculativeStats* cumulative_stats) {
    LaneControl& control = open_control(lane);
    if (!drafter_enabled()) {
        control.speculative = {};
        return;
    }
    if (phase == RestorePhase::Decoding && cumulative_stats != nullptr) {
        // A live resume: the evidence came with the continuation image.
        control.speculative = *cumulative_stats;
        return;
    }
    // Drafts are greedy argmax whatever the target law, but acceptance depends on the target's
    // law, which the evidence records.
    const LaneSampling& sampling = control.sampling;
    runtime::chain_reset(state_.mtp_lane(lane).adaptive,
                         runtime::adaptive_draft_law(sampling.temperature, sampling.p_less));
    control.speculative = SpeculativeStats{
        .backend      = SpeculativeBackend::Mtp,
        .enabled      = true,
        .draft_window = static_cast<std::uint32_t>(draft_tokens_),
    };
    control.speculative.accepted_per_position.assign(kMaxDrafts, 0);
    control.speculative.rounds_per_draft.assign(kMaxDrafts + 1, 0);
}

void Program::close_lane(Lane lane) {
    LaneControl& control = open_control(lane);
    if (open_prefill_ && open_prefill_->lane == lane) { drop_prefill_step(); }
    // Another lane's step reads the staging slots that this lane's prefill holds.
    if (staging_lane_ == lane) { join_prefill_work(); }
    release_staging(lane);
    state_.close(lane, stream_);
    control = LaneControl{};
    extents_.give_back(*store_);
    note_lifecycle();
}

void Program::resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens) {
    static_cast<void>(open_control(lane));
    // Another lane's step reads none of the pages given up or taken from the free ones, only the
    // expert copies in extents that make_room would take back from the cache.
    const std::uint64_t wanted =
        pages_for_tokens(std::clamp<std::int64_t>(reserve_tokens, 1, state_.lane_capacity()));
    const bool takes_extents =
        wanted > std::uint64_t{state_.pages(lane).mapped_page_count()} + state_.pool().free_pages();
    if (takes_extents || staging_lane_ == lane || (open_prefill_ && open_prefill_->lane == lane)) {
        join_prefill_work();
    }
    release_staging(lane);
    // State::resize keeps at most the pages of the new reservation and maps up to it. Extents are
    // taken back only for a resize it accepts; it throws for the others before any page moves.
    if (reserve_tokens >= 1 && reserve_tokens <= state_.lane_capacity() && frontier >= 0 &&
        frontier <= reserve_tokens && frontier <= state_.committed(lane)) {
        const std::uint32_t pages  = pages_for_tokens(reserve_tokens);
        const std::uint32_t mapped = state_.pages(lane).mapped_page_count();
        if (pages > mapped) { extents_.make_room(pages - mapped, *store_); }
    }
    state_.resize(lane, frontier, reserve_tokens, stream_);
    extents_.give_back(*store_);
    note_lifecycle();
}

void Program::reuse_lane(Lane lane, std::int64_t reserve_tokens,
                         std::span<const std::int32_t> prefix, const LaneSampling& sampling,
                         const void* image, [[maybe_unused]] RestorePhase phase) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    if (prefix.empty() || prefix.size() > static_cast<std::size_t>(state_.committed(lane)) ||
        (image == nullptr && prefix.size() != static_cast<std::size_t>(state_.committed(lane)))) {
        throw std::logic_error("mistral5 reuse requires an exact continuation image");
    }
    resize_lane(lane, static_cast<std::int32_t>(prefix.size()), reserve_tokens);
    if (image != nullptr) { state_.unpack_continuation(lane, image, stream_); }
    state_.reset_sampling(lane, stream_);
    control = LaneControl{
        .phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false, .speculative = {}};
    // Another request: its drafting statistics and evidence start afresh.
    initialize_speculative(lane, RestorePhase::Prompt, nullptr);
    note_lifecycle();
}

void Program::restore_lane(Lane lane, std::span<const std::int32_t> prefix,
                           const LaneSampling& sampling, const void* image, RestorePhase phase,
                           const SpeculativeStats* cumulative_stats) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    if ((cumulative_stats != nullptr &&
         (phase != RestorePhase::Decoding || cumulative_stats->enabled != drafter_enabled())) ||
        control.phase != LanePhase::Prompt || state_.committed(lane) != 0 || image == nullptr ||
        prefix.empty() || static_cast<std::int64_t>(prefix.size()) > state_.reserved_tokens(lane)) {
        throw std::logic_error("mistral5 restore requires an empty lane and a complete image");
    }
    join_prefill_work();
    state_.unpack_continuation(lane, image, stream_);
    state_.advance(lane, static_cast<std::int32_t>(prefix.size()));
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase       = phase == RestorePhase::Decoding ? LanePhase::Decoding
                                                                         : LanePhase::Prompt,
                          .sampling    = sampling,
                          .mask_armed  = false,
                          .speculative = {}};
    initialize_speculative(lane, phase, cumulative_stats);
    note_lifecycle();
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    const auto law = runtime::adaptive_draft_law(sampling.temperature, sampling.p_less);
    if (drafter_enabled() && pending_round_ && state_.mtp_lane(lane).adaptive.law != law) {
        throw std::logic_error("mistral5 cannot change the sampling law mid-round");
    }
    control.sampling = sampling;
    // A law change is a request-control operation at a settled boundary: the evidence learned
    // under the previous law does not describe the new one. The same law keeps it.
    if (drafter_enabled() && state_.mtp_lane(lane).adaptive.law != law) {
        runtime::chain_reset(state_.mtp_lane(lane).adaptive, law);
        note_lifecycle();
    }
}

void Program::set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                                 const qwen3_6::OutputSession* output) {
    LaneControl& control = open_control(lane);
    if (words.size() != static_cast<std::size_t>(kAllowedTokenWords)) {
        throw std::invalid_argument("mistral5 Program: an eligibility mask holds " +
                                    std::to_string(kAllowedTokenWords) + " words");
    }
    // Bits past the token domain in the last word are ignored by the sampler.
    constexpr std::uint32_t kLastWordBits =
        kTokenDomain % 32 == 0 ? ~0U : (1U << (kTokenDomain % 32)) - 1U;
    const bool any =
        std::any_of(words.begin(), words.end() - 1, [](std::uint32_t word) { return word != 0; }) ||
        (words.back() & kLastWordBits) != 0;
    if (!any) {
        throw std::invalid_argument("mistral5 Program: an eligibility mask must allow a "
                                    "token");
    }
    // Staged on the host; upload_masks copies it before the next sampling call. Sampling calls
    // synchronize before returning, so no transfer out of the staging is in flight here.
    std::ranges::copy(words, static_cast<std::uint32_t*>(mask_staging_.data()) +
                                 static_cast<std::size_t>(lane) * State::kAllowedTokenWordStride);
    control.mask_armed  = true;
    control.mask_output = output;
    masks_staged_.set(static_cast<std::size_t>(lane));
}

void Program::upload_masks() {
    // The lanes' masks follow each other in the staging as they do on the device, so each run of
    // neighbouring staged lanes is one transfer. A sampling configuration names a lane's mask only
    // while it is armed, and arming stages it, so the other lanes' stale words are never read.
    constexpr auto kStride   = static_cast<std::size_t>(State::kAllowedTokenWordStride);
    const auto* const staged = static_cast<const std::uint32_t*>(mask_staging_.data());
    for (std::size_t lane = 0; lane < masks_staged_.size();) {
        if (!masks_staged_.test(lane)) {
            ++lane;
            continue;
        }
        const std::size_t first = lane;
        while (lane < masks_staged_.size() && masks_staged_.test(lane)) { ++lane; }
        // A kernel copies them, as Forward's inputs of a round.
        constexpr std::size_t kMaskBytes = kStride * sizeof(std::uint32_t);
        copy_device_rows_async(state_.allowed_tokens(static_cast<Lane>(first)), kMaskBytes,
                               staged + first * kStride, kMaskBytes, kMaskBytes, lane - first,
                               stream_);
    }
    masks_staged_.reset();
}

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
    start_prefill_step(lane, remaining, token_limit, tail);
    return finish_prefill_step();
}

void Program::start_prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                 std::int32_t token_limit, PrefillTail tail) {
    if (open_prefill_) {
        throw std::logic_error("mistral5 Program: the previous prefill step was not finished");
    }
    const LaneControl& control = open_control(lane);
    if (control.phase != LanePhase::Prompt) {
        throw std::logic_error("mistral5 Program: lane " + std::to_string(lane) +
                               " has completed its prompt");
    }
    if (remaining.empty() || static_cast<std::int64_t>(remaining.size()) >
                                 state_.reserved_tokens(lane) - state_.committed(lane)) {
        throw std::out_of_range("mistral5 Program: the remaining prompt is empty or exceeds the "
                                "lane's reservation");
    }
    if (token_limit < 0) {
        throw std::invalid_argument("mistral5 Program: a negative prefill token limit");
    }
    note_lifecycle();
    std::size_t count =
        std::min(remaining.size(), static_cast<std::size_t>(prefill_chunk_tokens()));
    if (token_limit > 0) { count = std::min(count, static_cast<std::size_t>(token_limit)); }
    const bool complete = count == remaining.size();
    // One prefill at a time holds staging slots; another one that interrupts it uses them too.
    if (cache_ && !staging_lane_ && count >= kStagingChunkTokens) {
        staging_      = cache_->begin_staging(stream_);
        staging_lane_ = lane;
    }
    // The completing step captures the tail it samples from; an internal boundary only on request.
    const ChunkTail chunk_tail =
        complete || tail == PrefillTail::Capture ? ChunkTail::Capture : ChunkTail::Skip;
    const std::span<const std::int32_t> tokens = remaining.first(count);
    const OpenPrefill step{
        .lane = lane, .consumed = static_cast<std::int32_t>(count), .complete = complete};
    if (!prefill_forward_) {
        // An internal step reports only its host count; its device work stays in stream order.
        static_cast<void>(forward_.prefill(lane, tokens, *store_, chunk_tail));
        if (cache_) { cache_->end_prefill_step(); }
        open_prefill_ = step;
        return;
    }
    order_prefill_stream();
    cache_->begin_prefill_step();
    prefill_worker_->start([this, lane, tokens, chunk_tail] {
        // Returns with its work complete on both cards (Forward, expert helpers).
        static_cast<void>(prefill_forward_->prefill(lane, tokens, *store_, chunk_tail));
    });
    open_prefill_ = step;
}

bool Program::prefill_step_finished() const {
    return open_prefill_ &&
           (!prefill_worker_ || !prefill_worker_->started() || prefill_worker_->finished());
}

void Program::order_prefill_stream() {
    if (!prefill_stream_) { return; }
    CUDA_CHECK(cudaEventRecord(before_prefill_.get(), stream_));
    CUDA_CHECK(cudaStreamWaitEvent(prefill_stream_->get(), before_prefill_.get(), 0));
    // The step may continue a lane whose last decode round is still being folded.
    state_.join_fold(prefill_stream_->get());
}

void Program::join_prefill_work() {
    if (!prefill_worker_ || !prefill_worker_->started()) { return; }
    try {
        prefill_worker_->join();
    } catch (...) {
        prefill_failure_ = std::current_exception();
        cache_->fail(prefill_failure_);
    }
    cache_->end_prefill_step();
}

void Program::drop_prefill_step() {
    join_prefill_work();
    open_prefill_.reset();
}

PrefillStep Program::finish_prefill_step() {
    if (!open_prefill_) { throw std::logic_error("mistral5 Program: no prefill step was started"); }
    join_prefill_work();
    const OpenPrefill open = *std::exchange(open_prefill_, std::nullopt);
    if (prefill_failure_) { std::rethrow_exception(prefill_failure_); }
    PrefillStep step;
    if (open.complete) { step = finish_prompt(open.lane); }
    step.consumed = open.consumed;
    return step;
}

PrefillStep Program::finish_prompt(Lane lane) {
    LaneControl& control = open_control(lane);
    if (control.phase != LanePhase::Prompt || state_.committed(lane) == 0) {
        throw std::logic_error("mistral5 finalization requires a complete prompt frontier");
    }
    release_staging(lane);
    note_lifecycle();
    upload_masks();
    const SampledRows rows =
        forward_.sample_retained(lane, sampling_config(lane), control.sampling.top_logprobs);
    control.mask_armed  = false;
    control.mask_output = nullptr;
    control.phase       = LanePhase::Decoding;
    PrefillStep step;
    step.complete     = true;
    step.next_token   = rows.tokens[0];
    step.next_logprob = rows.logprobs[0];
    if (control.sampling.top_logprobs) {
        std::copy_n(rows.top_ids.begin(), kTopLogprobs, step.top_ids.begin());
        std::copy_n(rows.top_logprobs.begin(), kTopLogprobs, step.top_logprobs.begin());
    }
    return step;
}

RoundRows Program::decode_round(std::span<const Lane> lanes, std::span<const std::int32_t> anchors,
                                std::span<const std::uint32_t> output_limits,
                                RoundLogprobs logprobs,
                                runtime::AdaptiveTimingSample timing_sample) {
    if (drafter_enabled()) {
        return speculative_round(lanes, anchors, output_limits, logprobs, timing_sample);
    }
    if (pending_round_ || lanes.empty() ||
        lanes.size() > static_cast<std::size_t>(state_.lanes()) || anchors.size() != lanes.size() ||
        output_limits.size() != lanes.size()) {
        throw std::invalid_argument("mistral5 decode round has invalid membership or pending "
                                    "state");
    }
    const std::size_t rows = lanes.size();
    std::array<ops::SamplingConfig, kMaxLanes> configs{};
    std::array<std::int32_t, kMaxLanes> positions{};
    std::array<std::int32_t, kMaxLanes> report{};
    for (std::size_t row = 0; row < rows; ++row) {
        const Lane lane = lanes[row];
        if (open_control(lane).phase != LanePhase::Decoding || output_limits[row] == 0) {
            throw std::logic_error("mistral5 round row is not decode-ready");
        }
        configs.at(row) = sampling_config(lane);
        // The RNG of a row is keyed by the position of the token whose distribution it samples:
        // the anchor's.
        positions.at(row) = state_.committed(lane);
        report.at(row)    = logprobs == RoundLogprobs::Report ? 1 : 0;
    }
    upload_masks();
    publish_experts();
    SampledRows sampled;
    try {
        forward_.decode(lanes, anchors, *store_);
        sampled = forward_.sample(std::span(configs).first(rows), std::span(positions).first(rows),
                                  std::span(report).first(rows), ops::kSamplePurposeDecode);
    } catch (...) {
        if (cache_) { cache_->fail(std::current_exception()); }
        throw;
    }
    const std::size_t ranked = rows * static_cast<std::size_t>(kTopLogprobs);
    for (std::size_t row = 0; row < rows; ++row) {
        auto& control       = controls_.at(static_cast<std::size_t>(lanes[row]));
        control.mask_armed  = false;
        control.mask_output = nullptr;
    }
    std::copy_n(sampled.tokens.begin(), rows, round_tokens_.begin());
    std::fill_n(round_counts_.begin(), rows, 1);
    if (logprobs == RoundLogprobs::Report) {
        std::copy_n(sampled.logprobs.begin(), rows, round_logprobs_.begin());
        std::copy_n(sampled.top_ids.begin(), ranked, round_top_ids_.begin());
        std::copy_n(sampled.top_logprobs.begin(), ranked, round_top_logprobs_.begin());
    }
    pending_round_ = true;
    pending_rows_  = static_cast<std::int32_t>(rows);
    return RoundRows{
        .width        = 1,
        .tokens       = std::span<const std::int32_t>(round_tokens_).first(rows),
        .counts       = std::span<const std::int32_t>(round_counts_).first(rows),
        .row_errors   = {},
        .logprobs     = std::span<const float>(round_logprobs_).first(rows),
        .top_ids      = std::span<const std::int32_t>(round_top_ids_).first(ranked),
        .top_logprobs = std::span<const float>(round_top_logprobs_).first(ranked),
    };
}

void Program::resolve_round(std::span<const std::int32_t> counts,
                            std::span<const std::uint64_t> request_ids) {
    if (!pending_round_ || counts.size() != static_cast<std::size_t>(pending_rows_) ||
        (!request_ids.empty() && request_ids.size() != counts.size())) {
        throw std::logic_error("mistral5 resolution does not match its pending packet");
    }
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (counts[row] < 0 || counts[row] > round_counts_.at(row)) {
            throw std::invalid_argument("mistral5 resolution exceeds its licensed packet");
        }
    }
    if (drafter_enabled()) { resolve_speculative(counts, request_ids); }
    if (cache_) {
        // Both cards have finished the round, whatever the Engine publishes of it.
        const mistral5::RoundUse round = forward_.round_use();
        const std::int32_t slow        = mirrors_any_ ? kSlowBankRefill : kSlowRefill;
        cache_->settle(round,
                       background_copies_ ? std::numeric_limits<std::int32_t>::max()
                       : slow_refill_     ? slow
                                          : 0,
                       stream_);
        round_settled_ = true;
        waits_.rounds += round.waits_us.empty() ? 0 : 1;
        for (const float wait : round.waits_us) {
            waits_.us += wait;
            waits_.layers += wait > mistral5::ExpertCacheConfig{}.min_wait_us ? 1 : 0;
        }
        log_cache_uses();
        if (counts_history_) { counts_history_->add_round(round, pending_rows_); }
        cut_expert_history();
    }
    pending_round_ = false;
}

std::int32_t Program::choose_drafts(std::span<const Lane> lanes, std::span<const std::int32_t> room,
                                    bool exchange, runtime::AdaptiveTimingSample timing_sample) {
    pending_chain_     = false;
    pending_legal_max_ = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        pending_caps_.at(row) = static_cast<std::uint32_t>(room[row]);
        pending_legal_max_    = std::max(pending_legal_max_, pending_caps_.at(row));
    }
    if (draft_selection_ == DraftSelection::Fixed || forced_arm_) {
        // Fixed and forced counts keep their width until every row is root-only; output clipping
        // alone must not change a symmetric proposal's width. A fixed count too wide for this many
        // rows is lowered; a forced one fits a round of every lane.
        if (pending_legal_max_ == 0) { return 0; }
        return forced_arm_.value_or(
            std::min(draft_tokens_, round_draft_limit(static_cast<std::int32_t>(lanes.size()))));
    }
    std::array<runtime::ChainRow<static_cast<std::uint32_t>(kMaxDrafts)>, kMaxLanes> rows{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        rows.at(row) = {.evidence = &state_.mtp_lane(lanes[row]).adaptive,
                        .cap      = pending_caps_.at(row)};
    }
    pending_chain_ = true;
    return static_cast<std::int32_t>(
        chain_
            .choose(std::span<const runtime::ChainRow<static_cast<std::uint32_t>(kMaxDrafts)>>(rows)
                        .first(lanes.size()),
                    pending_legal_max_, pending_length_, exchange, membership_, timing_sample)
            .arm);
}

RoundRows Program::speculative_round(std::span<const Lane> lanes,
                                     std::span<const std::int32_t> anchors,
                                     std::span<const std::uint32_t> output_limits,
                                     RoundLogprobs logprobs,
                                     runtime::AdaptiveTimingSample timing_sample) {
    if (pending_round_ || lanes.empty() ||
        lanes.size() > static_cast<std::size_t>(state_.lanes()) || anchors.size() != lanes.size() ||
        output_limits.size() != lanes.size()) {
        throw std::invalid_argument("mistral5 decode round has invalid membership or pending "
                                    "state");
    }
    round_started_ = std::chrono::steady_clock::now();
    // pending_lanes_ still holds the previous round's compact lanes.
    if (lanes.size() != previous_rows_ ||
        !std::equal(lanes.begin(), lanes.end(), pending_lanes_.begin())) {
        ++membership_;
    }
    previous_rows_         = lanes.size();
    const std::size_t rows = lanes.size();
    std::array<ops::SamplingConfig, kMaxLanes> configs{};
    std::array<const qwen3_6::OutputSession*, kMaxLanes> outputs{};
    std::array<std::int32_t, kMaxLanes> report{};
    std::array<std::int32_t, kMaxLanes> room{};
    // The round's ceiling bounds every row's room, so the picker, the statistics and the log all
    // work with the count that can run.
    const std::int32_t ceiling =
        std::min(draft_tokens_, round_draft_limit(static_cast<std::int32_t>(rows)));
    std::int32_t length = 0;
    bool exchange       = false;
    for (std::size_t row = 0; row < rows; ++row) {
        const Lane lane            = lanes[row];
        const LaneControl& control = open_control(lane);
        if (control.phase != LanePhase::Decoding || output_limits[row] == 0) {
            throw std::logic_error("mistral5 round row is not decode-ready");
        }
        configs.at(row) = sampling_config(lane);
        outputs.at(row) = control.mask_armed ? control.mask_output : nullptr;
        report.at(row)  = logprobs == RoundLogprobs::Report ? 1 : 0;
        const std::int64_t funded =
            state_.reserved_tokens(lane) - static_cast<std::int64_t>(state_.committed(lane));
        if (funded < 1) { throw std::logic_error("mistral5 round row has no funded slot"); }
        // Raw masks and active cycle exclusions describe only the root distribution.
        const bool root_only = configs.at(row).allowed_token_words != nullptr &&
                               (outputs.at(row) == nullptr || configs.at(row).typical_exclude >= 0);
        room.at(row)         = root_only ? 0
                                         : static_cast<std::int32_t>(std::min<std::int64_t>(
                                               {static_cast<std::int64_t>(output_limits[row]) - 1,
                                                funded - 1, static_cast<std::int64_t>(ceiling)}));
        length               = std::max(length, state_.committed(lane));
        // A session-backed row puts the round on the mask-exchange path (Forward::speculate
        // exchanges masks at every positive count), a price cell of its own.
        exchange = exchange || outputs.at(row) != nullptr;
    }
    pending_length_      = length;
    pending_exchange_    = exchange;
    const std::int32_t k = choose_drafts(lanes, std::span<const std::int32_t>(room).first(rows),
                                         exchange, timing_sample);
    for (std::size_t row = 0; row < rows; ++row) {
        pending_extents_.at(row) = std::min(k, room.at(row));
        if (speculation_log_ && uses_online_draft_picker()) {
            const auto& evidence = state_.mtp_lane(lanes[row]).adaptive;
            pending_predicted_.at(row) =
                runtime::chain_row_yield(evidence, static_cast<std::uint32_t>(k),
                                         pending_caps_.at(row))
                    .tokens;
            pending_first_hop_.at(row) = runtime::chain_first_hop(evidence);
        }
    }
    std::ranges::copy(lanes, pending_lanes_.begin());
    SpeculativeRows packet;
    try {
        upload_masks();
        publish_experts();
        packet = forward_.speculate(lanes, anchors, std::span(configs).first(rows), k,
                                    std::span<const std::int32_t>(pending_extents_).first(rows),
                                    std::span(report).first(rows), std::span(outputs).first(rows),
                                    *store_);
    } catch (...) {
        if (cache_) { cache_->fail(std::current_exception()); }
        // A failed round charges its work and teaches no acceptance.
        if (pending_chain_) {
            std::array<runtime::ChainOutcome<static_cast<std::uint32_t>(kMaxDrafts)>, kMaxLanes>
                outcomes{};
            for (std::size_t row = 0; row < rows; ++row) {
                outcomes.at(row).evidence = &state_.mtp_lane(lanes[row]).adaptive;
            }
            chain_.resolve(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - round_started_)
                    .count(),
                timing_sample,
                std::span<const runtime::ChainOutcome<static_cast<std::uint32_t>(kMaxDrafts)>>(
                    outcomes)
                    .first(rows));
            pending_chain_ = false;
        }
        throw;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        auto& control       = controls_.at(static_cast<std::size_t>(lanes[row]));
        control.mask_armed  = false;
        control.mask_output = nullptr;
    }
    const std::size_t columns = rows * static_cast<std::size_t>(packet.width);
    const std::size_t ranked  = columns * static_cast<std::size_t>(kTopLogprobs);
    std::ranges::copy(packet.tokens, round_tokens_.begin());
    std::ranges::copy(packet.counts, round_counts_.begin());
    std::ranges::copy(packet.accepted, pending_accepted_.begin());
    std::ranges::copy(packet.raw_counts, pending_raw_counts_.begin());
    std::ranges::copy(packet.raw_accepted, pending_raw_accepted_.begin());
    std::ranges::copy(packet.mask_valid, pending_mask_valid_.begin());
    if (logprobs == RoundLogprobs::Report) {
        std::ranges::copy(packet.logprobs, round_logprobs_.begin());
        std::ranges::copy(packet.top_ids, round_top_ids_.begin());
        std::ranges::copy(packet.top_logprobs, round_top_logprobs_.begin());
    }
    pending_drafts_        = k;
    pending_timing_sample_ = timing_sample;
    pending_round_         = true;
    pending_rows_          = static_cast<std::int32_t>(rows);
    return RoundRows{
        .width        = packet.width,
        .tokens       = std::span<const std::int32_t>(round_tokens_).first(columns),
        .counts       = std::span<const std::int32_t>(round_counts_).first(rows),
        .row_errors   = packet.row_errors,
        .logprobs     = std::span<const float>(round_logprobs_).first(columns),
        .top_ids      = std::span<const std::int32_t>(round_top_ids_).first(ranked),
        .top_logprobs = std::span<const float>(round_top_logprobs_).first(ranked),
    };
}

void Program::resolve_speculative(std::span<const std::int32_t> counts,
                                  std::span<const std::uint64_t> request_ids) {
    // Beside a prefill step the fold would wait behind the step's kernels, which have its priority,
    // and the next round for the fold.
    const bool prefilling = open_prefill_ && !prefill_step_finished();
    forward_.settle_round(counts, prefilling ? RoundFold::InOrder : RoundFold::Beside);
    const auto k = static_cast<std::uint32_t>(pending_drafts_);
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (counts[row] == 0) { continue; }
        const Lane lane             = pending_lanes_.at(row);
        SpeculativeStats& stats     = open_control(lane).speculative;
        const std::int32_t extent   = pending_extents_.at(row);
        const std::int32_t accepted = std::min(pending_accepted_.at(row), counts[row]);
        stats.live_draft_tokens     = k;
        ++stats.rounds_per_draft.at(k);
        if (extent == 0) {
            ++stats.fallback_steps;
        } else {
            ++stats.rounds;
            stats.drafted_tokens += static_cast<std::uint64_t>(extent);
            stats.accepted_tokens += static_cast<std::uint64_t>(accepted);
            for (std::int32_t hop = 0; hop < accepted; ++hop) {
                ++stats.accepted_per_position.at(static_cast<std::size_t>(hop));
            }
        }
    }
    // The round's service time ends with its settlement, before any trace formatting.
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - round_started_).count();
    if (uses_online_draft_picker()) {
        // Only a completely observed walk is an acceptance trial; a prefix cut by licensing, a
        // stop or an output limit only ages the evidence. A forced count teaches acceptance only.
        std::array<runtime::ChainOutcome<static_cast<std::uint32_t>(kMaxDrafts)>, kMaxLanes>
            outcomes{};
        for (std::size_t row = 0; row < counts.size(); ++row) {
            outcomes.at(row) = {.evidence = &state_.mtp_lane(pending_lanes_.at(row)).adaptive,
                                .extent   = static_cast<std::uint32_t>(pending_extents_.at(row)),
                                .depth = static_cast<std::uint32_t>(pending_raw_accepted_.at(row)),
                                .committed = counts[row] > 0,
                                .complete  = complete_walk(row, counts[row])};
        }
        const auto rows =
            std::span<const runtime::ChainOutcome<static_cast<std::uint32_t>(kMaxDrafts)>>(outcomes)
                .first(counts.size());
        if (pending_chain_) {
            chain_.resolve(seconds, pending_timing_sample_, rows);
        } else {
            chain_.learn(k, rows);
        }
    }
    if (speculation_log_ && !request_ids.empty()) { log_round(counts, request_ids, seconds); }
    pending_chain_ = false;
}

bool Program::complete_walk(std::size_t row, std::int32_t published) const noexcept {
    const std::int32_t raw = pending_raw_counts_.at(row);
    return published > 0 && pending_mask_valid_.at(row) != 0 &&
           raw == pending_raw_accepted_.at(row) + 1 && round_counts_.at(row) == raw &&
           published == raw;
}

void Program::log_round(std::span<const std::int32_t> counts,
                        std::span<const std::uint64_t> request_ids, double seconds) noexcept {
    std::array<runtime::ChainLogRecord, kMaxLanes + 1> records;
    const auto batch     = ++logged_batch_;
    const auto selection = pending_chain_ ? runtime::ChainLogSelection::Adaptive
                           : forced_arm_  ? runtime::ChainLogSelection::Forced
                                          : runtime::ChainLogSelection::Fixed;
    runtime::ChainLogBatch item{
        .batch    = batch,
        .start_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(round_started_.time_since_epoch())
                .count()),
        .c          = static_cast<std::uint32_t>(counts.size()),
        .membership = membership_,
        .frontier   = pending_length_,
        .legal_max  = pending_legal_max_,
        .arm        = static_cast<std::uint32_t>(pending_drafts_),
        .selection  = selection,
        .timing     = pending_timing_sample_,
        .exchange   = pending_exchange_,
        .discarded  = std::ranges::none_of(counts, [](std::int32_t count) { return count > 0; }),
        .seconds    = seconds};
    if (pending_chain_) { runtime::chain_log_trace(item, chain_.trace()); }
    const ExpertLookupStats lookups = expert_stats().decode;
    const std::uint64_t host_reads  = lookups.promotions + lookups.mapped_reads;
    item.host_reads                 = host_reads - logged_host_reads_;
    logged_host_reads_              = host_reads;
    records[0]                      = item;
    const bool learned              = selection != runtime::ChainLogSelection::Fixed;
    for (std::size_t row = 0; row < counts.size(); ++row) {
        const LaneSampling& sampling =
            controls_.at(static_cast<std::size_t>(pending_lanes_.at(row))).sampling;
        records[row + 1] = runtime::ChainLogRow{
            .batch       = batch,
            .request     = request_ids[row],
            .row         = static_cast<std::uint32_t>(row),
            .law         = state_.mtp_lane(pending_lanes_.at(row)).adaptive.law,
            .temperature = sampling.temperature,
            .cap         = pending_caps_.at(row),
            .extent      = static_cast<std::uint32_t>(pending_extents_.at(row)),
            .depth       = static_cast<std::uint32_t>(pending_raw_accepted_.at(row)),
            .raw_count   = static_cast<std::uint32_t>(pending_raw_counts_.at(row)),
            .licensed    = static_cast<std::uint32_t>(round_counts_.at(row)),
            .published   = static_cast<std::uint32_t>(counts[row]),
            .mask_valid  = pending_mask_valid_.at(row) != 0,
            .complete    = complete_walk(row, counts[row]),
            .predicted   = learned ? pending_predicted_.at(row) : 0.0,
            .first_hop   = learned ? pending_first_hop_.at(row) : 0.0};
    }
    speculation_log_->submit(std::span(records).first(counts.size() + 1));
}

SpeculativeStats Program::speculative_stats(Lane lane) const {
    if (!state_.is_open(lane)) {
        throw std::out_of_range("mistral5 Program: lane " + std::to_string(lane) + " is not open");
    }
    return controls_.at(static_cast<std::size_t>(lane)).speculative;
}

void Program::flush_context(std::span<const Lane> lanes) const {
    // The drafter keeps its context in the lane State, settled with each round; there is
    // nothing to flush, so the lanes are only checked.
    for (const Lane lane : lanes) {
        if (!state_.is_open(lane)) {
            throw std::out_of_range("mistral5 Program: lane " + std::to_string(lane) +
                                    " is not open");
        }
    }
}

std::optional<std::chrono::milliseconds> Program::service_expert_refill(bool allow) {
    // Without a helper, promotions happen inside decode calls; there is nothing to service.
    if (!cache_) { return std::nullopt; }
    background_copies_ = allow;
    // The settlement of a round starts the copies beside the next one; the call after the last
    // round only asks to be called again.
    if (std::exchange(round_settled_, false)) { return kRefillPoll; }
    if (!allow || pending_round_ || open_prefill_) { return std::nullopt; }
    if (std::chrono::steady_clock::now() - counts_saved_ >= kCountsSaveInterval) {
        save_expert_counts();
    }
    cut_expert_history();
    if (cache_->plan_fills(stream_)) { return kRefillPoll; }
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_bank_check_) {
        if (helpers_->check_banks()) { return kRefillPoll; }
        next_bank_check_ = now + kBankCheckInterval;
    }
    return std::chrono::ceil<std::chrono::milliseconds>(next_bank_check_ - now);
}

std::vector<float> Program::score(std::span<const std::int32_t> tokens) {
    if (tokens.size() < 2) { return {}; }
    const auto reserve             = static_cast<std::int64_t>(tokens.size() - 1);
    const std::optional<Lane> lane = open_lane(reserve, LaneSampling{});
    if (!lane.has_value()) {
        throw std::runtime_error("mistral5 Program: no lane or pages are free to score " +
                                 std::to_string(tokens.size()) +
                                 " tokens, or they exceed one lane's context");
    }
    try {
        order_prefill_stream();
        std::vector<float> scores = prefill_forward().score(*lane, tokens, *store_);
        if (cache_) { cache_->end_prefill_step(); }
        close_lane(*lane);
        return scores;
    } catch (...) {
        // A failed score leaves the Engine usable, so the call's queued work, which reads the
        // lane's pages and the Forward's buffers, finishes before the lane's pages are released.
        prefill_forward().drain();
        if (cache_) { cache_->end_prefill_step(); }
        close_lane(*lane);
        throw;
    }
}

ProgramMemory Program::memory() const noexcept {
    ProgramMemory out{
        .state_bytes      = state_.device_bytes(),
        .activation_bytes = forward_.activation_bytes() +
                            (prefill_forward_ ? prefill_forward_->activation_bytes() : 0),
        .workspace_bytes  = forward_.workspace_bytes() +
                            (prefill_forward_ ? prefill_forward_->workspace_bytes() : 0),
    };
    const auto bytes = [](std::int64_t records) {
        return static_cast<std::size_t>(records) * ExpertResidency::kRecordBytes;
    };
    if (cache_) {
        const auto homes = [this](ExpertHome home) {
            return static_cast<std::int64_t>(std::ranges::count(placement_.home, home));
        };
        const auto extent_slots =
            static_cast<std::int64_t>(extents_.extents()) * extents_.slots_per_extent();
        out.resident_expert_bytes = bytes(primary_slots_);
        out.tail_expert_bytes     = ExpertCacheResidency::host_pool_bytes(placement_, state_.mtp());
        out.helper_expert_bytes   = bytes(homes(ExpertHome::Helper0) + homes(ExpertHome::Helper1));
        out.flex_cache_bytes      = bytes(extent_slots);
        return out;
    }
    out.resident_expert_bytes = bytes(residency_->vram_slots());
    out.tail_expert_bytes     = bytes(residency_->host_slots());
    out.file_expert_bytes =
        bytes(ExpertResidency::kRecords -
              (residency_->vram_slots() - ExpertResidency::kSpareSlots) - residency_->host_slots());
    out.flex_cache_bytes = bytes(residency_->copy_slots());
    return out;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
