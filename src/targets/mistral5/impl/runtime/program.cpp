#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr auto kPageTokens = static_cast<std::int64_t>(ops::kDsaPageTokens);

// Pages that hold `tokens` tokens; the caller bounds tokens by one lane's capacity.
std::uint32_t pages_for_tokens(std::int64_t tokens) {
    return static_cast<std::uint32_t>((tokens + kPageTokens - 1) / kPageTokens);
}

// The validated draft count; throws std::invalid_argument outside [0, kMaxDrafts], for an
// adaptive selection without drafts, or for a forced count without adaptive selection or above
// the draft count.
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

// The pinned host slots: the requested bytes, at most one slot per record, or by default every
// record the VRAM slots do not hold. Slots beyond that default keep VRAM records clean
// (expert_residency.h).
std::int32_t host_slots(const ProgramOptions& options, std::int32_t vram_slots) {
    const std::int64_t outside =
        ExpertResidency::kRecords - (vram_slots - ExpertResidency::kSpareSlots);
    const std::int64_t requested =
        options.expert_host_bytes.has_value()
            ? static_cast<std::int64_t>(*options.expert_host_bytes / ExpertResidency::kRecordBytes)
            : outside;
    // The residency requires a whole MoE block's experts even when VRAM holds every record.
    return static_cast<std::int32_t>(
        std::clamp<std::int64_t>(requested, ExpertResidency::kExperts, ExpertResidency::kRecords));
}

// The head draft steps read, empty without the drafter.
Weight draft_weight(const std::optional<DraftHead>& head) {
    return head ? head->weight() : Weight{};
}

// The residency's copy slots: the KV extents' slots, then the draft head's region.
std::vector<std::byte*> copy_slot_addresses(const KvExtents& extents,
                                            const std::optional<DraftHead>& head) {
    const std::span<std::byte* const> lent = extents.slot_addresses();
    std::vector<std::byte*> addresses(lent.begin(), lent.end());
    if (head) {
        const std::span<std::byte* const> parked = head->slot_addresses();
        addresses.insert(addresses.end(), parked.begin(), parked.end());
    }
    return addresses;
}

} // namespace

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : stream_(device.stream), draft_tokens_(draft_tokens(options)),
      draft_selection_(options.draft_selection),
      state_(options.lanes, options.context_tokens, pool_tokens(options),
             draft_tokens_ > 0 ? MtpExecution::Enabled : MtpExecution::Disabled),
      draft_head_(draft_tokens_ > 0 ? std::make_optional<DraftHead>(model.view().mtp.draft_head)
                                    : std::nullopt),
      forward_(model.view(), state_, options.prefill_chunk_tokens, draft_weight(draft_head_),
               device.stream),
      extents_(state_.pool(), device.stream, device.copy_stream),
      vram_slots_(measured_vram_slots(options.kv_capacity_headroom_bytes)),
      experts_(model.expert_records(), vram_slots_, host_slots(options, vram_slots_), state_.mtp(),
               copy_slot_addresses(extents_, draft_head_)),
      controls_(static_cast<std::size_t>(options.lanes)),
      mask_staging_(sizeof(std::uint32_t) *
                    static_cast<std::size_t>(State::kAllowedTokenWordStride) *
                    static_cast<std::size_t>(options.lanes)),
      chain_(static_cast<std::uint32_t>(options.lanes), options.context_tokens),
      forced_arm_(options.forced_draft_tokens),
      speculation_log_(options.speculation_log_path.empty()
                           ? nullptr
                           : std::make_unique<runtime::ChainLog>(options.speculation_log_path)) {
    flex_demand_     = plan_flex_demand(experts_, extents_);
    draft_copy_slot_ = static_cast<std::int32_t>(extents_.slot_addresses().size());
    if (drafter_enabled()) { set_drafter_resident(forced_arm_.value_or(draft_tokens_) > 0); }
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

void Program::note_lifecycle() {
    ++membership_;
    if (!chain_.pending()) { chain_.interrupt(); }
}

void Program::force_adaptive_arm(std::optional<std::int32_t> arm) {
    if (!uses_online_draft_picker() || (arm && (*arm < 0 || *arm > draft_tokens_))) {
        throw std::invalid_argument(
            "mistral5 forced adaptive arm requires adaptive MTP and K in [0, draft tokens]");
    }
    forced_arm_ = arm;
    parking_.restart();
    drafter_wanted_ = true;
    note_lifecycle();
}

void Program::set_drafter_resident(bool resident) {
    if (resident == drafter_resident_) { return; }
    const DraftHead& head = draft_head_.value();
    const auto slots      = static_cast<std::int32_t>(head.slot_addresses().size());
    if (resident) {
        // Every reader of the dropped copies precedes this on the compute stream, which also waits
        // for the promotions that may still write them.
        experts_.borrow_copy_slots(draft_copy_slot_, slots, stream_);
        head.upload(stream_);
    } else {
        // The draft steps that read the head are enqueued on the compute stream ahead of the
        // routed ids the next prepare waits for, so no promotion overwrites a head in use.
        experts_.return_copy_slots(draft_copy_slot_, slots);
    }
    drafter_resident_ = resident;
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
    // can_open bounds reserve_tokens by the lane capacity, which fits a page count.
    extents_.make_room(pages_for_tokens(reserve_tokens), experts_);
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
    state_.close(lane, stream_);
    control = LaneControl{};
    extents_.give_back(experts_);
    note_lifecycle();
}

void Program::resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens) {
    static_cast<void>(open_control(lane));
    // State::resize keeps at most the pages of the new reservation and maps up to it. Extents are
    // taken back only for a resize it accepts; it throws for the others before any page moves.
    if (reserve_tokens >= 1 && reserve_tokens <= state_.lane_capacity() && frontier >= 0 &&
        frontier <= reserve_tokens && frontier <= state_.committed(lane)) {
        const std::uint32_t pages  = pages_for_tokens(reserve_tokens);
        const std::uint32_t mapped = state_.pages(lane).mapped_page_count();
        if (pages > mapped) { extents_.make_room(pages - mapped, experts_); }
    }
    state_.resize(lane, frontier, reserve_tokens, stream_);
    extents_.give_back(experts_);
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
    // Staged on the host; upload_masks copies every lane's staging in one transfer before the
    // next sampling call. Sampling calls synchronize before returning, so no transfer out of the
    // staging is in flight here.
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
        std::min(remaining.size(), static_cast<std::size_t>(forward_.max_chunk_tokens()));
    if (token_limit > 0) { count = std::min(count, static_cast<std::size_t>(token_limit)); }
    const bool complete = count == remaining.size();
    // The completing step captures the tail it samples from; an internal boundary only on request.
    static_cast<void>(forward_.prefill(lane, remaining.first(count), experts_,
                                       complete || tail == PrefillTail::Capture ? ChunkTail::Capture
                                                                                : ChunkTail::Skip));
    PrefillStep step;
    step.consumed = static_cast<std::int32_t>(count);
    // An internal step reports only its host count; its device work stays in stream order.
    if (!complete) { return step; }
    PrefillStep result = finish_prompt(lane);
    result.consumed    = step.consumed;
    return result;
}

PrefillStep Program::finish_prompt(Lane lane) {
    LaneControl& control = open_control(lane);
    if (control.phase != LanePhase::Prompt || state_.committed(lane) == 0) {
        throw std::logic_error("mistral5 finalization requires a complete prompt frontier");
    }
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
    forward_.decode(lanes, anchors, experts_);
    const SampledRows sampled =
        forward_.sample(std::span(configs).first(rows), std::span(positions).first(rows),
                        std::span(report).first(rows), ops::kSamplePurposeDecode);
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
    pending_round_ = false;
}

std::int32_t Program::choose_drafts(std::span<const Lane> lanes, std::span<const std::int32_t> room,
                                    bool exchange, runtime::AdaptiveTimingSample timing_sample) {
    pending_chain_      = false;
    pending_legal_max_  = 0;
    pending_preference_ = runtime::DraftPreference::None;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        pending_caps_.at(row) = static_cast<std::uint32_t>(room[row]);
        pending_legal_max_    = std::max(pending_legal_max_, pending_caps_.at(row));
    }
    if (draft_selection_ == DraftSelection::Fixed || forced_arm_) {
        // Fixed and forced counts keep their width until every row is root-only; output clipping
        // alone must not change a symmetric proposal's width.
        const std::int32_t count = forced_arm_.value_or(draft_tokens_);
        set_drafter_resident(count > 0);
        return pending_legal_max_ == 0 ? 0 : count;
    }
    set_drafter_resident(drafter_wanted_);
    std::array<runtime::ChainRow<static_cast<std::uint32_t>(kMaxDrafts)>, kMaxLanes> rows{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        rows.at(row) = {.evidence = &state_.mtp_lane(lanes[row]).adaptive,
                        .cap      = pending_caps_.at(row)};
    }
    const auto batch =
        std::span<const runtime::ChainRow<static_cast<std::uint32_t>(kMaxDrafts)>>(rows).first(
            lanes.size());
    if (!drafter_resident_ && pending_legal_max_ > 0) {
        // No row can draft, which the controller sees as rows without room: K0 outside its timing.
        pending_preference_ =
            chain_.preferred(batch, pending_legal_max_, pending_length_, exchange) == 0
                ? runtime::DraftPreference::Zero
                : runtime::DraftPreference::Draft;
        pending_legal_max_ = 0;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            rows.at(row).cap      = 0;
            pending_caps_.at(row) = 0;
        }
    }
    pending_chain_ = true;
    const auto arm =
        static_cast<std::int32_t>(chain_
                                      .choose(batch, pending_legal_max_, pending_length_, exchange,
                                              membership_, timing_sample)
                                      .arm);
    if (pending_legal_max_ > 0) {
        pending_preference_ = chain_.trace().ranked == 0 ? runtime::DraftPreference::Zero
                                                         : runtime::DraftPreference::Draft;
    }
    return arm;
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
        room.at(row) = root_only ? 0
                                 : static_cast<std::int32_t>(std::min<std::int64_t>(
                                       {static_cast<std::int64_t>(output_limits[row]) - 1,
                                        funded - 1, static_cast<std::int64_t>(draft_tokens_)}));
        length       = std::max(length, state_.committed(lane));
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
        packet = forward_.speculate(lanes, anchors, std::span(configs).first(rows), k,
                                    std::span<const std::int32_t>(pending_extents_).first(rows),
                                    std::span(report).first(rows), std::span(outputs).first(rows),
                                    experts_);
    } catch (...) {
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
    forward_.settle_round(counts);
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
            switch (parking_.observe(drafter_resident_, pending_preference_, seconds)) {
            case runtime::DrafterMove::Keep:
                break;
            case runtime::DrafterMove::Park:
                drafter_wanted_ = false;
                break;
            case runtime::DrafterMove::Review:
                chain_.remeasure();
                [[fallthrough]];
            case runtime::DrafterMove::Resume:
                drafter_wanted_ = true;
                break;
            }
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
    const ExpertLookupStats& lookups = experts_.stats().decode;
    const std::uint64_t host_reads   = lookups.promotions + lookups.mapped_reads;
    item.host_reads                  = host_reads - logged_host_reads_;
    logged_host_reads_               = host_reads;
    records[0]                       = item;
    const bool learned               = selection != runtime::ChainLogSelection::Fixed;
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

std::optional<std::chrono::milliseconds>
Program::service_expert_refill([[maybe_unused]] bool allow) const {
    // Promotions happen inside decode calls; there is no background refill to service.
    return std::nullopt;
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
        std::vector<float> scores = forward_.score(*lane, tokens, experts_);
        close_lane(*lane);
        return scores;
    } catch (...) {
        // A failed score leaves the Engine usable, so the call's queued work, which reads the
        // lane's pages and the Forward's buffers, finishes before the lane's pages are released.
        forward_.drain();
        close_lane(*lane);
        throw;
    }
}

ProgramMemory Program::memory() const noexcept {
    return ProgramMemory{
        .state_bytes      = state_.device_bytes(),
        .activation_bytes = forward_.activation_bytes() + (draft_head_ ? draft_head_->bytes() : 0),
        .workspace_bytes  = forward_.workspace_bytes(),
        .resident_expert_bytes =
            static_cast<std::size_t>(experts_.vram_slots()) * ExpertResidency::kRecordBytes,
        .tail_expert_bytes =
            static_cast<std::size_t>(experts_.host_slots()) * ExpertResidency::kRecordBytes,
        .file_expert_bytes =
            static_cast<std::size_t>(ExpertResidency::kRecords -
                                     (experts_.vram_slots() - ExpertResidency::kSpareSlots) -
                                     experts_.host_slots()) *
            ExpertResidency::kRecordBytes,
        .flex_cache_bytes = extents_.slot_addresses().size() * ExpertResidency::kRecordBytes,
    };
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
