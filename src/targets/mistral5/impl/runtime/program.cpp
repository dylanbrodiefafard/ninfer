#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr auto kPageTokens = static_cast<std::int64_t>(ops::kDsaPageTokens);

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
    if (!options.expert_prior.empty() &&
        options.expert_prior.size() != static_cast<std::size_t>(ExpertResidency::kRecords)) {
        throw std::invalid_argument("mistral5 Program: the expert prior needs one count per "
                                    "routed record");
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

} // namespace

KvExtents::KvExtents(const PagedKVPool& pool, cudaStream_t stream, cudaStream_t copy_stream)
    : pool_(pool), stream_(stream), copy_stream_(copy_stream) {
    const std::uint32_t pages = pool.page_group_count();
    extents_                  = static_cast<std::int32_t>(pages / kExtentPages);
    first_page_               = pages - static_cast<std::uint32_t>(extents_) * kExtentPages;
}

std::int32_t KvExtents::lendable_extents() const noexcept {
    std::int32_t count = 0;
    for (std::int32_t x = 0; x < extents_; ++x) {
        if (pool_.pages_free(first_page_ + static_cast<std::uint32_t>(x) * kExtentPages,
                             kExtentPages)) {
            ++count;
        }
    }
    return count;
}

void KvExtents::record_tier_copy(cudaEvent_t done) const {
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, done, 0));
    CUDA_CHECK(cudaEventRecord(done, copy_stream_));
}

void KvExtents::wait_tier_copy(cudaEvent_t done) const {
    CUDA_CHECK(cudaStreamWaitEvent(stream_, done, 0));
}

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : stream_(device.stream), state_(options.lanes, options.context_tokens, pool_tokens(options)),
      forward_(model.view(), state_, options.prefill_chunk_tokens, device.stream),
      extents_(state_.pool(), device.stream, device.copy_stream),
      vram_slots_(measured_vram_slots(options.kv_capacity_headroom_bytes)),
      experts_(model.expert_records(), vram_slots_, host_slots(options, vram_slots_),
               options.expert_prior, device.copy_stream),
      controls_(static_cast<std::size_t>(options.lanes)),
      mask_staging_(sizeof(std::uint32_t) *
                    static_cast<std::size_t>(State::kAllowedTokenWordStride) *
                    static_cast<std::size_t>(options.lanes)) {}

Program::LaneControl& Program::open_control(Lane lane) {
    if (!state_.is_open(lane)) {
        throw std::out_of_range("mistral5 Program: lane " + std::to_string(lane) + " is not open");
    }
    return controls_.at(static_cast<std::size_t>(lane));
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!state_.can_open(reserve_tokens)) { return std::nullopt; }
    const std::optional<Lane> lane = state_.open(reserve_tokens, stream_);
    if (!lane.has_value()) { return std::nullopt; }
    controls_.at(static_cast<std::size_t>(*lane)) =
        LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
    return lane;
}

void Program::close_lane(Lane lane) {
    LaneControl& control = open_control(lane);
    state_.close(lane, stream_);
    control = LaneControl{};
}

void Program::resize_lane(Lane lane, std::int32_t frontier, std::int64_t reserve_tokens) {
    static_cast<void>(open_control(lane));
    state_.resize(lane, frontier, reserve_tokens, stream_);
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
    state_.resize(lane, static_cast<std::int32_t>(prefix.size()), reserve_tokens, stream_);
    if (image != nullptr) { state_.unpack_continuation(lane, image, stream_); }
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase = LanePhase::Prompt, .sampling = sampling, .mask_armed = false};
}

void Program::restore_lane(Lane lane, std::span<const std::int32_t> prefix,
                           const LaneSampling& sampling, const void* image, RestorePhase phase,
                           const SpeculativeStats* cumulative_stats) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    if ((cumulative_stats != nullptr &&
         (phase != RestorePhase::Decoding || cumulative_stats->enabled)) ||
        control.phase != LanePhase::Prompt || state_.committed(lane) != 0 || image == nullptr ||
        prefix.empty() || static_cast<std::int64_t>(prefix.size()) > state_.reserved_tokens(lane)) {
        throw std::logic_error("mistral5 restore requires an empty lane and a complete image");
    }
    state_.unpack_continuation(lane, image, stream_);
    state_.advance(lane, static_cast<std::int32_t>(prefix.size()));
    state_.reset_sampling(lane, stream_);
    control = LaneControl{.phase      = phase == RestorePhase::Decoding ? LanePhase::Decoding
                                                                        : LanePhase::Prompt,
                          .sampling   = sampling,
                          .mask_armed = false};
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    LaneControl& control = open_control(lane);
    validate_sampling(sampling);
    control.sampling = sampling;
}

void Program::set_allowed_tokens(Lane lane, std::span<const std::uint32_t> words,
                                 [[maybe_unused]] const qwen3_6::OutputSession* output) {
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
    control.mask_armed = true;
    masks_staged_      = true;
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
    upload_masks();
    const SampledRows rows =
        forward_.sample_retained(lane, sampling_config(lane), control.sampling.top_logprobs);
    control.mask_armed = false;
    control.phase      = LanePhase::Decoding;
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
                                [[maybe_unused]] runtime::AdaptiveTimingSample timing_sample) {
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
        controls_.at(static_cast<std::size_t>(lanes[row])).mask_armed = false;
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
    for (const std::int32_t count : counts) {
        if (count < 0 || count > 1) {
            throw std::invalid_argument("mistral5 resolution exceeds its licensed packet");
        }
    }
    pending_round_ = false;
}

SpeculativeStats Program::speculative_stats(Lane lane) const {
    if (!state_.is_open(lane)) {
        throw std::out_of_range("mistral5 Program: lane " + std::to_string(lane) + " is not open");
    }
    return SpeculativeStats{};
}

void Program::flush_context(std::span<const Lane> lanes) const {
    // No drafter keeps per-lane context to flush; the lanes are only checked.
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
        close_lane(*lane);
        throw;
    }
}

ProgramMemory Program::memory() const noexcept {
    return ProgramMemory{
        .state_bytes      = state_.device_bytes(),
        .activation_bytes = forward_.activation_bytes(),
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
    };
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
