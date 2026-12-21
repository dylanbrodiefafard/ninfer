#include "targets/qwen4/impl/runtime/state.h"

#include "targets/qwen4/impl/runtime/continuation_metadata.h"

#include "core/device.h"
#include "core/layout.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The fixed DFlash metadata block that ends a continuation image (continuation_metadata.h:
// 512 bytes on a resident-expert leaf, 256 on the helper leaf), independent of host
// struct padding: the pending feature count (I32), the p-less draft temperature (FP32), the
// proposal calibration sums (FP64) and counts (U64) per grid temperature, then the adaptive-width
// evidence: on a resident-expert leaf the chain controller's acceptance counts, otherwise the
// online picker's discounted failures and exposure per hop (FP32 [kDflashMaxK] each).
// Padding before the schema word is zero.
namespace dflash_metadata {
constexpr std::size_t kGrid        = ops::kPLessProposalCalibrationTemperatureCount;
constexpr std::size_t kHops        = kDflashMaxK;
constexpr std::size_t kPending     = 0;
constexpr std::size_t kTemperature = 4;
constexpr std::size_t kSums        = 8;
constexpr std::size_t kCounts      = kSums + kGrid * sizeof(double);
constexpr std::size_t kEvidence    = kCounts + kGrid * sizeof(std::uint64_t);
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
// ChainEvidence's (success, trials) FP32 pairs: kHops common hops, then the triangular width
// prefixes, then the law (U8) and the last committed arm (U8, 0xFF before one).
constexpr std::size_t kCommonPairs = kHops;
constexpr std::size_t kWidthPairs  = DraftEvidence::kWidthPairs;
constexpr std::size_t kLaw =
    kEvidence + (kCommonPairs + kWidthPairs) * sizeof(runtime::ChainHopCount);
constexpr std::size_t kLastArm = kLaw + 1;
static_assert(sizeof(runtime::ChainHopCount) == 2 * sizeof(float));
static_assert(kLastArm + sizeof(std::uint8_t) <= kVersionOffset);
#else
constexpr std::size_t kHazardFailures = kEvidence;
constexpr std::size_t kHazardExposure = kHazardFailures + kHops * sizeof(float);
constexpr std::size_t kLaw            = kHazardExposure + kHops * sizeof(float);
static_assert(kLaw + sizeof(std::uint8_t) <= kVersionOffset);
static_assert(kHops <= runtime::kAdaptiveMaxHops);
#endif
} // namespace dflash_metadata

namespace {

constexpr std::size_t kAlignment = 256;

// I32 entries per lane id: each id starts its own 16-byte group, the alignment the QSA Ops require
// of a lanes selector.
constexpr std::int32_t kLaneIdStride = 4;
constexpr auto kPageTokens           = static_cast<std::int64_t>(ops::kQsaPageTokens);

struct StateLayout {
    LinearAttentionStatePoolLayout gdn;
    PagedKVPoolLayout qsa;
    TensorRegion ple_history;
    TensorRegion lane_ids;
    TensorRegion token_counts;
    TensorRegion allowed;
    TensorRegion tail_logits;
    std::optional<CyclicKVCacheLayout> dflash;
    TensorRegion dflash_pending_features;
    std::size_t bytes = 0;
};

// Pages of `tokens` tokens, rounded up; tokens >= 1.
std::int64_t pages_of(std::int64_t tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }

StateLayout plan_state(std::int32_t lanes, std::int32_t lane_capacity, std::int64_t pool_pages,
                       ops::QsaKvFormat format, DflashExecution dflash) {
    LayoutBuilder builder;
    StateLayout layout;
    layout.gdn = plan_linear_attention_state_pool(
        builder, LinearAttentionStatePoolSpec{.layers         = kGdnLayers,
                                              .conv_channels  = kGdnConvChannels,
                                              .conv_width     = kGdnConvState,
                                              .value_heads    = kGdnValueHeads,
                                              .value_head_dim = kGdnHeadDim,
                                              .key_head_dim   = kGdnHeadDim,
                                              .slot_count     = lanes,
                                              .conv_dtype     = DType::BF16});
    const std::vector<PagedKVPlaneSpec> layer_planes = ops::qsa_paged_plane_specs(format);
    PagedKVPoolSpec spec{
        .page_group_count      = static_cast<std::uint32_t>(pool_pages),
        .logical_page_capacity = static_cast<std::uint32_t>(lane_capacity / ops::kQsaPageTokens),
        .table_rows            = lanes,
        .plane_order           = PagedKVPlaneOrder::PageMajor,
        .planes                = {},
    };
    spec.planes.reserve(layer_planes.size() * kQsaLayers);
    for (std::int32_t layer = 0; layer < kQsaLayers; ++layer) {
        spec.planes.insert(spec.planes.end(), layer_planes.begin(), layer_planes.end());
    }
    layout.qsa = plan_paged_kv_pool(builder, spec);
    layout.ple_history =
        builder.add_tensor(DType::BF16, {kPle.conv_history(), kPle.channels(), lanes}, kAlignment,
                           "PLE convolution history");
    layout.lane_ids =
        builder.add_tensor(DType::I32, {kLaneIdStride, lanes}, kAlignment, "lane ids");
    layout.token_counts =
        builder.add_tensor(DType::I32, {kVocabRows, lanes}, kAlignment, "sampling token counts");
    // U32 words held as I32 storage (DType has no U32).
    layout.allowed = builder.add_tensor(DType::I32, {State::kAllowedTokenWordStride, lanes},
                                        kAlignment, "token eligibility bitsets");
    layout.tail_logits =
        builder.add_tensor(DType::BF16, {kVocabRows, lanes}, kAlignment, "retained tail logits");
    if (dflash == DflashExecution::Enabled) {
        layout.dflash = plan_cyclic_kv_cache(builder, kDflashLayers, kDflashWindow,
                                             kDflashSwa.kv_heads, kDflashHeadDim, lanes);
        layout.dflash_pending_features =
            builder.add_tensor(DType::BF16, {kDflashFeatures, kDflashWidth, lanes}, kAlignment,
                               "DFlash pending target features");
    }
    layout.bytes = builder.finish(kAlignment, "Qwen4-family lane state");
    return layout;
}

// Binds QSA layer `layer`'s planes, in qsa_paged_plane_specs order, from the pool.
ops::QsaPagedState qsa_view(const PagedKVPool& pool, ops::QsaKvFormat format, std::int32_t layer) {
    const std::size_t per_layer = ops::qsa_paged_plane_specs(format).size();
    const std::size_t base      = static_cast<std::size_t>(layer) * per_layer;
    const auto plane            = [&](std::size_t index) { return pool.plane(base + index); };
    if (format == ops::QsaKvFormat::BF16) {
        return ops::QsaPagedState{.format       = format,
                                  .k            = plane(0),
                                  .v            = plane(1),
                                  .k_scales     = Tensor(),
                                  .v_scales     = Tensor(),
                                  .index_keys   = plane(2),
                                  .positions    = plane(3),
                                  .block_keys   = plane(4),
                                  .block_tables = pool.block_tables()};
    }
    return ops::QsaPagedState{.format       = format,
                              .k            = plane(0),
                              .v            = plane(1),
                              .k_scales     = plane(2),
                              .v_scales     = plane(3),
                              .index_keys   = plane(4),
                              .positions    = plane(5),
                              .block_keys   = plane(6),
                              .block_tables = pool.block_tables()};
}

// Validates the constructor arguments and returns one lane's capacity: the context in whole QSA
// pages (the native capacity is itself a page multiple).
std::int32_t checked_lane_capacity(std::int32_t lanes, std::int32_t context_tokens,
                                   std::int64_t pool_tokens) {
    if (lanes < 1 || lanes > kMaxLanes) {
        throw std::invalid_argument("qwen4 State: lanes must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    if (context_tokens < 1 || context_tokens > kQsa.native_capacity) {
        throw std::invalid_argument("qwen4 State: the context must be in [1, " +
                                    std::to_string(kQsa.native_capacity) + "]");
    }
    // The QSA Ops address at most kQsaMaximumPages physical pages.
    if (pool_tokens < 1 || pages_of(pool_tokens) > ops::kQsaMaximumPages) {
        throw std::invalid_argument("qwen4 State: the QSA pool must hold 1 to "
                                    "2^24 pages");
    }
    return static_cast<std::int32_t>(pages_of(context_tokens) * kPageTokens);
}

} // namespace

std::size_t State::device_bytes(std::int32_t lanes, std::int32_t context_tokens,
                                std::int64_t pool_tokens, ops::QsaKvFormat format,
                                DflashExecution dflash) {
    const std::int32_t lane_capacity = checked_lane_capacity(lanes, context_tokens, pool_tokens);
    return plan_state(lanes, lane_capacity, pages_of(pool_tokens), format, dflash).bytes;
}

State::State(std::int32_t lanes, std::int32_t context_tokens, std::int64_t pool_tokens,
             ops::QsaKvFormat format, DflashExecution dflash)
    : lanes_(lanes), lane_capacity_(checked_lane_capacity(lanes, context_tokens, pool_tokens)),
      format_(format) {
    const StateLayout layout =
        plan_state(lanes, lane_capacity_, pages_of(pool_tokens), format, dflash);
    backing_ = DeviceBuffer(layout.bytes);
    const DeviceSpan span{backing_.p, backing_.bytes};
    gdn_  = LinearAttentionStatePool(span, layout.gdn);
    pool_ = std::make_unique<PagedKVPool>(span, layout.qsa);
    for (std::int32_t layer = 0; layer < kQsaLayers; ++layer) {
        qsa_.at(static_cast<std::size_t>(layer)) = qsa_view(*pool_, format, layer);
    }
    ple_history_  = layout.ple_history.bind(span);
    lane_ids_     = layout.lane_ids.bind(span);
    token_counts_ = layout.token_counts.bind(span);
    allowed_      = layout.allowed.bind(span);
    tail_logits_  = layout.tail_logits.bind(span);
    if (layout.dflash) {
        dflash_cache_            = std::make_unique<CyclicKVCache>(span, *layout.dflash);
        dflash_pending_features_ = layout.dflash_pending_features.bind(span);
    }
    lane_states_.resize(static_cast<std::size_t>(lanes));
    // The static image size sizes host slabs before any State exists; it must equal the image
    // pack_continuation writes from the bound objects.
    const ImageRange logits = continuation_tail_logits();
    const std::size_t bound =
        logits.offset + logits.bytes +
        (dflash_cache_ == nullptr
             ? 0
             : dflash_cache_->lane_host_bytes() + dflash_pending_features_.slice(2, 0, 1).bytes() +
                   dflash_metadata::kBytes);
    if (bound != continuation_bytes()) {
        throw std::logic_error("qwen4 State: the continuation image is " + std::to_string(bound) +
                               " bytes, not the static " + std::to_string(continuation_bytes()));
    }

    // Every lane starts closed: zero state and every block-table entry unmapped (-1).
    backing_.fill(0);
    const Tensor& tables = pool_->block_tables();
    CUDA_CHECK(cudaMemset(tables.data, 0xff, tables.bytes()));
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kLaneIdStride) *
                                  static_cast<std::size_t>(lanes));
    for (std::int32_t lane = 0; lane < lanes; ++lane) {
        ids[static_cast<std::size_t>(kLaneIdStride) * static_cast<std::size_t>(lane)] = lane;
    }
    CUDA_CHECK(cudaMemcpy(lane_ids_.data, ids.data(), ids.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
}

std::int64_t State::pool_tokens() const noexcept {
    return static_cast<std::int64_t>(pool_->page_group_count()) * kPageTokens;
}

std::int64_t State::free_tokens() const noexcept {
    return static_cast<std::int64_t>(pool_->page_group_count() - pool_->entitled_pages()) *
           kPageTokens;
}

bool State::can_open(std::int64_t reserve_tokens) const noexcept {
    if (reserve_tokens < 1 || reserve_tokens > lane_capacity_) { return false; }
    bool free_lane = false;
    for (const LaneState& lane : lane_states_) { free_lane = free_lane || !lane.open; }
    return free_lane && pool_->can_reserve(static_cast<std::uint32_t>(pages_of(reserve_tokens)));
}

std::optional<std::int32_t> State::open(std::int64_t reserve_tokens, cudaStream_t stream) {
    if (!can_open(reserve_tokens)) { return std::nullopt; }
    std::int32_t lane = 0;
    while (lane_states_.at(static_cast<std::size_t>(lane)).open) { ++lane; }
    LaneState& state             = lane_states_[static_cast<std::size_t>(lane)];
    const auto pages             = static_cast<std::uint32_t>(pages_of(reserve_tokens));
    PagedKVAllocation allocation = pool_->reserve(pages);
    allocation.materialize_pages(pages, stream);
    allocation.bind_row(lane, stream);
    order_after_gdn_writes(stream);
    gdn_.zero_slot(lane, stream);
    const Tensor history = ple_history_.slice(2, lane, 1);
    CUDA_CHECK(cudaMemsetAsync(history.data, 0, history.bytes(), stream));
    const Tensor counts = token_counts_.slice(1, lane, 1);
    CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), stream));
    state = LaneState{.open            = true,
                      .committed       = 0,
                      .reserved_tokens = reserve_tokens,
                      .pages           = std::move(allocation)};
    return lane;
}

void State::close(std::int32_t lane, cudaStream_t stream) {
    static_cast<void>(open_lane(lane));
    LaneState& state = lane_states_[static_cast<std::size_t>(lane)];
    // The row is unmapped in stream order, after every enqueued reader of the lane.
    const Tensor row = pool_->block_table_row(lane);
    CUDA_CHECK(cudaMemsetAsync(row.data, 0xff, row.bytes(), stream));
    state = LaneState{};
}

const State::LaneState& State::open_lane(std::int32_t lane) const {
    if (lane < 0 || lane >= lanes_ || !lane_states_[static_cast<std::size_t>(lane)].open) {
        throw std::out_of_range("qwen4 State: lane " + std::to_string(lane) + " is not open");
    }
    return lane_states_[static_cast<std::size_t>(lane)];
}

bool State::is_open(std::int32_t lane) const noexcept {
    return lane >= 0 && lane < lanes_ && lane_states_[static_cast<std::size_t>(lane)].open;
}

std::int32_t State::committed(std::int32_t lane) const { return open_lane(lane).committed; }

std::int64_t State::reserved_tokens(std::int32_t lane) const {
    return open_lane(lane).reserved_tokens;
}

void State::advance(std::int32_t lane, std::int32_t tokens) {
    const LaneState& checked = open_lane(lane);
    if (tokens < 0 || tokens > checked.reserved_tokens - checked.committed) {
        throw std::out_of_range("qwen4 State: " + std::to_string(tokens) + " tokens exceed lane " +
                                std::to_string(lane) + "'s remaining reservation of " +
                                std::to_string(checked.reserved_tokens - checked.committed));
    }
    lane_states_[static_cast<std::size_t>(lane)].committed += tokens;
}

void State::resize(std::int32_t lane, std::int32_t frontier, std::int64_t reserve_tokens,
                   cudaStream_t stream) {
    const LaneState& checked = open_lane(lane);
    if (frontier < 0 || reserve_tokens < 1 || reserve_tokens > lane_capacity_ ||
        frontier > reserve_tokens || frontier > checked.committed) {
        throw std::out_of_range("qwen4 resize exceeds the lane's valid extent");
    }
    auto& state = lane_states_.at(static_cast<std::size_t>(lane));
    // A rewind is followed by a restored image (State::unpack_continuation, which also clears
    // ambiguity); the deferred prefix past the new frontier is dropped now, while an ambiguous lane
    // stays ambiguous until that image replaces its slot.
    if (frontier < state.committed) { state.gdn_pending = 0; }
    const auto pages     = static_cast<std::uint32_t>(pages_of(reserve_tokens));
    const auto old_pages = state.pages.mapped_page_count();
    const PagedKVResize change{.allocation       = &state.pages,
                               .mapped_pages     = std::min(state.pages.mapped_page_count(), pages),
                               .page_entitlement = pages};
    resize_paged_kv_bundle(std::span(&change, 1));
    state.pages.materialize_pages(pages, stream);
    if (pages < old_pages) {
        auto* table = static_cast<std::int32_t*>(pool_->block_table_row(lane).data);
        CUDA_CHECK(cudaMemsetAsync(
            table + pages, 0xff, static_cast<std::size_t>(old_pages - pages) * sizeof(std::int32_t),
            stream));
    }
    state.pages.publish_mapping(stream);
    state.committed       = frontier;
    state.reserved_tokens = reserve_tokens;
}

void State::reset_sampling(std::int32_t lane, cudaStream_t stream) {
    static_cast<void>(open_lane(lane));
    CUDA_CHECK(cudaMemsetAsync(token_counts(lane), 0,
                               static_cast<std::size_t>(kVocabRows) * sizeof(std::int32_t),
                               stream));
}

PagedKVAllocation& State::pages(std::int32_t lane) {
    (void)open_lane(lane);
    return lane_states_.at(static_cast<std::size_t>(lane)).pages;
}

State::ImageRange State::continuation_tail_logits() const noexcept {
    return {.offset = gdn_.conv_host_image_bytes() + gdn_.recurrent_host_image_bytes() +
                      static_cast<std::size_t>(kPle.conv_history()) * kPle.channels() *
                          sizeof(std::uint16_t),
            .bytes  = static_cast<std::size_t>(kVocabRows) * sizeof(std::uint16_t)};
}

std::size_t State::continuation_bytes(DflashExecution dflash) noexcept {
    constexpr auto bf16 = sizeof(std::uint16_t);
    constexpr std::size_t gdn =
        static_cast<std::size_t>(kGdnLayers) *
        (static_cast<std::size_t>(kGdnConvChannels) * kGdnConvState * bf16 +
         static_cast<std::size_t>(kGdnHeadDim) * kGdnHeadDim * kGdnValueHeads * sizeof(float));
    constexpr std::size_t lane =
        gdn + static_cast<std::size_t>(kPle.conv_history()) * kPle.channels() * bf16 +
        static_cast<std::size_t>(kVocabRows) * bf16;
    if (dflash == DflashExecution::Disabled) { return lane; }
    // The drafter's cyclic K and V (plan_state: KV heads of kDflashHeadDim, window padded to 128
    // slots).
    constexpr std::size_t padded_window =
        (static_cast<std::size_t>(kDflashWindow) + 127) / 128 * 128;
    constexpr std::size_t cyclic = static_cast<std::size_t>(kDflashLayers) * 2 * kDflashHeadDim *
                                   padded_window * static_cast<std::size_t>(kDflashSwa.kv_heads) *
                                   bf16;
    return lane + cyclic + static_cast<std::size_t>(kDflashFeatures) * kDflashWidth * bf16 +
           dflash_metadata::kBytes;
}

std::size_t State::continuation_bytes() const noexcept {
    return continuation_bytes(dflash_cache_ ? DflashExecution::Enabled : DflashExecution::Disabled);
}

Tensor State::tail_logits(std::int32_t lane) const {
    static_cast<void>(open_lane(lane));
    return tail_logits_.slice(1, lane, 1);
}

void State::pack_continuation(std::int32_t lane, void* destination, cudaStream_t stream,
                              HazardEvidence hazards) {
    static_cast<void>(open_lane(lane));
    settle_recurrent(std::span<const std::int32_t>(&lane, 1), stream);
    auto* bytes            = static_cast<std::byte*>(destination);
    const std::size_t conv = gdn_.conv_host_image_bytes();
    order_after_gdn_writes(stream);
    gdn_.pack_slot_to_host(lane, bytes, bytes + conv, stream);
    bytes += conv + gdn_.recurrent_host_image_bytes();
    const Tensor ple = ple_history_.slice(2, lane, 1);
    CUDA_CHECK(cudaMemcpyAsync(bytes, ple.data, ple.bytes(), cudaMemcpyDeviceToHost, stream));
    bytes += ple.bytes();
    const Tensor logits = tail_logits(lane);
    CUDA_CHECK(cudaMemcpyAsync(bytes, logits.data, logits.bytes(), cudaMemcpyDeviceToHost, stream));
    if (dflash_cache_) {
        bytes += logits.bytes();
        dflash_cache_->copy_lane_to_host(lane, bytes, stream);
        bytes += dflash_cache_->lane_host_bytes();
        const Tensor pending = dflash_pending_features_.slice(2, lane, 1);
        CUDA_CHECK(
            cudaMemcpyAsync(bytes, pending.data, pending.bytes(), cudaMemcpyDeviceToHost, stream));
        bytes += pending.bytes();
        namespace m = dflash_metadata;
        std::memset(bytes, 0, m::kBytes);
        const auto& metadata = open_lane(lane).dflash;
        std::memcpy(bytes + m::kPending, &metadata.pending, sizeof(metadata.pending));
        std::memcpy(bytes + m::kTemperature, &metadata.draft_temperature,
                    sizeof(metadata.draft_temperature));
        std::memcpy(bytes + m::kSums, metadata.calibration_sum.data(),
                    sizeof(metadata.calibration_sum));
        std::memcpy(bytes + m::kCounts, metadata.calibration_count.data(),
                    sizeof(metadata.calibration_count));
        m::write_version(bytes);
        // A rewrite image may be indexed as a host execution frontier, but it was never
        // the completed turn. Strip the evidence at capture, regardless of its future label.
        if (hazards == HazardEvidence::Preserve) {
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
            std::memcpy(bytes + m::kEvidence, metadata.adaptive.common.data(),
                        sizeof(metadata.adaptive.common));
            std::memcpy(bytes + m::kEvidence + sizeof(metadata.adaptive.common),
                        metadata.adaptive.width.data(), sizeof(metadata.adaptive.width));
#else
            std::memcpy(bytes + m::kHazardFailures, metadata.adaptive.hazard_failures,
                        m::kHops * sizeof(float));
            std::memcpy(bytes + m::kHazardExposure, metadata.adaptive.hazard_exposure,
                        m::kHops * sizeof(float));
#endif
        }
        bytes[m::kLaw] = static_cast<std::byte>(metadata.adaptive.law);
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        bytes[m::kLastArm] =
            static_cast<std::byte>(hazards == HazardEvidence::Preserve ? metadata.adaptive.last_arm
                                                                       : runtime::kChainNoArm);
#endif
    }
}

void State::unpack_continuation(std::int32_t lane, const void* source, cudaStream_t stream) {
    static_cast<void>(open_lane(lane));
    const auto* bytes = static_cast<const std::byte*>(source);
    DflashLaneState restored;
    if (dflash_cache_) {
        namespace m        = dflash_metadata;
        const auto* header = bytes + continuation_bytes() - m::kBytes;
        m::require_version(header);
        const auto law = std::to_integer<std::uint8_t>(header[m::kLaw]);
        if (law >= runtime::kAdaptiveDraftLaws) {
            throw std::invalid_argument("qwen4 continuation has an invalid sampling law");
        }
        restored.adaptive.law = static_cast<runtime::AdaptiveDraftLaw>(law);
        std::memcpy(&restored.pending, header + m::kPending, sizeof(restored.pending));
        std::memcpy(&restored.draft_temperature, header + m::kTemperature,
                    sizeof(restored.draft_temperature));
        std::memcpy(restored.calibration_sum.data(), header + m::kSums,
                    sizeof(restored.calibration_sum));
        std::memcpy(restored.calibration_count.data(), header + m::kCounts,
                    sizeof(restored.calibration_count));
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        std::memcpy(restored.adaptive.common.data(), header + m::kEvidence,
                    sizeof(restored.adaptive.common));
        std::memcpy(restored.adaptive.width.data(),
                    header + m::kEvidence + sizeof(restored.adaptive.common),
                    sizeof(restored.adaptive.width));
        restored.adaptive.last_arm = std::to_integer<std::uint8_t>(header[m::kLastArm]);
        const bool evidence_valid  = runtime::chain_counts_valid(restored.adaptive) &&
                                     (restored.adaptive.last_arm <= kDflashMaxK ||
                                      restored.adaptive.last_arm == runtime::kChainNoArm);
#else
        std::memcpy(restored.adaptive.hazard_failures, header + m::kHazardFailures,
                    m::kHops * sizeof(float));
        std::memcpy(restored.adaptive.hazard_exposure, header + m::kHazardExposure,
                    m::kHops * sizeof(float));
        const auto valid_sum = [](float value) { return std::isfinite(value) && value >= 0.0F; };
        const bool evidence_valid =
            std::all_of(restored.adaptive.hazard_failures,
                        restored.adaptive.hazard_failures + m::kHops, valid_sum) &&
            std::all_of(restored.adaptive.hazard_exposure,
                        restored.adaptive.hazard_exposure + m::kHops, valid_sum);
#endif
        if (restored.pending < 0 || restored.pending > kDflashWidth ||
            !std::isfinite(restored.draft_temperature) ||
            !std::all_of(restored.calibration_sum.begin(), restored.calibration_sum.end(),
                         [](double value) { return std::isfinite(value) && value >= 0.0; }) ||
            !evidence_valid) {
            throw std::invalid_argument("qwen4 continuation has invalid DFlash metadata");
        }
    }
    const std::size_t conv = gdn_.conv_host_image_bytes();
    order_after_gdn_writes(stream);
    // Validation has passed; the image replaces the slot and any deferred prefix with it.
    discard_gdn_pending(lane_states_[static_cast<std::size_t>(lane)]);
    gdn_.unpack_slot_from_host(lane, bytes, bytes + conv, stream);
    bytes += conv + gdn_.recurrent_host_image_bytes();
    const Tensor ple = ple_history_.slice(2, lane, 1);
    CUDA_CHECK(cudaMemcpyAsync(ple.data, bytes, ple.bytes(), cudaMemcpyHostToDevice, stream));
    bytes += ple.bytes();
    const Tensor logits = tail_logits(lane);
    CUDA_CHECK(cudaMemcpyAsync(logits.data, bytes, logits.bytes(), cudaMemcpyHostToDevice, stream));
    if (dflash_cache_) {
        bytes += logits.bytes();
        dflash_cache_->copy_lane_from_host(bytes, lane, stream);
        bytes += dflash_cache_->lane_host_bytes();
        const Tensor pending = dflash_pending_features_.slice(2, lane, 1);
        CUDA_CHECK(
            cudaMemcpyAsync(pending.data, bytes, pending.bytes(), cudaMemcpyHostToDevice, stream));
        lane_states_.at(static_cast<std::size_t>(lane)).dflash = restored;
    }
}

void State::copy_prefix(std::int32_t destination, std::int32_t source, std::int32_t frontier,
                        cudaStream_t stream) {
    const auto& from = open_lane(source);
    static_cast<void>(open_lane(destination));
    if (destination == source || frontier < 1 || frontier > from.committed) {
        throw std::out_of_range("qwen4 prefix copy has an invalid source extent");
    }
    settle_recurrent(std::span<const std::int32_t>(&source, 1), stream);
    auto& to = lane_states_.at(static_cast<std::size_t>(destination));
    discard_gdn_pending(to);
    copy_paged_kv_allocation(from.pages, to.pages, *pool_,
                             static_cast<std::uint32_t>(pages_of(frontier)), stream);
    order_after_gdn_writes(stream);
    gdn_.copy_slot(source, destination, stream);
    const Tensor ple_from = ple_history_.slice(2, source, 1);
    const Tensor ple_to   = ple_history_.slice(2, destination, 1);
    CUDA_CHECK(cudaMemcpyAsync(ple_to.data, ple_from.data, ple_from.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    const Tensor logits_from = tail_logits(source);
    const Tensor logits_to   = tail_logits(destination);
    CUDA_CHECK(cudaMemcpyAsync(logits_to.data, logits_from.data, logits_from.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    if (dflash_cache_) {
        dflash_cache_->copy_lane_from(*dflash_cache_, source, destination, stream);
        const Tensor from_features = dflash_pending_features_.slice(2, source, 1);
        const Tensor to_features   = dflash_pending_features_.slice(2, destination, 1);
        CUDA_CHECK(cudaMemcpyAsync(to_features.data, from_features.data, from_features.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        to.dflash = from.dflash;
    }
    to.committed = frontier;
}

DflashLaneState& State::dflash_lane(std::int32_t lane) {
    static_cast<void>(open_lane(lane));
    if (!dflash_cache_) { throw std::logic_error("qwen4 DFlash state is disabled"); }
    return lane_states_.at(static_cast<std::size_t>(lane)).dflash;
}

void State::set_dflash_pending_count(std::int32_t lane, std::int32_t count) {
    if (!dflash_cache_ || count < 0 || count > kDflashWidth || count > committed(lane)) {
        throw std::invalid_argument("qwen4 DFlash pending prefix is invalid");
    }
    lane_states_.at(static_cast<std::size_t>(lane)).dflash.pending = count;
}

void State::record_gdn_writes(cudaStream_t writer) {
    CUDA_CHECK(cudaEventRecord(gdn_written_.get(), writer));
}

void State::bind_gdn_pending_bank(const GdnReplayRecords& bank) {
    if (gdn_pending_any() || bank.spec.record_capacity != lanes_ || bank.spec.width < 1 ||
        bank.key.data == nullptr || bank.value.data == nullptr || bank.gate.data == nullptr) {
        throw std::invalid_argument("qwen4 pending GDN bank binding is invalid");
    }
    gdn_bank_       = bank;
    gdn_bank_width_ = 0;
    gdn_bank_rows_  = 0;
}

void State::unbind_gdn_pending_bank() noexcept {
    for (LaneState& lane : lane_states_) { discard_gdn_pending(lane); }
    gdn_bank_       = {};
    gdn_bank_width_ = 0;
    gdn_bank_rows_  = 0;
}

void State::defer_gdn_prefixes(std::span<const std::int32_t> lanes,
                               std::span<const std::int32_t> counts, std::int32_t width) {
    if (gdn_bank_.key.data == nullptr || gdn_pending_any() || lanes.size() != counts.size() ||
        lanes.empty() || lanes.size() > static_cast<std::size_t>(lanes_) || width < 1 ||
        width > gdn_bank_.spec.width) {
        throw std::logic_error("qwen4 GDN prefix deferral is invalid");
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        static_cast<void>(open_lane(lanes[row]));
        if (counts[row] < 0 || counts[row] > width ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row),
                      lanes[row]) != lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("qwen4 GDN prefix deferral has an invalid row");
        }
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        LaneState& lane      = lane_states_[static_cast<std::size_t>(lanes[row])];
        lane.gdn_pending     = counts[row];
        lane.gdn_record_row  = static_cast<std::int32_t>(row);
        gdn_bank_lanes_[row] = lanes[row];
    }
    gdn_bank_width_ = width;
    gdn_bank_rows_  = static_cast<std::int32_t>(lanes.size());
}

ops::GdnPendingFoldRow State::gdn_pending(std::int32_t lane) const {
    const LaneState& state = open_lane(lane);
    if (state.gdn_ambiguous) {
        throw std::logic_error("qwen4 lane GDN state is ambiguous after a failed round");
    }
    if (state.gdn_pending == 0) {
        return {.record_row = 0, .commit_columns = 0, .width = 1, .reserved = 0};
    }
    return {.record_row     = state.gdn_record_row,
            .commit_columns = state.gdn_pending,
            .width          = gdn_bank_width_,
            .reserved       = 0};
}

bool State::gdn_pending_any() const noexcept {
    return std::any_of(lane_states_.begin(), lane_states_.end(),
                       [](const LaneState& lane) { return lane.gdn_pending != 0; });
}

bool State::gdn_deferred(std::int32_t lane) const noexcept {
    return lane >= 0 && lane < lanes_ && lane_states_[static_cast<std::size_t>(lane)].open &&
           lane_states_[static_cast<std::size_t>(lane)].gdn_pending != 0;
}

void State::consume_gdn_pending(std::int32_t lane) {
    static_cast<void>(open_lane(lane));
    lane_states_[static_cast<std::size_t>(lane)].gdn_pending = 0;
}

void State::mark_gdn_ambiguous(std::int32_t lane) noexcept {
    if (lane >= 0 && lane < lanes_ && lane_states_[static_cast<std::size_t>(lane)].open) {
        LaneState& state    = lane_states_[static_cast<std::size_t>(lane)];
        state.gdn_ambiguous = state.gdn_ambiguous || state.gdn_pending != 0;
        state.gdn_pending   = 0;
    }
}

void State::discard_gdn_pending(LaneState& lane) noexcept {
    lane.gdn_pending    = 0;
    lane.gdn_record_row = 0;
    lane.gdn_ambiguous  = false;
}

void State::settle_recurrent(std::span<const std::int32_t> lanes, cudaStream_t stream) {
    // Bank row r was written for gdn_bank_lanes_[r]; those lanes are distinct, so every fold row
    // names a distinct slot, and rows that settle nothing are the Op's strict no-ops.
    std::array<ops::GdnReplayFoldRow, kMaxLanes> rows{};
    bool any = false;
    for (std::int32_t row = 0; row < gdn_bank_rows_; ++row) {
        rows[static_cast<std::size_t>(row)] = {.linear_state_slot =
                                                   gdn_bank_lanes_[static_cast<std::size_t>(row)],
                                               .commit_columns = 0,
                                               .path_length    = -1};
    }
    for (const std::int32_t lane : lanes) {
        const LaneState& state = open_lane(lane);
        if (state.gdn_ambiguous) {
            throw std::logic_error("qwen4 lane GDN state is ambiguous after a failed round");
        }
        if (state.gdn_pending == 0) { continue; }
        rows[static_cast<std::size_t>(state.gdn_record_row)].commit_columns = state.gdn_pending;
        any                                                                 = true;
    }
    if (!any) { return; }
    const std::int32_t outer = lanes_ * gdn_bank_.spec.layers;
    GdnReplayRecords bank    = gdn_bank_;
    bank.spec.width          = gdn_bank_width_;
    bank.key   = Tensor(gdn_bank_.key.data, DType::BF16,
                        {bank.spec.key_dim, bank.spec.qk_heads, gdn_bank_width_, outer});
    bank.value = Tensor(gdn_bank_.value.data, DType::BF16,
                        {bank.spec.value_dim, bank.spec.value_heads, gdn_bank_width_, outer});
    bank.gate  = Tensor(gdn_bank_.gate.data, DType::FP32,
                        {2, bank.spec.value_heads, gdn_bank_width_, outer});
    bank.conv  = Tensor();
    order_after_gdn_writes(stream);
    ops::gdn_replay_fold(bank, gdn_.all_layers_view(),
                         std::span<const ops::GdnReplayFoldRow>(
                             rows.data(), static_cast<std::size_t>(gdn_bank_rows_)),
                         stream, ops::GdnReplayFoldPart::Recurrence);
    record_gdn_writes(stream);
    for (const std::int32_t lane : lanes) {
        lane_states_[static_cast<std::size_t>(lane)].gdn_pending = 0;
    }
}

void State::order_after_gdn_writes(cudaStream_t consumer) const {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(consumer, &capture));
    CUDA_CHECK(cudaStreamWaitEvent(
        consumer, gdn_written_.get(),
        capture == cudaStreamCaptureStatusActive ? cudaEventWaitExternal : cudaEventWaitDefault));
}

Tensor State::gdn_convolution_pool(std::int32_t gdn_layer) const {
    return gdn_.conv.at(static_cast<std::size_t>(gdn_layer));
}

Tensor State::gdn_recurrent_pool(std::int32_t gdn_layer) const {
    return gdn_.recurrent.at(static_cast<std::size_t>(gdn_layer));
}

Tensor State::gdn_convolution(std::int32_t gdn_layer, std::int32_t lane) const {
    return gdn_.conv_slot(static_cast<std::uint32_t>(gdn_layer), lane);
}

Tensor State::gdn_recurrent(std::int32_t gdn_layer, std::int32_t lane) const {
    return gdn_.recurrent_slot(static_cast<std::uint32_t>(gdn_layer), lane);
}

ops::QsaPagedState& State::qsa(std::int32_t qsa_layer) {
    return qsa_.at(static_cast<std::size_t>(qsa_layer));
}

Tensor State::lane_id(std::int32_t lane) const {
    if (lane < 0 || lane >= lanes_) { throw std::out_of_range("qwen4 State: lane out of range"); }
    return Tensor(lane_ids_.slice(1, lane, 1).data, DType::I32, {1});
}

std::int32_t* State::token_counts(std::int32_t lane) const {
    static_cast<void>(lane_id(lane)); // validates the lane
    return static_cast<std::int32_t*>(token_counts_.slice(1, lane, 1).data);
}

std::uint32_t* State::allowed_tokens(std::int32_t lane) const {
    static_cast<void>(lane_id(lane)); // validates the lane
    return static_cast<std::uint32_t*>(allowed_.slice(1, lane, 1).data);
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
