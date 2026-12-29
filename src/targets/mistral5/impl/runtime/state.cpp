#include "targets/mistral5/impl/runtime/state.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/layout.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kAlignment = 256;
// I32 entries per lane id: each id starts its own 16-byte group, the alignment the DSA Ops require
// of a lanes selector.
constexpr std::int32_t kLaneIdStride = 4;
constexpr auto kPageTokens           = static_cast<std::int64_t>(ops::kDsaPageTokens);
constexpr auto kAttentionBlocks      = static_cast<std::int32_t>(Geometry::attention_blocks.size());
constexpr std::int32_t kConvHistory  = Geometry::gdp_conv_kernel - 1;

static_assert(std::is_trivially_copyable_v<MtpLaneState>,
              "a lane's drafting evidence is copied into the continuation image as bytes");

[[nodiscard]] constexpr bool enabled(MtpExecution mtp) noexcept {
    return mtp == MtpExecution::Enabled;
}

// One slot per lane: a verification round publishes no GDP state until it is folded.
constexpr LinearAttentionStatePoolSpec gdp_spec(std::int32_t lanes) {
    return LinearAttentionStatePoolSpec{.layers         = Geometry::gdp_blocks,
                                        .conv_channels  = Geometry::gdp_conv_channels,
                                        .conv_width     = kConvHistory,
                                        .value_heads    = ops::kGdpControlHeads,
                                        .value_head_dim = ops::kGdpValueDim,
                                        .key_head_dim   = ops::kGdpKeyDim,
                                        .slot_count     = lanes,
                                        .conv_dtype     = DType::BF16};
}

// The verification round records: GdpFoldRecords planes over every GDP block.
struct RecordsLayout {
    TensorRegion input;
    TensorRegion key;
    TensorRegion value;
    TensorRegion decay;
    TensorRegion beta;
};

// One DSA layer's row cache (ops::DsaRowCache) of State::kCachedRows rows per lane.
struct RowCacheLayout {
    TensorRegion codes;
    TensorRegion scales;
    TensorRegion map;
    TensorRegion owners;
    TensorRegion stamps;
    TensorRegion clocks;
};

struct StateLayout {
    LinearAttentionStatePoolLayout gdp;
    std::optional<RecordsLayout> records;
    PagedKVPoolLayout dsa;
    std::vector<RowCacheLayout> row_caches; // per DSA layer
    TensorRegion window_codes;
    TensorRegion window_scales;
    TensorRegion lane_ids;
    TensorRegion token_counts;
    TensorRegion allowed;
    TensorRegion tail_logits;
    std::optional<TensorRegion> mtp_hidden;
    std::size_t bytes = 0;
};

// Pages of `tokens` tokens, rounded up; tokens >= 1.
std::int64_t pages_of(std::int64_t tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }

StateLayout plan_state(std::int32_t lanes, std::int32_t lane_capacity, std::int64_t pool_pages,
                       MtpExecution mtp) {
    LayoutBuilder builder;
    StateLayout layout;
    layout.gdp = plan_linear_attention_state_pool(builder, gdp_spec(lanes));
    if (enabled(mtp)) {
        // kVerifyWidth x 12 x 32 fits comfortably in I32 shape entries.
        const std::int32_t columns = kVerifyWidth * lanes;
        const std::int32_t blocks  = Geometry::gdp_blocks;
        layout.records             = RecordsLayout{
            .input = builder.add_tensor(DType::BF16, {Geometry::gdp_conv_channels, columns, blocks},
                                        kAlignment, "GDP round inputs"),
            .key   = builder.add_tensor(DType::BF16, {Geometry::gdp_key_rows, columns, blocks},
                                        kAlignment, "GDP round keys"),
            .value = builder.add_tensor(DType::BF16, {Geometry::gdp_value_rows, columns, blocks},
                                        kAlignment, "GDP round values"),
            .decay = builder.add_tensor(DType::FP32, {ops::kGdpControlHeads, columns, blocks},
                                        kAlignment, "GDP round decays"),
            .beta  = builder.add_tensor(DType::FP32,
                                        {ops::kGdpUpdates * ops::kGdpControlHeads, columns, blocks},
                                        kAlignment, "GDP round betas"),
        };
    }
    const std::vector<PagedKVPlaneSpec> block_planes = ops::dsa_paged_plane_specs();
    PagedKVPoolSpec spec{
        .page_group_count      = static_cast<std::uint32_t>(pool_pages),
        .logical_page_capacity = static_cast<std::uint32_t>(lane_capacity / ops::kDsaPageTokens),
        .table_rows            = lanes,
        .plane_order           = PagedKVPlaneOrder::PageMajor,
        .planes                = {},
    };
    // The MTP head's planes follow the attention blocks' as one more DSA layer.
    const std::int32_t dsa_layers = kAttentionBlocks + (enabled(mtp) ? 1 : 0);
    spec.planes.reserve(block_planes.size() * static_cast<std::size_t>(dsa_layers));
    for (std::int32_t block = 0; block < dsa_layers; ++block) {
        spec.planes.insert(spec.planes.end(), block_planes.begin(), block_planes.end());
    }
    layout.dsa                          = plan_paged_kv_pool(builder, spec);
    constexpr std::int32_t kRowBytes    = 2 * ops::kDsaHeadDim;
    constexpr std::int32_t kRowScales   = 2 * ops::kDsaKvGroups;
    constexpr std::int32_t kCachedRows  = State::kCachedRows;
    constexpr std::int32_t kMapRowBytes = sizeof(std::uint16_t);
    layout.row_caches.reserve(static_cast<std::size_t>(dsa_layers));
    for (std::int32_t layer = 0; layer < dsa_layers; ++layer) {
        layout.row_caches.push_back(RowCacheLayout{
            .codes  = builder.add_tensor(DType::U8, {kRowBytes, kCachedRows, lanes}, kAlignment,
                                         "cached K|V codes"),
            .scales = builder.add_tensor(DType::U8, {kRowScales, kCachedRows, lanes}, kAlignment,
                                         "cached K|V scales"),
            .map = builder.add_tensor(DType::U8, {kMapRowBytes, lane_capacity, lanes}, kAlignment,
                                      "cached K|V row map"),
            .owners = builder.add_tensor(DType::I32, {kCachedRows, lanes}, kAlignment,
                                         "cached K|V row owners"),
            .stamps = builder.add_tensor(DType::I32, {kCachedRows, lanes}, kAlignment,
                                         "cached K|V row stamps"),
            .clocks = builder.add_tensor(DType::I32, {lanes}, kAlignment, "K|V cache clocks"),
        });
    }
    layout.window_codes =
        builder.add_tensor(DType::U8, {kRowBytes, lane_capacity}, kAlignment, "K|V window codes");
    layout.window_scales =
        builder.add_tensor(DType::U8, {kRowScales, lane_capacity}, kAlignment, "K|V window scales");
    layout.lane_ids =
        builder.add_tensor(DType::I32, {kLaneIdStride, lanes}, kAlignment, "lane ids");
    layout.token_counts =
        builder.add_tensor(DType::I32, {kVocabRows, lanes}, kAlignment, "sampling token counts");
    // U32 words held as I32 storage (DType has no U32).
    layout.allowed = builder.add_tensor(DType::I32, {State::kAllowedTokenWordStride, lanes},
                                        kAlignment, "token eligibility bitsets");
    layout.tail_logits =
        builder.add_tensor(DType::BF16, {kVocabRows, lanes}, kAlignment, "retained tail logits");
    if (enabled(mtp)) {
        layout.mtp_hidden = builder.add_tensor(DType::BF16, {Geometry::hidden, lanes}, kAlignment,
                                               "pending MTP hidden states");
    }
    layout.bytes = builder.finish(kAlignment, "Mistral 5 lane state");
    return layout;
}

// Binds attention block `block`'s planes, in dsa_paged_plane_specs order, from the pool. A
// PageMajor plane is [lead, 64, 1, P] (one head); the DSA Ops take the same bytes as [lead, 64, P].
DsaLayer bind_dsa_layer(const PagedKVPool& pool, const RowCacheLayout& cache, DeviceSpan span,
                        std::int32_t block) {
    const std::size_t per_block = ops::dsa_paged_plane_specs().size();
    const std::size_t base      = static_cast<std::size_t>(block) * per_block;
    const auto plane            = [&](std::size_t index) {
        const Tensor& full = pool.plane(base + index);
        return Tensor(full.data, full.dtype, {full.ne[0], full.ne[1], full.ne[3]});
    };
    return DsaLayer{.state       = {.kv_codes     = plane(0),
                                    .kv_scales    = plane(1),
                                    .index_codes  = plane(2),
                                    .index_scales = plane(3),
                                    .block_tables = pool.block_tables()},
                    .cache       = {.rows   = {.codes  = cache.codes.bind(span),
                                               .scales = cache.scales.bind(span),
                                               .map    = cache.map.bind(span)},
                                    .owners = cache.owners.bind(span),
                                    .stamps = cache.stamps.bind(span),
                                    .clocks = cache.clocks.bind(span)},
                    .first_plane = base};
}

// Validates the constructor arguments and returns one lane's capacity: the context in whole DSA
// pages.
std::int32_t checked_lane_capacity(std::int32_t lanes, std::int32_t context_tokens,
                                   std::int64_t pool_tokens) {
    if (lanes < 1 || lanes > kMaxLanes) {
        throw std::invalid_argument("mistral5 State: lanes must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    if (context_tokens < 1 || context_tokens > ops::kDsaMaximumCapacity) {
        throw std::invalid_argument("mistral5 State: the context must be in [1, " +
                                    std::to_string(ops::kDsaMaximumCapacity) + "]");
    }
    if (pool_tokens < 1 || pages_of(pool_tokens) > ops::kDsaMaximumPages) {
        throw std::invalid_argument("mistral5 State: the DSA pool must hold 1 to 2^24 pages");
    }
    // kDsaMaximumCapacity is a page multiple, so the rounded context stays within it.
    return static_cast<std::int32_t>(pages_of(context_tokens) * kPageTokens);
}

} // namespace

std::size_t State::device_bytes(std::int32_t lanes, std::int32_t context_tokens,
                                std::int64_t pool_tokens, MtpExecution mtp) {
    const std::int32_t lane_capacity = checked_lane_capacity(lanes, context_tokens, pool_tokens);
    return plan_state(lanes, lane_capacity, pages_of(pool_tokens), mtp).bytes;
}

State::State(std::int32_t lanes, std::int32_t context_tokens, std::int64_t pool_tokens,
             MtpExecution mtp)
    : lanes_(lanes), lane_capacity_(checked_lane_capacity(lanes, context_tokens, pool_tokens)),
      mtp_(mtp) {
    const StateLayout layout = plan_state(lanes, lane_capacity_, pages_of(pool_tokens), mtp);
    backing_                 = DeviceBuffer(layout.bytes);
    const DeviceSpan span{backing_.p, backing_.bytes};
    gdp_ = LinearAttentionStatePool(span, layout.gdp);
    if (layout.records) {
        records_ = ops::GdpFoldRecords{.input = layout.records->input.bind(span),
                                       .key   = layout.records->key.bind(span),
                                       .value = layout.records->value.bind(span),
                                       .decay = layout.records->decay.bind(span),
                                       .beta  = layout.records->beta.bind(span)};
    }
    require_host_memory("the mistral5 KV pool's host rows", layout.dsa.host_bytes);
    pool_                         = std::make_unique<PagedKVPool>(span, layout.dsa);
    const std::int32_t dsa_layers = kAttentionBlocks + (enabled(mtp) ? 1 : 0);
    for (std::int32_t block = 0; block < dsa_layers; ++block) {
        const auto layer = static_cast<std::size_t>(block);
        dsa_.at(layer)   = bind_dsa_layer(*pool_, layout.row_caches.at(layer), span, block);
    }
    row_window_   = ops::DsaRows{.codes  = layout.window_codes.bind(span),
                                 .scales = layout.window_scales.bind(span),
                                 .map    = Tensor()};
    lane_ids_     = layout.lane_ids.bind(span);
    token_counts_ = layout.token_counts.bind(span);
    allowed_      = layout.allowed.bind(span);
    tail_logits_  = layout.tail_logits.bind(span);
    if (layout.mtp_hidden) { mtp_hidden_ = layout.mtp_hidden->bind(span); }
    lane_states_.resize(static_cast<std::size_t>(lanes));
    // Host tiers size their slabs from the static image size; it must equal the bound image.
    const std::size_t mtp_bytes =
        enabled(mtp) ? mtp_hidden_.slice(1, 0, 1).bytes() + sizeof(MtpLaneState) : 0;
    if (gdp_.conv_host_image_bytes() + gdp_.recurrent_host_image_bytes() +
            tail_logits_.slice(1, 0, 1).bytes() + mtp_bytes !=
        continuation_bytes(mtp)) {
        throw std::logic_error("mistral5 State: the bound continuation image differs from the "
                               "static size");
    }

    // Every lane starts closed: zero state and every block-table entry unmapped (-1). open resets
    // a lane's row caches before their first use.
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
    const bool free_lane = std::any_of(lane_states_.begin(), lane_states_.end(),
                                       [](const LaneState& lane) { return !lane.open; });
    return free_lane && pool_->can_reserve(static_cast<std::uint32_t>(pages_of(reserve_tokens)));
}

std::optional<std::int32_t> State::open(std::int64_t reserve_tokens, cudaStream_t stream) {
    if (!can_open(reserve_tokens)) { return std::nullopt; }
    std::int32_t lane = 0;
    while (lane_states_.at(static_cast<std::size_t>(lane)).open) { ++lane; }
    const auto pages             = static_cast<std::uint32_t>(pages_of(reserve_tokens));
    PagedKVAllocation allocation = pool_->reserve(pages);
    allocation.materialize_pages(pages, stream);
    allocation.bind_row(lane, stream);
    gdp_.zero_slot(lane, stream);
    reset_sampling_counts(lane, stream);
    reset_row_caches(lane, stream);
    lane_states_[static_cast<std::size_t>(lane)] = LaneState{.open            = true,
                                                             .committed       = 0,
                                                             .reserved_tokens = reserve_tokens,
                                                             .pages = std::move(allocation)};
    return lane;
}

void State::close(std::int32_t lane, cudaStream_t stream) {
    static_cast<void>(open_lane(lane));
    // The row is unmapped in stream order, after every enqueued reader of the lane.
    const Tensor row = pool_->block_table_row(lane);
    CUDA_CHECK(cudaMemsetAsync(row.data, 0xff, row.bytes(), stream));
    lane_states_[static_cast<std::size_t>(lane)] = LaneState{};
}

const State::LaneState& State::open_lane(std::int32_t lane) const {
    if (lane < 0 || lane >= lanes_ || !lane_states_[static_cast<std::size_t>(lane)].open) {
        throw std::out_of_range("mistral5 State: lane " + std::to_string(lane) + " is not open");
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
        throw std::out_of_range("mistral5 State: " + std::to_string(tokens) +
                                " tokens exceed lane " + std::to_string(lane) +
                                "'s remaining reservation of " +
                                std::to_string(checked.reserved_tokens - checked.committed));
    }
    lane_states_[static_cast<std::size_t>(lane)].committed += tokens;
}

void State::resize(std::int32_t lane, std::int32_t frontier, std::int64_t reserve_tokens,
                   cudaStream_t stream) {
    const LaneState& checked = open_lane(lane);
    if (frontier < 0 || reserve_tokens < 1 || reserve_tokens > lane_capacity_ ||
        frontier > reserve_tokens || frontier > checked.committed) {
        throw std::out_of_range("mistral5 resize exceeds the lane's valid extent");
    }
    LaneState& state     = lane_states_[static_cast<std::size_t>(lane)];
    const auto pages     = static_cast<std::uint32_t>(pages_of(reserve_tokens));
    const auto old_pages = state.pages.mapped_page_count();
    const PagedKVResize change{.allocation       = &state.pages,
                               .mapped_pages     = std::min(old_pages, pages),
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
    reset_sampling_counts(lane, stream);
}

void State::reset_sampling_counts(std::int32_t lane, cudaStream_t stream) const {
    const Tensor counts = token_counts_.slice(1, lane, 1);
    CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), stream));
}

std::span<DsaLayer> State::dsa_layers() noexcept {
    return std::span(dsa_).first(Geometry::attention_blocks.size() + (enabled(mtp_) ? 1 : 0));
}

void State::reset_row_caches(std::int32_t lane, cudaStream_t stream) {
    for (DsaLayer& layer : dsa_layers()) { ops::dsa_row_cache_reset(layer.cache, lane, stream); }
}

void State::stage_rows(const DsaLayer& layer, std::int32_t lane, std::int32_t first,
                       std::int32_t count, cudaStream_t stream) {
    const LaneState& state = open_lane(lane);
    if (first < 0 || count < 0 || first > lane_capacity_ - count) {
        throw std::invalid_argument("mistral5 State: staged rows exceed the lane capacity");
    }
    // The codes and scales planes lead the layer's, in DsaRows order.
    const std::array<const Tensor*, 2> window{&row_window_.codes, &row_window_.scales};
    for (std::size_t plane = 0; plane < window.size(); ++plane) {
        copy_paged_kv_rows_to_device(
            state.pages, *pool_, layer.first_plane + plane, static_cast<std::uint32_t>(first),
            static_cast<std::uint32_t>(count),
            static_cast<std::byte*>(window[plane]->data) + first * window[plane]->nb[1], stream);
    }
}

PagedKVAllocation& State::pages(std::int32_t lane) {
    static_cast<void>(open_lane(lane));
    return lane_states_[static_cast<std::size_t>(lane)].pages;
}

std::size_t State::continuation_bytes(MtpExecution mtp) noexcept {
    constexpr std::size_t gdp_block = static_cast<std::size_t>(Geometry::gdp_conv_channels) *
                                          kConvHistory * sizeof(std::uint16_t) +
                                      static_cast<std::size_t>(ops::kGdpKeyDim) *
                                          ops::kGdpValueDim * ops::kGdpControlHeads * sizeof(float);
    constexpr std::size_t mtp_bytes =
        static_cast<std::size_t>(Geometry::hidden) * sizeof(std::uint16_t) + sizeof(MtpLaneState);
    return static_cast<std::size_t>(Geometry::gdp_blocks) * gdp_block +
           static_cast<std::size_t>(kVocabRows) * sizeof(std::uint16_t) +
           (enabled(mtp) ? mtp_bytes : 0);
}

Tensor State::tail_logits(std::int32_t lane) const {
    static_cast<void>(open_lane(lane));
    return tail_logits_.slice(1, lane, 1);
}

void State::pack_continuation(std::int32_t lane, void* destination, cudaStream_t stream,
                              HazardEvidence hazards) const {
    static_cast<void>(open_lane(lane));
    auto* bytes            = static_cast<std::byte*>(destination);
    const std::size_t conv = gdp_.conv_host_image_bytes();
    gdp_.pack_slot_to_host(lane, bytes, bytes + conv, stream);
    bytes += conv + gdp_.recurrent_host_image_bytes();
    const Tensor logits = tail_logits(lane);
    CUDA_CHECK(cudaMemcpyAsync(bytes, logits.data, logits.bytes(), cudaMemcpyDeviceToHost, stream));
    if (!enabled(mtp_)) { return; }
    bytes += logits.bytes();
    const Tensor hidden = mtp_hidden(lane);
    CUDA_CHECK(cudaMemcpyAsync(bytes, hidden.data, hidden.bytes(), cudaMemcpyDeviceToHost, stream));
    // Host data, written now, disjoint from the bytes the stream's copies write. A checkpoint
    // carries the lane's drafting law but none of its request's acceptance evidence.
    MtpLaneState image = lane_states_[static_cast<std::size_t>(lane)].mtp;
    if (hazards == HazardEvidence::Checkpoint) {
        runtime::chain_reset(image.adaptive, image.adaptive.law);
    }
    std::memcpy(bytes + hidden.bytes(), &image, sizeof(MtpLaneState));
}

void State::unpack_continuation(std::int32_t lane, const void* source, cudaStream_t stream) {
    static_cast<void>(open_lane(lane));
    const auto* bytes      = static_cast<const std::byte*>(source);
    const std::size_t conv = gdp_.conv_host_image_bytes();
    const Tensor logits    = tail_logits(lane);
    // The image is complete when it is handed over, so its host evidence is read and validated
    // before any of it replaces the lane's state.
    MtpLaneState image;
    if (enabled(mtp_)) {
        std::memcpy(&image,
                    bytes + conv + gdp_.recurrent_host_image_bytes() + logits.bytes() +
                        mtp_hidden(lane).bytes(),
                    sizeof(MtpLaneState));
        std::uint8_t law = 0;
        std::memcpy(&law, &image.adaptive.law, sizeof(law));
        if (law >= runtime::kAdaptiveDraftLaws || !runtime::chain_counts_valid(image.adaptive) ||
            (image.adaptive.last_arm > kMaxDrafts &&
             image.adaptive.last_arm != runtime::kChainNoArm)) {
            throw std::invalid_argument("mistral5 continuation has invalid MTP drafting evidence");
        }
    }
    // The image accompanies restored pages, or a rewind over them.
    reset_row_caches(lane, stream);
    gdp_.unpack_slot_from_host(lane, bytes, bytes + conv, stream);
    bytes += conv + gdp_.recurrent_host_image_bytes();
    CUDA_CHECK(cudaMemcpyAsync(logits.data, bytes, logits.bytes(), cudaMemcpyHostToDevice, stream));
    if (!enabled(mtp_)) { return; }
    bytes += logits.bytes();
    const Tensor hidden = mtp_hidden(lane);
    CUDA_CHECK(cudaMemcpyAsync(hidden.data, bytes, hidden.bytes(), cudaMemcpyHostToDevice, stream));
    lane_states_[static_cast<std::size_t>(lane)].mtp = image;
}

void State::copy_prefix(std::int32_t destination, std::int32_t source, std::int32_t frontier,
                        cudaStream_t stream) {
    const LaneState& from = open_lane(source);
    static_cast<void>(open_lane(destination));
    if (destination == source || frontier < 1 || frontier > from.committed) {
        throw std::out_of_range("mistral5 prefix copy has an invalid source extent");
    }
    LaneState& to = lane_states_[static_cast<std::size_t>(destination)];
    copy_paged_kv_allocation(from.pages, to.pages, *pool_,
                             static_cast<std::uint32_t>(pages_of(frontier)), stream);
    reset_row_caches(destination, stream);
    gdp_.copy_slot(source, destination, stream);
    const Tensor logits_from = tail_logits(source);
    const Tensor logits_to   = tail_logits(destination);
    CUDA_CHECK(cudaMemcpyAsync(logits_to.data, logits_from.data, logits_from.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    if (enabled(mtp_)) {
        const Tensor hidden_from = mtp_hidden(source);
        const Tensor hidden_to   = mtp_hidden(destination);
        CUDA_CHECK(cudaMemcpyAsync(hidden_to.data, hidden_from.data, hidden_from.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        to.mtp = from.mtp;
    }
    to.committed = frontier;
}

void State::settle_recurrent(std::span<const std::int32_t> lanes, cudaStream_t /*stream*/) const {
    for (const std::int32_t lane : lanes) { static_cast<void>(open_lane(lane)); }
}

void State::require_mtp() const {
    if (!enabled(mtp_)) { throw std::logic_error("mistral5 State: the MTP drafter is disabled"); }
}

State::RoundRecords State::round_records(std::int32_t gdp_block, std::int32_t columns) const {
    require_mtp();
    if (gdp_block < 0 || gdp_block >= Geometry::gdp_blocks) {
        throw std::out_of_range("mistral5 State: GDP block " + std::to_string(gdp_block) +
                                " out of range");
    }
    if (columns < 1 || columns > kVerifyWidth * lanes_) {
        throw std::out_of_range("mistral5 State: " + std::to_string(columns) +
                                " round columns outside the record capacity");
    }
    // Block g's plane [rows, capacity] at [:, :columns]: the leading columns of one layer.
    const auto plane = [&](const Tensor& records) {
        return records.slice(2, gdp_block, 1).slice(1, 0, columns).view({records.ne[0], columns});
    };
    return RoundRecords{.input = plane(records_.input),
                        .key   = plane(records_.key),
                        .value = plane(records_.value),
                        .decay = plane(records_.decay),
                        .beta  = plane(records_.beta)};
}

void State::fold_round(std::int32_t width, std::span<const ops::GdpFoldRow> rows,
                       cudaStream_t stream) {
    require_mtp();
    for (const ops::GdpFoldRow& row : rows) { static_cast<void>(open_lane(row.state_slot)); }
    ops::gated_delta_product_fold(records_, width, gdp_.all_layers_view(), rows, stream);
}

Tensor State::gdp_convolution_pool(std::int32_t gdp_block) const {
    return gdp_.conv.at(static_cast<std::size_t>(gdp_block));
}

Tensor State::gdp_recurrent_pool(std::int32_t gdp_block) const {
    return gdp_.recurrent.at(static_cast<std::size_t>(gdp_block));
}

Tensor State::gdp_convolution(std::int32_t gdp_block, std::int32_t lane) const {
    return gdp_.conv_slot(static_cast<std::uint32_t>(gdp_block), lane);
}

Tensor State::gdp_recurrent(std::int32_t gdp_block, std::int32_t lane) const {
    return gdp_.recurrent_slot(static_cast<std::uint32_t>(gdp_block), lane);
}

DsaLayer& State::dsa(std::int32_t attention_block) {
    if (attention_block < 0 || attention_block >= kAttentionBlocks) {
        throw std::out_of_range("mistral5 State: attention block " +
                                std::to_string(attention_block) + " out of range");
    }
    return dsa_[static_cast<std::size_t>(attention_block)];
}

DsaLayer& State::mtp_dsa() {
    require_mtp();
    return dsa_[static_cast<std::size_t>(kAttentionBlocks)];
}

Tensor State::mtp_hidden(std::int32_t lane) const {
    require_mtp();
    static_cast<void>(open_lane(lane));
    return mtp_hidden_.slice(1, lane, 1);
}

MtpLaneState& State::mtp_lane(std::int32_t lane) {
    require_mtp();
    static_cast<void>(open_lane(lane));
    return lane_states_[static_cast<std::size_t>(lane)].mtp;
}

Tensor State::lane_id(std::int32_t lane) const {
    if (lane < 0 || lane >= lanes_) {
        throw std::out_of_range("mistral5 State: lane " + std::to_string(lane) +
                                " is outside the lanes");
    }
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

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
