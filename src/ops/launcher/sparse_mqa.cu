#include "ops/launcher/sparse_mqa.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.h"
#include "ops/common/tail_rope.cuh"
#include "ops/kernel/index_select.cuh"
#include "ops/kernel/kv_row_encode.cuh"
#include "ops/kernel/sparse_mqa_attention.cuh"
#include "ops/kernel/sparse_mqa_state.cuh"

#include <algorithm>
#include <array>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kEncodeThreads  = 256;
constexpr int kEncodeGridCap  = 4096;
constexpr int kRowWarpsPerCta = 8;
// Attention CTAs a decode-width call aims for: one per SM (a CTA's registers, 160 per thread,
// leave room for one per SM).
constexpr int kAttentionCtaTarget = 170;

// Call widths that take the Launch merge when the device cuts their cluster size (attention_plan).
// Each width is chosen from its own RTX 5090 evidence (plans/deepseek-v4.1-flash.md Section 8.4,
// S18a; public-Op times per call at 1,024 and 4,096 tokens, cold = L2 flushed before each call):
// - T = 8 (5 wanted splits, 4 clustered): 3.6-4.6 us faster cold, 3.5 us warm; P5 B8 gains on
//   the code and prose panels.
// - T = 14 (3, 2): 6.1-6.2 us faster cold, 4.4 us warm, the largest gain of any width.
// - T = 6 and 7 (7, 5 and 6, 5): 1.6-2.4 us faster cold, 1.2-1.6 us slower warm, where the cluster
//   route already holds two chunks per CTA and the gain is load parallelism; no P5 cell runs them.
// The other cut widths keep the cluster merge: T = 3 and 4 (10, 8) win the Op, but P5 B4 lost a
// prose pair beyond its drift; T = 5 (8, 7) ties or wins by 0.4 us cold and is 1.2 us slower warm.
constexpr bool launch_merge_width(std::int32_t columns) {
    return (columns >= 6 && columns <= 8) || columns == 14;
}

template <class Kernel>
void allow_dynamic_smem(Kernel kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes)));
}

template <bool QuantizedOut, SplitMerge Merge>
void configure_attention() {
    static const bool configured = [] {
        constexpr auto kernel = sparse_mqa_attention_kernel<QuantizedOut, Merge>;
        allow_dynamic_smem(kernel, kAttnSmemBytes);
        if constexpr (Merge == SplitMerge::Cluster) {
            CUDA_CHECK(
                cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        return true;
    }();
    (void)configured;
}

// Launches the attention kernel as a programmatic dependent: with the Cluster merge in clusters of
// args.splits CTAs along x (more than 8 is a non-portable cluster size); with the Launch merge as
// independent CTAs followed by the merge kernel, a programmatic dependent of the attention kernel.
template <bool QuantizedOut, SplitMerge Merge>
void launch_attention(const SparseMqaArgs& args, cudaStream_t stream) {
    configure_attention<QuantizedOut, Merge>();
    const bool clustered = Merge == SplitMerge::Cluster && args.splits > 1;
    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    if (clustered) {
        attributes[1].id               = cudaLaunchAttributeClusterDimension;
        attributes[1].val.clusterDim.x = static_cast<unsigned>(args.splits);
        attributes[1].val.clusterDim.y = 1;
        attributes[1].val.clusterDim.z = 1;
    }
    const unsigned pairs = static_cast<unsigned>(args.columns) * kAttnHeadGroups;
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(pairs * static_cast<unsigned>(args.splits));
    config.blockDim         = dim3(kAttnThreads);
    config.dynamicSmemBytes = kAttnSmemBytes;
    config.stream           = stream;
    config.attrs            = attributes;
    config.numAttrs         = clustered ? 2 : 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, sparse_mqa_attention_kernel<QuantizedOut, Merge>, args));
    if constexpr (Merge == SplitMerge::Launch) {
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dim3(pairs * kAttnMergeCtas), dim3(kAttnThreads), 0, stream},
            sparse_mqa_merge_kernel<QuantizedOut>, args));
    }
}

const std::uint8_t* bytes_of(const Tensor& t) { return static_cast<const std::uint8_t*>(t.data); }

std::uint8_t* bytes_of(Tensor& t) { return static_cast<std::uint8_t*>(t.data); }

} // namespace

void kv_row_encode_launch(const Tensor& x, KvRowCodec codec, Tensor& codes, Tensor& scales,
                          cudaStream_t stream) {
    const std::int32_t rows   = x.ne[1];
    const std::int64_t blocks = std::clamp<std::int64_t>(
        div_up<std::int64_t>(rows, kEncodeThreads / 32), 1, kEncodeGridCap);
    const std::int64_t x_stride     = x.nb[1] / 4;
    auto* scale_bytes               = scales.data != nullptr ? bytes_of(scales) : nullptr;
    const std::int64_t scale_stride = scales.data != nullptr ? scales.nb[1] : 0;
    const dim3 grid(static_cast<unsigned>(blocks));
    switch (codec) {
    case KvRowCodec::E4M3_UE8M0_G32:
        kv_row_encode_kernel<KvRowCodec::E4M3_UE8M0_G32><<<grid, kEncodeThreads, 0, stream>>>(
            static_cast<const float*>(x.data), x_stride, bytes_of(codes), codes.nb[1], scale_bytes,
            scale_stride, rows);
        break;
    case KvRowCodec::E2M1_UE8M0_G32:
        kv_row_encode_kernel<KvRowCodec::E2M1_UE8M0_G32><<<grid, kEncodeThreads, 0, stream>>>(
            static_cast<const float*>(x.data), x_stride, bytes_of(codes), codes.nb[1], scale_bytes,
            scale_stride, rows);
        break;
    case KvRowCodec::E2M1_E4M3_G16:
        kv_row_encode_kernel<KvRowCodec::E2M1_E4M3_G16><<<grid, kEncodeThreads, 0, stream>>>(
            static_cast<const float*>(x.data), x_stride, bytes_of(codes), codes.nb[1], scale_bytes,
            scale_stride, rows);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void swa_kv_row_launch(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                       const Tensor* lanes, TailRope rope, const SwaRing* ring,
                       const SwaStaging* staging, cudaStream_t stream) {
    const std::int32_t columns = kv.ne[1];
    const dim3 grid(static_cast<unsigned>(div_up(columns, kRowWarpsPerCta)));
    const TailRopeFreqs freqs = tail_rope_freqs(rope);
    if (staging != nullptr) {
        swa_kv_row_kernel<true><<<grid, 32 * kRowWarpsPerCta, 0, stream>>>(
            static_cast<const float*>(kv.data), static_cast<const float*>(norm_weight.data),
            static_cast<const std::int32_t*>(positions.data), nullptr, columns, freqs,
            static_cast<std::uint8_t*>(staging->rows.data), 0, 0, staging->start,
            staging->rows.ne[1]);
    } else {
        swa_kv_row_kernel<false><<<grid, 32 * kRowWarpsPerCta, 0, stream>>>(
            static_cast<const float*>(kv.data), static_cast<const float*>(norm_weight.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(lanes->data), columns, freqs,
            static_cast<std::uint8_t*>(ring->rows.data), ring->rows.nb[2], ring->rows.ne[2], 0, 0);
    }
    CUDA_CHECK(cudaGetLastError());
}

void swa_kv_append_normalized_query_launch(const Tensor& kv, const Tensor& kv_weight,
                                           const Tensor& positions, const Tensor& lanes,
                                           TailRope rope, SwaRing& ring, const Tensor& q,
                                           const Tensor& query_weight, I8G32Activation& query_i8,
                                           const Tensor* query_bf16, cudaStream_t stream) {
    const SwaNormalizedQueryArgs query{
        .input    = static_cast<const float*>(q.data),
        .weight   = static_cast<const float*>(query_weight.data),
        .codes    = static_cast<std::uint8_t*>(query_i8.codes.data),
        .params   = static_cast<float2*>(query_i8.group_params.data),
        .capacity = query_i8.codes.nb[2] / 32,
        .bf16     = query_bf16 != nullptr ? static_cast<__nv_bfloat16*>(query_bf16->data) : nullptr,
    };
    swa_kv_append_normalized_query_kernel<<<static_cast<unsigned>(kv.ne[1]), kSwaQueryThreads, 0,
                                            stream>>>(
        static_cast<const float*>(kv.data), static_cast<const float*>(kv_weight.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(lanes.data), tail_rope_freqs(rope), bytes_of(ring.rows),
        ring.rows.nb[2], ring.rows.ne[2], query);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_launch(const SwaStaging& staging, std::int32_t count, std::int32_t lane,
                            SwaRing& ring, cudaStream_t stream) {
    const std::int32_t first = std::max(0, count - kSparseMqaWindow);
    const std::int32_t rows  = count - first;
    constexpr int kThreads   = 256;
    const std::int64_t words = static_cast<std::int64_t>(rows) * (kSwaRowBytes / 16);
    swa_ring_commit_kernel<<<static_cast<unsigned>(div_up<std::int64_t>(words, kThreads)), kThreads,
                             0, stream>>>(
        bytes_of(staging.rows), staging.rows.nb[1], first, rows, staging.start,
        bytes_of(ring.rows) + static_cast<std::int64_t>(lane) * ring.rows.nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

CompressedPlanes compressed_planes(CompressedKvState& state) {
    return {bytes_of(state.main),
            bytes_of(state.index_codes),
            bytes_of(state.index_scales),
            state.main.nb[2],
            state.index_codes.nb[2],
            state.index_scales.nb[2],
            static_cast<const std::int32_t*>(state.block_tables.data),
            state.block_tables.ne[0],
            state.main.ne[2],
            state.block_tables.ne[1],
            state.ratio};
}

} // namespace

void kv_compress_launch(const Tensor& kv, const Tensor& score, const Tensor& pending,
                        const Tensor& norm_weight, const Tensor& index_key_weight,
                        const Tensor& index_key_norm, const Tensor& positions, const Tensor& lanes,
                        TailRope rope, CompressedKvState& state, cudaStream_t stream) {
    const bool pooled = state.ratio == 2;
    kv_compress_kernel<<<static_cast<unsigned>(kv.ne[1]), kCompressThreads, 0, stream>>>(
        static_cast<const float*>(kv.data),
        pooled ? static_cast<const float*>(score.data) : nullptr,
        pooled ? static_cast<const float*>(pending.data) : nullptr, pooled ? pending.nb[2] / 4 : 0,
        static_cast<const float*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(index_key_weight.data),
        static_cast<const float*>(index_key_norm.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(lanes.data), tail_rope_freqs(rope),
        compressed_planes(state));
    CUDA_CHECK(cudaGetLastError());
}

void kv_compress_commit_launch(const Tensor& kv, const Tensor& score, const Tensor& positions,
                               const Tensor& lanes, const Tensor& columns, Tensor& pending,
                               cudaStream_t stream) {
    kv_compress_commit_kernel<<<static_cast<unsigned>(columns.ne[0]), kMainKvRowDim / 4, 0,
                                stream>>>(
        static_cast<const float*>(kv.data), static_cast<const float*>(score.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(columns.data), kv.ne[1], pending.ne[2],
        static_cast<float*>(pending.data), pending.nb[2] / 4);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Slice CTAs a decode-width call aims for: one per SM of the 170 with a little slack (a slice CTA
// holds most of an SM's shared memory).
constexpr std::int64_t kIndexTargetCtas = 160;
// Slice-columns per launch; wider calls run several launches so the workspace stays bounded.
constexpr std::int64_t kIndexLaunchSlices  = 4096;
constexpr std::size_t kIndexWorkspaceAlign = 256;

std::size_t align_up(std::size_t bytes) {
    return (bytes + kIndexWorkspaceAlign - 1) / kIndexWorkspaceAlign * kIndexWorkspaceAlign;
}

template <IndexSelectMode Mode>
void launch_index_select_group(const IndexSelectArgs& args, std::int32_t columns,
                               cudaStream_t stream) {
    constexpr std::size_t kSliceSmem = sizeof(IndexSliceSmem);
    constexpr std::size_t kMergeSmem = sizeof(IndexMergeSmem);
    static const bool configured     = [] {
        allow_dynamic_smem(index_slice_kernel<Mode, true>, kSliceSmem);
        allow_dynamic_smem(index_slice_kernel<Mode, false>, kSliceSmem);
        allow_dynamic_smem(index_merge_kernel<Mode>, kMergeSmem);
        return true;
    }();
    (void)configured;
    const dim3 slice_grid(static_cast<unsigned>(columns) * static_cast<unsigned>(args.slices));
    if (args.slices == 1) {
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{slice_grid, dim3(kIndexSliceThreads), kSliceSmem, stream},
            index_slice_kernel<Mode, true>, args));
        return;
    }
    CUDA_CHECK(pdl::launch_dependent(
        pdl::LaunchConfig{slice_grid, dim3(kIndexSliceThreads), kSliceSmem, stream},
        index_slice_kernel<Mode, false>, args));
    const dim3 merge_grid(static_cast<unsigned>(columns),
                          Mode == IndexSelectMode::FullWithPool ? 2U : 1U);
    CUDA_CHECK(pdl::launch_dependent(
        pdl::LaunchConfig{merge_grid, dim3(kIndexMergeThreads), kMergeSmem, stream},
        index_merge_kernel<Mode>, args));
}

} // namespace

IndexSelectPlan index_select_plan(std::int32_t columns, const CompressedKvState& state,
                                  IndexSelectMode mode) {
    const std::int64_t capacity_rows =
        static_cast<std::int64_t>(state.block_tables.ne[0]) * (kCompressedPageTokens / state.ratio);
    const std::int64_t capacity_units = mode == IndexSelectMode::PoolMasked
                                            ? kCandidateBlocks
                                            : div_up<std::int64_t>(capacity_rows, 8);
    const std::int64_t fit =
        std::max<std::int64_t>(div_up<std::int64_t>(capacity_units, kIndexSliceUnits), 1);
    const std::int64_t useful =
        std::max<std::int64_t>(div_up<std::int64_t>(capacity_units, kIndexSliceMinUnits), 1);
    const std::int64_t target = div_up<std::int64_t>(kIndexTargetCtas, columns);
    const std::int64_t slices = std::max(fit, std::min(target, useful));
    IndexSelectPlan plan;
    plan.slices        = static_cast<std::int32_t>(slices);
    plan.group_columns = slices == 1 ? columns
                                     : static_cast<std::int32_t>(std::clamp<std::int64_t>(
                                           kIndexLaunchSlices / slices, 1, columns));
    if (slices > 1) {
        const auto group = static_cast<std::size_t>(plan.group_columns);
        const auto slots = group * static_cast<std::size_t>(slices) * kIndexTopK;
        plan.keys_bytes  = align_up(slots * sizeof(std::uint32_t));
        plan.rows_bytes  = align_up(slots * sizeof(std::int32_t));
        plan.counts_bytes =
            align_up(group * static_cast<std::size_t>(slices) * sizeof(std::int32_t));
        if (mode == IndexSelectMode::FullWithPool) {
            plan.unit_keys_bytes = align_up(group * static_cast<std::size_t>(slices) *
                                            kIndexSliceUnits * sizeof(std::uint32_t));
        }
    }
    return plan;
}

void index_select_launch(const Tensor& index_query, const Tensor& head_weights,
                         const Tensor& positions, const Tensor& lanes,
                         const CompressedKvState& state, TailRope rope, IndexSelectMode mode,
                         const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                         const IndexSelectPlan& plan, const IndexSelectWorkspace& workspace,
                         cudaStream_t stream) {
    IndexSelectArgs base{};
    base.codes                 = bytes_of(state.index_codes);
    base.scales                = bytes_of(state.index_scales);
    base.codes_page_stride     = state.index_codes.nb[2];
    base.scales_page_stride    = state.index_scales.nb[2];
    base.tables                = static_cast<const std::int32_t*>(state.block_tables.data);
    base.logical_pages         = state.block_tables.ne[0];
    base.physical_pages        = state.index_codes.ne[2];
    base.table_lanes           = state.block_tables.ne[1];
    base.ratio                 = state.ratio;
    base.freqs                 = tail_rope_freqs(rope);
    base.slices                = plan.slices;
    base.candidate_keys        = workspace.keys;
    base.candidate_rows        = workspace.rows;
    base.candidate_counts      = workspace.counts;
    base.unit_keys             = workspace.unit_keys;
    const auto* query          = static_cast<const float*>(index_query.data);
    const auto* weights        = static_cast<const float*>(head_weights.data);
    const auto* position       = static_cast<const std::int32_t*>(positions.data);
    const auto* lane           = static_cast<const std::int32_t*>(lanes.data);
    const auto* pool           = static_cast<const std::int32_t*>(pool_in.data);
    auto* selected             = static_cast<std::int32_t*>(topk.data);
    auto* blocks               = static_cast<std::int32_t*>(pool_out.data);
    const std::int32_t columns = positions.ne[0];
    for (std::int32_t first = 0; first < columns; first += plan.group_columns) {
        const std::int32_t count = std::min(plan.group_columns, columns - first);
        const auto offset        = static_cast<std::int64_t>(first);
        IndexSelectArgs args     = base;
        args.query               = query + offset * kIndexHeads * kIndexKeyDim;
        args.head_weights        = weights + offset * kIndexHeads;
        args.positions           = position + offset;
        args.lanes               = lane + offset;
        args.pool_in             = pool != nullptr ? pool + offset * kCandidateBlocks : nullptr;
        args.topk                = selected + offset * kIndexTopK;
        args.pool_out            = blocks != nullptr ? blocks + offset * kCandidateBlocks : nullptr;
        switch (mode) {
        case IndexSelectMode::Full:
            launch_index_select_group<IndexSelectMode::Full>(args, count, stream);
            break;
        case IndexSelectMode::FullWithPool:
            launch_index_select_group<IndexSelectMode::FullWithPool>(args, count, stream);
            break;
        case IndexSelectMode::PoolMasked:
            launch_index_select_group<IndexSelectMode::PoolMasked>(args, count, stream);
            break;
        }
    }
}

namespace {

// The launch shape of sparse_mqa_attention for `columns` columns of `slots` key slots (the window's
// plus the selection entries). The wanted split count per (column, head group) is the largest
// that keeps the call in one wave at one CTA per SM, at most one split per 64-slot chunk. When the
// device holds that many clusters of the wanted size at once, the splits merge in their cluster;
// otherwise the cluster size falls until they fit. A cut call at a launch_merge_width keeps the
// wanted count as independent CTAs with the Launch merge instead. An uncut call never takes it:
// the merge launch costs 1-2 us, which only restored splits repay.
// A function of the shapes and the device only, so a captured graph replays it unchanged.
struct AttentionPlan {
    int splits       = 1;
    SplitMerge merge = SplitMerge::Cluster;
};

AttentionPlan attention_plan(std::int32_t columns, std::int32_t slots) {
    // resident[s]: clusters of s CTAs the device runs at once (both Cluster instantiations share
    // their launch shape and resources). Every caller sizes its workspace through this function
    // before it captures a graph, so all four instantiations are configured here, outside capture.
    static const std::array<int, kAttnMaxSplits + 1> resident = [] {
        configure_attention<true, SplitMerge::Cluster>();
        configure_attention<false, SplitMerge::Cluster>();
        configure_attention<true, SplitMerge::Launch>();
        configure_attention<false, SplitMerge::Launch>();
        std::array<int, kAttnMaxSplits + 1> counts{};
        for (int splits = 1; splits <= kAttnMaxSplits; ++splits) {
            cudaLaunchAttribute cluster{};
            cluster.id               = cudaLaunchAttributeClusterDimension;
            cluster.val.clusterDim.x = static_cast<unsigned>(splits);
            cluster.val.clusterDim.y = 1;
            cluster.val.clusterDim.z = 1;
            cudaLaunchConfig_t config{};
            config.gridDim          = dim3(static_cast<unsigned>(splits));
            config.blockDim         = dim3(kAttnThreads);
            config.dynamicSmemBytes = kAttnSmemBytes;
            config.attrs            = &cluster;
            config.numAttrs         = 1;
            CUDA_CHECK(cudaOccupancyMaxActiveClusters(
                &counts[static_cast<std::size_t>(splits)],
                sparse_mqa_attention_kernel<true, SplitMerge::Cluster>, &config));
        }
        return counts;
    }();
    const std::int64_t groups = static_cast<std::int64_t>(columns) * kAttnHeadGroups;
    const int chunks          = div_up(slots, kAttnChunk);
    const int wanted = static_cast<int>(std::clamp<std::int64_t>(kAttentionCtaTarget / groups, 1,
                                                                 std::min(chunks, kAttnMaxSplits)));
    int clustered    = wanted;
    while (clustered > 1 && groups > resident[static_cast<std::size_t>(clustered)]) { --clustered; }
    if (clustered < wanted && launch_merge_width(columns)) { return {wanted, SplitMerge::Launch}; }
    return {clustered, SplitMerge::Cluster};
}

} // namespace

void sparse_mqa_attention_launch(const Tensor& q, const Tensor& positions,
                                 const Tensor* window_ends, const Tensor& lanes,
                                 const SwaRing& ring, const SwaStaging* staging,
                                 const SparseMqaSelection* selection, const Tensor& sinks,
                                 TailRope rope, Tensor* out_bf16, I8G32Activation* out_i8g32,
                                 float* partials, cudaStream_t stream) {
    SparseMqaArgs args{};
    args.q         = static_cast<const __nv_bfloat16*>(q.data);
    args.positions = static_cast<const std::int32_t*>(positions.data);
    if (window_ends != nullptr) {
        args.window_ends = static_cast<const std::int32_t*>(window_ends->data);
        args.window      = kSparseMqaBlockWindow;
    } else {
        args.window = kSparseMqaWindow;
    }
    args.lanes            = static_cast<const std::int32_t*>(lanes.data);
    args.columns          = positions.ne[0];
    args.ring             = bytes_of(ring.rows);
    args.ring_lane_stride = ring.rows.nb[2];
    args.ring_lanes       = ring.rows.ne[2];
    if (staging != nullptr) {
        args.staging        = bytes_of(staging->rows);
        args.staging_stride = staging->rows.nb[1];
        args.staging_start  = staging->start;
        args.staging_rows   = staging->rows.ne[1];
        if (staging->history == SwaHistory::Truncated) { args.window_floor = staging->start; }
    }
    args.ratio = 1;
    if (selection != nullptr) {
        const CompressedKvState& state = *selection->state;
        args.topk                      = static_cast<const std::int32_t*>(selection->topk.data);
        args.selected                  = selection->topk.ne[0];
        args.main                      = bytes_of(state.main);
        args.main_page_stride          = state.main.nb[2];
        args.tables                    = static_cast<const std::int32_t*>(state.block_tables.data);
        args.logical_pages             = state.block_tables.ne[0];
        args.physical_pages            = state.main.ne[2];
        args.table_lanes               = state.block_tables.ne[1];
        args.ratio                     = state.ratio;
    }
    args.sinks = static_cast<const float*>(sinks.data);
    args.freqs = tail_rope_freqs(rope);
    if (out_i8g32 != nullptr) {
        args.out_codes    = static_cast<std::uint8_t*>(out_i8g32->codes.data);
        args.out_params   = static_cast<float2*>(out_i8g32->group_params.data);
        args.out_capacity = out_i8g32->codes.nb[2] / kI8G32GroupRows;
    } else {
        args.out_bf16 = static_cast<__nv_bfloat16*>(out_bf16->data);
    }
    const AttentionPlan plan = attention_plan(args.columns, args.window + args.selected);
    args.splits              = plan.splits;
    args.partials            = partials;
    const bool quantized     = out_i8g32 != nullptr;
    if (plan.merge == SplitMerge::Launch) {
        if (quantized) {
            launch_attention<true, SplitMerge::Launch>(args, stream);
        } else {
            launch_attention<false, SplitMerge::Launch>(args, stream);
        }
    } else if (quantized) {
        launch_attention<true, SplitMerge::Cluster>(args, stream);
    } else {
        launch_attention<false, SplitMerge::Cluster>(args, stream);
    }
}

std::size_t attention_workspace_bytes(std::int32_t columns, std::int32_t slots) {
    const int splits = attention_plan(columns, slots).splits;
    if (splits == 1) { return 0; }
    return static_cast<std::size_t>(columns) * kAttnHeadGroups * static_cast<std::size_t>(splits) *
           kAttnPartialFloats * sizeof(float);
}

} // namespace ninfer::ops::detail
