#include "ops/launcher/sparse_mqa.h"

#include "core/device.h"
#include "ops/common/cluster_launch.cuh"
#include "ops/common/math.h"
#include "ops/common/tail_rope.cuh"
#include "ops/kernel/index_select.cuh"
#include "ops/kernel/kv_row_encode.cuh"
#include "ops/kernel/sparse_mqa_attention.cuh"
#include "ops/kernel/sparse_mqa_state.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kEncodeThreads  = 256;
constexpr int kEncodeGridCap  = 4096;
constexpr int kRowWarpsPerCta = 8;
// Columns up to this count split each column's keys over a cluster of CTAs.
constexpr int kAttentionSplitColumns = 64;
constexpr int kAttentionSplits       = 8;

template <class Kernel>
void allow_dynamic_smem(Kernel kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes)));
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

template <IndexSelectMode Mode>
void launch_index_select(const IndexSelectArgs& args, std::int32_t columns, cudaStream_t stream) {
    constexpr std::size_t kSmem  = sizeof(IndexSelectSmem);
    static const bool configured = [] {
        allow_dynamic_smem(index_select_kernel<Mode>, kSmem);
        return true;
    }();
    (void)configured;
    launch_cluster(index_select_kernel<Mode>, dim3(static_cast<unsigned>(columns) * kIndexCtas),
                   dim3(kIndexThreads), kSmem, kIndexCtas, stream, args);
}

} // namespace

void index_select_launch(const Tensor& index_query, const Tensor& head_weights,
                         const Tensor& positions, const Tensor& lanes,
                         const CompressedKvState& state, TailRope rope, IndexSelectMode mode,
                         const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                         cudaStream_t stream) {
    IndexSelectArgs args{};
    args.query                 = static_cast<const float*>(index_query.data);
    args.head_weights          = static_cast<const float*>(head_weights.data);
    args.positions             = static_cast<const std::int32_t*>(positions.data);
    args.lanes                 = static_cast<const std::int32_t*>(lanes.data);
    args.codes                 = bytes_of(state.index_codes);
    args.scales                = bytes_of(state.index_scales);
    args.codes_page_stride     = state.index_codes.nb[2];
    args.scales_page_stride    = state.index_scales.nb[2];
    args.tables                = static_cast<const std::int32_t*>(state.block_tables.data);
    args.logical_pages         = state.block_tables.ne[0];
    args.physical_pages        = state.index_codes.ne[2];
    args.table_lanes           = state.block_tables.ne[1];
    args.ratio                 = state.ratio;
    args.freqs                 = tail_rope_freqs(rope);
    args.pool_in               = static_cast<const std::int32_t*>(pool_in.data);
    args.topk                  = static_cast<std::int32_t*>(topk.data);
    args.pool_out              = static_cast<std::int32_t*>(pool_out.data);
    const std::int32_t columns = positions.ne[0];
    switch (mode) {
    case IndexSelectMode::Full:
        launch_index_select<IndexSelectMode::Full>(args, columns, stream);
        break;
    case IndexSelectMode::FullWithPool:
        launch_index_select<IndexSelectMode::FullWithPool>(args, columns, stream);
        break;
    case IndexSelectMode::PoolMasked:
        launch_index_select<IndexSelectMode::PoolMasked>(args, columns, stream);
        break;
    }
}

void sparse_mqa_attention_launch(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                                 const SwaRing& ring, const SwaStaging* staging,
                                 const SparseMqaSelection* selection, const Tensor& sinks,
                                 TailRope rope, Tensor* out_bf16, I8G32Activation* out_i8g32,
                                 cudaStream_t stream) {
    SparseMqaArgs args{};
    args.q                = static_cast<const __nv_bfloat16*>(q.data);
    args.positions        = static_cast<const std::int32_t*>(positions.data);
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
    const std::int32_t columns = args.columns;
    const bool split           = columns <= kAttentionSplitColumns;
    const int splits           = split ? kAttentionSplits : 1;
    const dim3 grid(static_cast<unsigned>(columns) * kAttnHeadGroups *
                    static_cast<unsigned>(splits));
    const dim3 block(kAttnThreads);
    const bool quantized = out_i8g32 != nullptr;
    if (split && quantized) {
        launch_cluster(sparse_mqa_attention_kernel<kAttentionSplits, true>, grid, block,
                       kAttnSmemBytes, kAttentionSplits, stream, args);
    } else if (split) {
        launch_cluster(sparse_mqa_attention_kernel<kAttentionSplits, false>, grid, block,
                       kAttnSmemBytes, kAttentionSplits, stream, args);
    } else if (quantized) {
        launch_cluster(sparse_mqa_attention_kernel<1, true>, grid, block, kAttnSmemBytes, 1, stream,
                       args);
    } else {
        launch_cluster(sparse_mqa_attention_kernel<1, false>, grid, block, kAttnSmemBytes, 1,
                       stream, args);
    }
}

} // namespace ninfer::ops::detail
