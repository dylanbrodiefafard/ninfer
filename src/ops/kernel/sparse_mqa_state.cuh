#pragma once

// ninfer::ops - state transitions of the sparse MQA attention state
// (include/ninfer/ops/sparse_mqa.h): sliding-window row append and staging, the staging-to-ring
// commit, the compressor and its pending commit.

#include "core/pdl.cuh"
#include "ops/common/kv_row_codec.cuh"
#include "ops/common/rms_i8g32.cuh"
#include "ops/common/tail_rope.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kSwaRingMask = kSwaRingSlots - 1;
static_assert((kSwaRingSlots & kSwaRingMask) == 0);

// Physical page of compressed row `row` of table row `lane`, or -1 when unmapped.
__device__ __forceinline__ std::int32_t compressed_page(const std::int32_t* __restrict__ tables,
                                                        std::int32_t logical_pages,
                                                        std::int32_t physical_pages,
                                                        std::int32_t lane, std::int32_t row,
                                                        std::int32_t rows_per_page) {
    const std::int32_t logical = row / rows_per_page;
    if (logical >= logical_pages) { return -1; }
    const std::int32_t page = tables[static_cast<std::int64_t>(lane) * logical_pages + logical];
    return page >= 0 && page < physical_pages ? page : -1;
}

// Rotates the tail pairs a lane holds: `values` are elements [first, first + N) of a row whose
// tail starts at element tail_begin (first and tail_begin even; the range lies entirely inside or
// entirely outside the tail).
template <int N>
__device__ __forceinline__ void rotate_lane_tail(float (&values)[N], int first, int tail_begin,
                                                 int position, const detail::TailRopeFreqs& freqs,
                                                 bool inverse) {
    if (first < tail_begin) { return; }
#pragma unroll
    for (int k = 0; k < N / 2; ++k) {
        float c = 0.0F;
        float s = 0.0F;
        detail::tail_rope_cos_sin(freqs, position, (first - tail_begin) / 2 + k, c, s);
        if (inverse) { s = -s; }
        const float x0    = values[2 * k];
        const float x1    = values[2 * k + 1];
        values[2 * k]     = x0 * c - x1 * s;
        values[2 * k + 1] = x0 * s + x1 * c;
    }
}

// One warp encodes a 16-byte-aligned 528-byte row. Lane l owns dimensions [16 l, 16 l + 16)
// and participates in the square and scale reductions; lanes 28..31 rotate the tail.
template <bool Staged>
__device__ __forceinline__ void
swa_kv_row(const float* __restrict__ kv, const float* __restrict__ weight,
           const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ lanes,
           detail::TailRopeFreqs freqs, std::uint8_t* __restrict__ rows, std::int64_t lane_stride,
           std::int32_t lane_count, std::int32_t staging_start, std::int32_t staging_rows,
           int column) {
    const int lane     = static_cast<int>(threadIdx.x) % 32;
    const int position = positions[column];
    std::uint8_t* row  = nullptr;
    if constexpr (Staged) {
        const int index = position - staging_start;
        if (position < 0 || index < 0 || index >= staging_rows) { return; }
        row = rows + static_cast<std::int64_t>(index) * kSwaRowBytes;
    } else {
        const int owner = lanes[column];
        if (position < 0 || owner < 0 || owner >= lane_count) { return; }
        row = rows + static_cast<std::int64_t>(owner) * lane_stride +
              static_cast<std::int64_t>(position & kSwaRingMask) * kSwaRowBytes;
    }
    const float* in = kv + static_cast<std::int64_t>(column) * kSwaRowDim + 16 * lane;
    float v[16];
    float squares = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 packed = *reinterpret_cast<const float4*>(in + 4 * i);
        v[4 * i]            = packed.x;
        v[4 * i + 1]        = packed.y;
        v[4 * i + 2]        = packed.z;
        v[4 * i + 3]        = packed.w;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) { squares = fmaf(v[i], v[i], squares); }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        squares += __shfl_xor_sync(detail::kCodecFullWarp, squares, offset);
    }
    const float scale = rsqrtf(squares / static_cast<float>(kSwaRowDim) + 1e-20F);
#pragma unroll
    for (int i = 0; i < 16; ++i) { v[i] = v[i] * scale * weight[16 * lane + i]; }
    rotate_lane_tail(v, 16 * lane, kSwaRowDim - detail::kTailRopeDims, position, freqs, false);
    detail::encode_e4m3_ue8m0_row(v, lane, row);
}

// One warp per column (8 per CTA) writes its ring or staging row via warp-local exchange only.
template <bool Staged>
__global__ void swa_kv_row_kernel(const float* __restrict__ kv, const float* __restrict__ weight,
                                  const std::int32_t* __restrict__ positions,
                                  const std::int32_t* __restrict__ lanes, std::int32_t columns,
                                  detail::TailRopeFreqs freqs, std::uint8_t* __restrict__ rows,
                                  std::int64_t lane_stride, std::int32_t lane_count,
                                  std::int32_t staging_start, std::int32_t staging_rows) {
    const int column = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    if (column < columns) {
        swa_kv_row<Staged>(kv, weight, positions, lanes, freqs, rows, lane_stride, lane_count,
                           staging_start, staging_rows, column);
    }
}

inline constexpr int kSwaQueryWarps   = kSwaNormalizedQueryDim / 256;
inline constexpr int kSwaQueryThreads = 32 * (kSwaQueryWarps + 1);

struct SwaNormalizedQueryArgs {
    const float* input;
    const float* weight;
    std::uint8_t* codes;
    float2* params;
    std::int64_t capacity;
    __nv_bfloat16* bf16;
};

// One CTA per column. Warp 5 encodes and appends the KV row. The first five warps each reduce
// 256 FP32 query dimensions and publish one sum in shared memory. One CTA barrier makes
// those sums visible; each query warp merges them in ascending order, then normalizes its
// eight dimensions per lane. Each aligned quad quantizes its 32-row group. Inputs, the ring
// and BF16 output are 16-byte aligned; I8G32 planes follow the activation view contract.
__global__ void __launch_bounds__(kSwaQueryThreads)
    swa_kv_append_normalized_query_kernel(const float* kv, const float* weight,
                                          const std::int32_t* positions, const std::int32_t* lanes,
                                          detail::TailRopeFreqs freqs, std::uint8_t* rows,
                                          std::int64_t lane_stride, std::int32_t lane_count,
                                          SwaNormalizedQueryArgs q) {
    // A dependent of the normalized query may start its independent work before publication.
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    __shared__ float warp_sums[kSwaQueryWarps];
    const int column = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread / 32;
    const auto base  = static_cast<std::int64_t>(column) * kSwaNormalizedQueryDim;
    const int first  = thread * 8;
    float v[8];
    if (warp == kSwaQueryWarps) {
        swa_kv_row<false>(kv, weight, positions, lanes, freqs, rows, lane_stride, lane_count, 0, 0,
                          column);
    } else {
        rms_i8g32_load8(q.input + base + first, v);
        const float partial = rms_i8g32_warp_squares(v);
        if ((thread & 31) == 0) { warp_sums[warp] = partial; }
    }
    __syncthreads();
    if (warp == kSwaQueryWarps) { return; }
    float squares = 0.0F;
#pragma unroll
    for (int w = 0; w < kSwaQueryWarps; ++w) { squares += warp_sums[w]; }
    const float scale = rsqrtf(squares / static_cast<float>(kSwaNormalizedQueryDim) + 1e-20F);
    float gain[8];
    rms_i8g32_load8(q.weight + first, gain);
    const std::int64_t slot = static_cast<std::int64_t>(first / 32) * q.capacity + column;
    rms_i8g32_store(v, gain, scale, first, q.codes, q.params, slot,
                    q.bf16 != nullptr ? q.bf16 + base : nullptr);
}

// swa_ring_commit: one thread per 16-byte word of the copied rows.
__global__ void swa_ring_commit_kernel(const std::uint8_t* __restrict__ staging,
                                       std::int64_t staging_stride, std::int32_t first_row,
                                       std::int32_t rows, std::int32_t start_position,
                                       std::uint8_t* __restrict__ ring) {
    constexpr int kWords    = kSwaRowBytes / 16;
    const std::int64_t word = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (word >= static_cast<std::int64_t>(rows) * kWords) { return; }
    const int row      = first_row + static_cast<int>(word / kWords);
    const int part     = static_cast<int>(word % kWords);
    const int position = start_position + row;
    const auto* source =
        reinterpret_cast<const uint4*>(staging + static_cast<std::int64_t>(row) * staging_stride);
    auto* target = reinterpret_cast<uint4*>(
        ring + static_cast<std::int64_t>(position & kSwaRingMask) * kSwaRowBytes);
    target[part] = source[part];
}

struct CompressedPlanes {
    std::uint8_t* main;
    std::uint8_t* index_codes;
    std::uint8_t* index_scales;
    std::int64_t main_page_stride;
    std::int64_t codes_page_stride;
    std::int64_t scales_page_stride;
    const std::int32_t* tables;
    std::int32_t logical_pages;
    std::int32_t physical_pages;
    std::int32_t lane_count;
    std::int32_t ratio;
};

inline constexpr int kCompressThreads = 256;

// kv_compress. One CTA of 256 threads per column; columns that complete no group exit at once.
// Thread i < 256 owns latent dimensions i and i + 256. Shared memory: the normalized latent
// (FP32 [512]), the index key (FP32 [128]) and eight warp partial sums. Barriers separate the
// latent and its reduction, the key projection and its reduction. Warp 0 encodes the main row
// (lane l owns dimensions [16 l, 16 l + 16)); warp 1 encodes the index key (lane l owns
// dimensions [4 l, 4 l + 4)).
__global__ void __launch_bounds__(kCompressThreads) kv_compress_kernel(
    const float* __restrict__ kv, const float* __restrict__ score,
    const float* __restrict__ pending, std::int64_t pending_lane_stride,
    const float* __restrict__ norm_weight, const __nv_bfloat16* __restrict__ key_weight,
    const float* __restrict__ key_norm, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ lanes, detail::TailRopeFreqs freqs, CompressedPlanes planes) {
    __shared__ float latent[kMainKvRowDim];
    __shared__ float key[kIndexKeyDim];
    __shared__ float partial[kCompressThreads / 32];
    const int column   = static_cast<int>(blockIdx.x);
    const int thread   = static_cast<int>(threadIdx.x);
    const int lane_id  = thread % 32;
    const int warp     = thread / 32;
    const int position = positions[column];
    const int owner    = lanes[column];
    const int ratio    = planes.ratio;
    if (position < 0 || owner < 0 || owner >= planes.lane_count || (position + 1) % ratio != 0) {
        return;
    }
    const int group = position / ratio;
    const int page  = compressed_page(planes.tables, planes.logical_pages, planes.physical_pages,
                                      owner, group, kCompressedPageTokens / ratio);
    if (page < 0) { return; }
    const int slot = group % (kCompressedPageTokens / ratio);

    const float* own = kv + static_cast<std::int64_t>(column) * kMainKvRowDim;
    float squares    = 0.0F;
    float c[2];
    if (ratio == 1) {
        c[0] = own[thread];
        c[1] = own[thread + 256];
    } else {
        const bool in_call =
            column > 0 && lanes[column - 1] == owner && positions[column - 1] == position - 1;
        const float* partner_kv =
            in_call ? kv + static_cast<std::int64_t>(column - 1) * kMainKvRowDim
                    : pending + static_cast<std::int64_t>(owner) * pending_lane_stride;
        const float* partner_score =
            in_call ? score + static_cast<std::int64_t>(column - 1) * kMainKvRowDim
                    : partner_kv + kMainKvRowDim;
        const float* own_score = score + static_cast<std::int64_t>(column) * kMainKvRowDim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d    = thread + 256 * half;
            const float sa = partner_score[d];
            const float sb = own_score[d];
            const float m  = fmaxf(sa, sb);
            const float ea = expf(sa - m);
            const float eb = expf(sb - m);
            c[half]        = (ea * partner_kv[d] + eb * own[d]) / (ea + eb);
        }
    }
    squares = fmaf(c[0], c[0], c[1] * c[1]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        squares += __shfl_xor_sync(detail::kCodecFullWarp, squares, offset);
    }
    if (lane_id == 0) { partial[warp] = squares; }
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < kCompressThreads / 32; ++w) { total += partial[w]; }
    const float rstd     = rsqrtf(total / static_cast<float>(kMainKvRowDim) + 1e-20F);
    latent[thread]       = c[0] * rstd * norm_weight[thread];
    latent[thread + 256] = c[1] * rstd * norm_weight[thread + 256];
    __syncthreads();

    // Index key projection: warp w computes outputs [16 w, 16 w + 16), lane l the 16-element slice
    // [16 l, 16 l + 16) of each dot product.
    float slice[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { slice[i] = latent[16 * lane_id + i]; }
    for (int o = 0; o < 16; ++o) {
        const int output = 16 * warp + o;
        const uint4* w   = reinterpret_cast<const uint4*>(
            key_weight + static_cast<std::int64_t>(output) * kMainKvRowDim + 16 * lane_id);
        const uint4 packed[2] = {w[0], w[1]};
        const auto* values    = reinterpret_cast<const __nv_bfloat162*>(packed);
        float dot             = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 pair = __bfloat1622float2(values[i]);
            dot               = fmaf(pair.x, slice[2 * i], dot);
            dot               = fmaf(pair.y, slice[2 * i + 1], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(detail::kCodecFullWarp, dot, offset);
        }
        if (lane_id == 0) { key[output] = dot; }
    }
    __syncthreads();

    const int rope_position = group * ratio;
    if (warp == 0) {
        rotate_lane_tail(slice, 16 * lane_id, kMainKvRowDim - detail::kTailRopeDims, rope_position,
                         freqs, false);
        detail::encode_e2m1_e4m3_row(slice, lane_id,
                                     planes.main +
                                         static_cast<std::int64_t>(page) * planes.main_page_stride +
                                         static_cast<std::int64_t>(slot) * kMainKvRowBytes);
    } else if (warp == 1) {
        float k[4];
        float key_squares = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            k[i]        = key[4 * lane_id + i];
            key_squares = fmaf(k[i], k[i], key_squares);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            key_squares += __shfl_xor_sync(detail::kCodecFullWarp, key_squares, offset);
        }
        const float key_rstd = rsqrtf(key_squares / static_cast<float>(kIndexKeyDim) + 1e-20F);
#pragma unroll
        for (int i = 0; i < 4; ++i) { k[i] = k[i] * key_rstd * key_norm[4 * lane_id + i]; }
        rotate_lane_tail(k, 4 * lane_id, kIndexKeyDim - detail::kTailRopeDims, rope_position, freqs,
                         false);
        const detail::Mxfp4Lane encoded = detail::encode_mxfp4_lane(k);
        detail::store_mxfp4_lane(
            encoded, lane_id,
            planes.index_codes + static_cast<std::int64_t>(page) * planes.codes_page_stride +
                static_cast<std::int64_t>(slot) * kIndexKeyCodeBytes,
            planes.index_scales + static_cast<std::int64_t>(page) * planes.scales_page_stride +
                static_cast<std::int64_t>(slot) * kIndexKeyScaleBytes);
    }
}

// kv_compress_commit: one CTA of 128 threads per listed column; thread i copies four FP32 values
// of kv and of score.
__global__ void kv_compress_commit_kernel(
    const float* __restrict__ kv, const float* __restrict__ score,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ lanes,
    const std::int32_t* __restrict__ columns, std::int32_t column_count, std::int32_t lane_count,
    float* __restrict__ pending, std::int64_t pending_lane_stride) {
    const int column = columns[blockIdx.x];
    if (column < 0 || column >= column_count) { return; }
    const int position = positions[column];
    const int owner    = lanes[column];
    if (position < 0 || (position & 1) != 0 || owner < 0 || owner >= lane_count) { return; }
    const int i = static_cast<int>(threadIdx.x);
    float* slot = pending + static_cast<std::int64_t>(owner) * pending_lane_stride;
    reinterpret_cast<float4*>(slot)[i] =
        reinterpret_cast<const float4*>(kv + static_cast<std::int64_t>(column) * kMainKvRowDim)[i];
    reinterpret_cast<float4*>(slot + kMainKvRowDim)[i] = reinterpret_cast<const float4*>(
        score + static_cast<std::int64_t>(column) * kMainKvRowDim)[i];
}

} // namespace ninfer::ops
