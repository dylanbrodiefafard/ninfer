#include "ops/launcher/dsa.h"

#include "core/device.h"
#include "ops/common/ue8m0.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/sparse_selected_attention.cuh"
#include "ops/kernel/sparse_topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using sparse_topk::chunk_token;
using sparse_topk::SelectChunk;

constexpr int kHeadDim       = kDsaHeadDim;
constexpr int kKvGroup       = kDsaKvGroup;
constexpr int kKvGroups      = kDsaKvGroups;
constexpr int kKvRowBytes    = 2 * kHeadDim;  // key codes, then value codes
constexpr int kKvRowScales   = 2 * kKvGroups; // key group scales, then value group scales
constexpr int kIndexDim      = kDsaIndexHeadDim;
constexpr int kIndexHeads    = kDsaIndexHeads;
constexpr int kInputDim      = kDsaIndexInputDim;
constexpr int kTopK          = kDsaTopK;
constexpr int kPageTokens    = kDsaPageTokens;
constexpr float kNormEpsilon = 1.0e-6F;
// 1/sqrt(128) * 1/sqrt(4) = 2^-4.5, the indexer's weights_scale, rounded to FP32.
constexpr float kIndexScale = 0.0441941738241592203F;
static_assert(kIndexDim == 4 * kWarpSize && kKvGroup == 4 * kWarpSize);
static_assert(kHeadDim == sparse_attention::kHeadDim);

// --- FP8 rule (ninfer/ops/dsa.h; the group exponent and encoder are in ops/common/ue8m0.cuh) -----

// The exact value of an E4M3FN code.
__device__ __forceinline__ float decode_e4m3(std::uint32_t code) {
    const __half_raw raw =
        __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code & 0xFFU), __NV_E4M3);
    return __half2float(__half(raw));
}

__device__ __forceinline__ void unpack_bf16x4(const uint2& packed, float (&x)[4]) {
    x[0] = __uint_as_float(packed.x << 16);
    x[1] = __uint_as_float(packed.x & 0xFFFF0000U);
    x[2] = __uint_as_float(packed.y << 16);
    x[3] = __uint_as_float(packed.y & 0xFFFF0000U);
}

// --- paged state addressing --------------------------------------------------------------------

// The block-table row of packed column t, or -1 when the row's lane is outside the table.
__device__ __forceinline__ int column_lane(const DsaColumns& columns, const DsaStatePlanes& state,
                                           int token) {
    const int lane = columns.lanes[token / columns.width];
    return lane >= 0 && lane < state.table_rows ? lane : -1;
}

// `slot` of a column whose row reads lane `lane` (-1 for an out-of-range lane), or -1 for padding
// or a slot past the lane capacity.
__device__ __forceinline__ int lane_slot(const DsaStatePlanes& state, int lane, int slot) {
    return lane >= 0 && slot >= 0 && slot < kPageTokens * state.logical_pages ? slot : -1;
}

// The physical page holding logical slot `slot` (in [0, capacity)) of lane `lane`, or -1 when the
// table maps it outside the pool.
__device__ __forceinline__ int slot_page(const DsaStatePlanes& state, int lane, int slot) {
    const int page = state.block_tables[static_cast<std::int64_t>(lane) * state.logical_pages +
                                        slot / kPageTokens];
    return page >= 0 && page < state.physical_pages ? page : -1;
}

// The physical token row of slot `slot` of page `page`: below 2^30 (kDsaMaximumPages * 64).
__device__ __forceinline__ int token_row(int page, int slot) {
    return page * kPageTokens + slot % kPageTokens;
}

// --- row cache ---------------------------------------------------------------------------------

// Map values that name no row (DsaRows::map); kRowClaimed exists only inside one dsa_row_fetch.
constexpr std::uint16_t kRowAbsent  = 0xFFFFU;
constexpr std::uint16_t kRowClaimed = 0xFFFEU;
static_assert(kDsaMaximumCachedRows == kRowClaimed);

__device__ __forceinline__ std::uint16_t* map_entry(const DsaRowPlanes& rows, int lane, int slot) {
    return rows.map + static_cast<std::int64_t>(lane) * rows.capacity + slot;
}

// --- dsa_state_append --------------------------------------------------------------------------

constexpr int kAppendWarps = 2 * kKvGroups + 1;

// Grid (W*B), block 160 (5 warps): CTA t appends packed column t unless its slot is padding, past
// the capacity, or in an unmapped page. Warp w < 4 stores group w % 2 of the key row (w < 2) or the
// value row, lane l owning values 4l..4l+3 of the group; warp 4 normalizes the raw indexer key
// (lane l owning features 4l..4l+3: two-pass FP32 mean and variance by warp butterflies), rounds
// it to BF16 and stores it as one group, and its lane 0 drops the slot from the row cache. Group
// maxima are butterflies; no shared memory or barriers.
__global__ void __launch_bounds__(kAppendWarps* kWarpSize)
    append_kernel(const std::uint16_t* __restrict__ kv, const std::uint16_t* __restrict__ index_key,
                  const std::uint16_t* __restrict__ key_norm_weight,
                  const std::uint16_t* __restrict__ key_norm_bias, DsaColumns columns,
                  DsaStatePlanes state, DsaRowPlanes cached) {
    const int token = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane  = static_cast<int>(threadIdx.x) % kWarpSize;
    const int owner = column_lane(columns, state, token);
    const int slot  = lane_slot(state, owner, columns.slots[token]);
    if (slot < 0) { return; }
    const int page = slot_page(state, owner, slot);
    if (page < 0) { return; }
    const int row      = token_row(page, slot);
    const int features = 4 * lane;
    float x[4];
    if (warp < 2 * kKvGroups) {
        const bool value_row = warp >= kKvGroups;
        const int group      = warp % kKvGroups;
        const int column     = (value_row ? kHeadDim : 0) + group * kKvGroup + features;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(
                          kv + static_cast<std::int64_t>(token) * (2 * kHeadDim) + column),
                      x);
        const float amax =
            warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
        const int exponent = ue8m0_group_exponent(amax);
        *reinterpret_cast<std::uint32_t*>(state.kv_codes +
                                          static_cast<std::int64_t>(row) * kKvRowBytes + column) =
            encode_e4m3x4(x, exponent);
        if (lane == 0) {
            state.kv_scales[static_cast<std::int64_t>(row) * kKvRowScales + warp] =
                static_cast<std::uint8_t>(exponent + kUe8m0Bias);
        }
        return;
    }
    unpack_bf16x4(*reinterpret_cast<const uint2*>(
                      index_key + static_cast<std::int64_t>(token) * kIndexDim + features),
                  x);
    float weight[4];
    float bias[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(key_norm_weight + features), weight);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(key_norm_bias + features), bias);
    const float mean = warp_sum((x[0] + x[1]) + (x[2] + x[3])) * (1.0F / kIndexDim);
    float squares    = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) { squares = fmaf(x[i] - mean, x[i] - mean, squares); }
    const float inverse = 1.0F / sqrtf(warp_sum(squares) * (1.0F / kIndexDim) + kNormEpsilon);
    float amax          = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // The model's BF16 LayerNorm output (a semantic cast).
        x[i] = __bfloat162float(
            __float2bfloat16_rn(fmaf((x[i] - mean) * inverse, weight[i], bias[i])));
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const int exponent = ue8m0_group_exponent(warp_max(amax));
    *reinterpret_cast<std::uint32_t*>(state.index_codes +
                                      static_cast<std::int64_t>(row) * kIndexDim + features) =
        encode_e4m3x4(x, exponent);
    if (lane == 0) {
        state.index_scales[row]         = static_cast<std::uint8_t>(exponent + kUe8m0Bias);
        *map_entry(cached, owner, slot) = kRowAbsent;
    }
}

// --- dsa_index_select --------------------------------------------------------------------------

// The query's visible token count when it must rank its prefix, otherwise zero.
__device__ __forceinline__ int ranked_tokens(int slot, int max_visible_tokens) {
    if (slot < 0 || slot >= max_visible_tokens) { return 0; }
    return slot + 1 > kTopK ? slot + 1 : 0;
}

constexpr int kQueryThreads = kIndexHeads * kWarpSize;
constexpr int kInputWords   = kInputDim / 8; // 16-byte words of the indexer input
static_assert(kInputWords % kWarpSize == 0);

// Grid (W*B), block 128: warp h quantizes index-query head h of packed column t = blockIdx.x with
// the FP8 rule into query[t][h][128] (the codes' exact values; lane l holds features 4l..4l+3) and
// forms the head factor head[t][h] = w[h] * 2^eq[h] / sqrt(512), where w[h] is the dot of
// head_weight row h with the column's indexer input (lane l sums its twelve 16-byte words in FP32,
// then a butterfly) rounded once to BF16. Columns that rank nothing store zeros, so the score
// kernel never reads uninitialized workspace. No shared memory or barrier.
__global__ void __launch_bounds__(kQueryThreads)
    index_query_kernel(const std::uint16_t* __restrict__ index_query,
                       const std::uint16_t* __restrict__ index_input,
                       const std::uint16_t* __restrict__ head_weight, DsaColumns columns,
                       DsaStatePlanes state, int max_visible_tokens, float* __restrict__ query,
                       float* __restrict__ head) {
    const int token = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane  = static_cast<int>(threadIdx.x) % kWarpSize;
    const int owner = column_lane(columns, state, token);
    const bool ranks =
        ranked_tokens(lane_slot(state, owner, columns.slots[token]), max_visible_tokens) > 0;
    const auto query_at = static_cast<std::int64_t>(token) * kIndexHeads + h;
    float4* output      = reinterpret_cast<float4*>(query + query_at * kIndexDim) + lane;
    if (!ranks) {
        *output = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if (lane == 0) { head[query_at] = 0.0F; }
        return;
    }
    float x[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(index_query + query_at * kIndexDim + 4 * lane),
                  x);
    const int exponent = ue8m0_group_exponent(
        warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))));
    const std::uint32_t codes = encode_e4m3x4(x, exponent);
    *output = make_float4(decode_e4m3(codes), decode_e4m3(codes >> 8), decode_e4m3(codes >> 16),
                          decode_e4m3(codes >> 24));

    const auto* input =
        reinterpret_cast<const uint4*>(index_input + static_cast<std::int64_t>(token) * kInputDim);
    const auto* weight = reinterpret_cast<const uint4*>(head_weight + h * kInputDim);
    float dot          = 0.0F;
#pragma unroll 4
    for (int word = lane; word < kInputWords; word += kWarpSize) {
        const uint4 a             = __ldg(input + word);
        const uint4 b             = __ldg(weight + word);
        const std::uint32_t aw[4] = {a.x, a.y, a.z, a.w};
        const std::uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(__uint_as_float(aw[i] << 16), __uint_as_float(bw[i] << 16), dot);
            dot = fmaf(__uint_as_float(aw[i] & 0xFFFF0000U), __uint_as_float(bw[i] & 0xFFFF0000U),
                       dot);
        }
    }
    dot = warp_sum(dot);
    if (lane == 0) {
        const float w  = __bfloat162float(__float2bfloat16_rn(dot));
        head[query_at] = w * ldexpf(1.0F, exponent) * kIndexScale;
    }
}

// Streaming scoring: a CTA of 8 warps scores a group of 4 consecutive columns of one row (16
// query-head rows) against 32 * steps tokens, warp w taking 4 * steps consecutive tokens, four at a
// time; steps (a power of two up to 16) is chosen per launch so short prefixes still spread over
// the GPU, and a warp's tokens lie in one page. Lane l holds features 4l..4l+3 of all 16 rows in
// registers and decodes the same four code bytes of each token's key (one coalesced 128-byte row
// per warp load), forms 16 partial dots, and a transposing butterfly (8 + 4 + 2 + 1 + 1 shuffles)
// leaves lane l with row 8*b4 + 4*b3 + 2*b2 + b1 (b_i = bit i of l), i.e. query 2*b4 + b3 and head
// 2*b2 + b1, summed over all features; the lane weighs its ReLU by the head factor, two more
// shuffles sum the four heads, and lanes 0, 8, 16, 24 store the score times the key scale.
constexpr int kStreamQueries    = 4;
constexpr int kStreamRows       = kStreamQueries * kIndexHeads;
constexpr int kStreamWarps      = 8;
constexpr int kStreamMaxSteps   = 16;  // steps of four tokens per warp: one page at most
constexpr int kStreamTargetCtas = 340; // two per SM of the 170-SM RTX 5090
static_assert(kStreamRows == 16 && 4 * kStreamMaxSteps == kPageTokens);

// Reduces v (16 partial sums per lane) across the warp; returns the full sum of row
// 8*b4 + 4*b3 + 2*b2 + b1 of the lane (lanes l and l^1 hold the same row).
__device__ __forceinline__ float transpose_reduce16(float (&v)[kStreamRows], int lane) {
#pragma unroll
    for (int width = 8, offset = 16; width >= 1; width /= 2, offset /= 2) {
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            const float keep = upper ? v[width + i] : v[i];
            const float send = upper ? v[i] : v[width + i];
            v[i]             = keep + __shfl_xor_sync(kFullWarpMask, send, offset);
        }
    }
    return v[0] + __shfl_xor_sync(kFullWarpMask, v[0], 1);
}

// Grid (ceil(max_visible_tokens / (32 * steps)), row_count * ceil(column_count / 4)), block 256:
// CTA row y scores the four columns 4g.. of chunk row r (y = r * groups + g) and writes
// scores[query][token] for every token below each query's ranked count (-inf for a token in an
// unmapped page, so it ranks below every mapped one), reading the lane's keys through its block
// table. Tokens at or past the group's largest ranked count are not read. No shared memory or
// barrier.
__global__ void __launch_bounds__(kStreamWarps* kWarpSize)
    stream_score_kernel(const float* __restrict__ query, const float* __restrict__ head,
                        DsaStatePlanes state, DsaColumns columns, SelectChunk chunk,
                        int max_visible_tokens, int steps, float* __restrict__ scores) {
    const int warp         = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane         = static_cast<int>(threadIdx.x) % kWarpSize;
    const int groups       = (chunk.column_count + kStreamQueries - 1) / kStreamQueries;
    const int chunk_row    = static_cast<int>(blockIdx.y) / groups;
    const int group_column = (static_cast<int>(blockIdx.y) - chunk_row * groups) * kStreamQueries;
    // Chunk-local index of the group's first query, and its packed column: the group's columns
    // are consecutive columns of one row, packed index group_token + q.
    const int group_query = chunk_row * chunk.column_count + group_column;
    const int group_token = chunk_token(columns.width, chunk, group_query);
    const int key_lane    = column_lane(columns, state, group_token);
    const int first       = (static_cast<int>(blockIdx.x) * kStreamWarps + warp) * 4 * steps;
    int ranked[kStreamQueries];
    int tokens[kStreamQueries];
    int limit = 0;
#pragma unroll
    for (int q = 0; q < kStreamQueries; ++q) {
        const bool present = group_column + q < chunk.column_count;
        tokens[q]          = present ? group_token + q : -1;
        ranked[q] = present
                        ? ranked_tokens(lane_slot(state, key_lane, columns.slots[group_token + q]),
                                        max_visible_tokens)
                        : 0;
        limit     = max(limit, ranked[q]);
    }
    if (first >= limit) { return; }
    // steps is a power of two, so the warp's 4 * steps tokens start at a multiple of 4 * steps and
    // lie in one page.
    const int page = slot_page(state, key_lane, first);

    float4 rows[kStreamRows];
#pragma unroll
    for (int r = 0; r < kStreamRows; ++r) {
        const int q = r / kIndexHeads;
        rows[r] = tokens[q] >= 0
                      ? *reinterpret_cast<const float4*>(
                            query +
                            (static_cast<std::int64_t>(tokens[q]) * kIndexHeads + r % kIndexHeads) *
                                kIndexDim +
                            4 * lane)
                      : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
    const int row_query = 2 * ((lane >> 4) & 1) + ((lane >> 3) & 1);
    const int row_head  = 2 * ((lane >> 2) & 1) + ((lane >> 1) & 1);
    const int row_limit = ranked[0] * (row_query == 0) + ranked[1] * (row_query == 1) +
                          ranked[2] * (row_query == 2) + ranked[3] * (row_query == 3);
    const int row_token = tokens[0] * (row_query == 0) + tokens[1] * (row_query == 1) +
                          tokens[2] * (row_query == 2) + tokens[3] * (row_query == 3);
    const float factor =
        row_token >= 0 ? head[static_cast<std::int64_t>(row_token) * kIndexHeads + row_head] : 0.0F;
    float* const row_scores =
        scores + static_cast<std::int64_t>(group_query + row_query) * max_visible_tokens;
    for (int step = 0; step < steps; ++step) {
        const int base = first + 4 * step;
        if (base >= limit) { break; }
        std::uint32_t codes[4];
        std::uint32_t scale_bytes[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bool read = page >= 0 && base + u < limit;
            const int row   = token_row(max(page, 0), base + u);
            codes[u] = read ? __ldg(reinterpret_cast<const std::uint32_t*>(
                                  state.index_codes + static_cast<std::int64_t>(row) * kIndexDim +
                                  4 * lane))
                            : 0U;
            scale_bytes[u] = read ? state.index_scales[row] : 0U;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float k0 = decode_e4m3(codes[u]);
            const float k1 = decode_e4m3(codes[u] >> 8);
            const float k2 = decode_e4m3(codes[u] >> 16);
            const float k3 = decode_e4m3(codes[u] >> 24);
            float partial[kStreamRows];
#pragma unroll
            for (int r = 0; r < kStreamRows; ++r) {
                float dot  = rows[r].x * k0;
                dot        = fmaf(rows[r].y, k1, dot);
                dot        = fmaf(rows[r].z, k2, dot);
                partial[r] = fmaf(rows[r].w, k3, dot);
            }
            float total = factor * fmaxf(transpose_reduce16(partial, lane), 0.0F);
            total += __shfl_xor_sync(kFullWarpMask, total, 2);
            total += __shfl_xor_sync(kFullWarpMask, total, 4);
            const int position = base + u;
            if (lane % 8 == 0 && position < row_limit) {
                row_scores[position] = page >= 0 ? total * ue8m0_scale(scale_bytes[u]) : -INFINITY;
            }
        }
    }
}

// Grid (chunk queries * Ctas), block 1024, cluster (Ctas): the Ctas CTAs of cluster i select for
// chunk-local query i (sparse_topk::select_top_items over its visible tokens). A query that sees at
// most kDsaTopK tokens lists its whole prefix, and a padding, out-of-range or unmapped column an
// empty one.
template <int Ctas>
__global__ void __launch_bounds__(sparse_topk::kSelectThreads)
    select_kernel(const float* __restrict__ scores, DsaColumns columns, DsaStatePlanes state,
                  SelectChunk chunk, int max_visible_tokens,
                  std::int32_t* __restrict__ selected_ids,
                  std::int32_t* __restrict__ selected_count) {
    const int rank  = Ctas > 1 ? sparse_topk::cluster_cta_rank() : 0;
    const int query = static_cast<int>(blockIdx.x) / Ctas;
    const int token = chunk_token(columns.width, chunk, query);
    const int slot  = lane_slot(state, column_lane(columns, state, token), columns.slots[token]);
    std::int32_t* output = selected_ids + static_cast<std::int64_t>(token) * kTopK;
    // Both early exits depend only on the query, so they are uniform across the cluster.
    if (slot < 0 || slot >= max_visible_tokens) {
        sparse_topk::list_prefix(output, selected_count + token, 0, kTopK, rank, Ctas);
        return;
    }
    const int visible = slot + 1;
    if (visible <= kTopK) {
        sparse_topk::list_prefix(output, selected_count + token, visible, kTopK, rank, Ctas);
        return;
    }
    sparse_topk::select_top_items<Ctas, 1>(
        scores + static_cast<std::int64_t>(query) * max_visible_tokens, visible, kTopK, visible,
        kTopK, rank, output, selected_count + token);
}

// Launches select_kernel for one query chunk: clusters of kSelectClusterCtas CTAs per query for
// short chunks of long rows, one CTA per query otherwise.
void launch_select(const float* scores, const DsaColumns& columns, const DsaStatePlanes& state,
                   const SelectChunk& chunk, int max_visible_tokens, std::int32_t* selected_ids,
                   std::int32_t* selected_count, cudaStream_t stream) {
    const int chunk_queries = chunk.row_count * chunk.column_count;
    if (chunk_queries > sparse_topk::kSelectClusterQueries ||
        max_visible_tokens <= sparse_topk::kSelectTile) {
        select_kernel<1><<<chunk_queries, sparse_topk::kSelectThreads, 0, stream>>>(
            scores, columns, state, chunk, max_visible_tokens, selected_ids, selected_count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    cudaLaunchConfig_t config{};
    config.gridDim  = dim3(static_cast<unsigned>(chunk_queries * sparse_topk::kSelectClusterCtas));
    config.blockDim = dim3(sparse_topk::kSelectThreads);
    config.stream   = stream;
    cudaLaunchAttribute cluster{};
    cluster.id               = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = sparse_topk::kSelectClusterCtas;
    cluster.val.clusterDim.y = 1;
    cluster.val.clusterDim.z = 1;
    config.attrs             = &cluster;
    config.numAttrs          = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, select_kernel<sparse_topk::kSelectClusterCtas>, scores,
                                  columns, state, chunk, max_visible_tokens, selected_ids,
                                  selected_count));
}

// --- dsa_row_fetch -----------------------------------------------------------------------------

constexpr int kPlanThreads = 512;
// Ages (fetches since a row's last use) are binned here; the last bin holds every older row.
constexpr int kAgeBins = 256;

struct RowPlanShared {
    int claimed[kDsaMaximumFetch]; // the absent slots, in claim order
    int bins[kAgeBins];            // rows per age
    int claims;
    int older; // victims taken from ages above the threshold
    int equal; // rows seen at the threshold age
    int older_total;
    int threshold;
};

// Grid (B), block 512: CTA b plans lane lanes[b]'s fetch. Phase 1 (threads share the row's S*W
// listed ids): a cached slot's row is stamped with the lane's new clock, and one thread claims each
// absent slot by CAS on its map entry. Phase 2 (threads share the lane's R rows): the ages of the
// rows are binned, thread 0 finds the oldest age whose rows, with all older ones, cover the claims,
// and every row above that age plus enough at it takes one claim: its former slot leaves the map
// (unless that entry has moved on), the claimed slot enters it, and the move is listed for
// copy_rows_kernel. A row used by this call has age 0 and is never taken: at most S*W <= R rows are
// used or claimed, so the older rows always cover the claims. Barriers separate the phases; within
// one, threads write distinct entries or the same value.
__global__ void __launch_bounds__(kPlanThreads)
    plan_rows_kernel(const std::int32_t* __restrict__ selected_ids,
                     const std::int32_t* __restrict__ selected_count, int selected_slots,
                     DsaColumns columns, DsaStatePlanes state, DsaRowCachePlanes cache,
                     DsaRowMove* __restrict__ moves, std::int32_t* __restrict__ counts) {
    __shared__ RowPlanShared shared;
    const int thread     = static_cast<int>(threadIdx.x);
    const int row        = static_cast<int>(blockIdx.x);
    const int listed     = selected_slots * columns.width;
    const int owner_lane = columns.lanes[row];
    if (owner_lane < 0 || owner_lane >= state.table_rows) {
        if (thread == 0) { counts[row] = 0; }
        return;
    }
    const std::int64_t lane_rows = static_cast<std::int64_t>(owner_lane) * cache.rows.rows_per_lane;
    std::int32_t* owners         = cache.owners + lane_rows;
    std::int32_t* stamps         = cache.stamps + lane_rows;
    const int clock              = cache.clocks[owner_lane] + 1;
    if (thread < kAgeBins) { shared.bins[thread] = 0; }
    if (thread == 0) { shared.claims = shared.older = shared.equal = 0; }
    __syncthreads();

    for (int i = thread; i < listed; i += kPlanThreads) {
        const int column = row * columns.width + i / selected_slots;
        const int count  = selected_count[column];
        if (count > selected_slots || i % selected_slots >= count) { continue; }
        const int slot =
            lane_slot(state, owner_lane, selected_ids[static_cast<std::int64_t>(row) * listed + i]);
        if (slot < 0 || slot_page(state, owner_lane, slot) < 0) { continue; }
        std::uint16_t* entry = map_entry(cache.rows, owner_lane, slot);
        const auto held = static_cast<std::uint16_t>(atomicCAS(entry, kRowAbsent, kRowClaimed));
        if (held == kRowAbsent) {
            shared.claimed[atomicAdd(&shared.claims, 1)] = slot;
        } else if (held != kRowClaimed) {
            stamps[held] = clock;
        }
    }
    __syncthreads();

    const int claims   = shared.claims;
    const auto age_bin = [&](int r) { return min(clock - stamps[r], kAgeBins - 1); };
    if (claims > 0) {
        for (int r = thread; r < cache.rows.rows_per_lane; r += kPlanThreads) {
            atomicAdd(&shared.bins[age_bin(r)], 1);
        }
        __syncthreads();
        if (thread == 0) {
            int threshold = kAgeBins - 1;
            int above     = 0;
            while (above + shared.bins[threshold] < claims) { above += shared.bins[threshold--]; }
            shared.threshold   = threshold;
            shared.older_total = above;
        }
        __syncthreads();
        const int threshold   = shared.threshold;
        const int older_total = shared.older_total;
        for (int r = thread; r < cache.rows.rows_per_lane; r += kPlanThreads) {
            const int age = age_bin(r);
            if (age < threshold) { continue; }
            const int index = age > threshold ? atomicAdd(&shared.older, 1)
                                              : older_total + atomicAdd(&shared.equal, 1);
            if (index >= claims) { continue; }
            const int former = owners[r];
            if (former >= 0) {
                atomicCAS(map_entry(cache.rows, owner_lane, former), static_cast<std::uint16_t>(r),
                          kRowAbsent);
            }
            const int slot                           = shared.claimed[index];
            owners[r]                                = slot;
            stamps[r]                                = clock;
            *map_entry(cache.rows, owner_lane, slot) = static_cast<std::uint16_t>(r);
            moves[static_cast<std::int64_t>(row) * listed + index] =
                DsaRowMove{token_row(slot_page(state, owner_lane, slot), slot), r};
        }
    }
    if (thread == 0) {
        cache.clocks[owner_lane] = clock;
        counts[row]              = claims;
    }
}

constexpr int kCopyWarps = 8;
static_assert(kKvRowBytes == 16 * kWarpSize && kKvRowScales == sizeof(std::uint32_t));

// Grid (ceil(S*W / 8), B), block 256: warp w of CTA c copies move 8c + w of row b, if the plan
// listed one, lane l moving code bytes [16l, 16l+16) and lane 0 the scale word. The codes are read
// over the bus from the host plane. No shared memory or barriers.
__global__ void __launch_bounds__(kCopyWarps* kWarpSize)
    copy_rows_kernel(const DsaRowMove* __restrict__ moves, const std::int32_t* __restrict__ counts,
                     int listed, const std::int32_t* __restrict__ lanes, DsaStatePlanes state,
                     DsaRowPlanes rows) {
    const int row  = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int move = static_cast<int>(blockIdx.x) * kCopyWarps + warp;
    if (move >= counts[row]) { return; }
    const DsaRowMove m = moves[static_cast<std::int64_t>(row) * listed + move];
    const std::int64_t destination =
        static_cast<std::int64_t>(lanes[row]) * rows.rows_per_lane + m.destination;
    reinterpret_cast<uint4*>(rows.codes + destination * kKvRowBytes)[lane] =
        reinterpret_cast<const uint4*>(state.kv_codes +
                                       static_cast<std::int64_t>(m.source) * kKvRowBytes)[lane];
    if (lane == 0) {
        reinterpret_cast<std::uint32_t*>(rows.scales)[destination] =
            reinterpret_cast<const std::uint32_t*>(state.kv_scales)[m.source];
    }
}

// --- dsa_selected_attention --------------------------------------------------------------------

// The DSA KV layout for the shared selected-attention kernel (see
// ops/kernel/sparse_selected_attention.cuh): one KV head of E4M3 codes with a UE8M0 byte per
// 128-value group, in the rows of a DsaRows. A decoded value enters the BF16 MMA as
// code times scale, exact unless it is below the smallest BF16 subnormal (ninfer/ops/dsa.h).
struct DsaKvPolicy {
    static constexpr int kQueryHeads = kDsaQueryHeads;
    static constexpr int kKvHeads    = 1;
    using Columns                    = DsaColumns;
    using Planes                     = DsaRowPlanes;

    // Eight code bytes of features [feature, feature+8) and their group's scale byte.
    struct ValueRun {
        uint2 codes;
        std::uint32_t scale;
    };

    // The rows' lane of packed column `token`: a window serves every column.
    __device__ static int lane(const Columns& columns, const Planes& rows, int token) {
        if (rows.map == nullptr) { return 0; }
        const int lane = columns.lanes[token / columns.width];
        return lane >= 0 && lane < rows.lanes ? lane : -1;
    }

    __device__ static int capacity(const Planes& rows) { return rows.capacity; }

    __device__ static int physical_row(const Planes& rows, int lane, int /*kv_head*/, int slot) {
        if (rows.map == nullptr) { return slot; }
        const int row = *map_entry(rows, lane, slot);
        return row < rows.rows_per_lane ? lane * rows.rows_per_lane + row : -1;
    }

    // Lane quarter c's features [64c, 64c+64) are code bytes [64c, 64c+64) of the key row, all in
    // scale group c / 2; k-step s takes features 64c+4s .. 64c+4s+3 (four bytes of one word).
    __device__ static void load_key_fragments(const Planes& rows, std::int64_t row, bool valid,
                                              int c,
                                              std::uint32_t (&b)[sparse_attention::kKeySteps][2]) {
        const auto* codes = reinterpret_cast<const uint4*>(rows.codes + row * kKvRowBytes + 64 * c);
        const float scale = valid ? ue8m0_scale(rows.scales[row * kKvRowScales + c / 2]) : 0.0F;
#pragma unroll
        for (int m = 0; m < sparse_attention::kKeySteps / 4; ++m) {
            const uint4 words           = valid ? __ldg(codes + m) : make_uint4(0U, 0U, 0U, 0U);
            const std::uint32_t word[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t w = word[i];
                b[4 * m + i][0]       = sparse_attention::bf16x2_bits(decode_e4m3(w) * scale,
                                                                      decode_e4m3(w >> 8) * scale);
                b[4 * m + i][1]       = sparse_attention::bf16x2_bits(decode_e4m3(w >> 16) * scale,
                                                                      decode_e4m3(w >> 24) * scale);
            }
        }
    }

    __device__ static ValueRun fetch_value_run(const Planes& rows, std::int64_t row, bool valid,
                                               int feature) {
        ValueRun run{};
        if (!valid) { return run; }
        run.codes = __ldg(
            reinterpret_cast<const uint2*>(rows.codes + row * kKvRowBytes + kHeadDim + feature));
        run.scale = rows.scales[row * kKvRowScales + kKvGroups + feature / kKvGroup];
        return run;
    }

    __device__ static void decode_value_run(const ValueRun& run, float (&values)[8]) {
        const float scale = ue8m0_scale(run.scale);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i]     = decode_e4m3(run.codes.x >> (8 * i)) * scale;
            values[i + 4] = decode_e4m3(run.codes.y >> (8 * i)) * scale;
        }
    }
};

} // namespace

void dsa_state_append_launch(const std::uint16_t* kv, const std::uint16_t* index_key,
                             const std::uint16_t* key_norm_weight,
                             const std::uint16_t* key_norm_bias, const DsaColumns& columns,
                             const DsaStatePlanes& state, const DsaRowCachePlanes& cache,
                             cudaStream_t stream) {
    append_kernel<<<columns.width * columns.rows, kAppendWarps * kWarpSize, 0, stream>>>(
        kv, index_key, key_norm_weight, key_norm_bias, columns, state, cache.rows);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_index_select_launch(const std::uint16_t* index_query, const std::uint16_t* index_input,
                             const std::uint16_t* head_weight, const DsaStatePlanes& state,
                             const DsaColumns& columns, std::int32_t max_visible_tokens,
                             std::int32_t* selected_ids, std::int32_t* selected_count,
                             const DsaSelectWorkspace& workspace, cudaStream_t stream) {
    const std::int32_t queries = columns.width * columns.rows;
    const bool ranks           = max_visible_tokens > kTopK;
    if (ranks) {
        index_query_kernel<<<queries, kQueryThreads, 0, stream>>>(
            index_query, index_input, head_weight, columns, state, max_visible_tokens,
            workspace.query, workspace.head);
        CUDA_CHECK(cudaGetLastError());
    }
    const std::int32_t chunk_queries =
        ranks ? dsa_score_chunk_queries(queries, max_visible_tokens) : queries;
    // A power of two, so a warp's tokens lie in one page.
    const int wanted = std::clamp((max_visible_tokens + kStreamTargetCtas * kStreamWarps * 4 - 1) /
                                      (kStreamTargetCtas * kStreamWarps * 4),
                                  1, kStreamMaxSteps);
    int steps        = 1;
    while (steps < wanted) { steps *= 2; }
    const int cta_tokens = kStreamWarps * 4 * steps;
    sparse_topk::for_each_select_chunk(
        columns.width, columns.rows, chunk_queries, kStreamQueries, [&](const SelectChunk& chunk) {
            if (ranks) {
                const int groups = (chunk.column_count + kStreamQueries - 1) / kStreamQueries;
                stream_score_kernel<<<dim3((max_visible_tokens + cta_tokens - 1) / cta_tokens,
                                           static_cast<unsigned>(chunk.row_count * groups)),
                                      kStreamWarps * kWarpSize, 0, stream>>>(
                    workspace.query, workspace.head, state, columns, chunk, max_visible_tokens,
                    steps, workspace.scores);
                CUDA_CHECK(cudaGetLastError());
            }
            launch_select(workspace.scores, columns, state, chunk, max_visible_tokens, selected_ids,
                          selected_count, stream);
        });
}

void dsa_row_fetch_launch(const std::int32_t* selected_ids, const std::int32_t* selected_count,
                          std::int32_t selected_slots, const DsaColumns& columns,
                          const DsaStatePlanes& state, const DsaRowCachePlanes& cache,
                          const DsaRowFetchWorkspace& workspace, cudaStream_t stream) {
    const std::int32_t listed = selected_slots * columns.width;
    plan_rows_kernel<<<columns.rows, kPlanThreads, 0, stream>>>(
        selected_ids, selected_count, selected_slots, columns, state, cache, workspace.moves,
        workspace.counts);
    CUDA_CHECK(cudaGetLastError());
    copy_rows_kernel<<<dim3((listed + kCopyWarps - 1) / kCopyWarps, columns.rows),
                       kCopyWarps * kWarpSize, 0, stream>>>(
        workspace.moves, workspace.counts, listed, columns.lanes, state, cache.rows);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_selected_attention_launch(const std::uint16_t* q, const std::int32_t* selected_ids,
                                   const std::int32_t* selected_count, const DsaColumns& columns,
                                   const DsaRowPlanes& rows, std::int32_t selected_slots,
                                   std::uint16_t* out, const SparseAttentionWorkspace& workspace,
                                   cudaStream_t stream) {
    sparse_attention::launch_attention<DsaKvPolicy>(q, selected_ids, selected_count, columns,
                                                    columns.width * columns.rows, rows,
                                                    selected_slots, out, workspace, stream);
}

} // namespace ninfer::ops::detail
