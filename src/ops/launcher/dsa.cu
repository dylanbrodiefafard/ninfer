#include "ops/launcher/dsa.h"

#include "core/device.h"
#include "ops/common/mma.cuh"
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
// the FP8 rule into the codes query[t][h][128] (lane l holds features 4l..4l+3) and
// forms the head factor head[t][h] = w[h] * 2^eq[h] / sqrt(512), where w[h] is the dot of
// head_weight row h with the column's indexer input (lane l sums its twelve 16-byte words in FP32,
// then a butterfly) rounded once to BF16. Columns that rank nothing store zeros, so the score
// kernel never reads uninitialized workspace. No shared memory or barrier.
__global__ void __launch_bounds__(kQueryThreads)
    index_query_kernel(const std::uint16_t* __restrict__ index_query,
                       const std::uint16_t* __restrict__ index_input,
                       const std::uint16_t* __restrict__ head_weight, DsaColumns columns,
                       DsaStatePlanes state, int max_visible_tokens,
                       std::uint8_t* __restrict__ query, float* __restrict__ head) {
    const int token = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane  = static_cast<int>(threadIdx.x) % kWarpSize;
    const int owner = column_lane(columns, state, token);
    const bool ranks =
        ranked_tokens(lane_slot(state, owner, columns.slots[token]), max_visible_tokens) > 0;
    const auto query_at = static_cast<std::int64_t>(token) * kIndexHeads + h;
    auto* const output  = reinterpret_cast<std::uint32_t*>(query + query_at * kIndexDim) + lane;
    if (!ranks) {
        *output = 0U;
        if (lane == 0) { head[query_at] = 0.0F; }
        return;
    }
    float x[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(index_query + query_at * kIndexDim + 4 * lane),
                  x);
    const int exponent = ue8m0_group_exponent(
        warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))));
    *output = encode_e4m3x4(x, exponent);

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

// Scoring tile: one m16n8k32 E4M3 MMA per 32 features takes the four index heads of four
// consecutive columns of one row (A) and eight consecutive tokens' keys (B). A CTA scores up to
// kScoreTiles column tiles of one row against the same tokens, so they share the key reads.
constexpr int kTileQueries     = 4;
constexpr int kTileTokens      = 8;
constexpr int kScoreTiles      = 4;
constexpr int kScoreQueries    = kTileQueries * kScoreTiles;
constexpr int kScoreSteps      = kIndexDim / 32; // MMA steps over the features
constexpr int kScoreWarps      = 8;
constexpr int kScoreMaxTokens  = 16 * kPageTokens; // tokens per warp
constexpr int kScoreTargetCtas = 510; // of one launch: three for every SM of the 170-SM RTX 5090
static_assert(kTileQueries * kIndexHeads == 16 && kPageTokens % kTileTokens == 0);

// Grid (ceil(max_visible_tokens / (8 * warp_tokens)), row_count * ceil(column_count / 16)), block
// 256: CTA row y scores the columns 16g .. 16g+15 of chunk row r (y = r * groups + g) and writes
// scores[query][token] for every token below each query's ranked count (-inf for a token in an
// unmapped page, so it ranks below every mapped one), reading the lane's keys through its block
// table. Warp w takes `warp_tokens` consecutive tokens (a multiple of eight), eight at a time,
// which lie in one page. Tokens at or past the group's largest ranked count are read only within
// the last eight, and only from mapped pages. No shared memory or barrier.
//
// MMA row i of a tile is query i % 4, head 2 * ((i / 4) % 2) + i / 8, so a lane's two rows
// (lane / 4 and lane / 4 + 8) are two heads of one query and lane ^ 16 holds the other two; its two
// columns are tokens 2 * (lane % 4) + {0, 1}. Each lane weighs its ReLUs by the head factors, sums
// its two heads and exchanges one of its two tokens with lane ^ 16, which leaves every lane with
// the score of one (query, token).
__global__ void __launch_bounds__(kScoreWarps* kWarpSize)
    score_kernel(const std::uint8_t* __restrict__ query, const float* __restrict__ head,
                 DsaStatePlanes state, DsaColumns columns, SelectChunk chunk,
                 int max_visible_tokens, int warp_tokens, float* __restrict__ scores) {
    const int warp         = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane         = static_cast<int>(threadIdx.x) % kWarpSize;
    const int quad         = lane / 4;
    const int groups       = (chunk.column_count + kScoreQueries - 1) / kScoreQueries;
    const int chunk_row    = static_cast<int>(blockIdx.y) / groups;
    const int group_column = (static_cast<int>(blockIdx.y) - chunk_row * groups) * kScoreQueries;
    // Chunk-local index of the group's first query, and its packed column: the group's columns are
    // consecutive columns of one row, packed index group_token + q.
    const int group_query = chunk_row * chunk.column_count + group_column;
    const int group_token = chunk_token(columns.width, chunk, group_query);
    const int present     = min(kScoreQueries, chunk.column_count - group_column);
    const int tiles       = (present + kTileQueries - 1) / kTileQueries;
    const int key_lane    = column_lane(columns, state, group_token);
    const int first       = (static_cast<int>(blockIdx.x) * kScoreWarps + warp) * warp_tokens;

    const int tile_query = quad % 4;                    // this lane's query within every tile
    const int head_pair  = 2 * (quad / 4);              // its two heads: head_pair + {0, 1}
    const int column     = 2 * (lane % 4) + (quad / 4); // the token whose score it ends up with
    std::uint32_t a[kScoreTiles][kScoreSteps][4];
    float factor[kScoreTiles][2];
    int ranked[kScoreTiles]; // ranked tokens of this lane's query of each tile, 0 past the columns
    int limit = 0;
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {
        const int q     = kTileQueries * tile + tile_query;
        const int token = group_token + q;
        ranked[tile]    = 0;
        factor[tile][0] = factor[tile][1] = 0.0F;
#pragma unroll
        for (int step = 0; step < kScoreSteps; ++step) {
            a[tile][step][0] = a[tile][step][1] = a[tile][step][2] = a[tile][step][3] = 0U;
        }
        if (q >= present) { continue; }
        ranked[tile] =
            ranked_tokens(lane_slot(state, key_lane, columns.slots[token]), max_visible_tokens);
        limit = max(limit, ranked[tile]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto at     = static_cast<std::int64_t>(token) * kIndexHeads + head_pair + h;
            factor[tile][h]   = head[at];
            const auto* codes = reinterpret_cast<const std::uint32_t*>(query + at * kIndexDim);
#pragma unroll
            for (int step = 0; step < kScoreSteps; ++step) {
                a[tile][step][h]     = codes[8 * step + lane % 4];
                a[tile][step][2 + h] = codes[8 * step + 4 + lane % 4];
            }
        }
    }
    // Token counts stay below 2^24, so FP32 holds them exactly.
    limit = min(static_cast<int>(warp_max(static_cast<float>(limit))), first + warp_tokens);

    for (int base = first; base < limit; base += kTileTokens) {
        const int page                  = slot_page(state, key_lane, base);
        const int key_row               = token_row(max(page, 0), base);
        std::uint32_t b[kScoreSteps][2] = {};
        if (page >= 0) {
            const auto* codes = reinterpret_cast<const std::uint32_t*>(
                state.index_codes + static_cast<std::int64_t>(key_row + quad) * kIndexDim);
#pragma unroll
            for (int step = 0; step < kScoreSteps; ++step) {
                b[step][0] = __ldg(codes + 8 * step + lane % 4);
                b[step][1] = __ldg(codes + 8 * step + 4 + lane % 4);
            }
        }
        const float scale =
            page >= 0 ? ue8m0_scale(__ldg(state.index_scales + key_row + column)) : 0.0F;
        // Unrolled, so the query fragments stay in registers instead of indexed local memory.
#pragma unroll
        for (int tile = 0; tile < kScoreTiles; ++tile) {
            if (tile >= tiles) { break; }
            float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int step = 0; step < kScoreSteps; ++step) {
                const auto& x = a[tile][step];
                mma_fp8_e4m3(c[0], c[1], c[2], c[3], x[0], x[1], x[2], x[3], b[step][0],
                             b[step][1]);
            }
            const float* const w = factor[tile];
            const float even     = fmaf(w[1], fmaxf(c[2], 0.0F), w[0] * fmaxf(c[0], 0.0F));
            const float odd      = fmaf(w[1], fmaxf(c[3], 0.0F), w[0] * fmaxf(c[1], 0.0F));
            // Lanes below 16 keep the even token and hold heads 0 and 1.
            const float keep   = lane < 16 ? even : odd;
            const float send   = lane < 16 ? odd : even;
            const float score  = (keep + __shfl_xor_sync(kFullWarpMask, send, 16)) * scale;
            const int position = base + column;
            if (position < ranked[tile]) {
                scores[static_cast<std::int64_t>(group_query + kTileQueries * tile + tile_query) *
                           max_visible_tokens +
                       position] = page >= 0 ? score : -INFINITY;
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

// Launches select_kernel for one query chunk, each query split over sparse_topk::select_ctas CTAs.
void launch_select(const float* scores, const DsaColumns& columns, const DsaStatePlanes& state,
                   const SelectChunk& chunk, int max_visible_tokens, std::int32_t* selected_ids,
                   std::int32_t* selected_count, cudaStream_t stream) {
    const int queries = chunk.row_count * chunk.column_count;
    const int ctas    = sparse_topk::select_ctas(queries, max_visible_tokens);
    const auto kernel = ctas == 1   ? select_kernel<1>
                        : ctas == 2 ? select_kernel<2>
                        : ctas == 4 ? select_kernel<4>
                                    : select_kernel<8>;
    sparse_topk::launch_select_kernel(kernel, queries, ctas, stream, scores, columns, state, chunk,
                                      max_visible_tokens, selected_ids, selected_count);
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
    sparse_topk::for_each_select_chunk(
        columns.width, columns.rows, chunk_queries, kTileQueries, [&](const SelectChunk& chunk) {
            if (ranks) {
                const int groups =
                    chunk.row_count * ((chunk.column_count + kScoreQueries - 1) / kScoreQueries);
                // Enough tokens per warp to spread the chunk over about kScoreTargetCtas CTAs.
                const int spread      = kScoreWarps * std::max(kScoreTargetCtas / groups, 1);
                const int warp_tokens = std::clamp((max_visible_tokens / spread + kTileTokens - 1) /
                                                       kTileTokens * kTileTokens,
                                                   kTileTokens, kScoreMaxTokens);
                const int cta_tokens  = kScoreWarps * warp_tokens;
                score_kernel<<<dim3((max_visible_tokens + cta_tokens - 1) / cta_tokens,
                                    static_cast<unsigned>(groups)),
                               kScoreWarps * kWarpSize, 0, stream>>>(
                    workspace.query, workspace.head, state, columns, chunk, max_visible_tokens,
                    warp_tokens, workspace.scores);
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
