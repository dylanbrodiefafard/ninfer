#include "ops/launcher/dsa.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/ue8m0.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/sparse_selected_attention.cuh"
#include "ops/kernel/sparse_topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using sparse_topk::chunk_token;
using sparse_topk::SelectChunk;

constexpr int kHeadDim       = kDsaHeadDim;
constexpr int kKvGroup       = kDsaKvGroup;
constexpr int kKvGroups      = kDsaKvGroups;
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

// --- dsa_state_append --------------------------------------------------------------------------

constexpr int kAppendWarps = 2 * kKvGroups + 1;

// Grid (W*B), block 160 (5 warps): CTA t appends packed column t unless its slot is padding, past
// the capacity, or in an unmapped page. Warp w < 4 stores group w % 2 of the key row (w < 2) or the
// value row, lane l owning values 4l..4l+3 of the group; warp 4 normalizes the raw indexer key
// (lane l owning features 4l..4l+3: two-pass FP32 mean and variance by warp butterflies), rounds
// it to BF16 and stores it as one group. Group maxima are butterflies; no shared memory or
// barriers.
__global__ void __launch_bounds__(kAppendWarps* kWarpSize)
    append_kernel(const std::uint16_t* __restrict__ kv, const std::uint16_t* __restrict__ index_key,
                  const std::uint16_t* __restrict__ key_norm_weight,
                  const std::uint16_t* __restrict__ key_norm_bias, DsaColumns columns,
                  DsaStatePlanes state) {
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
        const int column     = group * kKvGroup + features;
        unpack_bf16x4(
            *reinterpret_cast<const uint2*>(kv + static_cast<std::int64_t>(token) * (2 * kHeadDim) +
                                            (value_row ? kHeadDim : 0) + column),
            x);
        const float amax =
            warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
        const int exponent                        = ue8m0_group_exponent(amax);
        std::uint8_t* codes                       = value_row ? state.v_codes : state.k_codes;
        std::uint8_t* scales                      = value_row ? state.v_scales : state.k_scales;
        *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::int64_t>(row) * kHeadDim +
                                          column) = encode_e4m3x4(x, exponent);
        if (lane == 0) {
            scales[static_cast<std::int64_t>(row) * kKvGroups + group] =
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
    if (lane == 0) { state.index_scales[row] = static_cast<std::uint8_t>(exponent + kUe8m0Bias); }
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
// the FP8 rule into query[t][h][128] (the codes' exact values, or with Codes the E4M3 codes
// themselves, one byte each; lane l holds features 4l..4l+3) and
// forms the head factor head[t][h] = w[h] * 2^eq[h] / sqrt(512), where w[h] is the dot of
// head_weight row h with the column's indexer input (lane l sums its twelve 16-byte words in FP32,
// then a butterfly) rounded once to BF16. With Codes, norms[t][h] is the
// Euclidean norm of the head's codes; otherwise it is unused. Columns that rank nothing store
// zeros, so the score kernel never reads uninitialized workspace. No shared memory or barrier.
template <bool Codes>
__global__ void __launch_bounds__(kQueryThreads)
    index_query_kernel(const std::uint16_t* __restrict__ index_query,
                       const std::uint16_t* __restrict__ index_input,
                       const std::uint16_t* __restrict__ head_weight, DsaColumns columns,
                       DsaStatePlanes state, int max_visible_tokens, float* __restrict__ query,
                       float* __restrict__ head, float* __restrict__ norms) {
    const int token = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane  = static_cast<int>(threadIdx.x) % kWarpSize;
    const int owner = column_lane(columns, state, token);
    const bool ranks =
        ranked_tokens(lane_slot(state, owner, columns.slots[token]), max_visible_tokens) > 0;
    const auto query_at = static_cast<std::int64_t>(token) * kIndexHeads + h;
    const auto store    = [&](std::uint32_t codes) {
        if constexpr (Codes) {
            reinterpret_cast<std::uint32_t*>(query)[query_at * (kIndexDim / 4) + lane] = codes;
        } else {
            reinterpret_cast<float4*>(query + query_at * kIndexDim)[lane] =
                make_float4(decode_e4m3(codes), decode_e4m3(codes >> 8), decode_e4m3(codes >> 16),
                            decode_e4m3(codes >> 24));
        }
    };
    if (!ranks) {
        store(0U);
        if (lane == 0) {
            head[query_at] = 0.0F;
            if constexpr (Codes) { norms[query_at] = 0.0F; }
        }
        return;
    }
    float x[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(index_query + query_at * kIndexDim + 4 * lane),
                  x);
    const int exponent = ue8m0_group_exponent(
        warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))));
    const std::uint32_t codes = encode_e4m3x4(x, exponent);
    store(codes);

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
    if constexpr (Codes) {
        float squares = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float value = decode_e4m3(codes >> (8 * i));
            squares           = fmaf(value, value, squares);
        }
        squares = warp_sum(squares);
        if (lane == 0) { norms[query_at] = sqrtf(squares); }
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
    float* const row_scores = scores + static_cast<std::int64_t>(group_query + row_query) *
                                           dsa_score_stride(max_visible_tokens);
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
            // Never contracted: rescore_tokens must round alike.
            float total        = __fmul_rn(factor, fmaxf(transpose_reduce16(partial, lane), 0.0F));
            total              = __fadd_rn(total, __shfl_xor_sync(kFullWarpMask, total, 2));
            total              = __fadd_rn(total, __shfl_xor_sync(kFullWarpMask, total, 4));
            const int position = base + u;
            if (lane % 8 == 0 && position < row_limit) {
                row_scores[position] = page >= 0 ? total * ue8m0_scale(scale_bytes[u]) : -INFINITY;
            }
        }
    }
}

// Tensor-core scoring (dsa_scores_on_tensor_cores). A CTA scores a tile of 8 * QueryWarps
// consecutive columns of one row against a run of whole pages. Its warps form a QueryWarps x 2
// grid: warp (a, b) owns columns 8a..8a+7 with their four heads (32 rows) and tokens 32b..32b+31 of
// the page. Row 8h + q of a warp is head h of its column q, so two m16n8k32 MMAs stacked over the
// rows leave lane l, by the m16n8 accumulator layout (rows l / 4 and l / 4 + 8, columns 2 (l % 4)
// and + 1), with all four heads of column l / 4 for two neighbouring tokens, and no shuffle is
// needed.
constexpr int kWarpQueries    = 8;
constexpr int kWarpRows       = kWarpQueries * kIndexHeads;
constexpr int kPageWarps      = 2;
constexpr int kWarpTokens     = kPageTokens / kPageWarps;
constexpr int kMaxQueryWarps  = 4;
constexpr int kWideQueries    = kMaxQueryWarps * kWarpQueries;
constexpr int kKeyStages      = 2;
constexpr int kRowSegments    = kIndexDim / 16; // 16-byte copies per 128-code row
constexpr int kMmaRows        = kWarpRows / 16;
constexpr int kMmaTokens      = kWarpTokens / 8;
constexpr int kMmaK           = kIndexDim / 32;
constexpr int kWideTargetCtas = 510; // three per SM of the 170-SM RTX 5090
constexpr int kWideCtasPerSm  = 3;
static_assert(kWarpRows == kWarpSize && kWideQueries == kWarpSize && kIndexHeads == 2 * kMmaRows);

// Shared-memory byte of code `column` of row `row`: the 16-byte segments are XOR-swizzled by row,
// so the eight rows an ldmatrix reads at one column lie in different banks.
__device__ __forceinline__ int swizzled_byte(int row, int column) {
    return ((column / 16) ^ (row % kRowSegments)) * 16 + column % 16;
}

// 2^(byte - 127), built from the exponent bits: a normal FP32 value, or 2^-127 for byte 0. Bytes
// are at most 247 (ninfer/ops/dsa.h).
__device__ __forceinline__ float key_scale(std::uint32_t byte) {
    return __uint_as_float(byte != 0U ? byte << 23 : 0x00400000U);
}

// Grid (ceil(prefix pages / pages), row_count * ceil(column_count / (8 * QueryWarps))), block
// 64 * QueryWarps: CTA (x, y) scores the tile's columns g.. of chunk row r against logical pages
// [x * pages, (x + 1) * pages) and writes scores[query][token] for every token below each query's
// ranked count (-inf in an unmapped page), and raises row_scales[r'] of call row r' to the largest
// scale byte it read. `query` holds the E4M3 codes. The scores differ from stream_score_kernel's by
// at most score_error_bound; select_kernel replaces those for which that could matter. A score of 0
// is final: every head's dot is then so far below 0 that its scalar dot is negative too, and both
// scores are the same sum of zeros. Any other sum of 0 is stored as FLT_MIN, within the bound.
//
// The dot of two code rows accumulates in the FP32 registers of four m16n8k32 E4M3 MMAs, 32
// features each. The PTX ISA leaves their accumulation order, rounding and subnormal inputs open;
// the head factors, the sum over the heads and the key scale are applied as in
// stream_score_kernel, in the same order and without contraction.
//
// Shared memory (static, 32 * QueryWarps + 128 rows of 128 bytes, at most 32 KB): the tile's query
// rows, then two stages of one page of key rows, both swizzled (swizzled_byte). Key rows at or past
// the tile's largest ranked count, or of an unmapped page, are zero-filled without a read.
// Synchronization: each stage is one cp.async group (the query rows belong to the first); every
// page waits for its group, then one __syncthreads before its MMAs and one before its stage is
// filled again. Requires 16-byte-aligned query and key rows.
template <int QueryWarps>
__global__ void __launch_bounds__(QueryWarps * kPageWarps * kWarpSize, kWideCtasPerSm)
    wide_score_kernel(const std::uint8_t* __restrict__ query, const float* __restrict__ head,
                      DsaStatePlanes state, DsaColumns columns, SelectChunk chunk,
                      const float* __restrict__ norms, int max_visible_tokens, int pages,
                      float* __restrict__ scores, std::uint32_t* __restrict__ row_scales) {
    constexpr int kThreads = QueryWarps * kPageWarps * kWarpSize;
    constexpr int kQueries = QueryWarps * kWarpQueries;
    constexpr int kRows    = QueryWarps * kWarpRows;
    __shared__ __align__(16) std::uint8_t query_rows[kRows][kIndexDim];
    __shared__ __align__(16) std::uint8_t key_rows[kKeyStages][kPageTokens][kIndexDim];

    const int thread       = static_cast<int>(threadIdx.x);
    const int warp         = thread / kWarpSize;
    const int lane         = thread % kWarpSize;
    const int query_warp   = warp / kPageWarps;
    const int page_warp    = warp % kPageWarps;
    const int groups       = (chunk.column_count + kQueries - 1) / kQueries;
    const int chunk_row    = static_cast<int>(blockIdx.y) / groups;
    const int group_column = (static_cast<int>(blockIdx.y) - chunk_row * groups) * kQueries;
    // The tile's columns are consecutive columns of one row, packed index group_token + q.
    const int group_query = chunk_row * chunk.column_count + group_column;
    const int group_token = chunk_token(columns.width, chunk, group_query);
    const int present     = min(kQueries, chunk.column_count - group_column);
    const int key_lane    = column_lane(columns, state, group_token);

    // Lane q of every warp reads column q's ranked count; the warp's maximum bounds the tile.
    const int lane_ranked =
        lane < present
            ? ranked_tokens(lane_slot(state, key_lane, columns.slots[group_token + lane]),
                            max_visible_tokens)
            : 0;
    int limit = lane_ranked;
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        limit = max(limit, __shfl_xor_sync(kFullWarpMask, limit, offset));
    }
    const int first_page = static_cast<int>(blockIdx.x) * pages;
    const int end_page   = min(first_page + pages, (limit + kPageTokens - 1) / kPageTokens);
    if (first_page >= end_page) { return; }

    // The lane's column, its visible tokens and its four head factors.
    const int column    = query_warp * kWarpQueries + lane / 4;
    const int row_limit = __shfl_sync(kFullWarpMask, lane_ranked, column);
    const float4 factor = column < present
                              ? reinterpret_cast<const float4*>(head)[group_token + column]
                              : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float4 norm   = column < present
                              ? reinterpret_cast<const float4*>(norms)[group_token + column]
                              : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    // Dots below this are negative in scalar FP32 too.
    const float surely_negative =
        -kDsaDotErrorBound * kDsaKeyNormBound * fmaxf(fmaxf(norm.x, norm.y), fmaxf(norm.z, norm.w));
    float* const row_scores = scores + static_cast<std::int64_t>(group_query + column) *
                                           dsa_score_stride(max_visible_tokens);

#pragma unroll 1
    for (int task = thread; task < kRows * kRowSegments; task += kThreads) {
        const int row     = task / kRowSegments;
        const int segment = task % kRowSegments;
        const int q       = row / kWarpRows * kWarpQueries + row % kWarpQueries;
        const int h       = row % kWarpRows / kWarpQueries;
        const bool valid  = q < present;
        cp_async_zfill<16, Cache::cg>(
            query_rows[row] + swizzled_byte(row, 16 * segment),
            query +
                (static_cast<std::int64_t>(group_token + (valid ? q : 0)) * kIndexHeads + h) *
                    kIndexDim +
                16 * segment,
            valid ? 16 : 0);
    }
    // Fills one stage with a page of key rows; returns the physical page, -1 for an unmapped one.
    const auto load_page = [&](int stage, int logical_page) {
        const int base = logical_page * kPageTokens;
        const int page = slot_page(state, key_lane, base);
#pragma unroll 1
        for (int task = thread; task < kPageTokens * kRowSegments; task += kThreads) {
            const int row     = task / kRowSegments;
            const int segment = task % kRowSegments;
            const bool valid  = page >= 0 && base + row < limit;
            cp_async_zfill<16, Cache::cg>(
                key_rows[stage][row] + swizzled_byte(row, 16 * segment),
                state.index_codes +
                    static_cast<std::int64_t>(valid ? token_row(page, row) : 0) * kIndexDim +
                    16 * segment,
                valid ? 16 : 0);
        }
        cp_commit();
        return page;
    };
    int physical_page      = load_page(0, first_page);
    int next_physical_page = first_page + 1 < end_page ? load_page(1, first_page + 1) : -1;

    // ldmatrix.x4 gives a lane the four words of its A row (rows l / 4 and + 8 of the MMA), x2 the
    // two of its B column: the addressing of ops/linear/fp8/fp8_a8_mma.cuh.
    const int a_row             = query_warp * kWarpRows + lane % 16;
    const int a_column          = lane / 16 * 16;
    const int b_row             = page_warp * kWarpTokens + lane % 8;
    const int b_column          = lane / 8 % 2 * 16;
    std::uint32_t largest_scale = 0;
#pragma unroll 1
    for (int page = first_page; page < end_page; ++page) {
        const int stage = (page - first_page) % kKeyStages;
        if (page + 1 < end_page) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        // The lane's tokens of MMA n are first_token + 8 n and the next one.
        const int first_token = page * kPageTokens + page_warp * kWarpTokens + 2 * (lane % 4);
        std::uint32_t scale_bytes[kMmaTokens][2];
        float dot[kMmaRows][kMmaTokens][4];
#pragma unroll
        for (int n = 0; n < kMmaTokens; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int token   = first_token + 8 * n + i;
                scale_bytes[n][i] = physical_page >= 0 && token < limit
                                        ? state.index_scales[token_row(physical_page, token)]
                                        : 0U;
            }
#pragma unroll
            for (int m = 0; m < kMmaRows; ++m) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { dot[m][n][i] = 0.0F; }
            }
        }
#pragma unroll
        for (int k = 0; k < kMmaK; ++k) {
            unsigned a[kMmaRows][4];
            unsigned b[kMmaTokens][2];
#pragma unroll
            for (int m = 0; m < kMmaRows; ++m) {
                const int row = a_row + 16 * m;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            smem_addr(query_rows[row] + swizzled_byte(row, 32 * k + a_column)));
            }
#pragma unroll
            for (int n = 0; n < kMmaTokens; ++n) {
                const int row = b_row + 8 * n;
                ldmatrix_x2(
                    b[n][0], b[n][1],
                    smem_addr(key_rows[stage][row] + swizzled_byte(row, 32 * k + b_column)));
            }
#pragma unroll
            for (int m = 0; m < kMmaRows; ++m) {
#pragma unroll
                for (int n = 0; n < kMmaTokens; ++n) {
                    mma_fp8_e4m3(dot[m][n][0], dot[m][n][1], dot[m][n][2], dot[m][n][3], a[m][0],
                                 a[m][1], a[m][2], a[m][3], b[n][0], b[n][1]);
                }
            }
        }
        __syncthreads();
        const int refill_physical_page =
            page + kKeyStages < end_page ? load_page(stage, page + kKeyStages) : -1;

#pragma unroll
        for (int n = 0; n < kMmaTokens; ++n) {
            const int token = first_token + 8 * n;
            float score[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                largest_scale = max(largest_scale, scale_bytes[n][i]);
                // Heads 0 and 1 are rows l / 4 and l / 4 + 8 of the first MMA, 2 and 3 of the
                // second.
                const float h0      = __fmul_rn(factor.x, fmaxf(dot[0][n][i], 0.0F));
                const float h1      = __fmul_rn(factor.y, fmaxf(dot[0][n][2 + i], 0.0F));
                const float h2      = __fmul_rn(factor.z, fmaxf(dot[1][n][i], 0.0F));
                const float h3      = __fmul_rn(factor.w, fmaxf(dot[1][n][2 + i], 0.0F));
                const float sum     = __fadd_rn(__fadd_rn(h0, h1), __fadd_rn(h2, h3));
                const float largest = fmaxf(fmaxf(dot[0][n][i], dot[0][n][2 + i]),
                                            fmaxf(dot[1][n][i], dot[1][n][2 + i]));
                const float scaled  = __fmul_rn(sum, key_scale(scale_bytes[n][i]));
                const bool unsure   = scaled == 0.0F && !(largest < surely_negative);
                score[i]            = physical_page < 0 ? -INFINITY : (unsure ? FLT_MIN : scaled);
            }
            if (token + 1 < row_limit) {
                *reinterpret_cast<float2*>(row_scores + token) = make_float2(score[0], score[1]);
            } else if (token < row_limit) {
                row_scores[token] = score[0];
            }
        }
        physical_page      = next_physical_page;
        next_physical_page = refill_physical_page;
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        largest_scale = max(largest_scale, __shfl_xor_sync(kFullWarpMask, largest_scale, offset));
    }
    if (lane == 0) { atomicMax(&row_scales[chunk.row_begin + chunk_row], largest_scale); }
}

// What a wide call keeps in the workspace's query buffer of W*B * 2048 bytes, and the head factors.
struct WideOperands {
    const std::uint8_t* codes; // E4M3 [W*B][4][128]
    float* norms;              // FP32 [W*B][4]: index_query_kernel
    std::uint32_t* row_scales; // [B]: the largest scale byte of each row's visible keys
    const float* head;         // FP32 [W*B][4]
};

WideOperands wide_operands(const DsaSelectWorkspace& workspace, const DsaColumns& columns) {
    const std::int64_t queries = static_cast<std::int64_t>(columns.width) * columns.rows;
    constexpr int kCodeFloats  = kIndexHeads * kIndexDim / static_cast<int>(sizeof(float));
    static_assert(kCodeFloats + kIndexHeads + 1 <= kIndexHeads * kIndexDim);
    float* const norms = workspace.query + queries * kCodeFloats;
    return {.codes      = reinterpret_cast<const std::uint8_t*>(workspace.query),
            .norms      = norms,
            .row_scales = reinterpret_cast<std::uint32_t*>(norms + queries * kIndexHeads),
            .head       = workspace.head};
}

// Launches wide_score_kernel for one chunk with the narrowest tile that takes its columns. The run
// of pages per CTA fills about kWideTargetCtas CTAs.
void launch_wide_score(const DsaSelectWorkspace& workspace, const DsaStatePlanes& state,
                       const DsaColumns& columns, const SelectChunk& chunk, int max_visible_tokens,
                       cudaStream_t stream) {
    const int query_warps =
        std::clamp((chunk.column_count + kWarpQueries - 1) / kWarpQueries, 2, kMaxQueryWarps);
    const int tile         = query_warps * kWarpQueries;
    const int tiles        = chunk.row_count * ((chunk.column_count + tile - 1) / tile);
    const int prefix_pages = (max_visible_tokens + kPageTokens - 1) / kPageTokens;
    // At most 65,535 columns against 2^14 pages: the product stays below 2^31.
    const int pages = (tiles * prefix_pages + kWideTargetCtas - 1) / kWideTargetCtas;
    const dim3 grid(static_cast<unsigned>((prefix_pages + pages - 1) / pages),
                    static_cast<unsigned>(tiles));
    const auto launch = [&](auto kernel) {
        kernel<<<grid, query_warps * kPageWarps * kWarpSize, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(workspace.query), workspace.head, state, columns,
            chunk, wide_operands(workspace, columns).norms, max_visible_tokens, pages,
            workspace.scores, wide_operands(workspace, columns).row_scales);
        CUDA_CHECK(cudaGetLastError());
    };
    if (query_warps == 2) {
        launch(wide_score_kernel<2>);
    } else if (query_warps == 3) {
        launch(wide_score_kernel<3>);
    } else {
        launch(wide_score_kernel<4>);
    }
}

// The largest difference between a query's score in wide_score_kernel and in stream_score_kernel,
// for any key whose scale byte is at most row_scales[row] (kDsaDotErrorBound). FLT_MIN covers the
// rounding of subnormal scores and the scores stored as FLT_MIN.
__device__ __forceinline__ float score_error_bound(const WideOperands& wide, int token, int row) {
    const std::int64_t at = static_cast<std::int64_t>(token) * kIndexHeads;
    const float4 head     = *reinterpret_cast<const float4*>(wide.head + at);
    const float4 norm     = *reinterpret_cast<const float4*>(wide.norms + at);
    const float sum       = (fabsf(head.x) * norm.x + fabsf(head.y) * norm.y) +
                            (fabsf(head.z) * norm.z + fabsf(head.w) * norm.w);
    return kDsaDotErrorBound * kDsaKeyNormBound * sum * key_scale(wide.row_scales[row]) + FLT_MIN;
}

// Tokens that one warp rescores at once.
constexpr int kRescoreTokens = kStreamRows / kIndexHeads;

// Replaces the scores of `count` in [1, kRescoreTokens] mapped tokens, slots[0 .. count), by those
// of stream_score_kernel, bit for bit: its arithmetic with four tokens of one query in place of
// four queries of one token. A lane adds its four products in feature order, transpose_reduce16
// adds the lanes, which leaves lane l with token l / 8 and head 2 (l / 4 % 2) + l / 2 % 2, and the
// epilogue is the same. `query` holds the lane's four codes of each head and `factor` its head's
// factor. Slots past `count` repeat another one. Every lane of the warp must call it with the same
// slots.
__device__ __forceinline__ void rescore_tokens(float* __restrict__ row,
                                               const int (&slots)[kRescoreTokens], int count,
                                               const std::uint32_t (&query)[kIndexHeads],
                                               float factor, const DsaStatePlanes& state,
                                               int key_lane, int lane) {
    int key_rows[kRescoreTokens];
    std::uint32_t keys[kRescoreTokens];
#pragma unroll
    for (int j = 0; j < kRescoreTokens; ++j) {
        key_rows[j] = token_row(slot_page(state, key_lane, slots[j]), slots[j]);
    }
#pragma unroll
    for (int j = 0; j < kRescoreTokens; ++j) {
        keys[j] = *reinterpret_cast<const std::uint32_t*>(
            state.index_codes + static_cast<std::int64_t>(key_rows[j]) * kIndexDim + 4 * lane);
    }
    const int own                  = lane / 8;
    const int own_key_row          = own == 0   ? key_rows[0]
                                     : own == 1 ? key_rows[1]
                                     : own == 2 ? key_rows[2]
                                                : key_rows[3];
    const std::uint32_t scale_byte = state.index_scales[own_key_row];
    float partial[kStreamRows];
#pragma unroll
    for (int r = 0; r < kStreamRows; ++r) {
        const std::uint32_t q = query[r % kIndexHeads];
        const std::uint32_t k = keys[r / kIndexHeads];
        float dot             = decode_e4m3(q) * decode_e4m3(k);
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            dot = fmaf(decode_e4m3(q >> (8 * i)), decode_e4m3(k >> (8 * i)), dot);
        }
        partial[r] = dot;
    }
    float total = __fmul_rn(factor, fmaxf(transpose_reduce16(partial, lane), 0.0F));
    total       = __fadd_rn(total, __shfl_xor_sync(kFullWarpMask, total, 2));
    total       = __fadd_rn(total, __shfl_xor_sync(kFullWarpMask, total, 4));
    if (lane % 8 == 0 && own < count) {
        const int slot = own == 0 ? slots[0] : own == 1 ? slots[1] : own == 2 ? slots[2] : slots[3];
        row[slot]      = __fmul_rn(total, key_scale(scale_byte));
    }
}

// Replaces scores in `row`, wide_score_kernel's scores of one query's `visible` tokens, so that the
// kTopK best of the row are the kTopK best by stream_score_kernel's scores. Leaves in `threshold`
// the state of the radix search over the changed row after the returned number of passes. Let S be
// the scalar score of a token, S' its score in the row, |S - S'| <= E, and T and T' the kTopK-th
// best S and S'. Then |T - T'| <= E. Steps:
//  1. Three radix passes give an interval [low, high] of 256 keys that holds T'.
//  2. Every token with S' in the band [low - 2E, high + 2E] gets its scalar score S. A token above
//     the band has S >= S' - E > T' + E >= T, so it is among the best, and its S' exceeds the S <=
//     T of every band token that is not. A token below the band has S < T, so it is not, and its S'
//     lies below the S >= T of every band token that is. Tokens with S = T are all in the band, so
//     ties go to the lower slot as before. A band token with S' = 0 keeps it, since S = 0 as well.
//  3. T lies in the band widened by E on both sides, and so do all scores of band tokens. The
//     search for it covers the 2^16 or 2^24 keys from the lower end on, when they hold that range,
//     in two or three passes; the tokens above these keys are counted in step 2. Otherwise it takes
//     all four passes.
// When the cut-off is -inf, too few tokens are mapped, the finite scores all win, and nothing is
// rescored. Requires finite head factors, as finite inputs of the Op give.
//
// Warp w rescores the band tokens among its own items, up to four at a time, so a band of many
// tokens costs time but no storage. Each CTA of a cluster rescores its own range. Shared memory:
// the count of step 2, cleared before the first barrier of step 1, summed over the cluster and read
// after a barrier, which also orders the writes to the row before its next reads.
template <int Ctas>
__device__ __forceinline__ int rescore_cutoff(float* __restrict__ row, int visible, int rank,
                                              const WideOperands& wide, const DsaColumns& columns,
                                              const DsaStatePlanes& state, int token,
                                              sparse_topk::Threshold& threshold) {
    __shared__ int cluster_above;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    const int first  = visible * rank / Ctas;
    const int last   = visible * (rank + 1) / Ctas;
    if (thread == 0) { cluster_above = 0; }
    threshold = {0U, 0U, kTopK};
    sparse_topk::narrow_threshold<Ctas>(row, first, last, 0, 3, threshold);
    const float low  = sparse_topk::score_at(threshold.prefix);
    const float high = sparse_topk::score_at(threshold.prefix | ~threshold.decided);
    if (!isfinite(low) || !isfinite(high)) { return 3; }

    const float error = score_error_bound(wide, token, token / columns.width);
    // Finite, so no token of an unmapped page (-inf) is in the band.
    const float band_low  = fmaxf(low - 2.0F * error, -FLT_MAX);
    const float band_high = high + 2.0F * error;
    // The keys of step 3: [origin, origin + 2^bits), or all of them for 32 bits.
    const std::uint32_t lowest = sparse_topk::score_key(band_low - error);
    const std::uint32_t range  = sparse_topk::score_key(band_high + error) - lowest;
    const int narrow_bits      = range < (1U << 16) ? 16 : 24;
    const bool all_keys        = range >= (1U << 24) || lowest > ~0U - (1U << 24);
    const int bits             = all_keys ? 32 : narrow_bits;
    const std::uint32_t origin = all_keys ? 0U : lowest;

    const int key_lane  = column_lane(columns, state, token);
    const auto query_at = static_cast<std::int64_t>(token) * kIndexHeads;
    const float factor  = wide.head[query_at + 2 * ((lane >> 2) & 1) + ((lane >> 1) & 1)];
    std::uint32_t query[kIndexHeads];
#pragma unroll
    for (int h = 0; h < kIndexHeads; ++h) {
        query[h] = *reinterpret_cast<const std::uint32_t*>(wide.codes + (query_at + h) * kIndexDim +
                                                           4 * lane);
    }
    int above = 0;
    for (int base = first; base < last; base += sparse_topk::kSelectThreads) {
        const int item          = base + thread;
        const float score       = item < last ? row[item] : -INFINITY;
        const std::uint32_t key = sparse_topk::score_key(score);
        above += !all_keys && key >= origin && ((key - origin) >> narrow_bits) != 0U ? 1 : 0;
        unsigned band =
            __ballot_sync(kFullWarpMask, score >= band_low && score <= band_high && score != 0.0F);
        while (band != 0U) {
            int slots[kRescoreTokens];
            int count = 0;
#pragma unroll
            for (int j = 0; j < kRescoreTokens; ++j) {
                slots[j] = band != 0U ? item - lane + __ffs(band) - 1 : slots[0];
                count += band != 0U ? 1 : 0;
                band &= band - 1U;
            }
            rescore_tokens(row, slots, count, query, factor, state, key_lane, lane);
        }
    }
    above = warp_sum(above);
    if constexpr (Ctas > 1) {
        if (lane == 0 && above != 0) {
            for (int cta = 0; cta < Ctas; ++cta) {
                sparse_topk::cluster_shared_add(&cluster_above, cta, above);
            }
        }
        sparse_topk::cluster_sync();
    } else {
        if (lane == 0 && above != 0) { atomicAdd(&cluster_above, above); }
        __syncthreads();
    }
    threshold = {0U, all_keys ? 0U : ~0U << narrow_bits, kTopK - cluster_above};
    sparse_topk::narrow_threshold<Ctas>(row, first, last, 4 - bits / 8, 4, threshold, origin);
    threshold.prefix += origin;
    return 4;
}

// Grid (chunk queries * Ctas), block 1024, cluster (Ctas): the Ctas CTAs of cluster i select for
// chunk-local query i (sparse_topk::select_top_items over its visible tokens). A query that sees at
// most kDsaTopK tokens lists its whole prefix, and a padding, out-of-range or unmapped column an
// empty one. With Wide the scores are wide_score_kernel's, and rescore_cutoff first replaces those
// near the cut-off, so the selected slots are those of stream_score_kernel's scores.
template <int Ctas, bool Wide>
__global__ void __launch_bounds__(sparse_topk::kSelectThreads)
    select_kernel(float* __restrict__ scores, WideOperands wide, DsaColumns columns,
                  DsaStatePlanes state, SelectChunk chunk, int max_visible_tokens,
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
    float* const row =
        scores + static_cast<std::int64_t>(query) * dsa_score_stride(max_visible_tokens);
    sparse_topk::Threshold threshold{0U, 0U, kTopK};
    int first_pass = 0;
    if constexpr (Wide) {
        first_pass =
            rescore_cutoff<Ctas>(row, visible, rank, wide, columns, state, token, threshold);
    }
    sparse_topk::select_top_items<Ctas, 1>(row, visible, kTopK, visible, kTopK, rank, output,
                                           selected_count + token, first_pass, threshold);
}

// Launches select_kernel for one query chunk: a cluster of kSelectClusterCtas CTAs per query when
// the rows exceed one listing tile and hold more than kSelectThreads tokens per query of the chunk,
// one CTA per query otherwise. A CTA reads its row in steps of kSelectThreads scores, so one CTA
// per query costs time in proportion to the row while SMs stay idle. Clusters divide that time, but
// add barriers per CTA, and more queries leave fewer idle SMs to divide it over. On the RTX 5090
// the break-even row grows from about 19,000 tokens at 20 queries to about 58,000 at 64.
template <bool Wide>
void launch_select(float* scores, const WideOperands& wide, const DsaColumns& columns,
                   const DsaStatePlanes& state, const SelectChunk& chunk, int max_visible_tokens,
                   std::int32_t* selected_ids, std::int32_t* selected_count, cudaStream_t stream) {
    const int chunk_queries = chunk.row_count * chunk.column_count;
    // At most 65,535 queries, so the product stays below 2^31.
    if (max_visible_tokens <=
        std::max(sparse_topk::kSelectTile, sparse_topk::kSelectThreads * chunk_queries)) {
        select_kernel<1, Wide><<<chunk_queries, sparse_topk::kSelectThreads, 0, stream>>>(
            scores, wide, columns, state, chunk, max_visible_tokens, selected_ids, selected_count);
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
    CUDA_CHECK(cudaLaunchKernelEx(&config, select_kernel<sparse_topk::kSelectClusterCtas, Wide>,
                                  scores, wide, columns, state, chunk, max_visible_tokens,
                                  selected_ids, selected_count));
}

// --- dsa_selected_attention --------------------------------------------------------------------

// The DSA KV layout for the shared selected-attention kernel (see
// ops/kernel/sparse_selected_attention.cuh): one KV head of E4M3 codes with a UE8M0 byte per
// 128-value group, physical row page * 64 + slot % 64. A decoded value enters the BF16 MMA as
// code times scale, exact unless it is below the smallest BF16 subnormal (ninfer/ops/dsa.h).
struct DsaKvPolicy {
    static constexpr int kQueryHeads = kDsaQueryHeads;
    static constexpr int kKvHeads    = 1;
    using Columns                    = DsaColumns;
    using Planes                     = DsaStatePlanes;

    // Eight code bytes of features [feature, feature+8) and their group's scale byte.
    struct ValueRun {
        uint2 codes;
        std::uint32_t scale;
    };

    __device__ static int lane(const Columns& columns, const Planes& state, int token) {
        return column_lane(columns, state, token);
    }

    __device__ static int capacity(const Planes& state) {
        return kPageTokens * state.logical_pages;
    }

    __device__ static int physical_row(const Planes& state, int lane, int /*kv_head*/, int slot) {
        const int page = slot_page(state, lane, slot);
        return page >= 0 ? token_row(page, slot) : -1;
    }

    // Lane quarter c's features [64c, 64c+64) are code bytes [64c, 64c+64) of the key row, all in
    // scale group c / 2; k-step s takes features 64c+4s .. 64c+4s+3 (four bytes of one word).
    __device__ static void load_key_fragments(const Planes& state, std::int64_t row, bool valid,
                                              int c,
                                              std::uint32_t (&b)[sparse_attention::kKeySteps][2]) {
        const auto* codes = reinterpret_cast<const uint4*>(state.k_codes + row * kHeadDim + 64 * c);
        const float scale = valid ? ue8m0_scale(state.k_scales[row * kKvGroups + c / 2]) : 0.0F;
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

    __device__ static ValueRun fetch_value_run(const Planes& state, std::int64_t row, bool valid,
                                               int feature) {
        ValueRun run{};
        if (!valid) { return run; }
        run.codes = __ldg(reinterpret_cast<const uint2*>(state.v_codes + row * kHeadDim + feature));
        run.scale = state.v_scales[row * kKvGroups + feature / kKvGroup];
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
                             const DsaStatePlanes& state, cudaStream_t stream) {
    append_kernel<<<columns.width * columns.rows, kAppendWarps * kWarpSize, 0, stream>>>(
        kv, index_key, key_norm_weight, key_norm_bias, columns, state);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_index_select_launch(const std::uint16_t* index_query, const std::uint16_t* index_input,
                             const std::uint16_t* head_weight, const DsaStatePlanes& state,
                             const DsaColumns& columns, std::int32_t max_visible_tokens,
                             std::int32_t* selected_ids, std::int32_t* selected_count,
                             const DsaSelectWorkspace& workspace, cudaStream_t stream) {
    const std::int32_t queries = columns.width * columns.rows;
    const bool ranks           = max_visible_tokens > kTopK;
    const bool wide            = dsa_scores_on_tensor_cores(columns.width, max_visible_tokens);
    const WideOperands wide_scoring =
        wide && ranks ? wide_operands(workspace, columns) : WideOperands{};
    if (ranks) {
        const auto quantize = [&](auto kernel) {
            kernel<<<queries, kQueryThreads, 0, stream>>>(
                index_query, index_input, head_weight, columns, state, max_visible_tokens,
                workspace.query, workspace.head, wide_scoring.norms);
            CUDA_CHECK(cudaGetLastError());
        };
        if (wide) {
            quantize(index_query_kernel<true>);
            CUDA_CHECK(cudaMemsetAsync(
                wide_scoring.row_scales, 0,
                static_cast<std::size_t>(columns.rows) * sizeof(std::uint32_t), stream));
        } else {
            quantize(index_query_kernel<false>);
        }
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
        columns.width, columns.rows, chunk_queries, wide ? kWideQueries : kStreamQueries,
        [&](const SelectChunk& chunk) {
            if (ranks && wide) {
                launch_wide_score(workspace, state, columns, chunk, max_visible_tokens, stream);
            } else if (ranks) {
                const int groups = (chunk.column_count + kStreamQueries - 1) / kStreamQueries;
                stream_score_kernel<<<dim3((max_visible_tokens + cta_tokens - 1) / cta_tokens,
                                           static_cast<unsigned>(chunk.row_count * groups)),
                                      kStreamWarps * kWarpSize, 0, stream>>>(
                    workspace.query, workspace.head, state, columns, chunk, max_visible_tokens,
                    steps, workspace.scores);
                CUDA_CHECK(cudaGetLastError());
            }
            const auto select = wide && ranks ? launch_select<true> : launch_select<false>;
            select(workspace.scores, wide_scoring, columns, state, chunk, max_visible_tokens,
                   selected_ids, selected_count, stream);
        });
}

void dsa_selected_attention_launch(const std::uint16_t* q, const std::int32_t* selected_ids,
                                   const std::int32_t* selected_count, const DsaColumns& columns,
                                   const DsaStatePlanes& state, std::int32_t selected_slots,
                                   std::uint16_t* out, const SparseAttentionWorkspace& workspace,
                                   cudaStream_t stream) {
    sparse_attention::launch_attention<DsaKvPolicy>(q, selected_ids, selected_count, columns,
                                                    columns.width * columns.rows, state,
                                                    selected_slots, out, workspace, stream);
}

} // namespace ninfer::ops::detail
