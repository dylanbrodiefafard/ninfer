#pragma once

// ninfer::ops - fused indexer scoring and top-k selection over compressed index keys
// (index_select, include/ninfer/ops/sparse_mqa.h).
//
// Units. A column's ranked rows are grouped in units of 8: unit u is rows [8 u, 8 u + 8) for the
// Full modes and the rows of pool block pool_in[u] for PoolMasked. The units of a column are cut
// into at most S slices of whole units (S is fixed per launch by the host plan); a slice holds at
// most 2048 units (16384 rows), so its scores always fit in shared memory and are computed once.
//
// Slice kernel. Grid S * G CTAs of 512 threads (16 warps): CTA s + S g handles slice s of the
// launch's column g. It rotates and MXFP4-encodes the column's 32 query heads (warp w: heads
// 2 w, 2 w + 1, the shared device encoder) into shared memory as twice-the-E2M1 int8 codes, and
// every lane keeps its m16n8k32 A fragments (two 16-head tiles x four 32-wide scale blocks) in
// registers. A warp scores four units per round, issuing all their loads (table entries, the
// lane's code word per block and two scale rows) before consuming any: lane l loads the code word
// of row l / 4 holding dimensions 8 q .. 8 q + 7 (q = l % 4) of each block, so the k order inside
// a block is permuted identically for A and B (a dot product does not depend on it); one s8 MMA
// per (head tile, block) gives the exact block dot products, which combine with the two
// power-of-two scales in FP32; the ReLU, the head weights (times 2^-8: 1/sqrt(128 * 32) and the
// 1/4 of the doubled codes) and the 32-head sum (xor shuffles over lanes of equal q) follow.
// Lanes 0..3 store the unit's 8 scores (rows 2 q, 2 q + 1) as order-preserving keys; an invalid
// row has key 0, below every finite score. Columns with at most 512 rows to rank (and no block
// ranking) store key 1 for every valid row without scoring.
//
// The slice then selects its top min(512, valid) rows with the CTA radix select (a tie goes to
// the lower row) and lists them in ascending row order. With S = 1 that listing is the column's
// selection and goes straight to topk (FullWithPool then also lists every block: a single slice
// holds at most 2048 units). With S > 1 the slice writes its candidates (key, row) into slots
// [512 s, 512 s + 512) of the column's candidate arrays, key-0 padded, and their count; for
// FullWithPool every slice also writes the key of each of its units (the maximum of its rows'
// keys, or the pinned key for the newest block) at the unit's index in the column's unit-key array.
//
// Merge kernel (S > 1). Grid G x (2 for FullWithPool, else 1) CTAs of 1024 threads, programmatic
// dependents of the slice kernel. CTA (g, 0) selects the column's top min(512, candidates) among
// the S * 512 candidate slots; slots in slice order with each slice's list ascending are in
// ascending row order, so the ordered listing of the taken slots is sorted. Every row the
// column's selection takes is in its own slice's selection (fewer than 512 rows of that slice
// precede it), so the union of the slice lists holds the column's selection. CTA (g, 1) selects
// the min(2048, units) highest unit keys in ascending unit order for pool_out. Keys are cached in
// shared memory when they fit (16384), otherwise every pass reads them from the workspace (L2).
//
// Shared memory (dynamic): slice: row keys [16384], unit keys [2048], query codes [32][32] words,
// query scales [32][4], head weights [32], the select scratch and counters; merge: key cache
// [16384], the select scratch and counters.

#include "core/pdl.cuh"
#include "ops/common/kv_row_codec.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/radix_select.cuh"
#include "ops/common/tail_rope.cuh"
#include "ops/kernel/sparse_mqa_state.cuh"

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kIndexSliceThreads = 512;
inline constexpr int kIndexSliceWarps   = kIndexSliceThreads / 32;
inline constexpr int kIndexMergeThreads = 1024;
inline constexpr int kIndexSliceUnits   = 2048; // at most 16384 rows per slice
inline constexpr int kIndexSliceRows    = 8 * kIndexSliceUnits;
// The smallest slice worth its own CTA: its candidates (at most 512) cost the merge as much as
// its rows cost the slice.
inline constexpr int kIndexSliceMinUnits  = 128;
inline constexpr int kIndexUnitsPerWarp   = 4; // units a warp scores per round
inline constexpr int kIndexRoundUnits     = kIndexUnitsPerWarp * kIndexSliceWarps;
inline constexpr int kIndexMergeCache     = 16384;
inline constexpr std::uint32_t kPinnedKey = 0xFFFFFFFFU;

struct IndexSliceSmem {
    std::uint32_t row_keys[kIndexSliceRows];
    std::uint32_t unit_keys[kIndexSliceUnits];
    std::uint32_t query_codes[kIndexHeads][kIndexKeyDim / 4];
    float query_scales[kIndexHeads][4];
    float head_weights[kIndexHeads];
    detail::CtaSelectScratch select;
    int listed;
    int rows;
    int valid;
};

struct IndexMergeSmem {
    std::uint32_t keys[kIndexMergeCache];
    detail::CtaSelectScratch select;
    int listed;
    int rows;
    int total;
};

// One launch covers `columns` consecutive columns; every pointer below is already offset to the
// launch's first column.
struct IndexSelectArgs {
    const float* query;
    const float* head_weights;
    const std::int32_t* positions;
    const std::int32_t* lanes;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    std::int64_t codes_page_stride;
    std::int64_t scales_page_stride;
    const std::int32_t* tables;
    std::int32_t logical_pages;
    std::int32_t physical_pages;
    std::int32_t table_lanes;
    std::int32_t ratio;
    detail::TailRopeFreqs freqs;
    const std::int32_t* pool_in;
    std::int32_t* topk;
    std::int32_t* pool_out;
    // Plan: slices per column and the S > 1 workspace (null when slices = 1).
    std::int32_t slices;
    std::uint32_t* candidate_keys;  // [columns][slices * 512]
    std::int32_t* candidate_rows;   // [columns][slices * 512]
    std::int32_t* candidate_counts; // [columns][slices]
    std::uint32_t* unit_keys;       // [columns][slices * 2048], FullWithPool only
};

// The column's visibility and units: visible rows V, its units and the valid rows among them.
struct IndexColumn {
    int position             = -1;
    int lane                 = -1;
    int visible              = 0;
    int units                = 0;
    int n_valid              = 0;
    const std::int32_t* pool = nullptr;
};

// Every thread must call it (PoolMasked counts the pool with a CTA reduction into *listed and
// *rows, which it initializes and synchronizes).
template <IndexSelectMode Mode, int Threads>
__device__ IndexColumn index_column(const IndexSelectArgs& a, int column, int* listed, int* rows) {
    IndexColumn c;
    c.position      = a.positions[column];
    c.lane          = a.lanes[column];
    const bool live = c.position >= 0 && c.lane >= 0 && c.lane < a.table_lanes;
    // Rows past the state's capacity are unmapped; clamping keeps every slice within the
    // plan's 2048 units (the selection over unmapped rows is unspecified anyway).
    const int capacity = a.logical_pages * (kCompressedPageTokens / a.ratio);
    c.visible          = live ? min((c.position + 1) / a.ratio, capacity) : 0;
    if constexpr (Mode == IndexSelectMode::PoolMasked) {
        c.pool           = a.pool_in + static_cast<std::int64_t>(column) * kCandidateBlocks;
        const int thread = static_cast<int>(threadIdx.x);
        if (thread == 0) {
            *listed = 0;
            *rows   = 0;
        }
        __syncthreads();
        int own_listed = 0;
        int own_rows   = 0;
        if (live) {
            for (int i = thread; i < kCandidateBlocks; i += Threads) {
                const int block = c.pool[i];
                if (block >= 0) {
                    ++own_listed;
                    own_rows += min(max(c.visible - 8 * block, 0), 8);
                }
            }
        }
        if (own_listed != 0) {
            atomicAdd(listed, own_listed);
            atomicAdd(rows, own_rows);
        }
        __syncthreads();
        c.units   = *listed;
        c.n_valid = *rows;
    } else {
        c.units   = (c.visible + 7) / 8;
        c.n_valid = c.visible;
    }
    return c;
}

// Units per slice of a column of `units` units in a launch of `slices` slices per column: an even
// split, but at least kIndexSliceMinUnits so that short columns use few slices (and the merge few
// candidates). The plan guarantees ceil(units / slices) <= kIndexSliceUnits.
__device__ __forceinline__ int index_slice_units(int units, int slices) {
    return max((units + slices - 1) / slices, kIndexSliceMinUnits);
}

template <IndexSelectMode Mode, bool Single>
__global__ void __launch_bounds__(kIndexSliceThreads) index_slice_kernel(IndexSelectArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<IndexSliceSmem*>(smem_raw);

    // Every input may be produced by the preceding kernel.
    pdl::wait_for_dependencies();

    const int thread     = static_cast<int>(threadIdx.x);
    const int lane_id    = thread % 32;
    const int warp       = thread / 32;
    const int quad       = lane_id % 4;
    const int g          = lane_id / 4;
    const int slice      = static_cast<int>(blockIdx.x) % a.slices;
    const int column     = static_cast<int>(blockIdx.x) / a.slices;
    const IndexColumn c  = index_column<Mode, kIndexSliceThreads>(a, column, &sm.listed, &sm.rows);
    const bool rank_rows = c.n_valid > kIndexTopK;
    const bool rank_blocks = Mode == IndexSelectMode::FullWithPool && c.units > kCandidateBlocks;
    const bool scored      = rank_rows || rank_blocks;
    const int per_slice    = index_slice_units(c.units, a.slices);
    const int unit_first   = min(c.units, per_slice * slice);
    const int slice_units  = min(c.units - unit_first, per_slice);
    // Slices past the column's units hold nothing; the merge reads only the occupied ones (with
    // S = 1 the only slice always lists the column).
    if (!Single && slice_units == 0) { return; }
    const int slice_rows    = 8 * slice_units;
    const int rows_per_page = kCompressedPageTokens / a.ratio;

    // Query codes, scales and weights.
    if (scored) {
        for (int head = 2 * warp; head < 2 * warp + 2; ++head) {
            const float4 x = *reinterpret_cast<const float4*>(
                a.query + (static_cast<std::int64_t>(column) * kIndexHeads + head) * kIndexKeyDim +
                4 * lane_id);
            float v[4] = {x.x, x.y, x.z, x.w};
            rotate_lane_tail(v, 4 * lane_id, kIndexKeyDim - detail::kTailRopeDims, c.position,
                             a.freqs, false);
            const detail::Mxfp4Lane encoded = detail::encode_mxfp4_lane(v);
            sm.query_codes[head][lane_id]   = detail::e2m1x4_to_s8x4(encoded.nibbles);
            if (lane_id % 8 == 0) {
                sm.query_scales[head][lane_id / 8] = detail::ue8m0_value(encoded.scale_byte);
            }
        }
        if (thread < kIndexHeads) {
            sm.head_weights[thread] =
                a.head_weights[static_cast<std::int64_t>(column) * kIndexHeads + thread] * 0x1p-8F;
        }
    }
    if (thread == 0) { sm.valid = 0; }
    __syncthreads();
    unsigned afrag[2][4][4] = {};
    float qscale[2][2][4]   = {};
    float weight[2][2]      = {};
    if (scored) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int head   = 16 * mt + g + 8 * half;
                weight[mt][half] = sm.head_weights[head];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    qscale[mt][half][b]    = sm.query_scales[head][b];
                    afrag[mt][b][half]     = sm.query_codes[head][8 * b + 2 * quad];
                    afrag[mt][b][2 + half] = sm.query_codes[head][8 * b + 2 * quad + 1];
                }
            }
        }
    }

    // The code and scale rows of the first row of 8-row unit block `block`, or false when the
    // block holds no visible mapped row. A page holds a whole number of units (32 or 64 rows), so
    // one table entry serves the unit; row 8 block + i is then i rows further.
    const auto unit_rows = [&](int block, const std::uint8_t** code_row,
                               const std::uint8_t** scale_row) {
        const int row = 8 * block;
        if (block < 0 || row >= c.visible) { return false; }
        const int page = compressed_page(a.tables, a.logical_pages, a.physical_pages, c.lane, row,
                                         rows_per_page);
        if (page < 0) { return false; }
        const int slot = row % rows_per_page;
        *code_row      = a.codes + static_cast<std::int64_t>(page) * a.codes_page_stride +
                         static_cast<std::int64_t>(slot) * kIndexKeyCodeBytes;
        *scale_row     = a.scales + static_cast<std::int64_t>(page) * a.scales_page_stride +
                         static_cast<std::int64_t>(slot) * kIndexKeyScaleBytes;
        return true;
    };
    const auto unit_block = [&](int unit) {
        if constexpr (Mode == IndexSelectMode::PoolMasked) {
            return c.pool[unit];
        } else {
            return unit;
        }
    };

    // Keys of every row and unit of the slice.
    int own_valid = 0;
    for (int round = 0; round < slice_units; round += kIndexRoundUnits) {
        int block[kIndexUnitsPerWarp];
        bool exist[kIndexUnitsPerWarp];
        std::uint32_t code_word[kIndexUnitsPerWarp][4]  = {};
        std::uint32_t scale_word[kIndexUnitsPerWarp][2] = {};
        bool valid[kIndexUnitsPerWarp][2]               = {};
#pragma unroll
        for (int u = 0; u < kIndexUnitsPerWarp; ++u) {
            const int local = round + warp + kIndexSliceWarps * u;
            exist[u]        = local < slice_units;
            block[u]        = exist[u] ? unit_block(unit_first + local) : -1;
        }
#pragma unroll
        for (int u = 0; u < kIndexUnitsPerWarp; ++u) {
            if (!scored) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    valid[u][j] = block[u] >= 0 && 8 * block[u] + 2 * quad + j < c.visible;
                }
                continue;
            }
            const std::uint8_t* code_row  = nullptr;
            const std::uint8_t* scale_row = nullptr;
            if (!unit_rows(block[u], &code_row, &scale_row)) { continue; }
            if (8 * block[u] + g < c.visible) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    code_word[u][b] = *reinterpret_cast<const std::uint32_t*>(
                        code_row + static_cast<std::int64_t>(g) * kIndexKeyCodeBytes + 16 * b +
                        4 * quad);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = 2 * quad + j;
                if (8 * block[u] + row < c.visible) {
                    valid[u][j]      = true;
                    scale_word[u][j] = *reinterpret_cast<const std::uint32_t*>(
                        scale_row + static_cast<std::int64_t>(row) * kIndexKeyScaleBytes);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kIndexUnitsPerWarp; ++u) {
            const int local       = round + warp + kIndexSliceWarps * u;
            std::uint32_t keys[2] = {valid[u][0] ? 1U : 0U, valid[u][1] ? 1U : 0U};
            if (scored) {
                float kscale[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        kscale[j][b] =
                            valid[u][j] ? detail::ue8m0_value((scale_word[u][j] >> (8 * b)) & 0xFFU)
                                        : 0.0F;
                    }
                }
                float partial[2] = {0.0F, 0.0F};
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int acc[4][4] = {};
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const std::uint32_t word = code_word[u][b];
                        mma_s8(acc[b][0], acc[b][1], acc[b][2], acc[b][3], afrag[mt][b][0],
                               afrag[mt][b][1], afrag[mt][b][2], afrag[mt][b][3],
                               detail::e2m1x4_to_s8x4(word & 0xFFFFU),
                               detail::e2m1x4_to_s8x4(word >> 16));
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int half = e / 2;
                        const int j    = e % 2;
                        float dot      = 0.0F;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            dot = fmaf(static_cast<float>(acc[b][e]),
                                       qscale[mt][half][b] * kscale[j][b], dot);
                        }
                        partial[j] = fmaf(fmaxf(dot, 0.0F), weight[mt][half], partial[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int offset = 4; offset < 32; offset <<= 1) {
                        partial[j] += __shfl_xor_sync(kFullWarpMask, partial[j], offset);
                    }
                    keys[j] = valid[u][j] ? detail::score_key(partial[j]) : 0U;
                }
            }
            if (exist[u] && lane_id < 4) {
                sm.row_keys[8 * local + 2 * quad]     = keys[0];
                sm.row_keys[8 * local + 2 * quad + 1] = keys[1];
                own_valid += (keys[0] != 0U ? 1 : 0) + (keys[1] != 0U ? 1 : 0);
            }
            if constexpr (Mode == IndexSelectMode::FullWithPool) {
                std::uint32_t unit_key = max(keys[0], keys[1]);
                unit_key               = max(unit_key, __shfl_xor_sync(kFullWarpMask, unit_key, 1));
                unit_key               = max(unit_key, __shfl_xor_sync(kFullWarpMask, unit_key, 2));
                if (block[u] == (c.visible - 1) / 8) { unit_key = kPinnedKey; }
                if (exist[u] && lane_id == 0) { sm.unit_keys[local] = unit_key; }
            }
        }
    }
    if (own_valid != 0) { atomicAdd(&sm.valid, own_valid); }
    __syncthreads();
    // The merge may launch once every slice has scored; it waits for this grid's completion
    // before reading the workspace.
    if (thread == 0) { pdl::trigger_dependents(); }
    const int slice_valid = sm.valid;

    const detail::CtaSelect rows = detail::cta_select<kIndexSliceThreads>(
        sm.row_keys, slice_rows, slice_valid, kIndexTopK, sm.select);
    const int listed = min(slice_valid, kIndexTopK);
    if constexpr (Single) {
        std::int32_t* topk = a.topk + static_cast<std::int64_t>(column) * kIndexTopK;
        detail::cta_list_selected<kIndexSliceThreads>(
            sm.row_keys, slice_rows, rows, sm.select, [&](int out, int index) {
                topk[out] = 8 * unit_block(unit_first + index / 8) + index % 8;
            });
        for (int i = listed + thread; i < kIndexTopK; i += kIndexSliceThreads) { topk[i] = -1; }
        if constexpr (Mode == IndexSelectMode::FullWithPool) {
            // A single slice holds every unit, at most 2048: the pool lists them all.
            std::int32_t* pool_out =
                a.pool_out + static_cast<std::int64_t>(column) * kCandidateBlocks;
            for (int i = thread; i < kCandidateBlocks; i += kIndexSliceThreads) {
                pool_out[i] = i < c.units ? i : -1;
            }
        }
    } else {
        const std::int64_t slot0 =
            (static_cast<std::int64_t>(column) * a.slices + slice) * kIndexTopK;
        std::uint32_t* keys_out = a.candidate_keys + slot0;
        std::int32_t* rows_out  = a.candidate_rows + slot0;
        detail::cta_list_selected<kIndexSliceThreads>(
            sm.row_keys, slice_rows, rows, sm.select, [&](int out, int index) {
                keys_out[out] = sm.row_keys[index];
                rows_out[out] = 8 * unit_block(unit_first + index / 8) + index % 8;
            });
        for (int i = listed + thread; i < kIndexTopK; i += kIndexSliceThreads) { keys_out[i] = 0U; }
        if (thread == 0) {
            a.candidate_counts[static_cast<std::int64_t>(column) * a.slices + slice] = listed;
        }
        if constexpr (Mode == IndexSelectMode::FullWithPool) {
            std::uint32_t* unit_out =
                a.unit_keys + static_cast<std::int64_t>(column) * a.slices * kIndexSliceUnits;
            for (int i = thread; i < slice_units; i += kIndexSliceThreads) {
                unit_out[unit_first + i] = sm.unit_keys[i];
            }
        }
    }
}

template <IndexSelectMode Mode>
__global__ void __launch_bounds__(kIndexMergeThreads) index_merge_kernel(IndexSelectArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<IndexMergeSmem*>(smem_raw);

    // The slice kernel's workspace is complete only after its grid has completed.
    pdl::wait_for_dependencies();

    const int thread          = static_cast<int>(threadIdx.x);
    const int column          = static_cast<int>(blockIdx.x);
    const bool of_blocks      = blockIdx.y == 1;
    const std::uint32_t* keys = nullptr;
    int length                = 0;
    int valid                 = 0;
    int need                  = 0;
    const IndexColumn c = index_column<Mode, kIndexMergeThreads>(a, column, &sm.listed, &sm.rows);
    if (!of_blocks) {
        const int per_slice = index_slice_units(c.units, a.slices);
        const int occupied  = (c.units + per_slice - 1) / per_slice;
        length              = occupied * kIndexTopK;
        keys = a.candidate_keys + static_cast<std::int64_t>(column) * a.slices * kIndexTopK;
        if (thread == 0) { sm.total = 0; }
        __syncthreads();
        int own = 0;
        for (int s = thread; s < occupied; s += kIndexMergeThreads) {
            own += a.candidate_counts[static_cast<std::int64_t>(column) * a.slices + s];
        }
        if (own != 0) { atomicAdd(&sm.total, own); }
        __syncthreads();
        valid = sm.total;
        need  = min(valid, kIndexTopK);
    } else {
        length = c.units;
        keys   = a.unit_keys + static_cast<std::int64_t>(column) * a.slices * kIndexSliceUnits;
        valid  = c.units;
        need   = min(valid, kCandidateBlocks);
    }
    if (length <= kIndexMergeCache) {
        for (int i = thread; i < length; i += kIndexMergeThreads) { sm.keys[i] = keys[i]; }
        __syncthreads();
        keys = sm.keys;
    }
    const detail::CtaSelect select =
        detail::cta_select<kIndexMergeThreads>(keys, length, valid, need, sm.select);
    if (!of_blocks) {
        std::int32_t* topk = a.topk + static_cast<std::int64_t>(column) * kIndexTopK;
        const std::int32_t* rows =
            a.candidate_rows + static_cast<std::int64_t>(column) * a.slices * kIndexTopK;
        detail::cta_list_selected<kIndexMergeThreads>(
            keys, length, select, sm.select, [&](int out, int index) { topk[out] = rows[index]; });
        for (int i = need + thread; i < kIndexTopK; i += kIndexMergeThreads) { topk[i] = -1; }
    } else {
        std::int32_t* pool_out = a.pool_out + static_cast<std::int64_t>(column) * kCandidateBlocks;
        detail::cta_list_selected<kIndexMergeThreads>(
            keys, length, select, sm.select, [&](int out, int index) { pool_out[out] = index; });
        for (int i = need + thread; i < kCandidateBlocks; i += kIndexMergeThreads) {
            pool_out[i] = -1;
        }
    }
}

} // namespace ninfer::ops
