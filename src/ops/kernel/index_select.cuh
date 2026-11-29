#pragma once

// ninfer::ops - fused indexer scoring and top-k selection over compressed index keys
// (index_select, include/ninfer/ops/sparse_mqa.h).
//
// Mapping. Grid T * 8 CTAs of 256 threads; the 8 CTAs of column t form a thread block cluster.
// The column's ranked rows are grouped in units of 8 (unit u = rows [8 u, 8 u + 8) for the Full
// modes, the rows of pool block pool_in[u] for PoolMasked); CTA r owns units
// [U r / 8, U (r + 1) / 8) and processes them in tiles of 32 units (256 rows).
//
// Scores. The CTA first rotates and MXFP4-encodes the column's 32 query heads (warp w: heads
// 4 w .. 4 w + 3, the shared device encoder) into shared memory as twice-the-E2M1 int8 codes, and
// every lane keeps its m16n8k32 A fragments (two 16-head tiles x four 32-wide scale blocks) in
// registers. A warp scores one unit at a time: lane l loads the code word of row l / 4 holding
// dimensions 8 q .. 8 q + 7 (q = l % 4) of each block, so the k order inside a block is permuted
// identically for A and B (a dot product does not depend on it); one s8 MMA per (head tile,
// block) gives the exact block dot products, which combine with the two power-of-two scales in
// FP32; the ReLU, the head weights (times 2^-8: 1/sqrt(128 * 32) and the 1/4 of the doubled codes)
// and the 32-head sum (xor shuffles over lanes of equal q) follow. Lanes 0..3 hold the unit's 8
// scores (rows 2 q, 2 q + 1) as order-preserving keys; an invalid row has key 0, below every
// finite score.
//
// Score storage. When the CTA's slice fits (at most 16384 rows: every layer up to a 131072-token
// context), all keys and the unit maxima are computed once into shared memory; otherwise every
// pass recomputes each tile into a tile buffer (deterministically: same instructions, same
// order), so no score ever leaves the chip and no workspace exists at any context length.
//
// Selection. A cluster-wide four-pass 8-bit radix select (ops/common/radix_select.cuh) finds the
// key of the k-th row and how many tied rows to take; CTAs then exchange their counts of rows
// above the key and tied with it, and list rows in ascending order (a CTA-wide scan per tile).
// FullWithPool runs a second select over the unit maxima (the newest block pinned above every
// score) for the candidate pool. Columns with at most k rows (or blocks) list every valid one
// without scoring. The rows and blocks selects use separate cluster buffers; both are cleared
// before an initial cluster barrier that precedes every remote add.
//
// Shared memory (dynamic): row key cache [16384], unit key cache [2048], tile buffers [256] and
// [32], query codes [32][32] words, query scales [32][4], head weights [32], histogram [256], the
// two selects' cluster sums [2][2][256] and before-counts [2][2], warp totals [8], and the pass
// decision.

#include "ops/common/kv_row_codec.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/radix_select.cuh"
#include "ops/common/tail_rope.cuh"
#include "ops/kernel/sparse_mqa_state.cuh"

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kIndexCtas       = 8;
inline constexpr int kIndexThreads    = 256;
inline constexpr int kIndexWarps      = kIndexThreads / 32;
inline constexpr int kIndexTileUnits  = 32;
inline constexpr int kIndexTileRows   = 8 * kIndexTileUnits;
inline constexpr int kIndexCacheRows  = 16384;
inline constexpr int kIndexCacheUnits = kIndexCacheRows / 8;

struct IndexSelectSmem {
    std::uint32_t row_cache[kIndexCacheRows];
    std::uint32_t unit_cache[kIndexCacheUnits];
    std::uint32_t tile_rows[kIndexTileRows];
    std::uint32_t tile_units[kIndexTileUnits];
    std::uint32_t query_codes[kIndexHeads][kIndexKeyDim / 4];
    float query_scales[kIndexHeads][4];
    float head_weights[kIndexHeads];
    int histogram[detail::kRadixBins];
    int combined[2][2][detail::kRadixBins]; // [select][pass parity][bin]
    int before[2][2];                       // [select][above, ties]
    int warp_totals[kIndexWarps];
    std::uint32_t pass_prefix;
    int pass_remaining;
    int reduce;
};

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
};

inline constexpr std::uint32_t kPinnedKey = 0xFFFFFFFFU;

template <IndexSelectMode Mode>
__global__ void __launch_bounds__(kIndexThreads) index_select_kernel(IndexSelectArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<IndexSelectSmem*>(smem_raw);

    const int rank     = detail::cluster_cta_rank();
    const int thread   = static_cast<int>(threadIdx.x);
    const int lane_id  = thread % 32;
    const int warp     = thread / 32;
    const int quad     = lane_id % 4;
    const int g        = lane_id / 4;
    const int column   = static_cast<int>(blockIdx.x) / kIndexCtas;
    const int position = a.positions[column];
    const int lane     = a.lanes[column];
    const bool live    = position >= 0 && lane >= 0 && lane < a.table_lanes;
    const int visible  = live ? (position + 1) / a.ratio : 0;
    const std::int32_t* pool =
        Mode == IndexSelectMode::PoolMasked
            ? a.pool_in + static_cast<std::int64_t>(column) * kCandidateBlocks
            : nullptr;
    const int rows_per_page = kCompressedPageTokens / a.ratio;

    // Clear the cluster buffers of both selects; the barrier below orders every clear before any
    // remote add.
    for (int i = thread; i < 4 * detail::kRadixBins; i += kIndexThreads) {
        (&sm.combined[0][0][0])[i] = 0;
    }
    if (thread < 4) { (&sm.before[0][0])[thread] = 0; }
    if (thread == 0) { sm.reduce = 0; }
    // Every CTA's buffers are cleared before any CTA adds into them (and every CTA of the cluster
    // has started before its shared memory is accessed remotely).
    detail::cluster_sync();

    // Units and valid rows of the column.
    int units   = 0;
    int n_valid = 0;
    if constexpr (Mode == IndexSelectMode::PoolMasked) {
        int listed = 0;
        int rows   = 0;
        if (live) {
            for (int i = thread; i < kCandidateBlocks; i += kIndexThreads) {
                const int block = pool[i];
                if (block >= 0) {
                    ++listed;
                    rows += min(max(visible - 8 * block, 0), 8);
                }
            }
        }
        atomicAdd(&sm.reduce, listed + (rows << 12));
        __syncthreads();
        units   = sm.reduce & 0xFFF;
        n_valid = sm.reduce >> 12;
    } else {
        units   = (visible + 7) / 8;
        n_valid = visible;
    }
    const int k            = min(kIndexTopK, n_valid);
    const bool rank_rows   = n_valid > kIndexTopK;
    const int block_k      = min(kCandidateBlocks, units);
    const bool rank_blocks = Mode == IndexSelectMode::FullWithPool && units > kCandidateBlocks;
    const bool scored      = rank_rows || rank_blocks;
    const int unit_first   = units * rank / kIndexCtas;
    const int unit_last    = units * (rank + 1) / kIndexCtas;
    const int slice_units  = unit_last - unit_first;
    const int slice_rows   = 8 * slice_units;
    const bool cached      = slice_rows <= kIndexCacheRows;
    const int tiles        = (slice_units + kIndexTileUnits - 1) / kIndexTileUnits;

    // Query codes, scales and weights.
    if (scored) {
        for (int head = 4 * warp; head < 4 * warp + 4; ++head) {
            const float4 x = *reinterpret_cast<const float4*>(
                a.query + (static_cast<std::int64_t>(column) * kIndexHeads + head) * kIndexKeyDim +
                4 * lane_id);
            float v[4] = {x.x, x.y, x.z, x.w};
            rotate_lane_tail(v, 4 * lane_id, kIndexKeyDim - detail::kTailRopeDims, position,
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

    // Code-row and scale-row addresses of compressed row `row`, or false when unmapped.
    const auto row_address = [&](int row, const std::uint8_t** code_row,
                                 const std::uint8_t** scale_row) {
        if (row < 0 || row >= visible) { return false; }
        const int page =
            compressed_page(a.tables, a.logical_pages, a.physical_pages, lane, row, rows_per_page);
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
            return pool[unit];
        } else {
            return unit;
        }
    };

    // Keys of tile `tile` (rows and unit maxima) into row_out[256] and unit_out[32]. Every thread
    // must call it.
    const auto compute_tile = [&](int tile, std::uint32_t* row_out, std::uint32_t* unit_out) {
        // Warp w scores the tile's units w, w + 8, w + 16, w + 24. Every load of the four units
        // (their table entries, the lane's code word per block and its two scale rows) is issued
        // before any of them is consumed, so the warp waits on one dependent load chain per tile
        // instead of one per unit.
        constexpr int kUnits = kIndexTileUnits / kIndexWarps;
        int block[kUnits];
        bool exist[kUnits];
        std::uint32_t code_word[kUnits][4]  = {};
        std::uint32_t scale_word[kUnits][2] = {};
        bool valid[kUnits][2]               = {};
#pragma unroll
        for (int u = 0; u < kUnits; ++u) {
            const int unit = unit_first + kIndexTileUnits * tile + warp + kIndexWarps * u;
            exist[u]       = unit < unit_last;
            block[u]       = exist[u] ? unit_block(unit) : -1;
        }
        if (scored) {
#pragma unroll
            for (int u = 0; u < kUnits; ++u) {
                const std::uint8_t* code_row  = nullptr;
                const std::uint8_t* scale_row = nullptr;
                if (block[u] >= 0 && row_address(8 * block[u] + g, &code_row, &scale_row)) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        code_word[u][b] =
                            *reinterpret_cast<const std::uint32_t*>(code_row + 16 * b + 4 * quad);
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (block[u] >= 0 &&
                        row_address(8 * block[u] + 2 * quad + j, &code_row, &scale_row)) {
                        valid[u][j]      = true;
                        scale_word[u][j] = *reinterpret_cast<const std::uint32_t*>(scale_row);
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kUnits; ++u) {
            const int local       = warp + kIndexWarps * u;
            std::uint32_t keys[2] = {0U, 0U};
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
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int row = 8 * block[u] + 2 * quad + j;
                    keys[j]       = block[u] >= 0 && row < visible ? 1U : 0U;
                }
            }
            if (lane_id < 4) {
                row_out[8 * local + 2 * quad]     = keys[0];
                row_out[8 * local + 2 * quad + 1] = keys[1];
            }
            std::uint32_t unit_key = max(keys[0], keys[1]);
            unit_key               = max(unit_key, __shfl_xor_sync(kFullWarpMask, unit_key, 1));
            unit_key               = max(unit_key, __shfl_xor_sync(kFullWarpMask, unit_key, 2));
            if (exist[u] && block[u] == (visible - 1) / 8) { unit_key = kPinnedKey; }
            if (lane_id == 0) { unit_out[local] = exist[u] ? unit_key : 0U; }
        }
    };

    if (cached) {
        for (int tile = 0; tile < tiles; ++tile) {
            compute_tile(tile, sm.row_cache + kIndexTileRows * tile,
                         sm.unit_cache + kIndexTileUnits * tile);
        }
        __syncthreads();
    }

    // Calls consume(keys, count, base) for every tile of rows (Units = false) or unit maxima
    // (Units = true) of the slice; every thread must call it.
    const auto for_tiles = [&](bool of_units, const auto& consume) {
        for (int tile = 0; tile < tiles; ++tile) {
            const std::uint32_t* keys = nullptr;
            if (cached) {
                keys = of_units ? sm.unit_cache + kIndexTileUnits * tile
                                : sm.row_cache + kIndexTileRows * tile;
            } else {
                compute_tile(tile, sm.tile_rows, sm.tile_units);
                __syncthreads();
                keys = of_units ? sm.tile_units : sm.tile_rows;
            }
            const int width = of_units ? kIndexTileUnits : kIndexTileRows;
            const int total = of_units ? slice_units : slice_rows;
            consume(keys, min(width, total - width * tile), width * tile);
            if (!cached) { __syncthreads(); }
        }
    };

    // Radix select of the `need`-th largest key: returns the key and the number of tied keys to
    // take through *prefix_out / *remaining_out. Without ranking every valid key (> 0) is taken.
    const auto select = [&](int which, bool of_units, bool ranked, int need,
                            std::uint32_t* prefix_out, int* remaining_out) {
        std::uint32_t prefix  = 0;
        std::uint32_t decided = 0;
        int remaining         = need;
        if (!ranked) {
            *prefix_out    = 0;
            *remaining_out = 0;
            return;
        }
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (thread < detail::kRadixBins) { sm.histogram[thread] = 0; }
            __syncthreads();
            for_tiles(of_units, [&](const std::uint32_t* keys, int count, int) {
                const bool in_range     = thread < count;
                const std::uint32_t key = in_range ? keys[thread] : 0U;
                const bool counted      = in_range && key != 0U && (key & decided) == prefix;
                const unsigned active   = __ballot_sync(kFullWarpMask, counted);
                if (counted) {
                    detail::histogram_add(sm.histogram, (key >> shift) & 0xFFU, active, lane_id);
                }
            });
            __syncthreads();
            int* sums = sm.combined[which][pass % 2];
            for (int i = thread; i < kIndexCtas * detail::kRadixBins; i += kIndexThreads) {
                const int bin = i % detail::kRadixBins;
                if (sm.histogram[bin] != 0) {
                    detail::cluster_shared_add(&sums[bin], i / detail::kRadixBins,
                                               sm.histogram[bin]);
                }
            }
            detail::cluster_sync();
            if (warp == 0) {
                // The decision always exists when the column's valid rows cover `need`; the
                // defaults keep an unmapped-row column (unspecified result) well defined.
                if (lane_id == 0) {
                    sm.pass_prefix    = prefix;
                    sm.pass_remaining = remaining;
                }
                __syncwarp();
                detail::radix_digit_decision(sums, prefix, shift, remaining, lane_id,
                                             &sm.pass_prefix, &sm.pass_remaining);
            }
            __syncthreads();
            prefix    = sm.pass_prefix;
            remaining = sm.pass_remaining;
            decided |= 0xFFU << shift;
            // Cleared for pass + 2: every CTA adds into it only after the next pass's cluster
            // barrier, which this CTA reaches after clearing.
            if (thread < detail::kRadixBins) { sums[thread] = 0; }
        }
        *prefix_out    = prefix;
        *remaining_out = remaining;
    };

    // Lists the selected keys in ascending order: a key above `prefix` always, a key equal to it
    // while fewer than `remaining` earlier ties were taken. write(position, slice_index).
    const auto emit = [&](int which, bool of_units, std::uint32_t prefix, int remaining,
                          const auto& write) {
        int above_count = 0;
        int tie_count   = 0;
        for_tiles(of_units, [&](const std::uint32_t* keys, int count, int) {
            for (int i = thread; i < count; i += kIndexThreads) {
                above_count += keys[i] > prefix ? 1 : 0;
                tie_count += keys[i] == prefix && prefix != 0U ? 1 : 0;
            }
        });
        int above_total = 0;
        int tie_total   = 0;
        (void)detail::block_exclusive_scan<kIndexThreads>(above_count, sm.warp_totals,
                                                          &above_total);
        (void)detail::block_exclusive_scan<kIndexThreads>(tie_count, sm.warp_totals, &tie_total);
        if (thread > rank && thread < kIndexCtas) {
            detail::cluster_shared_add(&sm.before[which][0], thread, above_total);
            detail::cluster_shared_add(&sm.before[which][1], thread, tie_total);
        }
        detail::cluster_sync();
        int above_rank = sm.before[which][0];
        int tie_rank   = sm.before[which][1];
        for_tiles(of_units, [&](const std::uint32_t* keys, int count, int base) {
            const bool in_range     = thread < count;
            const std::uint32_t key = in_range ? keys[thread] : 0U;
            const bool above        = in_range && key > prefix;
            const bool tie          = in_range && prefix != 0U && key == prefix;
            int tile_total          = 0;
            const int before        = detail::block_exclusive_scan<kIndexThreads>(
                (above ? 1 : 0) + (tie ? 1 << 16 : 0), sm.warp_totals, &tile_total);
            const int above_before = above_rank + (before & 0xFFFF);
            const int tie_before   = tie_rank + (before >> 16);
            if (above) {
                write(above_before + min(tie_before, remaining), base + thread);
            } else if (tie && tie_before < remaining) {
                write(above_before + tie_before, base + thread);
            }
            above_rank += tile_total & 0xFFFF;
            tie_rank += tile_total >> 16;
        });
    };

    std::int32_t* topk   = a.topk + static_cast<std::int64_t>(column) * kIndexTopK;
    std::uint32_t prefix = 0;
    int remaining        = 0;
    select(0, false, rank_rows, k, &prefix, &remaining);
    emit(0, false, prefix, remaining, [&](int out, int index) {
        const int unit = unit_first + index / 8;
        topk[out]      = 8 * unit_block(unit) + index % 8;
    });
    if (rank == 0) {
        for (int i = k + thread; i < kIndexTopK; i += kIndexThreads) { topk[i] = -1; }
    }
    if constexpr (Mode == IndexSelectMode::FullWithPool) {
        std::int32_t* pool_out = a.pool_out + static_cast<std::int64_t>(column) * kCandidateBlocks;
        select(1, true, rank_blocks, block_k, &prefix, &remaining);
        emit(1, true, prefix, remaining,
             [&](int out, int index) { pool_out[out] = unit_first + index; });
        if (rank == 0) {
            for (int i = block_k + thread; i < kCandidateBlocks; i += kIndexThreads) {
                pool_out[i] = -1;
            }
        }
    }
}

} // namespace ninfer::ops
