#pragma once

// Shared by: src/ops/launcher/qsa.cu (qsa_index_select), src/ops/launcher/dsa.cu
// (dsa_index_select).
// The exact top-`budget` selection of one query's FP32 score row: each score ranks an item of
// ItemTokens consecutive logical slots (QSA: a sealed block of four, DSA: one token), and the
// selected items' slots are listed in ascending item order, followed by the incomplete tail of
// the visible prefix. Exact score ties go to the lower item index. The listing is a set ordered
// for locality: attention over it does not depend on the order.

#include "ops/common/warp.cuh"

#include <cstdint>

namespace ninfer::ops::detail::sparse_topk {

inline constexpr int kSelectThreads = 1024;
inline constexpr int kSelectWarps   = kSelectThreads / kWarpSize;
inline constexpr int kSelectTile    = 8 * kSelectThreads; // listing tile: eight items per thread
inline constexpr int kRadixBins     = 256;
// Chunks of few queries whose rows exceed one listing tile are selected by a cluster of
// kSelectClusterCtas CTAs per query; larger chunks fill the GPU with one CTA per query, and a short
// row is cheaper on one CTA than across a cluster. kSelectClusterQueries is the largest such chunk
// of qsa.cu; dsa.cu has its own rule.
inline constexpr int kSelectClusterCtas    = 8;
inline constexpr int kSelectClusterQueries = 16;
static_assert(kSelectWarps == kWarpSize && kRadixBins == 8 * kWarpSize);
// Packed 16-bit tile counts: a tile holds fewer than 2^16 items.
static_assert(kSelectTile < (1 << 16));

// Unsigned comparison of the keys orders finite FP32 scores like FP32 comparison.
__device__ __forceinline__ std::uint32_t score_key(float score) {
    const std::uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
}

// Inclusive warp prefix sum.
__device__ __forceinline__ int warp_inclusive_scan(int value, int lane) {
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        const int other = __shfl_up_sync(kFullWarpMask, value, offset);
        if (lane >= offset) { value += other; }
    }
    return value;
}

// Exclusive prefix sum of `value` over the 1024-thread CTA in thread order; *total receives the
// CTA sum. warp_totals is shared [32]. Every thread must call it. Three barriers: the warp totals
// are published, scanned by warp 0, and kept intact until every thread has read them.
__device__ __forceinline__ int block_exclusive_scan(int value, int* warp_totals, int* total) {
    const int lane      = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp      = static_cast<int>(threadIdx.x) / kWarpSize;
    const int inclusive = warp_inclusive_scan(value, lane);
    if (lane == kWarpSize - 1) { warp_totals[warp] = inclusive; }
    __syncthreads();
    if (warp == 0) { warp_totals[lane] = warp_inclusive_scan(warp_totals[lane], lane); }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_totals[warp - 1];
    *total           = warp_totals[kSelectWarps - 1];
    __syncthreads();
    return before + inclusive - value;
}

// Thread block cluster primitives (PTX ISA 7.8, sm_90+).
__device__ __forceinline__ int cluster_cta_rank() {
    std::uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    return static_cast<int>(rank);
}

// Cluster-wide barrier: release orders this thread's shared-memory writes before every other
// CTA's acquire, so distributed shared-memory reads after it observe them.
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n"
                 "barrier.cluster.wait.acquire.aligned;\n" ::
                     : "memory");
}

// Adds `value` to the int at `local` (an address in this CTA's shared memory) in the shared memory
// of cluster CTA `rank`. The add is a fire-and-forget reduction; cluster_sync's release/acquire
// makes it visible to the target CTA.
__device__ __forceinline__ void cluster_shared_add(int* local, int rank, int value) {
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(local));
    std::uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(address), "r"(rank));
    asm volatile("red.relaxed.cluster.shared::cluster.add.s32 [%0], %1;\n" ::"r"(remote), "r"(value)
                 : "memory");
}

// Lists the visible prefix [0, visible) into the output column (count = visible) or, with
// visible = 0, an empty column; CTA `rank` of a cluster of `ctas` writes the 1024-entry stripes
// rank, rank + ctas, ... so the cluster shares the column.
__device__ __forceinline__ void list_prefix(std::int32_t* output, std::int32_t* count, int visible,
                                            int selected_slots, int rank, int ctas) {
    for (int i = rank * kSelectThreads + static_cast<int>(threadIdx.x); i < selected_slots;
         i += ctas * kSelectThreads) {
        output[i] = i < visible ? i : -1;
    }
    if (rank == 0 && threadIdx.x == 0) { *count = visible; }
}

// Adds one to histogram[digit] for every calling lane, one shared atomic per distinct digit of
// the warp (scores of nearby magnitude share their leading digits, so lanes collide heavily).
__device__ __forceinline__ void histogram_add(int* histogram, unsigned digit, unsigned active,
                                              int lane) {
    const unsigned peers = __match_any_sync(active, digit);
    if (lane == __ffs(peers) - 1) { atomicAdd(&histogram[digit], __popc(peers)); }
}

// A selection chunk: rows [row_begin, row_begin + row_count) and their columns
// [column_begin, column_begin + column_count), with row_count == 1 or whole rows. Chunk-local query
// i is row row_begin + i / column_count, column column_begin + i % column_count, and owns row i of
// the scores workspace. Score groups and tiles never span two rows, so they share one lane.
struct SelectChunk {
    int row_begin;
    int row_count;
    int column_begin;
    int column_count;
};

// The packed column of chunk-local query `local` in a call of `width` columns per row.
__device__ __forceinline__ int chunk_token(int width, const SelectChunk& chunk, int local) {
    const int row = local / chunk.column_count;
    return (chunk.row_begin + row) * width + chunk.column_begin + local - row * chunk.column_count;
}

// The selection chunks of a call of `rows` rows of `width` columns: runs of whole rows while a
// row fits the score workspace (at most `chunk_queries` queries per chunk), otherwise column
// ranges of one row whose starts are multiples of `quantum` (the scoring kernel's column group)
// once chunk_queries reaches it. Either way a row's columns keep the score-group positions of a
// single-row call, so a query's scores do not depend on the other rows.
template <class Visit>
void for_each_select_chunk(std::int32_t width, std::int32_t rows, std::int32_t chunk_queries,
                           std::int32_t quantum, Visit&& visit) {
    if (width <= chunk_queries) {
        const std::int32_t rows_per_chunk = chunk_queries / width;
        for (std::int32_t row = 0; row < rows; row += rows_per_chunk) {
            visit(SelectChunk{row, rows_per_chunk < rows - row ? rows_per_chunk : rows - row, 0,
                              width});
        }
        return;
    }
    const std::int32_t segment =
        chunk_queries >= quantum ? chunk_queries / quantum * quantum : chunk_queries;
    for (std::int32_t row = 0; row < rows; ++row) {
        for (std::int32_t column = 0; column < width; column += segment) {
            visit(SelectChunk{row, 1, column, segment < width - column ? segment : width - column});
        }
    }
}

// The score at `key`: score_key's inverse.
__device__ __forceinline__ float score_at(std::uint32_t key) {
    return __uint_as_float((key & 0x80000000U) != 0 ? key & 0x7FFFFFFFU : ~key);
}

// How far a search for the key T of the budget-th best item has come: T's leading digits, the mask
// of the decided bits, and the rank of T among the items that share them.
struct Threshold {
    std::uint32_t prefix  = 0;
    std::uint32_t decided = 0;
    int remaining         = 0;
};

// Passes [first_pass, last_pass) of a four-pass most-significant-digit radix select over the
// orderable score keys of one query's row, by the CTAs of a cluster of Ctas (1: a single CTA),
// block kSelectThreads, each CTA with its own items [first, last). `threshold` holds the outcome
// of the passes before first_pass (a budget and nothing decided before pass 0) and receives that
// of the last. Each pass histograms the 8-bit digit of the keys matching the decided prefix
// (shared histogram [256], warp-aggregated shared atomics); in a cluster every CTA adds its
// nonzero bins into every CTA's `combined` sums (distributed shared-memory reductions, two buffers
// alternating per pass, a buffer that a later pass reuses being cleared after its pass's decision
// and before the next cluster barrier), so no CTA waits on a remote load. Warp 0 scans the sums
// from the highest digit (lane l owns digits 255-8l .. 248-8l) and publishes the next prefix and
// remaining rank to its CTA. The search is over the keys minus `origin`, modulo 2^32, as
// `threshold` then is too. Every CTA of the cluster must call it with the same passes, threshold
// and origin. Cluster barriers: one after the initial clear and one per pass.
template <int Ctas>
__device__ __forceinline__ void narrow_threshold(const float* __restrict__ row, int first, int last,
                                                 int first_pass, int last_pass,
                                                 Threshold& threshold, std::uint32_t origin = 0U) {
    __shared__ int histogram[kRadixBins];   // this CTA's digit counts of the current pass
    __shared__ int combined[2][kRadixBins]; // the cluster's digit counts, alternating per pass
    __shared__ std::uint32_t pass_prefix;
    __shared__ int pass_remaining;
    const int thread      = static_cast<int>(threadIdx.x);
    const int lane        = thread % kWarpSize;
    const int warp        = thread / kWarpSize;
    std::uint32_t prefix  = threshold.prefix;
    std::uint32_t decided = threshold.decided;
    int remaining         = threshold.remaining;
    if constexpr (Ctas > 1) {
        // Every CTA's sums are cleared before any CTA adds into them.
        for (int i = thread; i < 2 * kRadixBins; i += kSelectThreads) { (&combined[0][0])[i] = 0; }
        cluster_sync();
    }
    for (int pass = first_pass; pass < last_pass; ++pass) {
        const int shift = 24 - 8 * pass;
        if (thread < kRadixBins) { histogram[thread] = 0; }
        __syncthreads();
        for (int base = first; base < last; base += kSelectThreads) {
            const int item          = base + thread;
            const std::uint32_t key = item < last ? score_key(row[item]) - origin : 0U;
            const bool counted      = item < last && (key & decided) == prefix;
            const unsigned active   = __ballot_sync(kFullWarpMask, counted);
            if (counted) { histogram_add(histogram, (key >> shift) & 0xFFU, active, lane); }
        }
        __syncthreads();
        const int* totals = histogram;
        if constexpr (Ctas > 1) {
            int* sums = combined[pass % 2];
            for (int i = thread; i < Ctas * kRadixBins; i += kSelectThreads) {
                const int bin = i % kRadixBins;
                if (histogram[bin] != 0) {
                    cluster_shared_add(&sums[bin], i / kRadixBins, histogram[bin]);
                }
            }
            cluster_sync();
            totals = sums;
        }
        if (warp == 0) {
            int counts[8];
            int lane_total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                counts[j] = totals[kRadixBins - 1 - 8 * lane - j];
                lane_total += counts[j];
            }
            const int through = warp_inclusive_scan(lane_total, lane);
            int above         = through - lane_total;
            if (above < remaining && remaining <= through) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (above + counts[j] >= remaining) {
                        const auto digit =
                            static_cast<std::uint32_t>(kRadixBins - 1 - 8 * lane - j);
                        pass_prefix    = prefix | (digit << shift);
                        pass_remaining = remaining - above;
                        break;
                    }
                    above += counts[j];
                }
            }
        }
        __syncthreads();
        prefix    = pass_prefix;
        remaining = pass_remaining;
        decided |= 0xFFU << shift;
        if constexpr (Ctas > 1) {
            // Cleared for pass + 2: every CTA adds into it only after the next pass's cluster
            // barrier, which this CTA reaches after clearing. The next call clears both itself.
            if (pass + 2 < last_pass && thread < kRadixBins) { combined[pass % 2][thread] = 0; }
        }
    }
    threshold = {prefix, decided, remaining};
}

// One query's selection by the CTAs of a cluster of Ctas (1: a single CTA), block kSelectThreads,
// CTA r (rank) owning items [items*r/Ctas, items*(r+1)/Ctas) of `row`, the query's FP32 scores
// of its `items` complete items, items > budget. `visible` slots (visible >= ItemTokens * items)
// are the query's causal prefix; slots [ItemTokens * items, visible) are its incomplete tail.
// Writes output[0, selected_slots) (the ItemTokens * budget slots of the selected items, then the
// tail, then -1) and *count. `threshold` is what the first first_pass passes of narrow_threshold
// over this row leave: {0, 0, budget} for first_pass 0. Every CTA of the cluster must call it, with
// the same arguments but rank. Steps:
//  1. narrow_threshold finds the key T of the budget-th best item and how many items with key T to
//     take (remaining).
//  2. Each CTA counts its items with key > T (above) and key == T (ties) and adds both into the
//     `before` counts of every higher-ranked CTA; after a cluster barrier every CTA knows the
//     items of each kind before its range. No remote access follows, so CTAs may exit freely.
//  3. Tiles of 8192 items, eight consecutive per thread: one CTA-wide exclusive scan of the packed
//     per-thread counts (ties << 16 | above; a tile holds at most 8192 of each) gives every item
//     its global count of earlier above items A and ties G; an above item lands at entry
//     A + min(G, remaining) and a tie with G < remaining at A + G.
// Cluster barriers: narrow_threshold's, the first of which covers the clear of `before`, and one
// after the range counts. CTA 0 lists the tail and the count. Each CTA reads its range of the row
// (L2-resident) once per radix pass, for the count and for the listing.
template <int Ctas, int ItemTokens>
__device__ __forceinline__ void
select_top_items(const float* __restrict__ row, int items, int budget, int visible,
                 int selected_slots, int rank, std::int32_t* __restrict__ output,
                 std::int32_t* __restrict__ count, int first_pass, Threshold threshold) {
    __shared__ int before[2]; // above items and ties of lower-ranked CTAs
    __shared__ int warp_totals[kSelectWarps];
    const int thread = static_cast<int>(threadIdx.x);
    const int first  = items * rank / Ctas;
    const int last   = items * (rank + 1) / Ctas;
    if constexpr (Ctas > 1) {
        if (thread < 2) { before[thread] = 0; }
    }
    narrow_threshold<Ctas>(row, first, last, first_pass, 4, threshold);
    const std::uint32_t prefix = threshold.prefix;
    const int remaining        = threshold.remaining;

    // Items above the threshold key and ties in this CTA's range, added into every higher-ranked
    // CTA's `before` counts.
    int above_count = 0;
    int tie_count   = 0;
    for (int item = first + thread; item < last; item += kSelectThreads) {
        const std::uint32_t key = score_key(row[item]);
        above_count += key > prefix ? 1 : 0;
        tie_count += key == prefix ? 1 : 0;
    }
    // Separate sums: a range may hold every one of its items as a tie (fewer than `budget` items
    // are above).
    int above_total = 0;
    int tie_total   = 0;
    (void)block_exclusive_scan(above_count, warp_totals, &above_total);
    (void)block_exclusive_scan(tie_count, warp_totals, &tie_total);
    int above_before = 0;
    int ties_before  = 0;
    if constexpr (Ctas > 1) {
        if (thread > rank && thread < Ctas) {
            cluster_shared_add(&before[0], thread, above_total);
            cluster_shared_add(&before[1], thread, tie_total);
        }
        cluster_sync();
        above_before = before[0];
        ties_before  = before[1];
    }

    constexpr int kItems = kSelectTile / kSelectThreads;
    for (int tile = first; tile < last; tile += kSelectTile) {
        const int base = tile + kItems * thread;
        std::uint32_t keys[kItems];
        int packed = 0;
#pragma unroll
        for (int j = 0; j < kItems; ++j) {
            keys[j] = base + j < last ? score_key(row[base + j]) : 0U;
            packed += base + j < last && keys[j] > prefix ? 1 : 0;
            packed += base + j < last && keys[j] == prefix ? 1 << 16 : 0;
        }
        int tile_total   = 0;
        const int before = block_exclusive_scan(packed, warp_totals, &tile_total);
        int above_rank   = above_before + (before & 0xFFFF);
        int tie_rank     = ties_before + (before >> 16);
#pragma unroll
        for (int j = 0; j < kItems; ++j) {
            if (base + j >= last) { continue; }
            int position = -1;
            if (keys[j] > prefix) {
                position = above_rank + min(tie_rank, remaining);
                ++above_rank;
            } else if (keys[j] == prefix) {
                position = tie_rank < remaining ? above_rank + tie_rank : -1;
                ++tie_rank;
            }
            if (position >= 0) {
#pragma unroll
                for (int token_in_item = 0; token_in_item < ItemTokens; ++token_in_item) {
                    output[ItemTokens * position + token_in_item] =
                        ItemTokens * (base + j) + token_in_item;
                }
            }
        }
        above_before += tile_total & 0xFFFF;
        ties_before += tile_total >> 16;
    }

    if (rank == 0) {
        const int listed     = ItemTokens * budget;
        const int tail_begin = ItemTokens * items;
        for (int i = listed + thread; i < selected_slots; i += kSelectThreads) {
            const int id = tail_begin + i - listed;
            output[i]    = id < visible ? id : -1;
        }
        if (thread == 0) { *count = listed + visible - tail_begin; }
    }
}

} // namespace ninfer::ops::detail::sparse_topk
