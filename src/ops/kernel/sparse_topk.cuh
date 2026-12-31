#pragma once

// Shared by: src/ops/launcher/qsa.cu (qsa_index_select), src/ops/launcher/dsa.cu
// (dsa_index_select).
// The exact top-`budget` selection of one query's FP32 score row: each score ranks an item of
// ItemTokens consecutive logical slots (QSA: a sealed block of four, DSA: one token), and the
// selected items' slots are listed in ascending item order, followed by the incomplete tail of
// the visible prefix. Exact score ties go to the lower item index. The listing is a set ordered
// for locality: attention over it does not depend on the order.

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cstdint>

namespace ninfer::ops::detail::sparse_topk {

inline constexpr int kSelectThreads = 1024;
inline constexpr int kSelectWarps   = kSelectThreads / kWarpSize;
inline constexpr int kSelectRounds  = 8;                              // coalesced reads per tile
inline constexpr int kSelectTile    = kSelectRounds * kSelectThreads; // items listed per scan
inline constexpr int kRadixBins     = 256;
// Items one CTA holds in shared memory: the sample, then the candidates.
inline constexpr int kSelectHeld = 6144;
// Largest thread block cluster one query is split over, and the CTAs a launch aims for: a selection
// CTA fills an SM of the 170-SM RTX 5090.
inline constexpr int kSelectMaxCtas    = 8;
inline constexpr int kSelectTargetCtas = 170;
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

// Exclusive prefix sum of a per-warp count over the 32 warps of the CTA; *total receives the CTA
// sum. `count` is uniform within a warp and warp_totals is shared [32]. Every thread must call it.
// Three barriers: the counts are published, scanned by warp 0, and kept intact until every thread
// has read them.
__device__ __forceinline__ int warp_exclusive_scan(int count, int* warp_totals, int* total) {
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    if (lane == 0) { warp_totals[warp] = count; }
    __syncthreads();
    if (warp == 0) { warp_totals[lane] = warp_inclusive_scan(warp_totals[lane], lane); }
    __syncthreads();
    const int before = warp_totals[warp] - count;
    *total           = warp_totals[kSelectWarps - 1];
    __syncthreads();
    return before;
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
// ranges of one row whose starts are multiples of `quantum` (the columns of one scoring tile) once
// chunk_queries reaches it. Either way a row's columns keep the tile positions of a single-row
// call, so a query's scores do not depend on the other rows.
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

// CTAs per query (a power of two) of a launch selecting `queries` rows of `items` items: enough for
// each CTA to hold its whole range, which needs no sample, as far as the launch stays within
// kSelectTargetCtas.
[[nodiscard]] constexpr int select_ctas(int queries, int items) {
    int ctas = 1;
    while (ctas < kSelectMaxCtas && 2 * ctas * queries <= kSelectTargetCtas &&
           items > ctas * kSelectHeld) {
        ctas *= 2;
    }
    return ctas;
}

// Launches `kernel`, a selection kernel instantiated for clusters of `ctas` CTAs, over `queries`
// queries: grid (queries * ctas), block kSelectThreads.
template <class... Parameters, class... Arguments>
void launch_select_kernel(void (*kernel)(Parameters...), int queries, int ctas, cudaStream_t stream,
                          Arguments... arguments) {
    cudaLaunchConfig_t config{};
    config.gridDim  = dim3(static_cast<unsigned>(queries * ctas));
    config.blockDim = dim3(kSelectThreads);
    config.stream   = stream;
    cudaLaunchAttribute cluster{};
    cluster.id               = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = static_cast<unsigned>(ctas);
    cluster.val.clusterDim.y = 1;
    cluster.val.clusterDim.z = 1;
    config.attrs             = &cluster;
    config.numAttrs          = ctas > 1 ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, arguments...));
}

// Shared memory of one selection CTA (about 51 KiB).
struct SelectShared {
    std::uint32_t keys[kSelectHeld]; // the sample's keys, then the candidates' keys
    int items[kSelectHeld];          // the candidates' items, ascending
    int histogram[kRadixBins];       // this CTA's digit counts of the current radix pass
    int combined[2][kRadixBins];     // the cluster's digit counts, alternating per pass
    int tally[2];                    // the cluster's candidates, and its CTAs that ran out of room
    int before[2];                   // above items and ties of lower-ranked CTAs
    int warp_totals[kSelectWarps];
    std::uint32_t prefix;
    int remaining;
};

// The CTA's items first .. first + count - 1 of a score row, or its candidates in shared memory.
struct RowItems {
    const float* row;
    int first;

    __device__ std::uint32_t key(int i) const { return score_key(row[first + i]); }

    __device__ int item(int i) const { return first + i; }
};

struct HeldItems {
    const SelectShared& shared;

    __device__ std::uint32_t key(int i) const { return shared.keys[i]; }

    __device__ int item(int i) const { return shared.items[i]; }
};

struct RadixThreshold {
    std::uint32_t key; // the budget-th largest key
    int ties;          // how many items with that key are among the budget largest
};

// The budget-th largest key among the cluster's items, this CTA contributing source items
// [0, count); the cluster holds at least `budget`, 1 <= budget. A four-pass most-significant-digit
// radix select: each pass histograms the 8-bit digit of the keys matching the decided prefix
// (warp-aggregated shared atomics); in a cluster every CTA adds its nonzero bins into every CTA's
// `combined` sums (distributed shared-memory reductions), so no CTA waits on a remote load. Warp 0
// scans the sums from the highest digit (lane l owns digits 255-8l .. 248-8l) and publishes the
// next prefix and remaining rank to its CTA. Both `combined` buffers are zero on entry and on
// return: each is cleared after its pass's decision, and the next CTA to add into it does so only
// after a later cluster barrier. One cluster barrier per pass.
template <int Ctas, class Source>
__device__ __forceinline__ RadixThreshold radix_threshold(SelectShared& shared,
                                                          const Source& source, int count,
                                                          int budget) {
    const int thread      = static_cast<int>(threadIdx.x);
    const int lane        = thread % kWarpSize;
    const int warp        = thread / kWarpSize;
    std::uint32_t prefix  = 0;
    std::uint32_t decided = 0;
    int remaining         = budget;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (thread < kRadixBins) { shared.histogram[thread] = 0; }
        __syncthreads();
        for (int base = 0; base < count; base += kSelectThreads) {
            const int i             = base + thread;
            const std::uint32_t key = i < count ? source.key(i) : 0U;
            const bool counted      = i < count && (key & decided) == prefix;
            const unsigned active   = __ballot_sync(kFullWarpMask, counted);
            if (counted) { histogram_add(shared.histogram, (key >> shift) & 0xFFU, active, lane); }
        }
        __syncthreads();
        const int* totals = shared.histogram;
        if constexpr (Ctas > 1) {
            int* sums = shared.combined[pass % 2];
            for (int i = thread; i < Ctas * kRadixBins; i += kSelectThreads) {
                const int bin = i % kRadixBins;
                if (shared.histogram[bin] != 0) {
                    cluster_shared_add(&sums[bin], i / kRadixBins, shared.histogram[bin]);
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
                        shared.prefix    = prefix | (digit << shift);
                        shared.remaining = remaining - above;
                        break;
                    }
                    above += counts[j];
                }
            }
        }
        __syncthreads();
        prefix    = shared.prefix;
        remaining = shared.remaining;
        decided |= 0xFFU << shift;
        if constexpr (Ctas > 1) {
            if (thread < kRadixBins) { shared.combined[pass % 2][thread] = 0; }
        }
    }
    return {prefix, remaining};
}

// A key that about `budget` of the cluster's items reach, estimated from every stride-th item of
// the row, or 0 (which every key reaches) when each CTA can hold its whole range. The rank taken
// in the sample exceeds the expected count of selected items by 3.5 standard deviations of a random
// sample, so too few candidates are rare; the caller checks.
template <int Ctas>
__device__ __forceinline__ std::uint32_t candidate_floor(SelectShared& shared, const float* row,
                                                         int items, int budget, int first,
                                                         int last) {
    const int range = (items + Ctas - 1) / Ctas; // the largest range of any CTA
    if (range <= kSelectHeld) { return 0U; }
    const int stride = (range + kSelectHeld - 1) / kSelectHeld;
    const int count  = (last - first + stride - 1) / stride;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += kSelectThreads) {
        shared.keys[i] = score_key(row[first + i * stride]);
    }
    __syncthreads();
    const float expected = static_cast<float>(budget) / static_cast<float>(stride);
    const int rank       = static_cast<int>(expected + 3.5F * sqrtf(expected)) + 1;
    // The cluster samples at least items / stride items, of which budget / stride are expected
    // above the threshold.
    return radix_threshold<Ctas>(shared, HeldItems{shared}, count, min(rank, items / stride)).key;
}

// Visits, in ascending order, this CTA's source items [0, count) that lie above the threshold key
// or are among its first `ties` ties: calls visit(position, i, key) for source item i, where an
// item with A earlier above items and G earlier ties lands at position A + min(G, ties). `above`
// and `tied` carry the number of items of each kind before the range in and past it out. Tiles of
// kSelectTile items: warp w reads items [256 w, 256 w + 256) of the tile in eight coalesced rows of
// 32, whose ballots give every lane its rank within the warp, and one scan per tile of the packed
// counts (ties << 16 | above) gives the warps' offsets.
template <class Source, class Visit>
__device__ __forceinline__ void visit_top_items(int* warp_totals, const Source& source, int count,
                                                const RadixThreshold& threshold, int& above,
                                                int& tied, Visit&& visit) {
    const int lane       = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    const unsigned lower = (1U << lane) - 1U;
    for (int tile = 0; tile < count; tile += kSelectTile) {
        const int base = tile + kSelectRounds * kWarpSize * warp + lane;
        std::uint32_t keys[kSelectRounds];
        unsigned above_lanes[kSelectRounds];
        unsigned tied_lanes[kSelectRounds];
        int packed = 0;
#pragma unroll
        for (int j = 0; j < kSelectRounds; ++j) {
            const int i    = base + kWarpSize * j;
            keys[j]        = i < count ? source.key(i) : 0U;
            above_lanes[j] = __ballot_sync(kFullWarpMask, i < count && keys[j] > threshold.key);
            tied_lanes[j]  = __ballot_sync(kFullWarpMask, i < count && keys[j] == threshold.key);
            packed += __popc(above_lanes[j]) + (__popc(tied_lanes[j]) << 16);
        }
        int total        = 0;
        const int before = warp_exclusive_scan(packed, warp_totals, &total);
        int above_rank   = above + (before & 0xFFFF);
        int tied_rank    = tied + (before >> 16);
#pragma unroll
        for (int j = 0; j < kSelectRounds; ++j) {
            const int a        = above_rank + __popc(above_lanes[j] & lower);
            const int g        = tied_rank + __popc(tied_lanes[j] & lower);
            const bool is_tied = ((tied_lanes[j] >> lane) & 1U) != 0U;
            if (((above_lanes[j] >> lane) & 1U) != 0U || (is_tied && g < threshold.ties)) {
                visit(a + min(g, threshold.ties), base + kWarpSize * j, keys[j]);
            }
            above_rank += __popc(above_lanes[j]);
            tied_rank += __popc(tied_lanes[j]);
        }
        above += total & 0xFFFF;
        tied += total >> 16;
    }
}

// Collects this CTA's candidates, in ascending order, into shared.keys and shared.items: its items
// of the row above the floor and the first `budget` at it, the only ones there that can be
// selected, since a tie goes to the lower item. That bounds the candidates when a large part of the
// row ties at the floor, as the zeros of a rectified score do. Returns how many there are, of which
// only the first kSelectHeld are stored.
__device__ __forceinline__ int collect_candidates(SelectShared& shared, const RowItems& source,
                                                  int count, std::uint32_t floor, int budget) {
    int above = 0;
    int tied  = 0;
    visit_top_items(shared.warp_totals, source, count, RadixThreshold{floor, budget}, above, tied,
                    [&](int position, int i, std::uint32_t key) {
                        if (position < kSelectHeld) {
                            shared.keys[position]  = key;
                            shared.items[position] = source.item(i);
                        }
                    });
    __syncthreads();
    return above + min(tied, budget);
}

// Lists the slots of the selected ones of this CTA's source items [0, count), which ascend across
// the cluster. Every CTA counts its items above and at the threshold and adds both into the
// `before` counts of every higher-ranked CTA; no remote access follows the cluster barrier, so CTAs
// may exit freely.
template <int Ctas, int ItemTokens, class Source>
__device__ __forceinline__ void list_selected(SelectShared& shared, const Source& source, int count,
                                              const RadixThreshold& threshold, int rank,
                                              std::int32_t* __restrict__ output) {
    int above_before = 0;
    int ties_before  = 0;
    if constexpr (Ctas > 1) {
        const int thread = static_cast<int>(threadIdx.x);
        // Separate sums: a range may hold every one of its items as a tie.
        int above = 0;
        int ties  = 0;
        for (int i = thread; i < count; i += kSelectThreads) {
            const std::uint32_t key = source.key(i);
            above += key > threshold.key ? 1 : 0;
            ties += key == threshold.key ? 1 : 0;
        }
        int above_total = 0;
        int tie_total   = 0;
        (void)warp_exclusive_scan(warp_sum(above), shared.warp_totals, &above_total);
        (void)warp_exclusive_scan(warp_sum(ties), shared.warp_totals, &tie_total);
        if (thread > rank && thread < Ctas) {
            cluster_shared_add(&shared.before[0], thread, above_total);
            cluster_shared_add(&shared.before[1], thread, tie_total);
        }
        cluster_sync();
        above_before = shared.before[0];
        ties_before  = shared.before[1];
    }
    visit_top_items(shared.warp_totals, source, count, threshold, above_before, ties_before,
                    [&](int position, int i, std::uint32_t) {
                        const int item = source.item(i);
#pragma unroll
                        for (int t = 0; t < ItemTokens; ++t) {
                            output[ItemTokens * position + t] = ItemTokens * item + t;
                        }
                    });
}

// One query's selection by the CTAs of a cluster of Ctas (1: a single CTA), block kSelectThreads,
// CTA r (rank) owning items [items*r/Ctas, items*(r+1)/Ctas) of `row`, the query's FP32 scores
// of its `items` complete items, items > budget. `visible` slots (visible >= ItemTokens * items)
// are the query's causal prefix; slots [ItemTokens * items, visible) are its incomplete tail.
// Writes output[0, selected_slots) (the ItemTokens * budget slots of the selected items, then the
// tail, then -1) and *count. Every CTA of the cluster must call it, with the same arguments but
// rank. Steps:
//  1. candidate_floor estimates from a sample a key that somewhat more than `budget` items reach.
//  2. One read of the row collects the items that reach it into shared memory
//     (collect_candidates). The cluster holds every item of the selection there if it collected at
//     least `budget` and no CTA ran out of room; the CTAs agree on that through `tally`.
//  3. radix_threshold and list_selected select exactly among the candidates or, when step 2 failed,
//     among the whole row (four reads for the threshold, one for the listing and, in a cluster, one
//     for its counts). The sample decides only which of the two runs, never the selection.
// CTA 0 lists the tail and the count.
template <int Ctas, int ItemTokens>
__device__ __forceinline__ void select_top_items(const float* __restrict__ row, int items,
                                                 int budget, int visible, int selected_slots,
                                                 int rank, std::int32_t* __restrict__ output,
                                                 std::int32_t* __restrict__ count) {
    __shared__ SelectShared shared;
    const int thread = static_cast<int>(threadIdx.x);
    // items * rank stays below 2^31: items is at most 2^20 and rank below kSelectMaxCtas.
    const int first = items * rank / Ctas;
    const int last  = items * (rank + 1) / Ctas;
    if constexpr (Ctas > 1) {
        // Every CTA's sums are cleared before any CTA adds into them.
        for (int i = thread; i < 2 * kRadixBins; i += kSelectThreads) {
            (&shared.combined[0][0])[i] = 0;
        }
        if (thread < 2) { shared.tally[thread] = shared.before[thread] = 0; }
        cluster_sync();
    }
    const std::uint32_t floor = candidate_floor<Ctas>(shared, row, items, budget, first, last);
    const RowItems whole{row, first};
    const int held = collect_candidates(shared, whole, last - first, floor, budget);
    int candidates = held;
    bool complete  = held <= kSelectHeld;
    if constexpr (Ctas > 1) {
        if (thread < Ctas) {
            cluster_shared_add(&shared.tally[0], thread, held);
            cluster_shared_add(&shared.tally[1], thread, complete ? 0 : 1);
        }
        cluster_sync();
        candidates = shared.tally[0];
        complete   = shared.tally[1] == 0;
    }
    if (complete && candidates >= budget) {
        const HeldItems source{shared};
        list_selected<Ctas, ItemTokens>(shared, source, held,
                                        radix_threshold<Ctas>(shared, source, held, budget), rank,
                                        output);
    } else {
        list_selected<Ctas, ItemTokens>(shared, whole, last - first,
                                        radix_threshold<Ctas>(shared, whole, last - first, budget),
                                        rank, output);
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
