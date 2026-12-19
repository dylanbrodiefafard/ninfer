#pragma once

// Shared by: src/ops/launcher/qsa.cu (qsa_selected_attention), src/ops/launcher/dsa.cu
// (dsa_selected_attention).
// Softmax attention of each packed query column over its listed logical slots of a paged KV state:
//
//   logit[j]     = dot(q[:, h, t], K[:, j, g]) / 16                    (1/sqrt(256))
//   out[:, h, t] = sum_{j in J} softmax(logit)[j] * V[:, j, g]
//
// for query head h of KV group g. Implementation profile: logits are FP32-accumulated sums of exact
// BF16 products (BF16 tensor-core MMA, K decoded exactly to BF16); the softmax is FP32 in the
// base-2 domain; each weight enters the BF16 tensor-core value sum as the sum of two BF16 values
// (error at most 2^-16 of the weight) with FP32 accumulation; the output is rounded once to BF16.
// Short query batches split each query's listed slots across CTAs and merge the FP32 partial
// softmax states; the split count depends only on the packed width, the KV heads and the
// selected-id slots.

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/launcher/sparse_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail::sparse_attention {

// A Policy supplies the KV layout of one family (the kernel never reads a plane directly):
//
//   kQueryHeads, kKvHeads     query heads H and KV heads, H / kKvHeads <= 16;
//   Columns, Planes           the family's packed-column and paged-state views (by value);
//   lane(columns, planes, t)  the block-table row of packed column t, or -1;
//   capacity(planes)          the lane capacity in slots;
//   physical_row(planes, lane, kv_head, slot)
//                             the physical K/V row of logical slot `slot` (in [0, capacity)) of
//                             `lane`, or -1 when its page is unmapped; it fits an int;
//   load_key_fragments(planes, row, valid, c, b)
//                             the logit MMA's B fragments of key row `row` for lane quarter c
//                             (features [64c, 64c+64) in the permuted order of
//                             logical_query_column), exact BF16, zero when !valid;
//   ValueRun, fetch_value_run(planes, row, valid, feature), decode_value_run(run, values)
//                             eight value features [feature, feature+8) of row `row`, fetched
//                             undecoded (zero when !valid) and decoded exactly to FP32.

// The head width of every selected-attention geometry.
inline constexpr int kHeadDim = 256;
// One attention CTA serves one token, one KV group (its G = H / kv_heads query heads as the rows
// of a 16-row MMA tile, rows G..15 zero) and one split of the selected ranks, in tiles of 64
// ranks: warp w forms the logits of ranks [16w, 16w+16) of the tile and accumulates features
// [64w, 64w+64) of the output over all 64 ranks. Rows G..15 compute finite values from zero
// queries that are never stored.
inline constexpr int kAttentionWarps   = 4;
inline constexpr int kAttentionThreads = kAttentionWarps * kWarpSize;
inline constexpr int kKeyTile          = kSparseAttentionKeyTile;
inline constexpr int kWarpKeys         = kKeyTile / kAttentionWarps;
inline constexpr int kWarpFeatures     = kHeadDim / kAttentionWarps;
inline constexpr int kHeadRows         = 16;
inline constexpr int kQRowStride =
    kHeadDim + 8; // BF16 elements: 528-byte rows, ldmatrix conflict-free
inline constexpr int kPRowStride =
    kKeyTile + 8; // BF16 elements: 144-byte rows, ldmatrix conflict-free
inline constexpr int kOutRowStride = kHeadDim + 2;  // FP32 elements
inline constexpr int kKeySteps     = kHeadDim / 16; // MMA k-steps of one logit
inline constexpr int kValueTiles   = kWarpFeatures / 8;
// Logits are kept in the base-2 domain: dot / 16 * log2(e), so exp2 of their differences is the
// softmax weight.
inline constexpr float kLogitScaleLog2 = 0.0625F * 1.44269504088896341F;
static_assert(kWarpKeys == 16 && kWarpFeatures == 64);

static_assert(kSparseAttentionMinSplitSlots % kKeyTile == 0);

__device__ __forceinline__ std::uint32_t bf16x2_bits(float lo, float hi) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&packed);
}

struct AttentionShared {
    union {
        // The KV group's query rows in the logical k order of the logit MMA (see
        // logical_query_column).
        std::uint16_t q[kHeadRows][kQRowStride];
        // The output rows after the rank loop: normalized, or the split's unnormalized partial.
        // The two-float row pad limits the accumulator stores to two-way bank conflicts.
        float out[kHeadRows][kOutRowStride];
    };

    // The tile's softmax weights split as p = hi + lo, two BF16 values each, rows = heads.
    std::uint16_t p_hi[kHeadRows][kPRowStride];
    std::uint16_t p_lo[kHeadRows][kPRowStride];
    float warp_max[kAttentionWarps][kHeadRows];
    float warp_sum[kAttentionWarps][kHeadRows];
    // The listed in-range slot of each rank of a tile, -1 for none; two buffers alternate so the
    // next tile's slots are staged while the current tile runs.
    int tile_slots[2][kKeyTile];
};

// The logit MMA uses a permuted reduction order so each lane's key fragment is one contiguous
// run of its key row: in k-step s, logical columns 2c+e and 8+2c+e (c < 4, e < 2) hold features
// 64c+4s+e and 64c+4s+2+e. Lane (g = lane/4, c = lane%4) therefore needs features [64c, 64c+64) of
// its key. The query rows are stored in that logical order (logical column 16s + k), so ldmatrix
// yields matching A fragments.
__device__ __forceinline__ int logical_query_column(int feature) {
    const int owner = feature / 64;
    const int rest  = feature % 64;
    return 16 * (rest / 4) + 8 * ((rest % 4) / 2) + 2 * owner + rest % 2;
}

// Grid (splits, kv_heads, W*B), block 128 (4 warps), for the Policy's H query heads over its
// kv_heads KV heads, group G = H / kv_heads <= 16. The CTA owns selected ranks [split *
// split_slots, min(count, (split + 1) * split_slots)) of packed column blockIdx.z and KV head g =
// blockIdx.y; its MMA rows are query heads Gg + r (r < G; rows G..15 are zero). Lane (g' = lane/4,
// c = lane%4) holds accumulator rows g' and g'+8 throughout. Each listed logical slot is translated
// once, when its tile is staged, to its physical K/V row in the column's lane
// (Policy::physical_row).
//
// Shared memory (AttentionShared, about 23 KiB): the query rows in the permuted logit order (after
// the rank loop, the output rows [16][258] FP32), the tile's weights p = hi + lo as BF16 [16][72]
// each, per-warp row maxima and sums [4][16], and the listed slots of two tiles [2][64] (-1 for an
// unlisted, out-of-range, or unmapped rank; otherwise the physical K/V row). Per tile of 64
// ranks:
//  0. Threads 0..63 load the next tile's listed slots into registers, and every lane issues the
//     loads of its 16 value runs for step 4, so they overlap the logits.
//  1. Warp w loads the K rows of ranks 16w + n (n < 16) straight into B fragments (unlisted
//     slots are zero and masked) and forms S = Q K^T with 32 BF16 m16n8k16 MMAs (FP32
//     accumulation; products of BF16 values are exact), then the base-2 logits.
//  2. Row maxima over the warp's 16 ranks go to warp_max; barrier 1. Threads 0..63 then store
//     the next tile's slots into the other buffer, which barrier 2 publishes.
//  3. Every warp combines the four maxima into the same running maximum m, forms each of its
//     weights exactly once, p = exp2(logit - m), stores p as hi = BF16_rn(p) and lo = BF16_rn(p -
//     hi), and its row sums of p to warp_sum; barrier 2.
//  4. Every warp rescales its accumulator and denominator by exp2(m_old - m) and adds P V for its
//     64 features: the fetched eight-feature V runs are decoded, transposed into key-pair B
//     fragments in registers, and multiplied by the hi and lo weight fragments (ldmatrix), 64
//     MMAs.
// Barrier 1 of the next tile orders this tile's weight and slot reads before the next writes. After
// the loop a barrier retires the query rows and the output rows are staged through the same
// shared memory: with one split the normalized BF16 output (exact zero when nothing is listed),
// otherwise the unnormalized accumulators[t][h][split][256] and stats[t][h][split] = (m, l) in the
// base-2 domain for merge_kernel.
template <class Policy>
__global__ void __launch_bounds__(kAttentionThreads)
    attention_kernel(const std::uint16_t* __restrict__ q,
                     const std::int32_t* __restrict__ selected_ids,
                     const std::int32_t* __restrict__ selected_count,
                     typename Policy::Columns columns, typename Policy::Planes state,
                     int selected_slots, int split_slots, std::uint16_t* __restrict__ out,
                     float* __restrict__ accumulators, float* __restrict__ stats) {
    constexpr int QueryHeads  = Policy::kQueryHeads;
    constexpr int kGroupHeads = QueryHeads / Policy::kKvHeads;
    static_assert(QueryHeads % Policy::kKvHeads == 0 && kGroupHeads <= kHeadRows);
    __shared__ __align__(16) AttentionShared shared;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread / kWarpSize;
    const int lane    = thread % kWarpSize;
    const int group   = lane / 4;
    const int quarter = lane % 4;

    const int lane_row = Policy::lane(columns, state, token);
    int count          = lane_row >= 0 ? selected_count[token] : 0;
    if (count < 0 || count > selected_slots) { count = 0; }
    const int begin         = split * split_slots;
    const int end           = min(count, begin + split_slots);
    const std::int32_t* ids = selected_ids + static_cast<std::int64_t>(token) * selected_slots;
    const int capacity      = Policy::capacity(state);
    const std::uint16_t* query =
        q + (static_cast<std::int64_t>(token) * QueryHeads + kv_head * kGroupHeads) * kHeadDim;

    for (int index = thread; index < kHeadRows * kHeadDim / 2; index += kAttentionThreads) {
        const int row     = index / (kHeadDim / 2);
        const int feature = 2 * (index % (kHeadDim / 2));
        const std::uint32_t pair =
            row < kGroupHeads
                ? *reinterpret_cast<const std::uint32_t*>(query + row * kHeadDim + feature)
                : 0U;
        *reinterpret_cast<std::uint32_t*>(&shared.q[row][logical_query_column(feature)]) = pair;
    }
    // The physical K/V row of rank `rank`'s listed slot, or -1 when it is unlisted, out of range,
    // or unmapped. Every policy's physical rows fit an int.
    const auto listed_slot = [&](int rank) {
        const int id = rank < end ? ids[rank] : -1;
        if (id < 0 || id >= capacity) { return -1; }
        return Policy::physical_row(state, lane_row, kv_head, id);
    };
    if (thread < kKeyTile) { shared.tile_slots[0][thread] = listed_slot(begin + thread); }
    __syncthreads();

    // ldmatrix row addresses: lanes 8i..8i+7 address rows of matrix i (rows +8 for odd i, columns
    // +8 for i >= 2).
    const int matrix_row        = lane % 8 + 8 * ((lane / 8) % 2);
    const int matrix_column     = 8 * (lane / 16);
    const unsigned q_address    = smem_addr(&shared.q[matrix_row][matrix_column]);
    const unsigned p_hi_address = smem_addr(&shared.p_hi[matrix_row][matrix_column]);
    const unsigned p_lo_address = smem_addr(&shared.p_lo[matrix_row][matrix_column]);

    float accumulator[kValueTiles][4] = {};
    float maximum[2]                  = {-INFINITY, -INFINITY}; // rows group, group + 8
    float denominator[2]              = {0.0F, 0.0F};

    for (int tile = begin, buffer = 0; tile < end; tile += kKeyTile, buffer ^= 1) {
        const int* slots    = shared.tile_slots[buffer];
        const int next_slot = thread < kKeyTile ? listed_slot(tile + kKeyTile + thread) : -1;
        // The tile's value runs: lane (group, quarter) needs ranks 16*step + 2*quarter + {0, 1, 8,
        // 9} and features 64*warp + 8*group + i of value tile i (see the P V step below).
        const int feature = kWarpFeatures * warp + 8 * group;
        typename Policy::ValueRun runs[kKeyTile / 16][4];
#pragma unroll
        for (int step = 0; step < kKeyTile / 16; ++step) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = slots[16 * step + 2 * quarter + (j % 2) + 8 * (j / 2)];
                runs[step][j]  = Policy::fetch_value_run(state, max(slot, 0), slot >= 0, feature);
            }
        }
        float logits[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int slot   = slots[kWarpKeys * warp + 8 * n + group];
            const bool valid = slot >= 0;
            const int id     = max(slot, 0);
            std::uint32_t b[kKeySteps][2];
            Policy::load_key_fragments(state, id, valid, quarter, b);
            float* d = logits[n];
            d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
            for (int step = 0; step < kKeySteps; ++step) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, q_address + 32U * static_cast<unsigned>(step));
                mma_bf16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[step][0], b[step][1]);
            }
        }
        // Lane (group, quarter) holds tile ranks 16*warp + 8n + 2*quarter + {0,1} of rows group and
        // group + 8.
        float row_maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const bool valid = slots[kWarpKeys * warp + 8 * n + 2 * quarter + e] >= 0;
                logits[n][e]     = valid ? logits[n][e] * kLogitScaleLog2 : -INFINITY;
                logits[n][e + 2] = valid ? logits[n][e + 2] * kLogitScaleLog2 : -INFINITY;
                row_maximum[0]   = fmaxf(row_maximum[0], logits[n][e]);
                row_maximum[1]   = fmaxf(row_maximum[1], logits[n][e + 2]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            row_maximum[r] =
                fmaxf(row_maximum[r], __shfl_xor_sync(kFullWarpMask, row_maximum[r], 1));
            row_maximum[r] =
                fmaxf(row_maximum[r], __shfl_xor_sync(kFullWarpMask, row_maximum[r], 2));
        }
        if (quarter == 0) {
            shared.warp_max[warp][group]     = row_maximum[0];
            shared.warp_max[warp][group + 8] = row_maximum[1];
        }
        __syncthreads();
        // Every warp has finished the previous tile, the last reader of the other buffer.
        if (thread < kKeyTile) { shared.tile_slots[buffer ^ 1][thread] = next_slot; }

        float correction[2];
        float next_maximum[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_maximum = shared.warp_max[0][group + 8 * r];
#pragma unroll
            for (int w = 1; w < kAttentionWarps; ++w) {
                tile_maximum = fmaxf(tile_maximum, shared.warp_max[w][group + 8 * r]);
            }
            next_maximum[r] = fmaxf(maximum[r], tile_maximum);
            // While nothing is listed the maximum stays -inf; subtracting 0 then keeps every weight
            // and correction an exact zero instead of NaN.
            const float base = next_maximum[r] == -INFINITY ? 0.0F : next_maximum[r];
            correction[r]    = exp2f(maximum[r] - base);
            float row_sum    = 0.0F;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float p0 = exp2f(logits[n][2 * r] - base);
                const float p1 = exp2f(logits[n][2 * r + 1] - base);
                row_sum += p0 + p1;
                const __nv_bfloat162 hi = __floats2bfloat162_rn(p0, p1);
                const float2 rounded    = __bfloat1622float2(hi);
                const int column        = kWarpKeys * warp + 8 * n + 2 * quarter;
                *reinterpret_cast<__nv_bfloat162*>(&shared.p_hi[group + 8 * r][column]) = hi;
                *reinterpret_cast<std::uint32_t*>(&shared.p_lo[group + 8 * r][column]) =
                    bf16x2_bits(p0 - rounded.x, p1 - rounded.y);
            }
            row_sum += __shfl_xor_sync(kFullWarpMask, row_sum, 1);
            row_sum += __shfl_xor_sync(kFullWarpMask, row_sum, 2);
            if (quarter == 0) { shared.warp_sum[warp][group + 8 * r] = row_sum; }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kAttentionWarps; ++w) {
                tile_sum += shared.warp_sum[w][group + 8 * r];
            }
            denominator[r] = denominator[r] * correction[r] + tile_sum;
            maximum[r]     = next_maximum[r];
#pragma unroll
            for (int i = 0; i < kValueTiles; ++i) {
                accumulator[i][2 * r] *= correction[r];
                accumulator[i][2 * r + 1] *= correction[r];
            }
        }

        // P V over the tile's 64 ranks in k-steps of 16 with the fetched value runs.
#pragma unroll
        for (int step = 0; step < kKeyTile / 16; ++step) {
            float values[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) { Policy::decode_value_run(runs[step][j], values[j]); }
            unsigned hi0, hi1, hi2, hi3, lo0, lo1, lo2, lo3;
            ldmatrix_x4(hi0, hi1, hi2, hi3, p_hi_address + 32U * static_cast<unsigned>(step));
            ldmatrix_x4(lo0, lo1, lo2, lo3, p_lo_address + 32U * static_cast<unsigned>(step));
#pragma unroll
            for (int i = 0; i < kValueTiles; ++i) {
                const std::uint32_t b0 = bf16x2_bits(values[0][i], values[1][i]);
                const std::uint32_t b1 = bf16x2_bits(values[2][i], values[3][i]);
                float* d               = accumulator[i];
                mma_bf16(d[0], d[1], d[2], d[3], hi0, hi1, hi2, hi3, b0, b1);
                mma_bf16(d[0], d[1], d[2], d[3], lo0, lo1, lo2, lo3, b0, b1);
            }
        }
    }

    // Every warp is past its last query ldmatrix before the output rows overwrite them.
    __syncthreads();
    const bool single = gridDim.x == 1;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        // The denominator is zero only when nothing is listed, and then every accumulator is zero.
        const float scale = single ? (denominator[r] > 0.0F ? 1.0F / denominator[r] : 0.0F) : 1.0F;
#pragma unroll
        for (int i = 0; i < kValueTiles; ++i) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                shared.out[group + 8 * r][kWarpFeatures * warp + 8 * (2 * quarter + e) + i] =
                    accumulator[i][2 * r + e] * scale;
            }
        }
    }
    __syncthreads();

    const std::int64_t first_head =
        static_cast<std::int64_t>(token) * QueryHeads + kv_head * kGroupHeads;
    if (single) {
        for (int index = thread; index < kGroupHeads * kHeadDim / 2; index += kAttentionThreads) {
            const int row     = index / (kHeadDim / 2);
            const int feature = 2 * (index % (kHeadDim / 2));
            *reinterpret_cast<std::uint32_t*>(out + (first_head + row) * kHeadDim + feature) =
                bf16x2_bits(shared.out[row][feature], shared.out[row][feature + 1]);
        }
        return;
    }
    const int splits = static_cast<int>(gridDim.x);
    for (int index = thread; index < kGroupHeads * kHeadDim / 2; index += kAttentionThreads) {
        const int row           = index / (kHeadDim / 2);
        const int feature       = 2 * (index % (kHeadDim / 2));
        const std::int64_t part = (first_head + row) * splits + split;
        *reinterpret_cast<float2*>(accumulators + part * kHeadDim + feature) =
            *reinterpret_cast<const float2*>(&shared.out[row][feature]);
    }
    if (warp == 0 && quarter == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = group + 8 * r;
            if (row < kGroupHeads) {
                const std::int64_t part = (first_head + row) * splits + split;
                stats[2 * part]         = maximum[r];
                stats[2 * part + 1]     = denominator[r];
            }
        }
    }
}

inline constexpr int kMergeThreads = kHeadDim;
static_assert(sparse_attention_splits(1, 1, kSparseAttentionMaxSelectedSlots) <= kMergeThreads);

// Grid (H = QueryHeads query heads, W), block 256: merges one query head's split partial softmax
// states. With M the largest split maximum (base 2), split s weighs w_s = 2^(m_s - M); thread
// s < splits stages (m_s, l_s) (maxima, sums [256]), then forms w_s once into weights [256], and
// thread d writes feature d: out = sum_s w_s acc_s[d] / sum_s w_s l_s, its independent accumulator
// loads unrolled eight deep. A split without listed slots has m = -inf and weight zero; when every
// split is empty the output is exact zero. Barriers: stats staged, weights published.
template <int QueryHeads>
__global__ void __launch_bounds__(kMergeThreads)
    merge_kernel(const float* __restrict__ accumulators, const float* __restrict__ stats,
                 int splits, std::uint16_t* __restrict__ out) {
    __shared__ float maxima[kMergeThreads];
    __shared__ float sums[kMergeThreads];
    __shared__ float weights[kMergeThreads];
    const int head   = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int d      = static_cast<int>(threadIdx.x);
    const auto first = (static_cast<std::int64_t>(token) * QueryHeads + head) * splits;
    if (d < splits) {
        const float2 stat = *reinterpret_cast<const float2*>(stats + 2 * (first + d));
        maxima[d]         = stat.x;
        sums[d]           = stat.y;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int split = 0; split < splits; ++split) { maximum = fmaxf(maximum, maxima[split]); }
    if (d < splits) { weights[d] = maximum == -INFINITY ? 0.0F : exp2f(maxima[d] - maximum); }
    __syncthreads();
    float value       = 0.0F;
    float denominator = 0.0F;
#pragma unroll 8
    for (int split = 0; split < splits; ++split) {
        const float weight = weights[split];
        denominator        = fmaf(weight, sums[split], denominator);
        value              = fmaf(weight, accumulators[(first + split) * kHeadDim + d], value);
    }
    out[(static_cast<std::int64_t>(token) * QueryHeads + head) * kHeadDim + d] =
        __bfloat16_as_ushort(__float2bfloat16_rn(denominator > 0.0F ? value / denominator : 0.0F));
}

// Launches attention_kernel over `width` packed columns and, with more than one split,
// merge_kernel; the split policy is sparse_attention_split_slots at the Policy's KV heads.
template <class Policy>
void launch_attention(const std::uint16_t* q, const std::int32_t* selected_ids,
                      const std::int32_t* selected_count, const typename Policy::Columns& columns,
                      std::int32_t width, const typename Policy::Planes& state,
                      std::int32_t selected_slots, std::uint16_t* out,
                      const SparseAttentionWorkspace& workspace, cudaStream_t stream) {
    constexpr std::int32_t kv_heads = Policy::kKvHeads;
    const std::int32_t split_slots  = sparse_attention_split_slots(kv_heads, width, selected_slots);
    const std::int32_t splits       = sparse_attention_splits(kv_heads, width, selected_slots);
    attention_kernel<Policy><<<dim3(splits, kv_heads, width), kAttentionThreads, 0, stream>>>(
        q, selected_ids, selected_count, columns, state, selected_slots, split_slots, out,
        workspace.accumulators, workspace.stats);
    CUDA_CHECK(cudaGetLastError());
    if (splits > 1) {
        merge_kernel<Policy::kQueryHeads>
            <<<dim3(Policy::kQueryHeads, width), kMergeThreads, 0, stream>>>(
                workspace.accumulators, workspace.stats, splits, out);
        CUDA_CHECK(cudaGetLastError());
    }
}


} // namespace ninfer::ops::detail::sparse_attention
