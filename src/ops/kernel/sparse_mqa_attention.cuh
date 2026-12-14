#pragma once

// ninfer::ops - sparse multi-query attention with an attention sink
// (sparse_mqa_attention, include/ninfer/ops/sparse_mqa.h).
//
// Mapping. Grid x = S * 4 * T: CTA (s, g, t) = blockIdx.x as s + S (g + 4 t) handles heads
// [16 g, 16 g + 16) of column t over key split s (S <= 10, chosen by the launcher from T and W + n,
// and for the Cluster merge also from the device's cluster capacity; attention_plan). Block: 8
// warps. A column has W + n key slots: slot j < W is window position e - (W - 1) + j, where e is
// the column's window end (its position, or window_ends[t] for the block window) and W = 128 (133
// for the block window), slot W + i is selection entry i; the slots form C = ceil((W + n) / 64)
// chunks of 64 and split s owns chunks [C s / S, C (s + 1) / S) (S <= C, so every split owns at
// least one).
//
// Per 64-slot chunk: the CTA decodes the 64 rows exactly into BF16 (k_tile) from raw bytes it
// fetched into registers during the previous chunk (warp w decodes keys w, w + 8, ..., lane l its
// 16-element group l), then issues the next chunk's fetch in three load phases (selection
// entries, their pages, the row bytes). Warp w forms the full 512-wide logits of the 16 heads
// against keys [8 w, 8 w + 8) with m16n8k16 BF16 MMA (A = rotated query, B = keys; four
// independent accumulator chains over the 32 k-steps). The warps' row maxima meet in shared
// memory (warp_max) and every warp reduces them in the same order, so all warps hold identical
// running maxima; likewise the row sums (warp_sum). Each warp writes its probabilities, split into
// BF16 high and low parts, into the P tiles; then warp w multiplies all 64 probabilities with the
// tile as values (V = K, ldmatrix.trans) for output dimensions [64 w, 64 w + 64), accumulating
// FP32 O[16 heads, 64 dims]. Barriers per chunk: after the decode, after the maxima are
// published, after the probabilities and sums are published, and before the next chunk
// overwrites the tiles.
//
// Finalization. Each warp stores its unnormalized O and the CTA its row maxima and sums: with
// S > 1 into the CTA's slot of the workspace partials ([16][512] O, then [2][16]), otherwise into
// shared memory over the dead key tile (o_state). The split merge (SplitMerge) is one of:
//   Cluster: the S CTAs of one (g, t) form a thread block cluster. With S > 1 a cluster barrier
//     (release/acquire) publishes the partials and CTA s merges the 32-dimension groups
//     [256 s / S, 256 (s + 1) / S) of the 16 heads x 16 groups from all S partials, read through
//     L2 (the partials go through global memory because distributed shared-memory loads proved
//     far slower on this part); with S = 1 the CTA merges all 256 groups from shared memory.
//   Launch: the S > 1 CTAs are independent, so the grid is not limited by how many clusters of S
//     the device holds at once; they only store their partials, and sparse_mqa_merge_kernel
//     merges them in a second, programmatically dependent launch.
// An aligned quad of threads merges one group (merge_unit: 8 consecutive dimensions each, the
// layout of i8g32_quantize_quad); every split's state is loaded before any is consumed; the merge
// adds the sink to the denominator, applies the inverse rotation to the tail (dimensions
// 448..511) and writes BF16 or the I8G32 codec.
//
// Shared memory: q_tile BF16 [16][520] and k_tile BF16 [64][520] (rows padded by 16 bytes so
// ldmatrix row addresses fall in distinct banks), p_hi and p_lo BF16 [16][72] (likewise),
// warp_max and warp_sum FP32 [8][16], key validity [64], rope (cos, sin) [32]; o_state FP32
// [16][512] and the row maxima and sums [2][16] overlay k_tile.
//
// The 32 tail (cos, sin) pairs of the column are computed once per CTA into shared memory (rope)
// and serve the query rotation and the inverse output rotation of all 16 heads.
//
// PDL: the kernel is a programmatic dependent of the preceding kernel and waits for it before its
// first global access; it lets its own dependents launch once its key loop is done. After the
// trigger the Cluster instantiation still reads sinks, writes and reads the workspace partials
// and writes the output, and the Launch instantiation still writes the workspace partials, which
// its dependent, the merge kernel, reads before writing the output. A dependent must wait before
// touching any of them.

#include "core/pdl.cuh"
#include "ops/common/cluster.cuh"
#include "ops/common/i8g32_quantize.cuh"
#include "ops/common/kv_row_codec.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/tail_rope.cuh"
#include "ops/kernel/sparse_mqa_state.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kAttnHeadsPerCta = 16;
inline constexpr int kAttnHeadGroups  = kSparseMqaHeads / kAttnHeadsPerCta;
inline constexpr int kAttnThreads     = 256;
inline constexpr int kAttnWarps       = kAttnThreads / 32;
inline constexpr int kAttnWarpDims    = kSparseMqaHeadDim / kAttnWarps; // 64
inline constexpr int kAttnChunk       = 64;
inline constexpr int kAttnWarpKeys    = kAttnChunk / kAttnWarps; // 8, one MMA n-tile
inline constexpr int kAttnMaxSplits   = 10;                      // ceil((128 + 512) / 64) chunks
inline constexpr int kAttnRowPitch    = kSparseMqaHeadDim + 8;   // BF16 elements
inline constexpr int kAttnPPitch      = kAttnChunk + 8;          // BF16 elements
inline constexpr int kAttnQBytes      = kAttnHeadsPerCta * kAttnRowPitch * 2;
inline constexpr int kAttnKBytes      = kAttnChunk * kAttnRowPitch * 2;
inline constexpr int kAttnPBytes      = kAttnHeadsPerCta * kAttnPPitch * 2;
inline constexpr int kAttnStateFloats = kAttnHeadsPerCta * kSparseMqaHeadDim;
inline constexpr int kAttnGroups      = kAttnHeadsPerCta * kSparseMqaHeadDim / 32; // 256
inline constexpr int kAttnSmemBytes   = kAttnQBytes + kAttnKBytes + 2 * kAttnPBytes +
                                        2 * kAttnWarps * kAttnHeadsPerCta * 4 + kAttnChunk * 4 +
                                        detail::kTailRopePairs * 8;
// A CTA's merge state: unnormalized O [16][512], then row maxima and sums [2][16].
inline constexpr int kAttnPartialFloats = kAttnStateFloats + 2 * kAttnHeadsPerCta;
static_assert(kAttnPartialFloats * 4 <= kAttnKBytes && kAttnPartialFloats % 4 == 0);
static_assert(kAttnWarpKeys == 8);
// CTAs of sparse_mqa_merge_kernel per (column, head group): one thread per 8-dimension quarter of
// a 32-dimension group.
inline constexpr int kAttnMergeCtas = 4 * kAttnGroups / kAttnThreads;
static_assert(kAttnMergeCtas * kAttnThreads == 4 * kAttnGroups);

// How the key splits of a (column, head group) merge their partial softmax states (see the
// Finalization notes above).
enum class SplitMerge : std::uint8_t { Cluster, Launch };

struct SparseMqaArgs {
    const __nv_bfloat16* q;
    const std::int32_t* positions;
    const std::int32_t* window_ends; // null: each column's window ends at its position
    std::int32_t window;             // window slots W
    const std::int32_t* lanes;
    std::int32_t columns;
    // Sliding-window rows.
    const std::uint8_t* ring;
    std::int64_t ring_lane_stride;
    std::int32_t ring_lanes;
    const std::uint8_t* staging; // null without staging
    std::int64_t staging_stride;
    std::int32_t staging_start;
    std::int32_t staging_rows;
    // The first position any window reaches: 0, or staging_start for a truncated staging window
    // (SwaHistory::Truncated).
    std::int32_t window_floor;
    // Selection (selected = 0 without one).
    const std::int32_t* topk;
    std::int32_t selected;
    const std::uint8_t* main;
    std::int64_t main_page_stride;
    const std::int32_t* tables;
    std::int32_t logical_pages;
    std::int32_t physical_pages;
    std::int32_t table_lanes;
    std::int32_t ratio;
    const float* sinks;
    detail::TailRopeFreqs freqs;
    std::int32_t splits; // key-split CTAs per (column, head group)
    float* partials;     // S > 1: [grid][kAttnPartialFloats] merge states, else null
    // Output: BF16 [512, 64, T] or I8G32 [32768, T].
    __nv_bfloat16* out_bf16;
    std::uint8_t* out_codes;
    float2* out_params;
    std::int64_t out_capacity;
};

enum class KeyKind : std::uint32_t { Invalid, Window, Main };

// The raw bytes of one 16-element group of a key row, fetched ahead of its decode: the codes (16
// E4M3 bytes of a window row, or 8 nibble bytes of a main row in .x/.y) and the aligned word that
// holds the group's scale byte, with the byte's bit offset. The word is kept whole so the fetch
// issues no instruction that waits for the load; the decode extracts the byte.
struct KeyGroupRaw {
    uint4 codes;
    std::uint32_t scale_word;
    std::uint32_t scale_shift;
    KeyKind kind;
};

__device__ __forceinline__ KeyGroupRaw fetch_key_group(const std::uint8_t* row, bool window,
                                                       int group) {
    if (row == nullptr) { return {make_uint4(0U, 0U, 0U, 0U), 0U, 0U, KeyKind::Invalid}; }
    if (window) {
        // Scale byte kSwaRowDim + group / 2: word group / 8, byte (group / 2) % 4.
        return {*reinterpret_cast<const uint4*>(row + 16 * group),
                *reinterpret_cast<const std::uint32_t*>(row + kSwaRowDim + 4 * (group / 8)),
                8U * static_cast<std::uint32_t>((group / 2) % 4), KeyKind::Window};
    }
    // Scale byte kMainKvRowDim / 2 + group: word group / 4, byte group % 4.
    const uint2 codes = *reinterpret_cast<const uint2*>(row + 8 * group);
    return {make_uint4(codes.x, codes.y, 0U, 0U),
            *reinterpret_cast<const std::uint32_t*>(row + kMainKvRowDim / 2 + 4 * (group / 4)),
            8U * static_cast<std::uint32_t>(group % 4), KeyKind::Main};
}

// Decodes a fetched group into eight BF16 pairs (exact); an invalid group decodes to zeros.
__device__ __forceinline__ void decode_key_group(const KeyGroupRaw& raw, __nv_bfloat162 (&out)[8]) {
    const std::uint32_t words[4] = {raw.codes.x, raw.codes.y, raw.codes.z, raw.codes.w};
    if (raw.kind == KeyKind::Window) {
        const float scale = detail::ue8m0_value((raw.scale_word >> raw.scale_shift) & 0xFFU);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t word = words[i / 2] >> (16 * (i % 2));
            out[i] = __floats2bfloat162_rn(detail::e4m3_value(word & 0xFFU) * scale,
                                           detail::e4m3_value((word >> 8) & 0xFFU) * scale);
        }
    } else if (raw.kind == KeyKind::Main) {
        const float scale = detail::e4m3_value((raw.scale_word >> raw.scale_shift) & 0xFFU);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t byte = (words[i / 4] >> (8 * (i % 4))) & 0xFFU;
            out[i] = __floats2bfloat162_rn(detail::e2m1_value(byte & 0xFU) * scale,
                                           detail::e2m1_value(byte >> 4) * scale);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { out[i] = __floats2bfloat162_rn(0.0F, 0.0F); }
    }
}

// The sliding-window row of window slot j < W of a column whose window ends at `window_end`, of
// `lane`, or null when the slot precedes the window floor (the sequence start or a truncated
// staging start) or lies past the staging rows.
__device__ __forceinline__ const std::uint8_t* window_row(const SparseMqaArgs& a, int window_end,
                                                          int lane, int slot) {
    const int key = window_end - (a.window - 1) + slot;
    if (key < a.window_floor) { return nullptr; }
    if (a.staging != nullptr && key >= a.staging_start) {
        const int index = key - a.staging_start;
        return index < a.staging_rows
                   ? a.staging + static_cast<std::int64_t>(index) * a.staging_stride
                   : nullptr;
    }
    return a.ring + static_cast<std::int64_t>(lane) * a.ring_lane_stride +
           static_cast<std::int64_t>(key & kSwaRingMask) * kSwaRowBytes;
}

// Rotates elements [first, first + 8) of a 512-wide row by the tail rotation whose 32 (cos, sin)
// pairs are in `table` (shared memory); a range below the tail (first < 448) is unchanged.
__device__ __forceinline__ void rotate_tail_from_table(float (&values)[8], int first,
                                                       const float2* table, bool inverse) {
    constexpr int kTailBegin = kSparseMqaHeadDim - detail::kTailRopeDims;
    if (first < kTailBegin) { return; }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 cs   = table[(first - kTailBegin) / 2 + k];
        const float sine  = inverse ? -cs.y : cs.y;
        const float x0    = values[2 * k];
        const float x1    = values[2 * k + 1];
        values[2 * k]     = x0 * cs.x - x1 * sine;
        values[2 * k + 1] = x0 * sine + x1 * cs.x;
    }
}

// Merges quad unit `unit` of one (column, head group): dimensions [8 (unit % 64), + 8) of head
// head0 + unit / 64. Split s's row maximum and sum of a head come from load_row(s, index) and its
// slice of O from load_slice(s, index) (float4, indices into a kAttnPartialFloats state). A
// thread with `owned` false computes but stores nothing, and every lane of the warp must call this
// (the I8G32 quad quantizer shuffles within quads). A column that is not live writes zeros.
template <bool QuantizedOut, class LoadRow, class LoadSlice>
__device__ __forceinline__ void merge_unit(const SparseMqaArgs& a, int column, int head0, int unit,
                                           bool owned, bool live, int splits, const float2* rope,
                                           const LoadRow& load_row, const LoadSlice& load_slice) {
    const int head  = unit / (4 * kSparseMqaHeadDim / 32);
    const int first = 8 * (unit % (4 * kSparseMqaHeadDim / 32));
    float o[8]      = {};
    if (live && owned) {
        const float sink = a.sinks[head0 + head];
        // Every split's row state and slice are loaded before any is consumed (the loop is
        // unrolled to the split bound and predicated), so the L2 latencies overlap instead of
        // adding up once per split.
        float maxima[kAttnMaxSplits];
        float sums[kAttnMaxSplits];
        float4 parts[kAttnMaxSplits][2];
#pragma unroll
        for (int s = 0; s < kAttnMaxSplits; ++s) {
            maxima[s]   = -INFINITY;
            sums[s]     = 0.0F;
            parts[s][0] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            parts[s][1] = parts[s][0];
            if (s < splits) {
                const int o = head * kSparseMqaHeadDim + first;
                maxima[s]   = load_row(s, kAttnStateFloats + head);
                sums[s]     = load_row(s, kAttnStateFloats + kAttnHeadsPerCta + head);
                parts[s][0] = load_slice(s, o);
                parts[s][1] = load_slice(s, o + 4);
            }
        }
        float merged_max = sink;
#pragma unroll
        for (int s = 0; s < kAttnMaxSplits; ++s) { merged_max = fmaxf(merged_max, maxima[s]); }
        float denominator = expf(sink - merged_max);
#pragma unroll
        for (int s = 0; s < kAttnMaxSplits; ++s) {
            // A split past `splits` (or one with no valid key) has maximum -inf: weight 0.
            const float weight = expf(maxima[s] - merged_max);
            denominator        = fmaf(weight, sums[s], denominator);
            o[0]               = fmaf(weight, parts[s][0].x, o[0]);
            o[1]               = fmaf(weight, parts[s][0].y, o[1]);
            o[2]               = fmaf(weight, parts[s][0].z, o[2]);
            o[3]               = fmaf(weight, parts[s][0].w, o[3]);
            o[4]               = fmaf(weight, parts[s][1].x, o[4]);
            o[5]               = fmaf(weight, parts[s][1].y, o[5]);
            o[6]               = fmaf(weight, parts[s][1].z, o[6]);
            o[7]               = fmaf(weight, parts[s][1].w, o[7]);
        }
        const float inverse = 1.0F / denominator;
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[i] *= inverse; }
        rotate_tail_from_table(o, first, rope, true);
    }
    const std::int64_t flat =
        static_cast<std::int64_t>(head0 + head) * kSparseMqaHeadDim + first; // row of [32768]
    if constexpr (QuantizedOut) {
        const detail::I8G32QuadGroup q = detail::i8g32_quantize_quad(o);
        if (owned) {
            const std::int64_t group_index = flat / detail::kI8G32GroupRows;
            const std::int64_t slot        = group_index * a.out_capacity + column;
            reinterpret_cast<uint2*>(a.out_codes)[slot * 4 + (unit & 3)] =
                make_uint2(q.codes[0], q.codes[1]);
            if ((unit & 3) == 0) { a.out_params[slot] = make_float2(q.scale, q.scaled_sum); }
        }
    } else if (owned) {
        uint4 packed;
        auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]); }
        *reinterpret_cast<uint4*>(
            a.out_bf16 + static_cast<std::int64_t>(column) * kSparseMqaHeads * kSparseMqaHeadDim +
            flat) = packed;
    }
}

// A live column: a real position on a lane the ring holds.
__device__ __forceinline__ bool live_column(const SparseMqaArgs& a, int position, int lane) {
    return position >= 0 && lane >= 0 && lane < a.ring_lanes;
}

template <bool QuantizedOut, SplitMerge Merge>
__global__ void __launch_bounds__(kAttnThreads) sparse_mqa_attention_kernel(SparseMqaArgs a) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* q_tile = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* k_tile = reinterpret_cast<__nv_bfloat16*>(smem + kAttnQBytes);
    auto* p_hi   = reinterpret_cast<__nv_bfloat16*>(smem + kAttnQBytes + kAttnKBytes);
    auto* p_lo   = reinterpret_cast<__nv_bfloat16*>(smem + kAttnQBytes + kAttnKBytes + kAttnPBytes);
    auto* warp_max = reinterpret_cast<float*>(smem + kAttnQBytes + kAttnKBytes + 2 * kAttnPBytes);
    auto* warp_sum = warp_max + kAttnWarps * kAttnHeadsPerCta;
    auto* valid    = warp_sum + kAttnWarps * kAttnHeadsPerCta;
    auto* rope     = reinterpret_cast<float2*>(valid + kAttnChunk); // [32]
    auto* o_state  = reinterpret_cast<float*>(smem + kAttnQBytes);  // [16][512], then [2][16]

    // q, the state rows and the selection may be produced by the preceding kernel, and the output
    // may still be read by it.
    pdl::wait_for_dependencies();

    const int thread     = static_cast<int>(threadIdx.x);
    const int lane_id    = thread % 32;
    const int warp       = thread / 32;
    const int splits     = a.splits;
    const int split      = static_cast<int>(blockIdx.x) % splits;
    const int group      = (static_cast<int>(blockIdx.x) / splits) % kAttnHeadGroups;
    const int column     = static_cast<int>(blockIdx.x) / (splits * kAttnHeadGroups);
    const int position   = a.positions[column];
    const int window_end = a.window_ends != nullptr ? a.window_ends[column] : position;
    const int lane       = a.lanes[column];
    const bool live      = live_column(a, position, lane);
    const int head0      = kAttnHeadsPerCta * group;
    const int window     = a.window;

    const int slots       = window + a.selected;
    const int chunks      = (slots + kAttnChunk - 1) / kAttnChunk;
    const int chunk_begin = live ? chunks * split / splits : 0;
    const int chunk_end   = live ? chunks * (split + 1) / splits : 0;

    // Key groups of a chunk: unit thread + 256 i (i < kGroupsPerThread) is group unit % 32 of key
    // unit / 32, so warp w fetches and decodes keys w, w + 8, ...
    constexpr int kGroupsPerThread = kAttnChunk * 32 / kAttnThreads;
    KeyGroupRaw raw[kGroupsPerThread];
    // The fetch runs in three phases over the thread's groups (selection entries, then their
    // pages, then the row bytes), so a chunk costs three dependent load round trips rather than
    // two per group.
    const int visible_rows  = (position + 1) / a.ratio;
    const int rows_per_page = kCompressedPageTokens / a.ratio;
    const auto fetch_chunk  = [&](int chunk) {
        int entry[kGroupsPerThread];
        int page[kGroupsPerThread];
#pragma unroll
        for (int i = 0; i < kGroupsPerThread; ++i) {
            const int slot = kAttnChunk * chunk + (thread + kAttnThreads * i) / 32;
            entry[i] = slot >= window && slot < slots
                           ? a.topk[static_cast<std::int64_t>(column) * a.selected + slot - window]
                           : -1;
        }
#pragma unroll
        for (int i = 0; i < kGroupsPerThread; ++i) {
            const bool mapped = entry[i] >= 0 && entry[i] < visible_rows && lane < a.table_lanes;
            page[i] = mapped ? compressed_page(a.tables, a.logical_pages, a.physical_pages, lane,
                                               entry[i], rows_per_page)
                             : -1;
        }
#pragma unroll
        for (int i = 0; i < kGroupsPerThread; ++i) {
            const int unit          = thread + kAttnThreads * i;
            const int slot          = kAttnChunk * chunk + unit / 32;
            const bool in_window    = slot < window;
            const std::uint8_t* row = nullptr;
            if (in_window) {
                row = window_row(a, window_end, lane, slot);
            } else if (page[i] >= 0) {
                row = a.main + static_cast<std::int64_t>(page[i]) * a.main_page_stride +
                      static_cast<std::int64_t>(entry[i] % rows_per_page) * kMainKvRowBytes;
            }
            raw[i] = fetch_key_group(row, in_window, unit % 32);
        }
    };
    if (chunk_begin < chunk_end) { fetch_chunk(chunk_begin); }

    // cos and sin of the column's 32 tail angles, shared by the 16 heads' rotations.
    if (thread < detail::kTailRopePairs) {
        float cosine = 1.0F;
        float sine   = 0.0F;
        if (live) { detail::tail_rope_cos_sin(a.freqs, position, thread, cosine, sine); }
        rope[thread] = make_float2(cosine, sine);
    }
    __syncthreads();

    if (live) {
        // Query: 16 heads x 512 BF16, rotated in FP32 and rounded back to BF16.
        for (int unit = thread; unit < kAttnHeadsPerCta * kSparseMqaHeadDim / 8;
             unit += kAttnThreads) {
            const int head   = unit / (kSparseMqaHeadDim / 8);
            const int first  = 8 * (unit % (kSparseMqaHeadDim / 8));
            const uint4 bits = *reinterpret_cast<const uint4*>(
                a.q +
                (static_cast<std::int64_t>(column) * kSparseMqaHeads + head0 + head) *
                    kSparseMqaHeadDim +
                first);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(pairs[i]);
                v[2 * i]       = f.x;
                v[2 * i + 1]   = f.y;
            }
            rotate_tail_from_table(v, first, rope, false);
            uint4 packed;
            auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
            *reinterpret_cast<uint4*>(q_tile + head * kAttnRowPitch + first) = packed;
        }
    }

    // Online-softmax state of heads g = lane / 4 and g + 8 (identical in every warp).
    const int g                     = lane_id / 4;
    const int quad                  = lane_id % 4;
    float row_max[2]                = {-INFINITY, -INFINITY};
    float row_sum[2]                = {0.0F, 0.0F};
    float acc[kAttnWarpDims / 8][4] = {};
    constexpr float kScale          = 0.044194173824159216F; // 1 / sqrt(512)
    const auto q_base               = static_cast<unsigned>(__cvta_generic_to_shared(q_tile));
    const auto k_base               = static_cast<unsigned>(__cvta_generic_to_shared(k_tile));
    const auto hi_base              = static_cast<unsigned>(__cvta_generic_to_shared(p_hi));
    const auto lo_base              = static_cast<unsigned>(__cvta_generic_to_shared(p_lo));

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        // Decode the fetched chunk exactly into BF16, then issue the next chunk's loads so they
        // overlap this chunk's products.
#pragma unroll
        for (int i = 0; i < kGroupsPerThread; ++i) {
            const int unit = thread + kAttnThreads * i;
            const int key  = unit / 32;
            const int part = unit % 32;
            __nv_bfloat162 values[8];
            decode_key_group(raw[i], values);
            auto* target = reinterpret_cast<uint4*>(k_tile + key * kAttnRowPitch + 16 * part);
            target[0]    = *reinterpret_cast<const uint4*>(&values[0]);
            target[1]    = *reinterpret_cast<const uint4*>(&values[4]);
            if (part == 0) { valid[key] = raw[i].kind != KeyKind::Invalid ? 0.0F : -INFINITY; }
        }
        if (chunk + 1 < chunk_end) { fetch_chunk(chunk + 1); }
        __syncthreads();

        // Logits of the 16 heads against this warp's 8 keys over all 512 dimensions: 32 k-steps
        // in four independent accumulator chains.
        float s[4][4]  = {};
        const int key0 = kAttnWarpKeys * warp;
#pragma unroll
        for (int step = 0; step < kSparseMqaHeadDim / 16; step += 2) {
            const int k0 = 16 * step;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3,
                        k_base + 2U * static_cast<unsigned>((key0 + lane_id % 8) * kAttnRowPitch +
                                                            k0 + 8 * (lane_id / 8)));
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            q_base +
                                2U * static_cast<unsigned>((lane_id % 16) * kAttnRowPitch + k0 +
                                                           16 * half + 8 * (lane_id / 16)));
                float* chain = s[(step + half) % 4];
                mma_bf16(chain[0], chain[1], chain[2], chain[3], a0, a1, a2, a3,
                         half == 0 ? b0 : b2, half == 0 ? b1 : b3);
            }
        }
        // Element e: head g + 8 (e / 2), key key0 + 2 quad + e % 2.
        float logit[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            logit[e] = ((s[0][e] + s[1][e]) + (s[2][e] + s[3][e])) * kScale +
                       valid[key0 + 2 * quad + e % 2];
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float m = fmaxf(logit[2 * half], logit[2 * half + 1]);
            m       = fmaxf(m, __shfl_xor_sync(kFullWarpMask, m, 1));
            m       = fmaxf(m, __shfl_xor_sync(kFullWarpMask, m, 2));
            if (quad == 0) { warp_max[warp * kAttnHeadsPerCta + g + 8 * half] = m; }
        }
        __syncthreads();

        float scale_old[2];
        float p[4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int head = g + 8 * half;
            float m        = warp_max[head];
#pragma unroll
            for (int w = 1; w < kAttnWarps; ++w) {
                m = fmaxf(m, warp_max[w * kAttnHeadsPerCta + head]);
            }
            const float next = fmaxf(row_max[half], m);
            // A head with no valid key so far keeps a finite reference so exp yields zeros.
            const float ref = next == -INFINITY ? 0.0F : next;
            scale_old[half] = expf(row_max[half] - ref);
            row_max[half]   = next;
            p[2 * half]     = expf(logit[2 * half] - ref);
            p[2 * half + 1] = expf(logit[2 * half + 1] - ref);
            float sum       = p[2 * half] + p[2 * half + 1];
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            if (quad == 0) { warp_sum[warp * kAttnHeadsPerCta + head] = sum; }
            // P as the PV A operand (rows = heads, k = keys), split into BF16 high and low parts.
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(p[2 * half], p[2 * half + 1]);
            const float2 hf         = __bfloat1622float2(h2);
            const __nv_bfloat162 l2 =
                __floats2bfloat162_rn(p[2 * half] - hf.x, p[2 * half + 1] - hf.y);
            const int offset = head * kAttnPPitch + key0 + 2 * quad;
            *reinterpret_cast<__nv_bfloat162*>(p_hi + offset) = h2;
            *reinterpret_cast<__nv_bfloat162*>(p_lo + offset) = l2;
        }
#pragma unroll
        for (int n = 0; n < kAttnWarpDims / 8; ++n) {
            acc[n][0] *= scale_old[0];
            acc[n][1] *= scale_old[0];
            acc[n][2] *= scale_old[1];
            acc[n][3] *= scale_old[1];
        }
        __syncthreads();

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int head = g + 8 * half;
            float sum      = warp_sum[head];
#pragma unroll
            for (int w = 1; w < kAttnWarps; ++w) { sum += warp_sum[w * kAttnHeadsPerCta + head]; }
            row_sum[half] = row_sum[half] * scale_old[half] + sum;
        }
        // O += P V over this warp's 64 dimensions, four 16-key steps.
#pragma unroll
        for (int kstep = 0; kstep < kAttnChunk / 16; ++kstep) {
            const unsigned p_offset = 2U * static_cast<unsigned>((lane_id % 16) * kAttnPPitch +
                                                                 16 * kstep + 8 * (lane_id / 16));
            unsigned h0, h1, h2, h3, l0, l1, l2, l3;
            ldmatrix_x4(h0, h1, h2, h3, hi_base + p_offset);
            ldmatrix_x4(l0, l1, l2, l3, lo_base + p_offset);
#pragma unroll
            for (int pair = 0; pair < kAttnWarpDims / 16; ++pair) {
                const int n0 = kAttnWarpDims * warp + 16 * pair;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              k_base + 2U * static_cast<unsigned>((16 * kstep + (lane_id % 8) +
                                                                   8 * ((lane_id / 8) % 2)) *
                                                                      kAttnRowPitch +
                                                                  n0 + 8 * (lane_id / 16)));
                float* t0 = acc[2 * pair];
                float* t1 = acc[2 * pair + 1];
                mma_bf16(t0[0], t0[1], t0[2], t0[3], h0, h1, h2, h3, b0, b1);
                mma_bf16(t0[0], t0[1], t0[2], t0[3], l0, l1, l2, l3, b0, b1);
                mma_bf16(t1[0], t1[1], t1[2], t1[3], h0, h1, h2, h3, b2, b3);
                mma_bf16(t1[0], t1[1], t1[2], t1[3], l0, l1, l2, l3, b2, b3);
            }
        }
        __syncthreads();
    }
    // The key loop is done: dependents may launch (they wait for this grid before reading).
    if (thread == 0) { pdl::trigger_dependents(); }

    // Publish this CTA's unnormalized state: with S > 1 into its partial slot in the workspace
    // (the merging CTAs read it through L2), otherwise into shared memory over the dead key tile.
    float* const state =
        splits > 1 ? a.partials + static_cast<std::int64_t>(blockIdx.x) * kAttnPartialFloats
                   : o_state;
#pragma unroll
    for (int n = 0; n < kAttnWarpDims / 8; ++n) {
        const int col = kAttnWarpDims * warp + 8 * n + 2 * quad;
        *reinterpret_cast<float2*>(state + g * kSparseMqaHeadDim + col) =
            make_float2(acc[n][0], acc[n][1]);
        *reinterpret_cast<float2*>(state + (g + 8) * kSparseMqaHeadDim + col) =
            make_float2(acc[n][2], acc[n][3]);
    }
    if (warp == 0 && quad == 0) {
        float* rows                    = state + kAttnStateFloats;
        rows[g]                        = row_max[0];
        rows[g + 8]                    = row_max[1];
        rows[kAttnHeadsPerCta + g]     = row_sum[0];
        rows[kAttnHeadsPerCta + g + 8] = row_sum[1];
    }
    // With the Launch merge the CTA is done: the merge kernel reads the partials after its grid
    // dependency wait, which observes every store of this grid.
    if constexpr (Merge == SplitMerge::Cluster) {
        // The cluster barrier's release and acquire order the partial stores before every cluster
        // CTA's loads below.
        if (splits > 1) {
            detail::cluster_sync();
        } else {
            __syncthreads();
        }
        // Split s's state of this column and head group: global partials (read through L2, so no
        // stale L1 line of an earlier call is observed) or this CTA's shared memory.
        const float* const partials =
            splits > 1
                ? a.partials + static_cast<std::int64_t>(blockIdx.x - split) * kAttnPartialFloats
                : nullptr;
        const auto load_row = [&](int s, int index) {
            return splits > 1 ? __ldcg(partials +
                                       static_cast<std::int64_t>(s) * kAttnPartialFloats + index)
                              : o_state[index];
        };
        const auto load_slice = [&](int s, int index) {
            return splits > 1
                       ? __ldcg(reinterpret_cast<const float4*>(
                             partials + static_cast<std::int64_t>(s) * kAttnPartialFloats + index))
                       : *reinterpret_cast<const float4*>(o_state + index);
        };

        // This CTA's groups; unit u = 4 group + j holds dimensions 8 j .. 8 j + 7 of the group. The
        // loop bound is uniform, so every warp calls the quad quantizer convergently.
        const int unit_first = 4 * (kAttnGroups * split / splits);
        const int unit_last  = 4 * (kAttnGroups * (split + 1) / splits);
        for (int base = unit_first; base < unit_last; base += kAttnThreads) {
            const int unit = base + thread;
            merge_unit<QuantizedOut>(a, column, head0, unit, unit < unit_last, live, splits, rope,
                                     load_row, load_slice);
        }
    }
}

// The Launch merge of sparse_mqa_attention_kernel<QuantizedOut, SplitMerge::Launch> (a.splits > 1).
// Grid x = kAttnMergeCtas * 4 * T: CTA (m, g, t) = blockIdx.x as m + kAttnMergeCtas (g + 4 t)
// merges heads [16 g + 4 m, 16 g + 4 m + 4) of column t, thread i the quad unit 256 m + i
// (merge_unit), from the S partials of (g, t) in the workspace. Shared memory: the column's 32
// tail (cos, sin) pairs, published by one barrier.
//
// PDL: a programmatic dependent of the attention kernel; it waits for it before its first global
// access (positions and lanes included), and lets its own dependents launch right away, so a
// dependent must wait before reading the output.
template <bool QuantizedOut>
__global__ void __launch_bounds__(kAttnThreads) sparse_mqa_merge_kernel(SparseMqaArgs a) {
    __shared__ float2 rope[detail::kTailRopePairs];
    pdl::wait_for_dependencies();
    const int thread = static_cast<int>(threadIdx.x);
    if (thread == 0) { pdl::trigger_dependents(); }
    const int part     = static_cast<int>(blockIdx.x) % kAttnMergeCtas;
    const int pair     = static_cast<int>(blockIdx.x) / kAttnMergeCtas; // column * 4 + group
    const int group    = pair % kAttnHeadGroups;
    const int column   = pair / kAttnHeadGroups;
    const int position = a.positions[column];
    const bool live    = live_column(a, position, a.lanes[column]);
    if (thread < detail::kTailRopePairs) {
        float cosine = 1.0F;
        float sine   = 0.0F;
        if (live) { detail::tail_rope_cos_sin(a.freqs, position, thread, cosine, sine); }
        rope[thread] = make_float2(cosine, sine);
    }
    __syncthreads();
    const float* const partials =
        a.partials + static_cast<std::int64_t>(pair) * a.splits * kAttnPartialFloats;
    const auto load_row = [&](int s, int index) {
        return __ldcg(partials + static_cast<std::int64_t>(s) * kAttnPartialFloats + index);
    };
    const auto load_slice = [&](int s, int index) {
        return __ldcg(reinterpret_cast<const float4*>(
            partials + static_cast<std::int64_t>(s) * kAttnPartialFloats + index));
    };
    merge_unit<QuantizedOut>(a, column, kAttnHeadsPerCta * group, kAttnThreads * part + thread,
                             true, live, a.splits, rope, load_row, load_slice);
}

} // namespace ninfer::ops
