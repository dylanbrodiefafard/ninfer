#pragma once

// ninfer::ops - sparse multi-query attention with an attention sink
// (sparse_mqa_attention, include/ninfer/ops/sparse_mqa.h).
//
// Mapping. Grid x = Splits * 4 * T: CTA (s, g, t) = blockIdx.x as s + Splits (g + 4 t) handles
// heads [16 g, 16 g + 16) of column t over key split s; with Splits > 1 the Splits CTAs of one
// (g, t) form a thread block cluster. Block: 8 warps. A column has 128 + n key slots: slot j < 128
// is window position p - 127 + j, slot 128 + e is selection entry e; split s owns slots
// [N s / Splits, N (s + 1) / Splits). Warp w owns output dimensions [64 w, 64 w + 64).
//
// Per 16-slot chunk: the CTA decodes the 16 rows exactly into BF16 (k_tile) from raw bytes it
// fetched into registers during the previous chunk, issues the next chunk's fetch, each warp forms
// the partial logits of its 64 dimensions with m16n8k16 BF16 MMA (A = rotated query, B = keys), the
// eight partials meet in shared memory (s_partial) and every warp sums them in the same order, so
// all warps hold identical logits, maxima and sums. The probabilities (split into BF16 high and
// low parts) multiply the same tile as values (V = K, ldmatrix.trans), accumulating FP32
// O[16 heads, 64 dims] per warp. Barriers: after the query load, after each chunk's decode,
// after the partial logits are published, and before the next chunk overwrites the tile.
//
// Finalization. Each warp stores its unnormalized O and the CTA stores its row maxima and sums in
// shared memory (o_state, overlaying the dead query and key tiles). With Splits > 1 a cluster
// barrier publishes them and CTA s merges dimensions [64 s, 64 s + 64) of all Splits CTAs through
// distributed shared memory; with Splits = 1 the CTA merges all 512 dimensions itself. Thread
// i < 128 handles head i / 8 and 8 consecutive dimensions; the merge adds the sink to the
// denominator, applies the inverse rotation to the tail (dimensions 448..511, which lie in one
// 64-wide slice) and writes BF16 or the I8G32 codec (an aligned quad of threads holds one 32-row
// group, the layout of i8g32_quantize_quad). A final cluster barrier keeps every CTA's shared
// memory alive until the remote reads complete.
//
// Shared memory: q_tile BF16 [16][520], k_tile BF16 [16][520] (rows padded by 16 bytes so
// ldmatrix row addresses fall in distinct banks), s_partial FP32 [8][16][16], key validity [16],
// then o_state FP32 [16][512] over the start of the region plus row maxima and sums [2][16].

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
inline constexpr int kAttnChunk       = 16;
inline constexpr int kAttnRowPitch    = kSparseMqaHeadDim + 8; // BF16 elements
inline constexpr int kAttnTileBytes   = kAttnHeadsPerCta * kAttnRowPitch * 2;
inline constexpr int kAttnStateFloats = kAttnHeadsPerCta * kSparseMqaHeadDim;
inline constexpr int kAttnSmemBytes   = 2 * kAttnTileBytes +
                                        kAttnWarps * kAttnHeadsPerCta * kAttnChunk * 4 +
                                        kAttnChunk * 4 + 2 * kAttnHeadsPerCta * 4;
static_assert(kAttnStateFloats * 4 <= 2 * kAttnTileBytes);

struct SparseMqaArgs {
    const __nv_bfloat16* q;
    const std::int32_t* positions;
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
    // Output: BF16 [512, 64, T] or I8G32 [32768, T].
    __nv_bfloat16* out_bf16;
    std::uint8_t* out_codes;
    float2* out_params;
    std::int64_t out_capacity;
};

// The raw bytes of one 16-element group of a key row, fetched ahead of its decode: the codes (16
// E4M3 bytes of a window row, or 8 nibble bytes of a main row in .x/.y) and the group's scale byte.
enum class KeyKind : std::uint32_t { Invalid, Window, Main };

struct KeyGroupRaw {
    uint4 codes;
    std::uint32_t scale;
    KeyKind kind;
};

__device__ __forceinline__ KeyGroupRaw fetch_key_group(const std::uint8_t* row, bool window,
                                                       int group) {
    if (row == nullptr) { return {make_uint4(0U, 0U, 0U, 0U), 0U, KeyKind::Invalid}; }
    if (window) {
        return {*reinterpret_cast<const uint4*>(row + 16 * group), row[kSwaRowDim + group / 2],
                KeyKind::Window};
    }
    const uint2 codes = *reinterpret_cast<const uint2*>(row + 8 * group);
    return {make_uint4(codes.x, codes.y, 0U, 0U), row[kMainKvRowDim / 2 + group], KeyKind::Main};
}

// Decodes a fetched group into eight BF16 pairs (exact); an invalid group decodes to zeros.
__device__ __forceinline__ void decode_key_group(const KeyGroupRaw& raw, __nv_bfloat162 (&out)[8]) {
    const std::uint32_t words[4] = {raw.codes.x, raw.codes.y, raw.codes.z, raw.codes.w};
    if (raw.kind == KeyKind::Window) {
        const float scale = detail::ue8m0_value(raw.scale);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t word = words[i / 2] >> (16 * (i % 2));
            out[i] = __floats2bfloat162_rn(detail::e4m3_value(word & 0xFFU) * scale,
                                           detail::e4m3_value((word >> 8) & 0xFFU) * scale);
        }
    } else if (raw.kind == KeyKind::Main) {
        const float scale = detail::e4m3_value(raw.scale);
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

// The row of key slot j of a column, or null when the slot is invalid. *window is set when the
// row is a sliding-window row.
__device__ __forceinline__ const std::uint8_t*
key_row(const SparseMqaArgs& a, int column, int position, int lane, int slot, bool* window) {
    if (slot < kSparseMqaWindow) {
        *window       = true;
        const int key = position - (kSparseMqaWindow - 1) + slot;
        if (key < 0) { return nullptr; }
        if (a.staging != nullptr && key >= a.staging_start) {
            const int index = key - a.staging_start;
            return index < a.staging_rows
                       ? a.staging + static_cast<std::int64_t>(index) * a.staging_stride
                       : nullptr;
        }
        return a.ring + static_cast<std::int64_t>(lane) * a.ring_lane_stride +
               static_cast<std::int64_t>(key & kSwaRingMask) * kSwaRowBytes;
    }
    *window = false;
    const int row =
        a.topk[static_cast<std::int64_t>(column) * a.selected + slot - kSparseMqaWindow];
    if (row < 0 || row >= (position + 1) / a.ratio || lane >= a.table_lanes) { return nullptr; }
    const int rows_per_page = kCompressedPageTokens / a.ratio;
    const int page =
        compressed_page(a.tables, a.logical_pages, a.physical_pages, lane, row, rows_per_page);
    if (page < 0) { return nullptr; }
    return a.main + static_cast<std::int64_t>(page) * a.main_page_stride +
           static_cast<std::int64_t>(row % rows_per_page) * kMainKvRowBytes;
}

template <int Splits, bool QuantizedOut>
__global__ void __launch_bounds__(kAttnThreads) sparse_mqa_attention_kernel(SparseMqaArgs a) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* q_tile    = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* k_tile    = reinterpret_cast<__nv_bfloat16*>(smem + kAttnTileBytes);
    auto* s_partial = reinterpret_cast<float*>(smem + 2 * kAttnTileBytes);
    auto* valid = reinterpret_cast<float*>(s_partial + kAttnWarps * kAttnHeadsPerCta * kAttnChunk);
    auto* row_state = valid + kAttnChunk; // [2][16]: maxima, sums
    auto* o_state   = reinterpret_cast<float*>(smem);

    const int thread   = static_cast<int>(threadIdx.x);
    const int lane_id  = thread % 32;
    const int warp     = thread / 32;
    const int split    = static_cast<int>(blockIdx.x) % Splits;
    const int group    = (static_cast<int>(blockIdx.x) / Splits) % kAttnHeadGroups;
    const int column   = static_cast<int>(blockIdx.x) / (Splits * kAttnHeadGroups);
    const int position = a.positions[column];
    const int lane     = a.lanes[column];
    const bool live    = position >= 0 && lane >= 0 && lane < a.ring_lanes;
    const int head0    = kAttnHeadsPerCta * group;

    if (live) {
        // Query: 16 heads x 512 BF16, rotated in FP32 and rounded back to BF16.
        for (int unit = thread; unit < kAttnHeadsPerCta * kSparseMqaHeadDim / 8;
             unit += kAttnThreads) {
            const int head  = unit / (kSparseMqaHeadDim / 8);
            const int first = 8 * (unit % (kSparseMqaHeadDim / 8));
            const uint4 raw = *reinterpret_cast<const uint4*>(
                a.q +
                (static_cast<std::int64_t>(column) * kSparseMqaHeads + head0 + head) *
                    kSparseMqaHeadDim +
                first);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(pairs[i]);
                v[2 * i]       = f.x;
                v[2 * i + 1]   = f.y;
            }
            rotate_lane_tail(v, first, kSparseMqaHeadDim - detail::kTailRopeDims, position, a.freqs,
                             false);
            uint4 packed;
            auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
            *reinterpret_cast<uint4*>(q_tile + head * kAttnRowPitch + first) = packed;
        }
    }
    __syncthreads();

    // Online-softmax state of rows g = lane / 4 and g + 8 (identical in every warp).
    const int g                     = lane_id / 4;
    float row_max[2]                = {-INFINITY, -INFINITY};
    float row_sum[2]                = {0.0F, 0.0F};
    float acc[kAttnWarpDims / 8][4] = {};
    const int slots                 = kSparseMqaWindow + a.selected;
    const int begin                 = live ? slots * split / Splits : 0;
    const int end                   = live ? slots * (split + 1) / Splits : 0;
    constexpr float kScale          = 0.044194173824159216F; // 1 / sqrt(512)
    const auto q_base               = static_cast<unsigned>(__cvta_generic_to_shared(q_tile));
    const auto k_base               = static_cast<unsigned>(__cvta_generic_to_shared(k_tile));

    // Key groups of a chunk: unit thread + 256 i (i < kGroupsPerThread) is group unit % 32 of key
    // unit / 32.
    constexpr int kGroupsPerThread = kAttnChunk * 32 / kAttnThreads;
    KeyGroupRaw raw[kGroupsPerThread];
    const auto fetch_chunk = [&](int chunk) {
#pragma unroll
        for (int i = 0; i < kGroupsPerThread; ++i) {
            const int unit = thread + kAttnThreads * i;
            const int slot = chunk + unit / 32;
            bool window    = true;
            const std::uint8_t* row =
                slot < end ? key_row(a, column, position, lane, slot, &window) : nullptr;
            raw[i] = fetch_key_group(row, window, unit % 32);
        }
    };
    if (begin < end) { fetch_chunk(begin); }

    for (int chunk = begin; chunk < end; chunk += kAttnChunk) {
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
        if (chunk + kAttnChunk < end) { fetch_chunk(chunk + kAttnChunk); }
        __syncthreads();

        // Partial logits over this warp's 64 dimensions: two 8-key tiles.
        float s[2][4] = {};
#pragma unroll
        for (int step = 0; step < kAttnWarpDims / 16; ++step) {
            const int k0 = kAttnWarpDims * warp + 16 * step;
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        q_base + 2U * static_cast<unsigned>((lane_id % 16) * kAttnRowPitch + k0 +
                                                            8 * (lane_id / 16)));
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3,
                        k_base + 2U * static_cast<unsigned>(((lane_id % 8) + 8 * (lane_id / 16)) *
                                                                kAttnRowPitch +
                                                            k0 + 8 * ((lane_id / 8) % 2)));
            mma_bf16(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1);
            mma_bf16(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3);
        }
        float* mine = s_partial + warp * kAttnHeadsPerCta * kAttnChunk;
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int col                        = 8 * tile + 2 * (lane_id % 4);
            mine[g * kAttnChunk + col]           = s[tile][0];
            mine[g * kAttnChunk + col + 1]       = s[tile][1];
            mine[(g + 8) * kAttnChunk + col]     = s[tile][2];
            mine[(g + 8) * kAttnChunk + col + 1] = s[tile][3];
        }
        __syncthreads();
        float logit[2][4];
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = g + 8 * (e / 2);
                const int col = 8 * tile + 2 * (lane_id % 4) + (e % 2);
                float total   = 0.0F;
#pragma unroll
                for (int w = 0; w < kAttnWarps; ++w) {
                    total += s_partial[(w * kAttnHeadsPerCta + row) * kAttnChunk + col];
                }
                logit[tile][e] = total * kScale + valid[col];
            }
        }
        float scale_old[2];
        float p[2][4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float m          = fmaxf(fmaxf(logit[0][2 * half], logit[0][2 * half + 1]),
                                     fmaxf(logit[1][2 * half], logit[1][2 * half + 1]));
            m                = fmaxf(m, __shfl_xor_sync(kFullWarpMask, m, 1));
            m                = fmaxf(m, __shfl_xor_sync(kFullWarpMask, m, 2));
            const float next = fmaxf(row_max[half], m);
            // A row with no valid key so far keeps a finite reference so exp yields zeros.
            const float ref = next == -INFINITY ? 0.0F : next;
            scale_old[half] = expf(row_max[half] - ref);
            row_max[half]   = next;
            float sum       = 0.0F;
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    p[tile][2 * half + e] = expf(logit[tile][2 * half + e] - ref);
                    sum += p[tile][2 * half + e];
                }
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            row_sum[half] = row_sum[half] * scale_old[half] + sum;
        }
#pragma unroll
        for (int n = 0; n < kAttnWarpDims / 8; ++n) {
            acc[n][0] *= scale_old[0];
            acc[n][1] *= scale_old[0];
            acc[n][2] *= scale_old[1];
            acc[n][3] *= scale_old[1];
        }
        // P as the A operand (rows = heads, k = 16 keys), split into BF16 high and low parts.
        unsigned hi[4];
        unsigned lo[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tile          = r / 2;
            const int e             = 2 * (r % 2);
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(p[tile][e], p[tile][e + 1]);
            const float2 hf         = __bfloat1622float2(h2);
            const __nv_bfloat162 l2 =
                __floats2bfloat162_rn(p[tile][e] - hf.x, p[tile][e + 1] - hf.y);
            hi[r] = *reinterpret_cast<const unsigned*>(&h2);
            lo[r] = *reinterpret_cast<const unsigned*>(&l2);
        }
#pragma unroll
        for (int pair = 0; pair < kAttnWarpDims / 16; ++pair) {
            const int n0 = kAttnWarpDims * warp + 16 * pair;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3,
                          k_base +
                              2U * static_cast<unsigned>(((lane_id % 8) + 8 * ((lane_id / 8) % 2)) *
                                                             kAttnRowPitch +
                                                         n0 + 8 * (lane_id / 16)));
            float* t0 = acc[2 * pair];
            float* t1 = acc[2 * pair + 1];
            mma_bf16(t0[0], t0[1], t0[2], t0[3], hi[0], hi[1], hi[2], hi[3], b0, b1);
            mma_bf16(t0[0], t0[1], t0[2], t0[3], lo[0], lo[1], lo[2], lo[3], b0, b1);
            mma_bf16(t1[0], t1[1], t1[2], t1[3], hi[0], hi[1], hi[2], hi[3], b2, b3);
            mma_bf16(t1[0], t1[1], t1[2], t1[3], lo[0], lo[1], lo[2], lo[3], b2, b3);
        }
        __syncthreads();
    }

    // Publish this CTA's unnormalized state (the tiles are dead after the last barrier).
#pragma unroll
    for (int n = 0; n < kAttnWarpDims / 8; ++n) {
        const int col                            = kAttnWarpDims * warp + 8 * n + 2 * (lane_id % 4);
        o_state[g * kSparseMqaHeadDim + col]     = acc[n][0];
        o_state[g * kSparseMqaHeadDim + col + 1] = acc[n][1];
        o_state[(g + 8) * kSparseMqaHeadDim + col]     = acc[n][2];
        o_state[(g + 8) * kSparseMqaHeadDim + col + 1] = acc[n][3];
    }
    if (warp == 0 && lane_id % 4 == 0) {
        row_state[g]                        = row_max[0];
        row_state[g + 8]                    = row_max[1];
        row_state[kAttnHeadsPerCta + g]     = row_sum[0];
        row_state[kAttnHeadsPerCta + g + 8] = row_sum[1];
    }
    if constexpr (Splits > 1) {
        detail::cluster_sync();
    } else {
        __syncthreads();
    }

    // The merge uses warps 0..3 (thread i: head i / 8, eight dimensions of a 64-wide slice).
    constexpr int kSlices = Splits > 1 ? 1 : kSparseMqaHeadDim / 64;
    const int head        = thread / 8;
    for (int slice = 0; slice < kSlices && thread < 128; ++slice) {
        const int first = 64 * (Splits > 1 ? split : slice) + 8 * (thread % 8);
        float o[8]      = {};
        if (live) {
            const auto remote = [&](float* local, int rank) -> const float* {
                if constexpr (Splits > 1) {
                    return detail::cluster_map(local, rank);
                } else {
                    (void)rank;
                    return local;
                }
            };
            float merged_max = a.sinks[head0 + head];
            for (int s = 0; s < Splits; ++s) {
                merged_max = fmaxf(merged_max, remote(row_state, s)[head]);
            }
            float denominator = expf(a.sinks[head0 + head] - merged_max);
            for (int s = 0; s < Splits; ++s) {
                const float* rows  = remote(row_state, s);
                const float weight = expf(rows[head] - merged_max);
                denominator        = fmaf(weight, rows[kAttnHeadsPerCta + head], denominator);
                const auto* src = reinterpret_cast<const float4*>(remote(o_state, s) +
                                                                  head * kSparseMqaHeadDim + first);
                const float4 x0 = src[0];
                const float4 x1 = src[1];
                o[0]            = fmaf(weight, x0.x, o[0]);
                o[1]            = fmaf(weight, x0.y, o[1]);
                o[2]            = fmaf(weight, x0.z, o[2]);
                o[3]            = fmaf(weight, x0.w, o[3]);
                o[4]            = fmaf(weight, x1.x, o[4]);
                o[5]            = fmaf(weight, x1.y, o[5]);
                o[6]            = fmaf(weight, x1.z, o[6]);
                o[7]            = fmaf(weight, x1.w, o[7]);
            }
            const float inverse = 1.0F / denominator;
#pragma unroll
            for (int i = 0; i < 8; ++i) { o[i] *= inverse; }
            rotate_lane_tail(o, first, kSparseMqaHeadDim - detail::kTailRopeDims, position, a.freqs,
                             true);
        }
        const std::int64_t flat =
            static_cast<std::int64_t>(head0 + head) * kSparseMqaHeadDim + first; // row of [32768]
        if constexpr (QuantizedOut) {
            const detail::I8G32QuadGroup q = detail::i8g32_quantize_quad(o);
            const std::int64_t group_index = flat / detail::kI8G32GroupRows;
            const std::int64_t slot        = group_index * a.out_capacity + column;
            reinterpret_cast<uint2*>(a.out_codes)[slot * 4 + (thread & 3)] =
                make_uint2(q.codes[0], q.codes[1]);
            if ((thread & 3) == 0) { a.out_params[slot] = make_float2(q.scale, q.scaled_sum); }
        } else {
            uint4 packed;
            auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]); }
            *reinterpret_cast<uint4*>(
                a.out_bf16 +
                static_cast<std::int64_t>(column) * kSparseMqaHeads * kSparseMqaHeadDim + flat) =
                packed;
        }
    }
    if constexpr (Splits > 1) { detail::cluster_sync(); }
}

} // namespace ninfer::ops
