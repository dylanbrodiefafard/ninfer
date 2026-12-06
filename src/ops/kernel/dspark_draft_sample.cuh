#pragma once

// Implements: include/ninfer/ops/dspark_draft_sample.h
// Match: V = 129280, Markov rank 256, hidden 5120, block 5, 1 <= B <= kDsparkMaxBatch, 16-byte
// aligned tensors (the wrapper validates the host-visible preconditions; the caller keeps every
// anchor in the vocabulary).

#include "ninfer/ops/dspark_draft_sample.h"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kDsparkScoreThreads = 256;
inline constexpr int kDsparkScoreWarps   = kDsparkScoreThreads / 32;
// Rows of W2 one score CTA covers, and the CTAs of one hop (the last covers 256 rows).
inline constexpr int kDsparkChunkRows = 512;
inline constexpr int kDsparkChunks    = (kDsparkVocab + kDsparkChunkRows - 1) / kDsparkChunkRows;
// Rows one warp scores per iteration: four lanes per row, each owning 64 of the 256 ranks.
inline constexpr int kDsparkWarpRows = 8;
// 16-byte groups (eight BF16 ranks) per Markov row, and those each of the four lanes reads.
inline constexpr int kDsparkRowGroups    = kDsparkMarkovRank / 8;
inline constexpr int kDsparkLaneGroups   = kDsparkRowGroups / 4;
inline constexpr int kDsparkMergeThreads = 256;
inline constexpr int kDsparkCopies       = 4;
// Chunk candidates of one row (lane) the merge reduces, and those one merge thread holds.
inline constexpr int kDsparkMergeKeys = kDsparkChunks * kDsparkCandidates;
inline constexpr int kDsparkMergeItems =
    (kDsparkMergeKeys + kDsparkMergeThreads - 1) / kDsparkMergeThreads;
static_assert(kDsparkVocab - (kDsparkChunks - 1) * kDsparkChunkRows >= kDsparkCandidates);
static_assert(kDsparkChunkRows % (kDsparkScoreWarps * kDsparkWarpRows) == 0);
static_assert(kDsparkChunkRows % 32 == 0 && kDsparkMergeItems == 16);

// Selection key whose unsigned order is the candidate order (greater value first, lower id first
// among equal values): bits 63..32 the order-preserving image of the FP32 value (-0 folded onto
// +0), bits 31..0 the complemented id. NaN maps to 0, which no live value reaches (the image of
// -inf is 0x007fffff), so NaN is never selected while 16 other values exist; ids are distinct,
// so distinct rows have distinct keys.
__device__ __forceinline__ std::uint64_t dspark_key(float value, int id) {
    if (value != value) { return 0; }
    if (value == 0.0f) { value = 0.0f; }
    const unsigned int bits  = __float_as_uint(value);
    const unsigned int order = (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
    return (static_cast<std::uint64_t>(order) << 32) | static_cast<std::uint32_t>(~id);
}

// Inverse of dspark_key; the empty key 0 decodes to id 0 at -inf (probability zero).
__device__ __forceinline__ void dspark_unkey(std::uint64_t key, float& value, int& id) {
    if (key == 0) {
        value = -CUDART_INF_F;
        id    = 0;
        return;
    }
    const auto order = static_cast<unsigned int>(key >> 32);
    value            = __uint_as_float((order & 0x80000000u) != 0 ? (order & 0x7fffffffu) : ~order);
    id               = static_cast<int>(~static_cast<std::uint32_t>(key));
}

__device__ __forceinline__ std::uint64_t dspark_warp_max(std::uint64_t key) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xffffffffu, key, offset);
        key                       = other > key ? other : key;
    }
    return key;
}

// The input token y_i of row b for hop i: the anchor for hop 0, else the previous hop's draft.
__device__ __forceinline__ int dspark_hop_token(const int* __restrict__ anchors,
                                                const int* __restrict__ drafts, int hops, int hop,
                                                int b) {
    return hop == 0 ? anchors[b] : drafts[(hop - 1) + b * hops];
}

/**
 * Score and chunk top-16 of one hop for every row.
 *
 * Grid: kDsparkChunks CTAs, CTA c covering Markov rows [512 c, min(512 c + 512, V)). Block: 256
 * threads (8 warps). Dynamic shared memory (dspark_markov_topk_shared_bytes): emb FP32
 * [MaxBatch][256] (each row's W1[:, y_i]) followed by z FP32 [MaxBatch][512], 3 KiB per row:
 * 36 KiB for the twelve-row tile, 48 KiB for sixteen and 60 KiB for twenty (above the 48 KiB
 * default, so its launcher raises the kernel's limit; one CTA fits an SM's 100 KiB). Each wider
 * tile serves only the batches the narrower one cannot, so B <= 12 and B <= 16 keep their register
 * and shared-memory footprint. Phase 1: thread k stages rank k of every row's embedding;
 * __syncthreads. Phase 2: warp w scores rows base + g (base = 8 w + 64 j, g = lane / 4) with
 * lane quarter q = lane % 4 reading the 16-byte groups 4 m + q (m < 8) of the W2 row, so the
 * eight rows of a warp read one contiguous 4 KiB span; the four quarter sums of each batch row
 * reduce by two xor shuffles, and quarter 0 adds U and stores z. The embedding reads of the four
 * quarters fall in disjoint banks. __syncthreads. Phase 3: warp w selects the top 16 keys of rows
 * b = w, w + 8 from z (16 keys per lane, 16 warp-max rounds) into cand[c][b][0..15], rank order.
 * The W2 row offset v * 32 (uint4) stays below 2^22; U's column offset (i + 5 b) V below 2^24.
 */
template <int MaxBatch>
constexpr std::size_t dspark_markov_topk_shared_bytes() {
    return static_cast<std::size_t>(MaxBatch) * (kDsparkMarkovRank + kDsparkChunkRows) *
           sizeof(float);
}

template <int MaxBatch>
__global__ void __launch_bounds__(kDsparkScoreThreads)
    dspark_markov_topk_kernel(const float* __restrict__ head_logits,
                              const uint4* __restrict__ markov_head,
                              const __nv_bfloat16* __restrict__ markov_embed,
                              const int* __restrict__ anchors, const int* __restrict__ drafts,
                              int hops, int hop, int batch, std::uint64_t* __restrict__ cand) {
    extern __shared__ float4 dspark_score_shared[];
    auto* emb = reinterpret_cast<float4(*)[kDsparkMarkovRank / 4]>(dspark_score_shared);
    auto* z   = reinterpret_cast<float (*)[kDsparkChunkRows]>(dspark_score_shared +
                                                              MaxBatch * (kDsparkMarkovRank / 4));
    const int tid   = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x);
    const int row0  = chunk * kDsparkChunkRows;
    const int rows  = min(kDsparkChunkRows, kDsparkVocab - row0);

    float* emb_scalar = reinterpret_cast<float*>(emb);
    for (int b = 0; b < batch; ++b) {
        const int y = dspark_hop_token(anchors, drafts, hops, hop, b);
        emb_scalar[b * kDsparkMarkovRank + tid] =
            __bfloat162float(markov_embed[static_cast<std::int64_t>(y) * kDsparkMarkovRank + tid]);
    }
    __syncthreads();

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int q    = lane % 4;
    const int g    = lane / 4;
    for (int base = warp * kDsparkWarpRows; base < kDsparkChunkRows;
         base += kDsparkScoreWarps * kDsparkWarpRows) {
        const int local = base + g;
        float acc[MaxBatch];
#pragma unroll
        for (int b = 0; b < MaxBatch; ++b) { acc[b] = 0.0f; }
        if (local < rows) {
            const uint4* row =
                markov_head + static_cast<std::int64_t>(row0 + local) * kDsparkRowGroups;
#pragma unroll
            for (int m = 0; m < kDsparkLaneGroups; ++m) {
                const int group    = 4 * m + q;
                const uint4 packed = row[group];
                const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
                const float2 w01   = __bfloat1622float2(pairs[0]);
                const float2 w23   = __bfloat1622float2(pairs[1]);
                const float2 w45   = __bfloat1622float2(pairs[2]);
                const float2 w67   = __bfloat1622float2(pairs[3]);
#pragma unroll
                for (int b = 0; b < MaxBatch; ++b) {
                    if (b < batch) {
                        const float4 e0 = emb[b][2 * group];
                        const float4 e1 = emb[b][2 * group + 1];
                        acc[b]          = fmaf(w01.x, e0.x, acc[b]);
                        acc[b]          = fmaf(w01.y, e0.y, acc[b]);
                        acc[b]          = fmaf(w23.x, e0.z, acc[b]);
                        acc[b]          = fmaf(w23.y, e0.w, acc[b]);
                        acc[b]          = fmaf(w45.x, e1.x, acc[b]);
                        acc[b]          = fmaf(w45.y, e1.y, acc[b]);
                        acc[b]          = fmaf(w67.x, e1.z, acc[b]);
                        acc[b]          = fmaf(w67.y, e1.w, acc[b]);
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MaxBatch; ++b) {
            if (b < batch) {
                acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
                acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
            }
        }
        if (q == 0 && local < rows) {
            const int v = row0 + local;
#pragma unroll
            for (int b = 0; b < MaxBatch; ++b) {
                if (b < batch) {
                    z[b][local] =
                        acc[b] + head_logits[static_cast<std::int64_t>(hop + kDsparkBlock * b) *
                                                 kDsparkVocab +
                                             v];
                }
            }
        }
    }
    __syncthreads();

    for (int b = warp; b < batch; b += kDsparkScoreWarps) {
        std::uint64_t keys[kDsparkChunkRows / 32];
#pragma unroll
        for (int k = 0; k < kDsparkChunkRows / 32; ++k) {
            const int local = lane + 32 * k;
            keys[k]         = local < rows ? dspark_key(z[b][local], row0 + local) : 0;
        }
        std::uint64_t* out =
            cand + (static_cast<std::int64_t>(chunk) * batch + b) * kDsparkCandidates;
        for (int r = 0; r < kDsparkCandidates; ++r) {
            std::uint64_t best = 0;
#pragma unroll
            for (int k = 0; k < kDsparkChunkRows / 32; ++k) {
                best = keys[k] > best ? keys[k] : best;
            }
            best = dspark_warp_max(best);
            if (lane == 0) { out[r] = best; }
            // Keys are distinct, so only the owner clears (a zero best clears nothing live).
#pragma unroll
            for (int k = 0; k < kDsparkChunkRows / 32; ++k) {
                if (keys[k] == best) { keys[k] = 0; }
            }
        }
    }
}

/**
 * Merge, draw and confidence of one hop.
 *
 * Grid: B CTAs, CTA b owning row b. Block: 256 threads (8 warps). Thread t holds the chunk keys
 * t + 256 k (k < 16) of row b; 16 rounds each take the block maximum (warp max, then warp 0 over
 * the eight warp maxima in warp_best) into top[r], separated by two __syncthreads, and its owner
 * clears it. The confidence logit is a block sum (FP32) over the collapsed hidden column
 * h[k] = sum_j pre[j] X_j[k] (the four residual copies) and the embedding row, merged in fixed
 * order through red[8]. Thread 0 then forms q, draws the token
 * and writes the hop's outputs; the next hop's launches read drafts[i, b] after this kernel
 * completes (stream order).
 */
__global__ void __launch_bounds__(kDsparkMergeThreads) dspark_draft_merge_kernel(
    const std::uint64_t* __restrict__ cand, const float* __restrict__ residual,
    const float* __restrict__ pre, const __nv_bfloat16* __restrict__ markov_embed,
    const float* __restrict__ confidence, const int* __restrict__ anchors,
    const int* __restrict__ positions, const SamplingConfig* __restrict__ configs, int hops,
    int hop, int batch, int* __restrict__ drafts, int* __restrict__ selector_ids,
    float* __restrict__ selector_q, float* __restrict__ confidence_logits) {
    __shared__ std::uint64_t warp_best[kDsparkMergeThreads / 32];
    __shared__ std::uint64_t top[kDsparkCandidates];
    __shared__ float red[kDsparkMergeThreads / 32];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int b    = static_cast<int>(blockIdx.x);

    std::uint64_t keys[kDsparkMergeItems];
#pragma unroll
    for (int k = 0; k < kDsparkMergeItems; ++k) {
        const int index = tid + kDsparkMergeThreads * k;
        keys[k]         = 0;
        if (index < kDsparkMergeKeys) {
            const int chunk = index / kDsparkCandidates;
            keys[k] = cand[(static_cast<std::int64_t>(chunk) * batch + b) * kDsparkCandidates +
                           index % kDsparkCandidates];
        }
    }
    for (int r = 0; r < kDsparkCandidates; ++r) {
        std::uint64_t best = 0;
#pragma unroll
        for (int k = 0; k < kDsparkMergeItems; ++k) { best = keys[k] > best ? keys[k] : best; }
        best = dspark_warp_max(best);
        if (lane == 0) { warp_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            std::uint64_t block = lane < kDsparkMergeThreads / 32 ? warp_best[lane] : 0;
            block               = dspark_warp_max(block);
            if (lane == 0) { top[r] = block; }
        }
        __syncthreads();
        const std::uint64_t chosen = top[r];
#pragma unroll
        for (int k = 0; k < kDsparkMergeItems; ++k) {
            if (keys[k] == chosen) { keys[k] = 0; }
        }
    }

    // c_i = w_c[0:5120] . h + w_c[5120:5376] . W1[:, y_i], h = sum_j pre[j] X_j of the column.
    const int y         = dspark_hop_token(anchors, drafts, hops, hop, b);
    const auto column   = static_cast<std::int64_t>(hop + kDsparkBlock * b);
    const float* copies = residual + column * kDsparkCopies * kDsparkHidden;
    const float* mix    = pre + column * kDsparkCopies;
    const float mix0 = mix[0], mix1 = mix[1], mix2 = mix[2], mix3 = mix[3];
    float partial = 0.0f;
    for (int k = tid; k < kDsparkHidden; k += kDsparkMergeThreads) {
        float h = mix0 * copies[k];
        h       = fmaf(mix1, copies[kDsparkHidden + k], h);
        h       = fmaf(mix2, copies[2 * kDsparkHidden + k], h);
        h       = fmaf(mix3, copies[3 * kDsparkHidden + k], h);
        partial = fmaf(confidence[k], h, partial);
    }
    partial =
        fmaf(confidence[kDsparkHidden + tid],
             __bfloat162float(markov_embed[static_cast<std::int64_t>(y) * kDsparkMarkovRank + tid]),
             partial);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_xor_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) { red[warp] = partial; }
    __syncthreads();
    if (tid != 0) { return; }

    float logit = 0.0f;
    for (int w = 0; w < kDsparkMergeThreads / 32; ++w) { logit += red[w]; }
    const SamplingConfig config = configs[b];
    const float temperature = config.p_less != 0 ? config.draft_temperature : config.temperature;
    float value[kDsparkCandidates];
    int id[kDsparkCandidates];
    for (int c = 0; c < kDsparkCandidates; ++c) { dspark_unkey(top[c], value[c], id[c]); }
    float weight[kDsparkCandidates];
    int pick            = 0;
    const float inverse = 1.0f / temperature;
    // A degenerate law (no finite leading candidate, or a temperature whose inverse overflows)
    // draws greedily.
    if (temperature > 0.0f && isfinite(inverse) && isfinite(value[0])) {
        float sum = 0.0f;
        for (int c = 0; c < kDsparkCandidates; ++c) {
            weight[c] = expf((value[c] - value[0]) * inverse);
            sum += weight[c];
        }
        const float u = sampling_uniform(config.seed, positions[b] + 1, kDsparkDraftSamplePurpose,
                                         static_cast<unsigned int>(hop));
        const float goal = u * sum;
        float run        = 0.0f;
        pick             = kDsparkCandidates - 1;
        for (int c = 0; c < kDsparkCandidates; ++c) {
            run += weight[c];
            if (goal < run) {
                pick = c;
                break;
            }
        }
        for (int c = 0; c < kDsparkCandidates; ++c) { weight[c] /= sum; }
    } else {
        for (int c = 0; c < kDsparkCandidates; ++c) { weight[c] = c == 0 ? 1.0f : 0.0f; }
    }
    const std::int64_t at = hop + static_cast<std::int64_t>(b) * hops;
    drafts[at]            = id[pick];
    confidence_logits[at] = logit;
    for (int c = 0; c < kDsparkCandidates; ++c) {
        selector_ids[at * kDsparkCandidates + c] = id[c];
        selector_q[at * kDsparkCandidates + c]   = weight[c];
    }
}

} // namespace ninfer::ops
