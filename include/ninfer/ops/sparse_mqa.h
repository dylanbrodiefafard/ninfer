#pragma once

// ninfer::ops - sparse multi-query attention over a sliding window and top-k selected compressed
// KV rows (DeepSeek-V4.1-Flash geometry), its persistent state transitions and its indexer.
//
// Geometry: 64 query heads of width 512 attend one shared 512-wide KV head whose rows serve as
// both keys and values. A query at position p sees the sliding-window rows of positions
// [max(0, p - 127), p] of its lane and, in layers with a compressed source of ratio r in {1, 2},
// the compressed rows i < floor((p + 1) / r) that its indexer selects (at most 512). The rotary
// embedding acts on the trailing 64 dimensions of every 512-wide row (and of every 128-wide
// indexer head) as 32 interleaved pairs (2 j, 2 j + 1), j < 32, of those dimensions.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/kv_state_codec.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kSparseMqaHeads   = 64;
inline constexpr std::int32_t kSparseMqaHeadDim = 512;
inline constexpr std::int32_t kSparseMqaWindow  = 128;
// The block window of sparse_mqa_block_attention: 128 committed rows and the 5 rows of a DSpark
// draft block.
inline constexpr std::int32_t kSparseMqaBlockWindow  = kSparseMqaWindow + 5;
inline constexpr std::int32_t kSwaRingSlots          = 256;
inline constexpr std::int32_t kSwaNormalizedQueryDim = 1280;
inline constexpr std::int32_t kIndexHeads            = 32;
inline constexpr std::int32_t kIndexTopK             = 512;
inline constexpr std::int32_t kCandidateBlockRows    = 8;
inline constexpr std::int32_t kCandidateBlocks       = 2048;
inline constexpr std::int32_t kCompressedPageTokens  = 64;

/**
 * The rotary embedding of the trailing 64 dimensions. Pair j < 32 rotates (x_{2j}, x_{2j+1}) of
 * those dimensions by the angle position * f_j:
 *
 *   Theta10000:        f_j = 10000^(-2j/64)                       (the sliding-window-only layers)
 *   Theta160000Yarn16: f_j = g_j / 16 * ramp_j + g_j * (1 - ramp_j), g_j = 160000^(-2j/64),
 *                      ramp_j = clamp((j - lo) / max(hi - lo, 0.001), 0, 1) with
 *                      lo = max(floor(c(32)), 0), hi = min(ceil(c(1)), 63) and
 *                      c(n) = 64 ln(65536 / (2 pi n)) / (2 ln 160000)    (YaRN, factor 16)
 *
 * x'_{2j} = x_{2j} cos a - x_{2j+1} sin a and x'_{2j+1} = x_{2j} sin a + x_{2j+1} cos a; the
 * inverse rotation uses -a. Implementation profile of every Op below: the angle is formed and
 * reduced modulo 2 pi in FP64 and the rotation runs in FP32.
 */
enum class TailRope : std::uint8_t {
    Theta10000,
    Theta160000Yarn16,
};

/**
 * Sliding-window KV rings of one layer: rows U8 [528, 256, R], ring slot s of lane r at
 * (s, r); a row is one E4M3_UE8M0_G32 row (kv_state_codec.h). The row of position p of a lane is
 * held in slot p mod 256. nb[1] = 528 and nb[2] is a multiple of 16; data is 16-byte aligned.
 */
struct SwaRing {
    Tensor rows;
};

/**
 * What a staged column's window holds before staging.start: the ring rows of the earlier
 * positions (Ring), or nothing (Truncated: decoder bounded replay, whose window of position p is
 * [max(start, p - 127), p]; the model was post-trained on this truncation).
 */
enum class SwaHistory : std::uint8_t { Ring, Truncated };

/**
 * Sliding-window rows of one chunk of one lane in transit (the prefill transaction): rows U8
 * [528, S], the row of position start + i at column i < S.
 */
struct SwaStaging {
    Tensor rows;
    std::int32_t start = 0;
    SwaHistory history = SwaHistory::Ring;
};

/**
 * Compressed KV state of one source layer of ratio r in {1, 2}, paged: logical page q of lane r
 * holds the compressed rows [q G, q G + G), G = 64 / ratio (one 64-position page), at physical page
 * block_tables[q + L r] (block_tables is contiguous I32 [L, R]). Physical page P' of a plane is
 * the slice [:, :, P'] of a U8 [row bytes, G, P] tensor with nb[1] = row bytes and nb[2] a multiple
 * of 16 bytes:
 *
 *   main          [288, G, P]  the E2M1_E4M3_G16 main row (the rotated, normalized latent);
 *   index_codes   [64, G, P]   the E2M1_UE8M0_G32 index-key code row;
 *   index_scales  [4, G, P]    its scale row.
 *
 * A physical page outside [0, P) is unmapped: writes to it are dropped and its rows are never
 * read. Planes and the block tables are pairwise disjoint.
 */
struct CompressedKvState {
    std::int32_t ratio = 1;
    Tensor main;
    Tensor index_codes;
    Tensor index_scales;
    Tensor block_tables;
};

/*
 * Columns. Every Op below processes T >= 1 columns; column t belongs to lane lanes[t] (device I32
 * [T]) at position positions[t] (device I32 [T], at most 2^24). A column with a negative position
 * or a lane outside the state's lanes is padding: it writes no state and, where it has an output,
 * produces exact zeros. Columns of one lane at distinct positions are independent unless an Op
 * states otherwise.
 */

/**
 * Op: swa_kv_append, swa_kv_stage
 *
 *   y   = kv[:, t] / sqrt(mean(kv[:, t]^2) + 1e-20) * norm_weight
 *   row = E4M3_UE8M0_G32(rope(y, positions[t]))
 *
 * kv FP32 [512, T] (the raw KV projection), norm_weight F32 [512]. swa_kv_append writes row into
 * ring slot positions[t] mod 256 of lane lanes[t] (decode and verify: a forward of at most 128
 * columns per lane never overwrites a slot a column of the same forward reads). swa_kv_stage writes
 * it into staging column positions[t] - staging.start, which must lie in [0, S) for every
 * non-padding column (lanes are ignored). Distinct columns write distinct rows.
 *
 * Numeric: the norm and rotation are FP32 (rsqrt of the FP32 mean of squares); the row bytes are
 * the codec of those FP32 values. The oracle is the FP64 formula; decoded rows compare within the
 * codec's half-quantum plus the FP32 profile, and the scale byte matches except where the FP64
 * block maximum lies within the profile of a power-of-two boundary.
 *
 * Workspace: none. Execution: asynchronous on `stream`, graph-capturable; invalid shapes throw
 * std::invalid_argument before any work is queued.
 */
void swa_kv_append(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                   const Tensor& lanes, TailRope rope, SwaRing& ring, cudaStream_t stream);
void swa_kv_stage(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                  TailRope rope, SwaStaging& staging, cudaStream_t stream);

/**
 * Op: swa_kv_append_normalized_query
 *
 * Applies swa_kv_append and independently computes q / sqrt(mean(q²) + 1e-20) * query_weight
 * for every column. q is FP32 [1280,T] and query_weight is FP32 [1280], both contiguous and
 * 16-byte aligned. The normalized query is written as I8G32 [1280,T] and optionally BF16
 * contiguous [1280,T] aligned to 16 bytes. Query normalization is independent of padding in
 * positions and lanes; only the ring skips a padding column. All writes are disjoint from
 * each other and from all inputs. No workspace; asynchronous and graph-capturable. Invalid
 * arguments throw before any work is queued.
 */
void swa_kv_append_normalized_query(const Tensor& kv, const Tensor& kv_weight,
                                    const Tensor& positions, const Tensor& lanes, TailRope rope,
                                    SwaRing& ring, const Tensor& q, const Tensor& query_weight,
                                    I8G32Activation& query_i8, Tensor* query_bf16,
                                    cudaStream_t stream);

/**
 * Op: swa_ring_commit
 *
 * Copies the staging rows of positions [staging.start + max(0, count - 128), staging.start +
 * count) byte-exactly into their ring slots (position mod 256) of lane `lane`: the rows the next
 * chunk's window and the following decode need. 1 <= count <= S; 0 <= lane < R. Every other ring
 * byte is unchanged. Ring and staging are disjoint. Asynchronous on `stream`, graph-capturable.
 */
void swa_ring_commit(const SwaStaging& staging, std::int32_t count, std::int32_t lane,
                     SwaRing& ring, cudaStream_t stream);

/**
 * Op: kv_compress
 *
 * Emits the compressed row of every group that a column completes. With ratio r, group i covers
 * positions [r i, r i + r); a column at position p completes group i = floor(p / r) when
 * (p + 1) mod r == 0. Its latent is
 *
 *   r = 1:  c = kv[:, t]
 *   r = 2:  c[d] = sum_{u in {a, b}} softmax_u(score_u[d]) * kv_u[d]   (per-channel softmax over
 *           the pair), b = column t, a = position p - 1 of the same lane: the column immediately
 *           before t when it has lane lanes[t] and position p - 1, otherwise the lane's pending
 *           pair pending[:, 0, lane] (kv) and pending[:, 1, lane] (score);
 *
 *   l    = c / sqrt(mean(c^2) + 1e-20) * norm_weight
 *   main = E2M1_E4M3_G16(rope(l, r i))
 *   k    = (index_key_weight . l), then k / sqrt(mean(k^2) + 1e-20) * index_key_norm
 *   index key = E2M1_UE8M0_G32(rope(k, r i))
 *
 * and is written as compressed row i of lane lanes[t] in `state` (ratio = state.ratio). kv and
 * score are FP32 [512, T] (score unused and empty for r = 1), pending FP32 [512, 2, R]
 * (read-only, unused for r = 1), norm_weight F32 [512], index_key_weight BF16 [128, 512] row-major
 * (Tensor ne {512, 128}), index_key_norm F32 [128]. Columns that complete no group write nothing.
 *
 * Numeric: the pooling, norms, the BF16-weight dot products (FP32 accumulation) and the rotation
 * are FP32; the bytes are the codecs of those values. The oracle is the FP64 formula; decoded rows
 * compare within the codec's half-quantum plus the FP32 profile.
 *
 * Workspace: none. Execution: asynchronous on `stream`, graph-capturable; invalid shapes throw.
 */
void kv_compress(const Tensor& kv, const Tensor& score, const Tensor& pending,
                 const Tensor& norm_weight, const Tensor& index_key_weight,
                 const Tensor& index_key_norm, const Tensor& positions, const Tensor& lanes,
                 TailRope rope, CompressedKvState& state, cudaStream_t stream);

/**
 * Op: kv_compress_commit
 *
 * For every entry c = columns[j] >= 0 (device I32 [N], c < T) whose column has an even position
 * and a valid lane: pending[:, 0, lanes[c]] = kv[:, c] and pending[:, 1, lanes[c]] = score[:, c],
 * byte-exact. kv and score FP32 [512, T]; pending FP32 [512, 2, R]. kv, score, positions, lanes
 * and pending must be contiguous and 16-byte aligned; columns needs only 4-byte alignment, so it
 * may be a view starting at any entry of a larger list. The caller lists at most one column per
 * lane (the committed frontier's last position). Asynchronous, graph-capturable.
 */
void kv_compress_commit(const Tensor& kv, const Tensor& score, const Tensor& positions,
                        const Tensor& lanes, const Tensor& columns, Tensor& pending,
                        cudaStream_t stream);

/** Which compressed rows an index_select call ranks. */
enum class IndexSelectMode : std::uint8_t {
    // Every visible row.
    Full,
    // Every visible row, and also the candidate pool of 8-row blocks (the candidate source).
    FullWithPool,
    // Only the visible rows of the column's candidate pool.
    PoolMasked,
};

/**
 * Op: index_select
 *
 * Column t at position p of lane r sees the compressed rows i < V = floor((p + 1) / ratio) of
 * lane r in `state`. Its index query and head weights are
 *
 *   q_h  = E2M1_UE8M0_G32(rope(index_query[:, h, t], p))       h < 32 (decoded values)
 *   w_h  = head_weights[h, t] / sqrt(128) / sqrt(32)
 *   score(i) = sum_h ReLU(q_h . k_i) * w_h                    k_i the decoded index key of row i
 *
 * The ranked rows R_t are every visible row (Full, FullWithPool) or the visible rows of the
 * blocks listed in pool_in[:, t] (PoolMasked): rows [8 b, 8 b + 8) of each listed block b. With
 * k = min(512, |R_t|), topk[:, t] lists the k rows of R_t with the highest scores in ascending row
 * order (a score tie at the cut goes to the lower row), then -1.
 *
 * FullWithPool also selects 8-row blocks: block b of the nb = ceil(V / 8) visible blocks has the
 * value max_{i in block, i < V} score(i), except the newest block nb - 1, whose value is +inf.
 * pool_out[:, t] lists the min(2048, nb) highest-valued blocks in ascending block order (a tie
 * goes to the lower block), then -1.
 *
 * index_query FP32 [128, 32, T] (the raw index query projection), head_weights FP32 [32, T],
 * topk I32 [512, T], pool_in and pool_out I32 [2048, T] (pool_in sorted ascending with -1 padding,
 * as pool_out writes it; empty unless PoolMasked; pool_out empty unless FullWithPool). A padding
 * column lists nothing (all -1). Every page holding a ranked row must be mapped; otherwise the
 * selection is unspecified (no unmapped row is read and no entry past the column is written).
 *
 * Numeric: the query rotation is FP32 and the query codec is exact on its FP32 values; each
 * 32-wide block dot product of codes is exact and the four block terms, the ReLU and the weighted
 * head sum are FP32. Selection is exact on those scores. The oracle evaluates the scores in FP64
 * from the decoded state and the FP64-rotated query codec; outputs are compared as sets, with the
 * oracle's k-th and (k+1)-th scores allowed to swap where they lie within the profile.
 *
 * Workspace: index_select_workspace_bytes(T, state, mode) bytes of `workspace`, released on
 * return. The ranked rows of a column are scored in slices of at most 16384 rows, each slice's
 * scores stay on chip, and only each slice's selected candidates (at most 512 rows, plus the
 * block maxima for FullWithPool) pass through the workspace to a per-column merge. The workspace
 * depends on T, the state's capacity (block_tables rows) and the mode, and is zero when one
 * slice covers a column. Execution: asynchronous on `stream`, graph-capturable for fixed shapes
 * and addresses; the kernels are programmatic dependents of the preceding kernel. Invalid shapes
 * throw std::invalid_argument before any work is queued.
 */
[[nodiscard]] std::size_t index_select_workspace_bytes(std::int32_t columns,
                                                       const CompressedKvState& state,
                                                       IndexSelectMode mode);
void index_select(const Tensor& index_query, const Tensor& head_weights, const Tensor& positions,
                  const Tensor& lanes, const CompressedKvState& state, TailRope rope,
                  IndexSelectMode mode, const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                  WorkspaceArena& workspace, cudaStream_t stream);

/** The compressed half of an attention call: the source state and each column's selection. */
struct SparseMqaSelection {
    const CompressedKvState* state = nullptr;
    Tensor topk; // I32 [n, T], n <= 512: compressed rows, -1 entries ignored
};

/**
 * Op: sparse_mqa_attention
 *
 * For column t at position p of lane r and head h < 64, the key set J_t is the window positions
 * [max(f, p - 127), p], f = staging.start when staging is given with SwaHistory::Truncated and
 * f = 0 otherwise (each the decoded sliding-window row of that position: from `staging` when
 * staging is given and the position is at least staging.start, otherwise from ring slot
 * position mod 256 of lane r) and, with a selection, the decoded main rows i = topk[j, t] with
 * 0 <= i < floor((p + 1) / ratio) of lane r (other entries are skipped). With K_j = V_j the decoded
 * row j, the sink logit s_h = sinks[h] and q' = rope(q[:, h, t], p):
 *
 *   logit_j = q' . K_j / sqrt(512)
 *   o       = sum_j exp(logit_j - m) V_j / (sum_j exp(logit_j - m) + exp(s_h - m))
 *   out[:, h, t] = rope^{-1}(o, p)
 *
 * q BF16 [512, 64, T]; sinks F32 [64]. The output is either BF16 [512, 64, T] or the I8G32
 * activation [32768, T] of it (row 512 h + d; the I8G32 codec of the FP32 result), the input of
 * the grouped output projection. A padding column outputs exact zeros.
 *
 * Numeric: the rotated query is rounded to BF16 for BF16 tensor-core products with the exactly
 * decoded rows; logits accumulate in FP32; softmax in FP32; each weight enters the value sum as
 * the sum of two BF16 values (error at most 2^-16 of the weight) with FP32 accumulation; the keys
 * are split over up to 10 CTAs (one per 64 key slots), a count chosen from T and n for a 170-CTA
 * target (and possibly cut to the device's cluster capacity) that falls to one per column and head
 * group at wide T, and their FP32 partial softmax states are merged, so results depend on T, n and
 * the device. The oracle is the FP64 formula over the decoded state rows and the BF16 query.
 *
 * Workspace: sparse_mqa_attention_workspace_bytes(T, n) bytes of `workspace` (n = 0 without a
 * selection), released on return: the split CTAs' FP32 merge states, which the merging CTAs (or,
 * at T = 6..8 and 14 when the cluster capacity would cut the splits, a second merge kernel) read
 * through L2; zero when the call does not split. Execution:
 * asynchronous on `stream`, graph-capturable for fixed shapes and addresses; each kernel is a
 * programmatic dependent of the preceding kernel. Invalid shapes throw.
 */
[[nodiscard]] std::size_t sparse_mqa_attention_workspace_bytes(std::int32_t columns,
                                                               std::int32_t selected);
void sparse_mqa_attention(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                          const SwaRing& ring, const SwaStaging* staging,
                          const SparseMqaSelection* selection, const Tensor& sinks, TailRope rope,
                          Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);
void sparse_mqa_attention(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                          const SwaRing& ring, const SwaStaging* staging,
                          const SparseMqaSelection* selection, const Tensor& sinks, TailRope rope,
                          I8G32Activation& out, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: sparse_mqa_block_attention
 *
 * The DSpark drafter's attention (plans/deepseek-v4.1-flash.md Section 3): sparse_mqa_attention
 * without staging or selection, whose window for column t is the 133 ring positions
 * [max(0, e - 132), e] of lane r with e = window_ends[t], instead of [max(0, p - 127), p]. The
 * query and output rotations stay at the column's own position p = positions[t]. A draft block
 * of lane r after its committed position a is five columns at p = a + 1 .. a + 5, all with
 * e = a + 5, so each block row sees the 128 committed rows [a - 127, a] and all five block rows
 * (bidirectional within the block); the caller writes the block rows into ring slots
 * (a + 1 .. a + 5) mod 256 first, where the 133 positions do not alias. A column with p < 0 is
 * padding and outputs exact zeros; for a live column, positions[t] <= window_ends[t] and the
 * ring holds every position of its window.
 *
 * window_ends is I32 [T]; the output is the I8G32 activation [32768, T]. Numerics, execution and
 * errors are those of sparse_mqa_attention with 133 window slots (up to 3 key splits);
 * workspace: sparse_mqa_block_attention_workspace_bytes(T) bytes.
 */
[[nodiscard]] std::size_t sparse_mqa_block_attention_workspace_bytes(std::int32_t columns);
void sparse_mqa_block_attention(const Tensor& q, const Tensor& positions, const Tensor& window_ends,
                                const Tensor& lanes, const SwaRing& ring, const Tensor& sinks,
                                TailRope rope, I8G32Activation& out, WorkspaceArena& workspace,
                                cudaStream_t stream);

} // namespace ninfer::ops
