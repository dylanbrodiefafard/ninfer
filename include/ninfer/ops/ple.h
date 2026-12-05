#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * N-gram (PLE) geometry: `rows_per_token` table rows of `row_width` values per token (the bigram
 * heads, then as many trigram heads), concatenated into one embedding, and `streams` residual
 * streams of `hidden` features whose `channels()` values the injection's depthwise convolution
 * (width `conv_width`, dilation `conv_dilation`) mixes over time. Channel c is feature
 * c % hidden of stream c / hidden. Exactly the two registered values below are executable; the
 * Ops select one from their operand shapes and throw std::invalid_argument for any other.
 */
struct PleGeometry {
    std::int32_t rows_per_token = 0;
    std::int32_t row_width      = 0;
    std::int32_t hidden         = 0;
    std::int32_t streams        = 0;
    std::int32_t conv_dilation  = 0;
    std::int32_t conv_width     = 0;

    [[nodiscard]] constexpr std::int32_t embedding() const { return rows_per_token * row_width; }

    [[nodiscard]] constexpr std::int32_t channels() const { return hidden * streams; }

    // Convolution inputs of the preceding tokens a column's taps can reach.
    [[nodiscard]] constexpr std::int32_t conv_history() const {
        return (conv_width - 1) * conv_dilation;
    }

    // int8_row table record: one FP16 scale (value = code * scale), then row_width int8 codes.
    [[nodiscard]] constexpr std::int32_t int8_row_bytes() const { return 2 + row_width; }

    friend constexpr bool operator==(const PleGeometry&, const PleGeometry&) = default;
};

// Qwen3.8-Flash-Next: 16 rows of 160 values (2560), four 2560-wide streams (10240 channels).
inline constexpr PleGeometry kFlashNextPle{.rows_per_token = 16,
                                           .row_width      = 160,
                                           .hidden         = 2560,
                                           .streams        = 4,
                                           .conv_dilation  = 3,
                                           .conv_width     = 4};
// Qwen4-35B-A3B: 16 rows of 128 values (2048), four 2048-wide streams (8192 channels).
inline constexpr PleGeometry kQwen4Ple{.rows_per_token = 16,
                                       .row_width      = 128,
                                       .hidden         = 2048,
                                       .streams        = 4,
                                       .conv_dilation  = 3,
                                       .conv_width     = 4};

/**
 * Op: ple_decode_rows
 *
 * With the registered geometry whose int8_row record is rows.ne[0] bytes (N = row_width: 160 for
 * Flash-Next, 128 for Qwen4; E = 16 * N):
 * embedding[r*N + j, t] = BF16(code[r,t,j] * scale[r,t]) for the 16 rows of each token, where
 * rows is U8 [2+N,16,T] holding int8_row records (little-endian FP16 scale, then N int8 codes) in
 * head order. The product of an int8 and an FP16 is exact in FP32; its BF16 rounding is the Op's
 * only rounding. embedding is BF16 [E,T]. Both are contiguous and disjoint, rows is 2-byte and
 * embedding 16-byte aligned, 1 <= T <= 65535. No workspace; asynchronous on stream.
 */
void ple_decode_rows(const Tensor& rows, Tensor& embedding, cudaStream_t stream);

/**
 * Source-checkpoint PLE weights of a registered geometry with H features per stream and
 * C = 4H channels: the zero-centered BF16 RMSNorm weights `norm_key`, `norm_query` and
 * `norm_conv` [C] (gamma = 1 + w, one H slice per stream) and the depthwise convolution `conv`
 * BF16 [4,C] (four taps per channel, oldest to newest, taps fastest). Contiguous device tensors.
 * Shapes in this header list ne[0] (fastest) first.
 */
struct PleWeights {
    Tensor norm_key;
    Tensor norm_query;
    Tensor norm_conv;
    Tensor conv;
};

/**
 * Workspace bytes of ple_inject and ple_inject_snapshot at a registered geometry for any call with
 * W*B <= max_tokens packed columns. Throws std::invalid_argument for an unregistered geometry or
 * max_tokens < 1.
 */
[[nodiscard]] std::size_t ple_inject_workspace_bytes(const PleGeometry& geometry,
                                                     std::int32_t max_tokens);

/**
 * Op: ple_inject
 *
 * Geometry:
 *   The registered geometry whose stream width is residual.ne[0]: H = 2560 (Flash-Next) or 2048
 *   (Qwen4), four streams, C = 4H channels, convolution width 4 and dilation 3 (nine history
 *   positions).
 *
 * Math / indexing:
 *   B independent sequences (rows) of W columns each. For column j of row b and stream i of
 *   residual R[:, i, j, b], with key = key_projection[:, j, b] (C) and value =
 *   value_projection[:, j, b] (H), the FP32 projections of the column's decoded embedding,
 *   RMSNorm (epsilon 1e-6) over each H slice, and gamma = 1 + w:
 *
 *     K_i  = RMSNorm(key_i) * gamma_key_i         Q_i = RMSNorm(R_i) * gamma_query_i
 *     s    = (K_i . Q_i) / sqrt(H)                g   = sign(s) * sqrt(max(|s|, 1e-6))
 *     G_i  = sigmoid(g) * value                   C_i = BF16(RMSNorm(G_i) * gamma_conv_i)
 *     conv[c,j] = sum_k conv[c,k] * C[c, j - 3*(3-k)]   (taps oldest to newest)
 *     R_i += G_i + SiLU(conv_i)
 *
 *   where C at a column before 0 is entry 9 + (j - 3*(3-k)) of the row's initial history: the
 *   history slot initial_state_slots[b] of conv_states, BF16 [9,C] per slot holding, per
 *   channel, C of the nine previous tokens oldest first (positions fastest). C crosses the
 *   represented BF16 boundary of the persistent history before the convolution reads it, as the
 *   source model's state does; the oracle applies that rounding. Everything else is FP32 and R is
 *   rounded once to BF16.
 *
 * Logical shapes:
 *   residual BF16 [H,4,W,B] (updated in place), key_projection FP32 [C,W,B], value_projection
 *   FP32 [H,W,B], conv_states BF16 [9,C,S], valid_columns empty (every row has W valid columns)
 *   or I32 [B] with every value in [0,W], and I32 [B] slot selectors with every slot in [0,S).
 *   1 <= B <= 12.
 *
 * Effects:
 *   A row's valid prefix [0, valid_columns[b]) is updated; its invalid tail columns of R are
 *   unchanged and do not enter its history. ple_inject: W >= 1 and initial and final history are
 *   the same slot, state_slots[b], which receives the last nine C of (old history, valid prefix)
 *   (unchanged for an empty prefix). Rows must name distinct slots. ple_inject_snapshot:
 *   1 <= W <= 16; row b reads initial_state_slots[b] and, after each valid column j, writes the
 *   last nine C through column j to slot snapshot_base_slots[b] + j; other slots are unchanged.
 *   The caller reserves disjoint complete [base, base+W) intervals and prevents one row from
 *   writing another row's initial slot; a row's own initial slot may lie in its interval.
 *
 *   Each row depends only on its own columns and history, and every column's arithmetic is
 *   independent of B, W, and the packing, so a batched call is bit-identical to one call per row,
 *   and chunked calls with carried history equal one call over the concatenation.
 *
 * Workspace / execution:
 *   All tensors are contiguous, 16-byte aligned and pairwise disjoint; the selectors are device
 *   tensors. workspace holds ple_inject_workspace_bytes(geometry, W*B) and is released on return.
 *   Invalid arguments, including a shape of no registered geometry, throw std::invalid_argument
 *   before any work is queued. Asynchronous on stream; graph-capturable for fixed B, W and
 *   addresses (slot and valid values may change per replay).
 */
void ple_inject(Tensor& residual, const Tensor& key_projection, const Tensor& value_projection,
                const PleWeights& weights, Tensor& conv_states, const Tensor& valid_columns,
                const Tensor& state_slots, WorkspaceArena& workspace, cudaStream_t stream);

/** Snapshot form of ple_inject; see its contract. */
void ple_inject_snapshot(Tensor& residual, const Tensor& key_projection,
                         const Tensor& value_projection, const PleWeights& weights,
                         Tensor& conv_states, const Tensor& valid_columns,
                         const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                         WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
