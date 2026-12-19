#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T], `out` is contiguous [D,T], and every id is in [0,vocab). `table`
 * has logical shape [vocab,D] and is contiguous BF16_CTRL, W8G32_F16S RowSplit,
 * FP8_E4M3FN_ROW_BF16S RowScale, or GGML_Q5_K Contiguous. Dense BF16 values are copied bit-exactly
 * to BF16 output, or widened exactly to FP32 for D=5120 with 16-byte-aligned input and output
 * rows. The BF16 table may live in device or mapped pinned host memory. W8 and FP8 output is BF16.
 * A GGML_Q5_K table is `[129280,5120]` with a 16-byte-aligned plane in
 * device memory or mapped pinned host memory (each row is read once, as whole 16-byte words); its
 * FP32 output is the normative weight value, the FP32 rounding of (d sc) q - (dmin m), and compares
 * exactly. For quantized tables, the oracle independently decodes each code and multiplies it
 * by the exact stored scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered quantized domains are W8 `[248320,5120]`, FP8 `[248320,5120]` and
 * `[248320,2560]`, and GGML_Q5_K `[129280,5120]`. W8 scales are FP16; FP8 has one BF16 multiplier
 * per row and requires 4-byte-aligned output storage. `out` must not overlap `ids` or any table
 * plane. There is no workspace or persistent state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
