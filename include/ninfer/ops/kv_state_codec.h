#pragma once

// ninfer::ops - block-scaled row codecs of persistent attention state (sparse MQA with compressed
// KV): the sliding-window KV rows, the compressed main KV rows and the index keys.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * The row codecs. Each encodes one row of D FP32 values (D a multiple of the block) block by block
 * along the row; `s` is the block scale and the decoded value of element x is code(x) * s.
 *
 *   E4M3_UE8M0_G32 (blocks of 32; the sliding-window KV row):
 *     amax = max(max_block |x|, FP32(1e-4))
 *     s    = 2^ceil2(FP32(amax * FP32(1/448)))
 *     code = E4M3_rn_satfinite(x / s)
 *   E2M1_UE8M0_G32 (blocks of 32; MXFP4, the index key and index query):
 *     amax = max(max_block |x|, FP32(6 * 2^-126))
 *     s    = 2^ceil2(FP32(amax * FP32(1/6)))
 *     code = E2M1_rn(clamp(x / s, -6, 6))
 *   E2M1_E4M3_G16 (blocks of 16; the compressed main KV row):
 *     amax = max(max_block |x|, FP32(6 * 2^-9))
 *     s    = E4M3_rn_satfinite(FP32(amax / 6))
 *     code = E2M1_rn(clamp(FP32(x / s), -6, 6))
 *
 * FP32(.) is IEEE single-precision rounding to nearest even of the exact product or quotient;
 * the constants 1/448 and 1/6 are their FP32 roundings. ceil2(v) is the IEEE exponent of v plus
 * one when its mantissa is nonzero (ceil(log2 v) for the normal values the floors guarantee). A
 * power-of-two scale divides exactly. E4M3 is FN E4M3 (bias 7, max 448, no infinities) and E2M1 is
 * {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign; both round to nearest, ties to even, and E4M3 saturates
 * finite values at +-448. These are DeepSeek's reference quantizers (`kernel.py` act_quant and
 * fp4_act_quant at revision 08c8657f, reproduced exactly by
 * tools/reference/deepseek_v4_1_flash/state_codecs.py).
 *
 * Row storage (every row 16-byte aligned):
 *   E4M3_UE8M0_G32, D = 512: 528 bytes, the 512 E4M3 codes in element order, then the 16 UE8M0
 *     scale bytes (s = 2^(byte - 127)) in block order.
 *   E2M1_E4M3_G16, D = 512: 288 bytes, 256 bytes of E2M1 codes (element 2i in the low nibble of
 *     byte i, element 2i + 1 in the high nibble; bit 3 of a nibble is the sign), then the 32 E4M3
 *     scale bytes in block order.
 *   E2M1_UE8M0_G32, D = 128: a 64-byte code row (nibbles as above) and, in a separate plane, a
 *     4-byte scale row of UE8M0 bytes in block order.
 * The codec state is the bytes; decoding is exact in FP32 (and in BF16: every decoded value has at
 * most six significant bits and an exponent inside the BF16 normal range).
 */
enum class KvRowCodec : std::uint8_t {
    E4M3_UE8M0_G32,
    E2M1_UE8M0_G32,
    E2M1_E4M3_G16,
};

inline constexpr std::int32_t kSwaRowDim          = 512;
inline constexpr std::int32_t kSwaRowBytes        = 528;
inline constexpr std::int32_t kMainKvRowDim       = 512;
inline constexpr std::int32_t kMainKvRowBytes     = 288;
inline constexpr std::int32_t kIndexKeyDim        = 128;
inline constexpr std::int32_t kIndexKeyCodeBytes  = 64;
inline constexpr std::int32_t kIndexKeyScaleBytes = 4;

/**
 * Op: kv_row_encode
 *
 * Math / indexing:
 *   For every row n < N of x FP32 [D, N]: codes[:, n] (and, for E2M1_UE8M0_G32, scales[:, n])
 *   receive the codec bytes of x[:, n] described at KvRowCodec.
 *
 * Supported domain:
 *   E4M3_UE8M0_G32 and E2M1_E4M3_G16 with D = 512, codes U8 [528, N] or [288, N] (scales empty);
 *   E2M1_UE8M0_G32 with D = 128, codes U8 [64, N] and scales U8 [4, N]. Every x is finite.
 *   1 <= N <= 2^24. Rows of every tensor are contiguous (nb[0] = element size) with a row stride
 *   nb[1] that is a multiple of 16 bytes, and data pointers are 16-byte aligned.
 *
 * Numeric:
 *   Exact: every output byte equals the codec oracle evaluated on the FP32 values of x.
 *
 * Effects:
 *   Writes exactly the N rows of codes (and scales); x is not written; outputs do not overlap x or
 *   each other.
 *
 * Workspace: none. Execution: asynchronous on `stream`, graph-capturable; invalid arguments throw
 *   std::invalid_argument before any work is queued.
 */
void kv_row_encode(const Tensor& x, KvRowCodec codec, Tensor& codes, Tensor& scales,
                   cudaStream_t stream);

} // namespace ninfer::ops
