#pragma once

// ninfer::ops::detail - device form of the block-scaled attention-state row codecs
// (include/ninfer/ops/kv_state_codec.h), shared by `kv_row_encode` and every producer that fuses
// the encoder into its epilogue (`swa_kv_append`, `kv_compress`, the index query of
// `index_select`), and the exact decoders the consumers use.
//
// Lane mapping: a warp encodes one row; lane l holds the E = D / 32 consecutive elements
// [E l, E l + E) of the row, so a block of B elements spans B / E consecutive lanes.

#include "ninfer/ops/kv_state_codec.h"

#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr unsigned kCodecFullWarp = 0xffffffffU;

// 2^ceil2(v) as a UE8M0 byte: the IEEE biased exponent of v plus one when the mantissa is nonzero.
// v is a positive normal FP32 value (the codec floors guarantee it).
__device__ __forceinline__ std::uint32_t ue8m0_ceil_byte(float v) {
    const std::uint32_t bits = __float_as_uint(v);
    return ((bits >> 23) & 0xFFU) + ((bits & 0x7FFFFFU) != 0U ? 1U : 0U);
}

// 2^(byte - 127) for byte in [1, 254].
__device__ __forceinline__ float ue8m0_value(std::uint32_t byte) {
    return __uint_as_float(byte << 23);
}

// E4M3 FN code of x, rounded to nearest even and saturated at +-448; the sign bit is the sign of x.
__device__ __forceinline__ std::uint32_t e4m3_encode(float x) {
    return static_cast<std::uint32_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_value(std::uint32_t code) {
    const __half_raw half =
        __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code & 0xFFU), __NV_E4M3);
    return __half2float(__half(half));
}

// E2M1 nibble of q, |q| <= 6, rounded to nearest even (a tie goes to the code with an even
// magnitude index); bit 3 is the sign of q.
__device__ __forceinline__ std::uint32_t e2m1_encode(float q) {
    const float a           = fabsf(q);
    const std::uint32_t mag = (a > 0.25F ? 1U : 0U) + (a >= 0.75F ? 1U : 0U) +
                              (a > 1.25F ? 1U : 0U) + (a >= 1.75F ? 1U : 0U) +
                              (a > 2.5F ? 1U : 0U) + (a >= 3.5F ? 1U : 0U) + (a > 5.0F ? 1U : 0U);
    return mag | (signbit(q) ? 8U : 0U);
}

// The E2M1 value of a nibble, built from its bits (a lookup table would live in local memory):
// exponent field e = bits 1..2 and mantissa m = bit 0 give m / 2 for e = 0 and
// 2^(e - 1) (1 + m / 2) otherwise.
__device__ __forceinline__ float e2m1_value(std::uint32_t nibble) {
    const std::uint32_t e = (nibble >> 1) & 3U;
    const std::uint32_t m = nibble & 1U;
    const std::uint32_t magnitude =
        e == 0U ? (m != 0U ? 0x3F000000U : 0U) : ((e + 126U) << 23) | (m << 22);
    return __uint_as_float(magnitude | ((nibble & 8U) << 28));
}

// Twice the E2M1 value as an int8 (exact: {0, 1, 2, 3, 4, 6, 8, 12} with sign), four nibbles at
// once: nibble i of `packed` (bits 4 i .. 4 i + 3) becomes byte i of the result.
__device__ __forceinline__ std::uint32_t e2m1x4_to_s8x4(std::uint32_t packed) {
    constexpr std::uint32_t kLow  = 0x03020100U; // magnitude indices 0..3 -> 0, 1, 2, 3
    constexpr std::uint32_t kHigh = 0x0C080604U; // magnitude indices 4..7 -> 4, 6, 8, 12
    const std::uint32_t magnitude = __byte_perm(kLow, kHigh, packed & 0x7777U);
    const std::uint32_t negative  = __byte_perm(0U, 0xFFFFFFFFU, ((packed >> 3) & 0x1111U) * 4U);
    return __vsub4(magnitude ^ negative, negative);
}

// Maximum of v over the `Width` consecutive lanes of an aligned group (Width a power of two).
template <int Width>
__device__ __forceinline__ float group_max(float v) {
#pragma unroll
    for (int offset = 1; offset < Width; offset <<= 1) {
        v = fmaxf(v, __shfl_xor_sync(kCodecFullWarp, v, offset));
    }
    return v;
}

// Encodes the warp's row of 512 elements (16 per lane) with E4M3_UE8M0_G32 into a 528-byte row.
// Every lane must call it convergently.
__device__ __forceinline__ void encode_e4m3_ue8m0_row(const float (&v)[16], int lane,
                                                      std::uint8_t* row) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    amax                     = fmaxf(group_max<2>(amax), 1e-4F);
    const std::uint32_t byte = ue8m0_ceil_byte(__fmul_rn(amax, 1.0F / 448.0F));
    const float inverse      = ue8m0_value(254U - byte); // 1 / s, exact
    std::uint32_t words[4]   = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) { words[i / 4] |= e4m3_encode(v[i] * inverse) << (8 * (i % 4)); }
    *reinterpret_cast<uint4*>(row + 16 * lane) = make_uint4(words[0], words[1], words[2], words[3]);
    if ((lane & 1) == 0) { row[kSwaRowDim + lane / 2] = static_cast<std::uint8_t>(byte); }
}

// Encodes the warp's row of 512 elements (16 per lane) with E2M1_E4M3_G16 into a 288-byte row.
// Needs no cross-lane exchange.
__device__ __forceinline__ void encode_e2m1_e4m3_row(const float (&v)[16], int lane,
                                                     std::uint8_t* row) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    amax                      = fmaxf(amax, 6.0F * 0x1p-9F);
    const std::uint32_t scale = e4m3_encode(__fdiv_rn(amax, 6.0F));
    const float s             = e4m3_value(scale);
    std::uint32_t words[2]    = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float q = fminf(fmaxf(__fdiv_rn(v[i], s), -6.0F), 6.0F);
        words[i / 8] |= e2m1_encode(q) << (4 * (i % 8));
    }
    *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(words[0], words[1]);
    row[kMainKvRowDim / 2 + lane]             = static_cast<std::uint8_t>(scale);
}

// The MXFP4 (E2M1_UE8M0_G32) encoding of the warp's row of 128 elements (4 per lane): the lane's
// four nibbles in the low 16 bits (element 4 l + i in nibble i) and its block's scale byte.
struct Mxfp4Lane {
    std::uint32_t nibbles;
    std::uint32_t scale_byte;
};

__device__ __forceinline__ Mxfp4Lane encode_mxfp4_lane(const float (&v)[4]) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    amax                     = fmaxf(group_max<8>(amax), 6.0F * 0x1p-126F);
    const std::uint32_t byte = ue8m0_ceil_byte(__fmul_rn(amax, 1.0F / 6.0F));
    const float inverse      = ue8m0_value(254U - byte);
    std::uint32_t nibbles    = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float q = fminf(fmaxf(v[i] * inverse, -6.0F), 6.0F);
        nibbles |= e2m1_encode(q) << (4 * i);
    }
    return {nibbles, byte};
}

// Writes a lane's MXFP4 encoding into a 64-byte code row and a 4-byte scale row.
__device__ __forceinline__ void store_mxfp4_lane(const Mxfp4Lane& encoded, int lane,
                                                 std::uint8_t* codes, std::uint8_t* scales) {
    *reinterpret_cast<std::uint16_t*>(codes + 2 * lane) =
        static_cast<std::uint16_t>(encoded.nibbles);
    if ((lane & 7) == 0) { scales[lane / 8] = static_cast<std::uint8_t>(encoded.scale_byte); }
}

} // namespace ninfer::ops::detail
