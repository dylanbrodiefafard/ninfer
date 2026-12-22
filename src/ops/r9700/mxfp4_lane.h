#pragma once

// The gfx1201 lane decode of an MXFP4_E2M1 record chunk (storage-layouts.md Section 8.6), used by
// Column<IqExpertCodec::Mxfp4> in iq_clamped_experts_helper_kernels.cuh. Everything except the
// cross-lane moves compiles for the host too, where tests/ops/test_mxfp4_lane.cpp runs it lane by
// lane.
//
// --- Loads ------------------------------------------------------------------------------------
//
// Kernel lane (kh, c), c = 8 r + g, computes row c over the groups t = kh and 2 + kh of each
// sub-block. Quad lane 4 g + t holds group t of rows g and g + 8, so the loads the IQ codecs use
// (both groups' streams, one row kept) would read every code twice. Instead lane (kh, 8 r + g)
// loads quad lane 4 g + 2 r + kh alone, each code once per wave: four 16-byte loads and the row's
// eight scale bytes. Lanes c and c ^ 8 then trade the words of each other's row:
//
//   group kh       lanes r = 0 hold it; lanes r = 1 take their row's word from lane c - 8
//   group 2 + kh   lanes r = 1 hold it; lanes r = 0 take their row's word from lane c + 8
//
// Each is one v_mov_b32 with a DPP row shift by eight, which leaves the lanes without a source
// (exactly the lanes that already hold their word) unwritten.
//
// --- Codes ------------------------------------------------------------------------------------
//
// A code word is eight nibbles, weight k in nibble k. Its even nibbles, as bytes, decode to weights
// 0, 2, 4, 6 and its odd nibbles to weights 1, 3, 5, 7. The kernel keeps that order and stages the
// activations in it (activation_pair), because reordering the activations once per item costs far
// less than reordering every weight.
//
// e2m1x4 decodes four codes with two v_perm_b32. The selector byte of a code n in [0, 16) reads
// table byte n for n < 8, while v_perm_b32 defines the bytes for larger selectors: 8..11 replicate
// the sign bit of table bytes 1, 3, 5, 7, 12 gives 0x00 and 13 and above 0xFF. So looking n up in
// one table and n ^ 8 in the other gives, for every code, one table byte and one known constant;
// each table holds its weights XORed with the other lookup's constant and the XOR of the two
// lookups is the weight, code 8 (-0) included. lane_tables_decode checks all sixteen codes.

#include "ops/kernel/iq_expert_common.h"

#include <cstdint>

#if defined(__HIPCC__)
#    include <hip/hip_runtime.h>
#endif

namespace ninfer::ops::iq::mxfp4 {

inline constexpr int kCodeStreams = 4; // 512-byte streams of a chunk, two sub-blocks each

struct Tables {
    std::uint32_t low;  // table bytes 0..3
    std::uint32_t high; // table bytes 4..7
};

inline constexpr Tables kPositive{0x030201FFU, 0xF3F7F904U}; // indexed by code n
inline constexpr Tables kNegative{0x0201FF00U, 0x0B0705FCU}; // indexed by n ^ 8

/** v_perm_b32 (RDNA4 ISA, VOP3): bytes of {high, low} chosen by the bytes of `select`. */
constexpr std::uint32_t perm_reference(std::uint32_t high, std::uint32_t low,
                                       std::uint32_t select) {
    const std::uint64_t data = (static_cast<std::uint64_t>(high) << 32) | low;
    std::uint32_t result     = 0;
    for (int b = 0; b < 4; ++b) {
        const std::uint32_t s = (select >> (8 * b)) & 0xFFU;
        std::uint32_t byte    = 0xFFU;
        if (s < 8) {
            byte = static_cast<std::uint32_t>(data >> (8 * s)) & 0xFFU;
        } else if (s < 12) {
            byte = ((data >> (16 * (s - 8) + 15)) & 1U) != 0 ? 0xFFU : 0U;
        } else if (s == 12) {
            byte = 0;
        }
        result |= byte << (8 * b);
    }
    return result;
}

NINFER_IQ_HD std::uint32_t perm(std::uint32_t high, std::uint32_t low, std::uint32_t select) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(high, low, select);
#else
    return perm_reference(high, low, select);
#endif
}

/** The int8 weights 2 e2m1(n) of four codes n, one per byte (high nibbles zero). */
NINFER_IQ_HD std::uint32_t e2m1x4(std::uint32_t codes) {
    return perm(kPositive.high, kPositive.low, codes) ^
           perm(kNegative.high, kNegative.low, codes ^ 0x08080808U);
}

constexpr bool lane_tables_decode() {
    constexpr int kMagnitude[8] = {0, 1, 2, 3, 4, 6, 8, 12}; // 2 e2m1
    for (std::uint32_t n = 0; n < 16; ++n) {
        const std::uint32_t codes = n * 0x01010101U;
        const std::uint32_t got =
            perm_reference(kPositive.high, kPositive.low, codes) ^
            perm_reference(kNegative.high, kNegative.low, codes ^ 0x08080808U);
        const int weight = n < 8 ? kMagnitude[n] : -kMagnitude[n - 8];
        if (got != (static_cast<std::uint32_t>(weight) & 0xFFU) * 0x01010101U) { return false; }
    }
    return true;
}

static_assert(lane_tables_decode());

/** The weights of a code word: `even` holds weights 0, 2, 4, 6 and `odd` weights 1, 3, 5, 7. */
NINFER_IQ_HD void decode_word(std::uint32_t word, std::uint32_t& even, std::uint32_t& odd) {
    even = e2m1x4(word & 0x0F0F0F0FU);
    odd  = e2m1x4((word >> 4) & 0x0F0F0F0FU);
}

/** Eight activation codes {x: 0..3, y: 4..7} in the weights' order. */
NINFER_IQ_HD void activation_pair(std::uint32_t& x, std::uint32_t& y) {
    const std::uint32_t even = perm(y, x, 0x06040200U);
    y                        = perm(y, x, 0x07050301U);
    x                        = even;
}

/** One lane's loads: the code words of quad lane 4 g + 2 r + kh and the scale words of row c. */
struct Raw {
    std::uint32_t code[kCodeStreams][4]; // [j][2 (ib % 2) + row half], sub-block ib = 2 j + ib % 2
    std::uint32_t scale[2];              // byte ib = the UE8M0 word of sub-block ib
};

/** The chunk offset of a lane's 16 bytes in code stream j. */
NINFER_IQ_HD int code_offset(int g, int r, int kh, int j) {
    return 512 * j + 16 * (4 * g + 2 * r + kh);
}

/** The chunk offset of row 8 r + g's eight scale bytes. */
NINFER_IQ_HD int scale_offset(int g, int r) { return Mxfp4Chunk::kScaleOffset + 16 * g + 8 * r; }

/** A lane's share of a chunk after the exchange: row c's codes in the groups 2 s + kh. */
struct Rows {
    std::uint32_t code[2][8]; // [s][ib]
    std::uint32_t scale[2];   // as in Raw
};

#if defined(__HIPCC__)
/** Trades each other row's words between lanes c and c ^ 8. Every lane of the wave calls it. */
__device__ __forceinline__ Rows exchange(const Raw& raw) {
    constexpr int kRowShiftLeft8  = 0x108; // DPP_ROW_SL8: lane L reads lane L + 8
    constexpr int kRowShiftRight8 = 0x118; // DPP_ROW_SR8: lane L reads lane L - 8
    Rows rows;
#    pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const std::uint32_t row0 = raw.code[ib >> 1][2 * (ib & 1)];
        const std::uint32_t row1 = raw.code[ib >> 1][2 * (ib & 1) + 1];
        rows.code[0][ib] =
            __builtin_amdgcn_update_dpp(row0, row1, kRowShiftRight8, 0xF, 0xF, false);
        rows.code[1][ib] = __builtin_amdgcn_update_dpp(row1, row0, kRowShiftLeft8, 0xF, 0xF, false);
    }
    rows.scale[0] = raw.scale[0];
    rows.scale[1] = raw.scale[1];
    return rows;
}
#endif

/**
 * 2^(s - 128), the scale of the int8 weights 2 e2m1, for UE8M0 byte `ib` of `scale`. Exact for
 * every admitted s in [0, 252]: s = 0 and 1 give the FP32 subnormals 2^-128 and 2^-127, which the
 * kernels' default denormal mode keeps.
 */
NINFER_IQ_HD float sub_scale(const std::uint32_t (&scale)[2], int ib) {
    const std::uint32_t biased = (scale[ib >> 2] >> (8 * (ib & 3))) & 0xFFU;
    const int exponent         = static_cast<int>(biased) - 128;
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_ldexpf(1.0F, exponent);
#else
    return std::ldexp(1.0F, exponent);
#endif
}

} // namespace ninfer::ops::iq::mxfp4
