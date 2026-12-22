#pragma once

// The gfx1201 lane decode of an MXB3_BOOK64 record chunk (storage-layouts.md Section 8.7), used by
// Column<IqExpertCodec::Mxb3> in iq_clamped_experts_helper_kernels.cuh. It compiles for the host
// too, where tests/ops/test_mxb3_lane.cpp runs it lane by lane.
//
// --- Loads ------------------------------------------------------------------------------------
//
// The stream ownership of MXFP4 (mxfp4_lane.h): kernel lane (kh, c), c = 8 r + g, loads quad lane
// 4 g + 2 r + kh of each of the three code streams, so a wave reads every code once, and trades the
// words of the other row with lane c ^ 8. Its row's eight descriptors and the quad's two base words
// complete the 58 bytes of a lane.
//
// --- Codes ------------------------------------------------------------------------------------
//
// A code word is eight nibbles, weight k in nibble k: the 3-bit code of sub-block 4 q + u in the
// low bits of stream u's word and, in the top bits of the three words, the codes of sub-block 4 q
// + 3. A book is eight signed bytes, so v_perm_b32 with the book as its 64-bit source and four
// codes as its selector bytes is the whole decode: one mask makes the selectors of the even weights
// and a shift and a mask those of the odd weights, which gives the weight order of
// mxfp4::decode_word and mxfp4::activation_pair.

#include "ops/kernel/iq_expert_common.h"
#include "ops/r9700/mxfp4_lane.h"

#include <cstdint>

namespace ninfer::ops::iq::mxb3 {

inline constexpr int kCodeStreams = 3;

/** One book of kMxb3Books: entries 0..3 and 4..7. */
struct alignas(8) Book {
    std::uint32_t low;
    std::uint32_t high;
};

/** One lane's loads. */
struct Raw {
    std::uint32_t code[kCodeStreams][4]; // [u][2 q + row half] of quad lane 4 g + 2 r + kh
    std::uint32_t descriptors[2];        // byte ib = the descriptor of sub-block ib of row c
    std::uint32_t bases;                 // byte r = the base word of row 8 r + g
};

/** The chunk offset of a lane's 16 bytes in code stream u. */
NINFER_IQ_HD int code_offset(int g, int r, int kh, int u) {
    return Mxb3Chunk::kCodeStreamBytes * u + 16 * (4 * g + 2 * r + kh);
}

/** The chunk offset of row 8 r + g's eight descriptors. */
NINFER_IQ_HD int descriptor_offset(int g, int r) {
    return Mxb3Chunk::kDescriptorOffset + 16 * g + 8 * r;
}

/** The chunk offset of the base words of rows g and g + 8. */
NINFER_IQ_HD int base_offset(int g) { return Mxb3Chunk::kBaseOffset + 2 * g; }

/** A lane's share of a chunk after the exchange. */
struct Rows {
    std::uint32_t code[2][2][kCodeStreams]; // [s][q][u]: row c's words of group 2 s + kh
    std::uint32_t descriptors[2];           // as in Raw
    float d8;                               // row c's factor 2^(base - 134)
};

#if defined(__HIPCC__)
/** Trades each other row's words between lanes c and c ^ 8. Every lane of the wave calls it. */
__device__ __forceinline__ Rows exchange(const Raw& raw, int r) {
    constexpr int kRowShiftLeft8  = 0x108; // DPP_ROW_SL8: lane L reads lane L + 8
    constexpr int kRowShiftRight8 = 0x118; // DPP_ROW_SR8: lane L reads lane L - 8
    Rows rows;
#    pragma unroll
    for (int q = 0; q < 2; ++q) {
#    pragma unroll
        for (int u = 0; u < kCodeStreams; ++u) {
            const std::uint32_t row0 = raw.code[u][2 * q];
            const std::uint32_t row1 = raw.code[u][2 * q + 1];
            rows.code[0][q][u] =
                __builtin_amdgcn_update_dpp(row0, row1, kRowShiftRight8, 0xF, 0xF, false);
            rows.code[1][q][u] =
                __builtin_amdgcn_update_dpp(row1, row0, kRowShiftLeft8, 0xF, 0xF, false);
        }
    }
    rows.descriptors[0] = raw.descriptors[0];
    rows.descriptors[1] = raw.descriptors[1];
    rows.d8             = mxb3_row_scale((raw.bases >> (8 * r)) & 0xFFU);
    return rows;
}
#endif

/**
 * The code word of sub-block 4 q + u from the three streams' words of (row, q). Bit 3 of each
 * nibble is arbitrary; decode_word masks it.
 */
NINFER_IQ_HD std::uint32_t code_word(const std::uint32_t (&stream)[kCodeStreams], int u) {
    if (u < kCodeStreams) { return stream[u]; }
    // Each step is one bit-field insert after a shift.
#if defined(__HIP_DEVICE_COMPILE__) && TRIM
    // Bits 3, 2 and 1 of each nibble from bit 3 of streams 2, 1 and 0, then one shift.
    std::uint32_t upper;
    std::uint32_t bits;
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(upper)
        : "s"(0x88888888U), "v"(stream[2]), "v"(stream[1] >> 1));
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(bits)
        : "s"(0xCCCCCCCCU), "v"(upper), "v"(stream[0] >> 2));
    return bits >> 1;
#endif
    constexpr std::uint32_t kBit1 = 0x22222222U;
    constexpr std::uint32_t kBit2 = 0x44444444U;
    const std::uint32_t low       = ((stream[1] >> 2) & kBit1) | ((stream[0] >> 3) & ~kBit1);
    return ((stream[2] >> 1) & kBit2) | (low & ~kBit2);
}

/** The weights of a code word: `even` holds weights 0, 2, 4, 6 and `odd` weights 1, 3, 5, 7. */
NINFER_IQ_HD void decode_word(const Book& book, std::uint32_t word, std::uint32_t& even,
                              std::uint32_t& odd) {
    even = mxfp4::perm(book.high, book.low, word & 0x07070707U);
    odd  = mxfp4::perm(book.high, book.low, (word >> 4) & 0x07070707U);
}

NINFER_IQ_HD std::uint32_t book_index(const std::uint32_t (&descriptors)[2], int ib) {
    return (descriptors[ib >> 2] >> (8 * (ib & 3))) & 63U;
}

/** log2 of sub-block ib's level 8 >> offset: 3 - offset, the complement of the two offset bits. */
NINFER_IQ_HD int level_shift(const std::uint32_t (&descriptors)[2], int ib) {
    return static_cast<int>((~descriptors[ib >> 2] >> (8 * (ib & 3) + 6)) & 3U);
}

} // namespace ninfer::ops::iq::mxb3
