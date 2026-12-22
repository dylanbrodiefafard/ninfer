#pragma once

// The gfx1201 lane decode of a VQ4B6_BOOK32 record chunk (storage-layouts.md Section 8.8), used by
// Column<IqExpertCodec::Vq4b6> in iq_clamped_experts_helper_kernels.cuh. It compiles for the host
// too, where tests/ops/test_vq4b6_lane.cpp runs it lane by lane.
//
// --- Loads ------------------------------------------------------------------------------------
//
// The stream ownership of MXFP4 (mxfp4_lane.h): kernel lane (kh, c), c = 8 r + g, loads the code
// words of quad lane 4 g + 2 r + kh, so a wave reads every code once, and trades the words of the
// other row with lane c ^ 8. Its row's eight descriptors and the quad's two base bytes complete the
// 34 bytes of a lane.
//
// --- Codes ------------------------------------------------------------------------------------
//
// A row's three code words hold sixteen 6-bit codes, n = 2 ib + h for weights 4 h .. 4 h + 3 of the
// lane's group in sub-block ib. Bit 5 of a code complements the selected book entry, so a staged
// table that lists a book's 32 entries and then their complements is indexed by the whole code:
// decoding four weights is one shift, one masked insert, one 4-byte read and one XOR with the mask
// of the sub-block's twin bit, which complements weights 2 and 3. The table takes 8 KiB for the
// 4 KiB of books.

#include "ops/kernel/iq_expert_common.h"

#include <cstdint>

namespace ninfer::ops::iq::vq4b6 {

inline constexpr int kCodeWords   = 3;
inline constexpr int kBooks       = 32;
inline constexpr int kBookEntries = 32;
inline constexpr int kBookWords   = kBooks * kBookEntries;
inline constexpr int kTableWords  = 2 * kBookWords;

/** One lane's loads. */
struct Raw {
    std::uint32_t code[kCodeWords][2]; // [u][row half] of quad lane 4 g + 2 r + kh
    std::uint32_t descriptors[2];      // byte ib = the descriptor of sub-block ib of row c
    std::uint32_t bases;               // byte r = the base byte of row 8 r + g
};

/** The chunk offset of a lane's 16 bytes of code words 0 and 1. */
NINFER_IQ_HD int code_low_offset(int g, int r, int kh) { return 16 * (4 * g + 2 * r + kh); }

/** The chunk offset of a lane's 8 bytes of code word 2. */
NINFER_IQ_HD int code_high_offset(int g, int r, int kh) {
    return Vq4b6Chunk::kCodeHighOffset + 8 * (4 * g + 2 * r + kh);
}

/** The chunk offset of row 8 r + g's eight descriptors. */
NINFER_IQ_HD int descriptor_offset(int g, int r) {
    return Vq4b6Chunk::kDescriptorOffset + 16 * g + 8 * r;
}

/** The chunk offset of the base bytes of rows g and g + 8. */
NINFER_IQ_HD int base_offset(int g) { return Vq4b6Chunk::kBaseOffset + 2 * g; }

/** A lane's share of a chunk after the exchange. */
struct Rows {
    std::uint32_t code[2][kCodeWords]; // [s][u]: row c's words of group 2 s + kh
    std::uint32_t descriptors[2];      // as in Raw
    float d8;                          // row c's factor vq4_row_scale(base)
};

#if defined(__HIPCC__)
/** Trades each other row's words between lanes c and c ^ 8. Every lane of the wave calls it. */
__device__ __forceinline__ Rows exchange(const Raw& raw, int r) {
    constexpr int kRowShiftLeft8  = 0x108; // DPP_ROW_SL8: lane L reads lane L + 8
    constexpr int kRowShiftRight8 = 0x118; // DPP_ROW_SR8: lane L reads lane L - 8
    Rows rows;
#    pragma unroll
    for (int u = 0; u < kCodeWords; ++u) {
        const std::uint32_t row0 = raw.code[u][0];
        const std::uint32_t row1 = raw.code[u][1];
        rows.code[0][u] = __builtin_amdgcn_update_dpp(row0, row1, kRowShiftRight8, 0xF, 0xF, false);
        rows.code[1][u] = __builtin_amdgcn_update_dpp(row1, row0, kRowShiftLeft8, 0xF, 0xF, false);
    }
    rows.descriptors[0] = raw.descriptors[0];
    rows.descriptors[1] = raw.descriptors[1];
    rows.d8             = vq4_row_scale((raw.bases >> (8 * r)) & 0xFFU);
    return rows;
}
#endif

/** Stores word `word` (below kBookWords) of the books and its complement. */
NINFER_IQ_HD void store_entry(std::uint32_t* table, int word, std::uint32_t entry) {
    const int plain             = word / kBookEntries * (2 * kBookEntries) + word % kBookEntries;
    table[plain]                = entry;
    table[plain + kBookEntries] = ~entry;
}

/** The byte offset in the table of sub-block ib's book. */
NINFER_IQ_HD std::uint32_t book_offset(const std::uint32_t (&descriptors)[2], int ib) {
    const std::uint32_t word = descriptors[ib >> 2];
    const int byte           = ib & 3;
    return (byte == 0 ? word << 8 : word >> (8 * byte - 8)) & 0x1F00U;
}

/** The complement mask of sub-block ib's twin bit: weights 2 and 3 of every code. */
NINFER_IQ_HD std::uint32_t twin_mask(const std::uint32_t (&descriptors)[2], int ib) {
    const std::uint32_t top = descriptors[ib >> 2] << (26 - 8 * (ib & 3));
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(top) >> 31) << 16;
}

/** The byte offset in the table of code n of a group: `book` is its sub-block's book_offset. */
NINFER_IQ_HD std::uint32_t entry_offset(const std::uint32_t (&code)[kCodeWords], int n,
                                        std::uint32_t book) {
    if (n < 15) {
        const std::uint32_t word = code[n / 5];
        const int bit            = 6 * (n % 5);
        return ((bit == 0 ? word << 2 : word >> (bit - 2)) & 0xFCU) | book;
    }
    // Code 15 is the top two bits of each word, those of word 0 lowest.
    return ((code[2] >> 24) & 0xC0U) |
           (((code[1] >> 26) & 0x30U) | (((code[0] >> 28) & 0x0CU) | book));
}

/** Sub-block ib's level, 5 + gain. */
NINFER_IQ_HD int level(const std::uint32_t (&descriptors)[2], int ib) {
    return 5 + static_cast<int>((descriptors[ib >> 2] >> (8 * (ib & 3) + 6)) & 3U);
}

} // namespace ninfer::ops::iq::vq4b6
