#pragma once

// The gfx1201 lane decode of the VQ4 record chunks, whose codes select four weights each:
// VQ4B6_BOOK32 with 6-bit codes (storage-layouts.md Section 8.8) and VQ4B7_BOOK16 with 7-bit codes
// (Section 8.9). Column in
// iq_clamped_experts_helper_kernels.cuh uses it. It compiles for the host too, where
// tests/ops/test_vq4_lane.cpp runs it lane by lane. `Bits` is the width of a code.
//
// --- Loads ------------------------------------------------------------------------------------
//
// The stream ownership of MXFP4 (mxfp4_lane.h): kernel lane (kh, c), c = 8 r + g, loads the code
// words of quad lane 4 g + 2 r + kh, so a wave reads every code once, and trades the words of the
// other row with lane c ^ 8. Its row's eight descriptors and the quad's two base bytes complete the
// lane's bytes.
//
// --- Codes ------------------------------------------------------------------------------------
//
// A row's code words hold sixteen codes, n = 2 ib + h for weights 4 h .. 4 h + 3 of the lane's
// group in sub-block ib. The top bit of a code complements the selected book entry, and the twin
// bit of the sub-block's descriptor complements its weights 2 and 3. The staged table holds every
// entry in all four forms, indexed by the twin bit, the book and the whole code, the first two
// being the low descriptor bits as stored: decoding four weights is one shift, one masked insert
// and one 4-byte read. The table takes 16 KiB for the 4 KiB of books. The 7-bit format has a second
// twin bit above the first, which complements weights 1 and 3; its forms would double the table, so
// it is an XOR after the read.

#include "ops/kernel/iq_expert_common.h"

#include <cstdint>

namespace ninfer::ops::iq::vq4 {

inline constexpr int kBookWords  = 1024;
inline constexpr int kTableWords = 4 * kBookWords;

/** The code streams and the descriptor fields of a code width. */
template <int Bits>
struct Format;

template <>
struct Format<6> {
    using Chunk                    = Vq4b6Chunk;
    static constexpr int kWords    = 3; // code words of a row's group
    static constexpr int kLevel    = 5; // the level of gain 0
    static constexpr int kGainBits = 2;
};

template <>
struct Format<7> {
    using Chunk                    = Vq4b7Chunk;
    static constexpr int kWords    = 4; // the last holds 16 bits of each row
    static constexpr int kLevel    = 5;
    static constexpr int kGainBits = 2;
};

/** Entries of a book: a code without its complement bit. */
template <int Bits>
inline constexpr int kBookEntries = 1 << (Bits - 1);

/** One lane's loads. */
template <int Bits>
struct Raw {
    std::uint32_t code[3][2];     // [u][row half] of quad lane 4 g + 2 r + kh
    std::uint32_t tail;           // 7-bit codes: the last 16 bits of both rows, row 1's on top
    std::uint32_t descriptors[2]; // byte ib = the descriptor of sub-block ib of row c
    std::uint32_t bases;          // byte r = the base byte of row 8 r + g
};

/** The chunk offset of a lane's 16 bytes of code words 0 and 1. */
NINFER_IQ_HD int code_low_offset(int g, int r, int kh) { return 16 * (4 * g + 2 * r + kh); }

/** The chunk offset of a lane's 8 bytes of code word 2. */
template <int Bits>
NINFER_IQ_HD int code_high_offset(int g, int r, int kh) {
    return Format<Bits>::Chunk::kCodeHighOffset + 8 * (4 * g + 2 * r + kh);
}

/** The chunk offset of a lane's 4 bytes with the last 16 code bits of both rows (7-bit codes). */
template <int Bits>
NINFER_IQ_HD int code_tail_offset(int g, int r, int kh) {
    return Format<Bits>::Chunk::kCodeTailOffset + 4 * (4 * g + 2 * r + kh);
}

/** The chunk offset of row 8 r + g's eight descriptors. */
template <int Bits>
NINFER_IQ_HD int descriptor_offset(int g, int r) {
    return Format<Bits>::Chunk::kDescriptorOffset + 16 * g + 8 * r;
}

/** The chunk offset of the base bytes of rows g and g + 8. */
template <int Bits>
NINFER_IQ_HD int base_offset(int g) {
    return Format<Bits>::Chunk::kBaseOffset + 2 * g;
}

/** A lane's share of a chunk after the exchange. */
template <int Bits>
struct Rows {
    std::uint32_t code[2][Format<Bits>::kWords]; // [s][u]: row c's words of group 2 s + kh
    std::uint32_t descriptors[2];                // as in Raw
    float d8;                                    // row c's factor vq4_row_scale(base)
};

#if defined(__HIPCC__)
/** Trades each other row's words between lanes c and c ^ 8. Every lane of the wave calls it. */
template <int Bits>
__device__ __forceinline__ Rows<Bits> exchange(const Raw<Bits>& raw, int r) {
    constexpr int kRowShiftLeft8  = 0x108; // DPP_ROW_SL8: lane L reads lane L + 8
    constexpr int kRowShiftRight8 = 0x118; // DPP_ROW_SR8: lane L reads lane L - 8
    Rows<Bits> rows;
#    pragma unroll
    for (int u = 0; u < 3; ++u) {
        const std::uint32_t row0 = raw.code[u][0];
        const std::uint32_t row1 = raw.code[u][1];
        rows.code[0][u] = __builtin_amdgcn_update_dpp(row0, row1, kRowShiftRight8, 0xF, 0xF, false);
        rows.code[1][u] = __builtin_amdgcn_update_dpp(row1, row0, kRowShiftLeft8, 0xF, 0xF, false);
    }
    if constexpr (Bits == 7) {
        // Both rows share a word: a lane keeps its own group and takes the other from lane c ^ 8.
        rows.code[0][3] =
            __builtin_amdgcn_update_dpp(raw.tail, raw.tail, kRowShiftRight8, 0xF, 0xF, false) >>
            (16 * r);
        rows.code[1][3] =
            __builtin_amdgcn_update_dpp(raw.tail, raw.tail, kRowShiftLeft8, 0xF, 0xF, false) >>
            (16 * r);
    }
    rows.descriptors[0] = raw.descriptors[0];
    rows.descriptors[1] = raw.descriptors[1];
    rows.d8             = vq4_row_scale((raw.bases >> (8 * r)) & 0xFFU);
    return rows;
}
#endif

/** Stores the four forms of word `word` (below kBookWords) of the books. */
template <int Bits>
NINFER_IQ_HD void store_entry(std::uint32_t* table, int word, std::uint32_t entry) {
    constexpr int kEntries         = kBookEntries<Bits>;
    const int plain                = word / kEntries * (2 * kEntries) + word % kEntries;
    const int twin                 = plain + kTableWords / 2;
    const std::uint32_t twin_entry = entry ^ 0xFFFF0000U;
    table[plain]                   = entry;
    table[plain + kEntries]        = ~entry;
    table[twin]                    = twin_entry;
    table[twin + kEntries]         = ~twin_entry;
}

/** The byte offset in the table of sub-block ib's book in the form its twin bit selects. */
template <int Bits>
NINFER_IQ_HD std::uint32_t book_offset(const std::uint32_t (&descriptors)[2], int ib) {
    // The table has 2^(Bits + 2) bytes for one book in one twin form.
    constexpr int kShift          = Bits + 2;
    constexpr std::uint32_t kMask = 4U * kTableWords - (1U << kShift);
    const std::uint32_t word      = descriptors[ib >> 2];
    const int bit                 = 8 * (ib & 3);
    return (bit < kShift ? word << (kShift - bit) : word >> (bit - kShift)) & kMask;
}

/** The byte offset in the table of code n of a group: `book` is its sub-block's book_offset. */
template <int Bits>
NINFER_IQ_HD std::uint32_t entry_offset(const std::uint32_t (&code)[Format<Bits>::kWords], int n,
                                        std::uint32_t book) {
    if constexpr (Bits == 6) {
        if (n < 15) {
            const std::uint32_t word = code[n / 5];
            const int bit            = 6 * (n % 5);
            return ((bit == 0 ? word << 2 : word >> (bit - 2)) & 0xFCU) | book;
        }
        // Code 15 is the top two bits of each word, those of word 0 lowest.
        return ((code[2] >> 24) & 0xC0U) |
               (((code[1] >> 26) & 0x30U) | (((code[0] >> 28) & 0x0CU) | book));
    } else {
        // Bits 7 n .. 7 n + 6 of the stream, brought to bits 2 .. 8. A code that crosses a word
        // boundary takes one v_alignbit_b32 in place of the shift. Bits 16 .. 31 of the last word
        // are arbitrary; the mask drops them.
        const int first = 7 * n - 2;
        if (first < 0) { return ((code[0] << 2) & 0x1FCU) | book; }
        const int u     = first / 32;
        const int shift = first % 32;
        // The two-shift form is that instruction; as one 64-bit value, the compiler reads both
        // words from memory at once and keeps the array on the stack.
        const std::uint32_t bits =
            shift + 9 <= 32 ? code[u] >> shift : (code[u] >> shift) | (code[u + 1] << (32 - shift));
        return (bits & 0x1FCU) | book;
    }
}

/** The 7-bit format's second twin bit of sub-block ib, descriptor bit 5, as a complement mask. */
NINFER_IQ_HD std::uint32_t second_twin_mask(const std::uint32_t (&descriptors)[2], int ib) {
    const std::uint32_t top = descriptors[ib >> 2] << (26 - 8 * (ib & 3));
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(top) >> 31) & 0xFF00FF00U;
}

/** Sub-block ib's level. */
template <int Bits>
NINFER_IQ_HD int level(const std::uint32_t (&descriptors)[2], int ib) {
    constexpr int kGainBits = Format<Bits>::kGainBits;
    return Format<Bits>::kLevel +
           static_cast<int>((descriptors[ib >> 2] >> (8 * (ib & 3) + 8 - kGainBits)) &
                            ((1U << kGainBits) - 1));
}

} // namespace ninfer::ops::iq::vq4
