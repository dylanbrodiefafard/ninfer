#pragma once

// ninfer::ops::detail - sm_120 lane decode of the DeepSeek-V4.1-Flash expert records
// (ninfer/ops/iq_expert_record.h, storage-layouts.md Section 8) into int8 m16n8k32 A fragments,
// and the per-16-scale token mapping of the MMA. The portable stream offsets, sign and scale
// primitives are in ops/kernel/iq_expert_common.h; this header adds the CUDA register forms.
//
// Fragment ownership. Lane L = 4 g + t of a warp owns local rows g (r = 0) and g + 8 (r = 1) of a
// chunk and, in every 32-K sub-block ib, the eight-weight group t (K offsets 32 ib + 8 t .. + 7).
// m16n8k32 s8 takes A slots 4 t + i and 16 + 4 t + i of rows g and g + 8 from lane (g, t); with the
// K permutation slot 4 t + i -> 8 t + i, slot 16 + 4 t + i -> 8 t + 4 + i applied to A and B alike
// (every product still pairs a weight with the activation of its own K) a lane's A registers are
// its decoded group: w[r][0] weights 0..3 and w[r][1] weights 4..7 of row r. The B operand of
// lane (g, t) is then column g's eight activation bytes at the same K offsets, one 8-byte load,
// and the D fragment holds rows g, g + 8 at columns 2 t and 2 t + 1.
//
// Every decoded code is the exact int8 of the weight divided by its scale: for the GGUF codecs the
// scale is d (2 s + 1) / 8 (IQ2 magnitudes {8, 25, 43} with their signs, IQ1_M 8 (g + delta) in
// {+-1, +-7, +-9}); for MXFP4 it is 2^(s - 128) (codes 2 e2m1 in {0, +-1, +-2, +-3, +-4, +-6, +-8,
// +-12}); for MXB3_BOOK64 it is 2^(B - 134) times the level 8 >> o, and the codes are the int8 book
// entries (at most 96 in magnitude).

#include "ops/kernel/iq_expert_common.h"
#include "ops/kernel/iq_grids.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::iq_mma {

using ninfer::ops::iq::apply_signs;
using ninfer::ops::iq::bits3;
using ninfer::ops::iq::half_to_float;
using ninfer::ops::iq::ksign_byte;
using ninfer::ops::iq::sign_mask4;

inline constexpr int kSubBlocks = 8; // 32-K sub-blocks per 256-K super-block

// --- Device grid tables ---------------------------------------------------------------------
//
// IQ2_XXS and IQ2_XS use the GGUF magnitude grids unchanged (byte j = weight j), and MXB3_BOOK64
// its book table unchanged (byte c = the entry of code c). IQ1_M stores g + 1 in {0, 1, 2} of
// weight b in the low nibble of byte b and of weight b + 4 in its high nibble, so one 32-bit word
// gives all eight weights. Each CTA copies its table into shared memory (iq_stage_grid) before
// decoding. The source is 16-byte aligned for its uint4 loads. VQ4B6_BOOK32 has no device table:
// its books end each plane (iq_stage_plane_grid).

template <class Word, int N>
struct alignas(16) IqGridTable {
    Word words[N];
};

constexpr IqGridTable<std::uint64_t, 256> iq2xxs_grid_table() {
    IqGridTable<std::uint64_t, 256> table{};
    for (int i = 0; i < 256; ++i) { table.words[i] = ops::iq::kIq2xxsGrid[i]; }
    return table;
}

constexpr IqGridTable<std::uint64_t, 512> iq2xs_grid_table() {
    IqGridTable<std::uint64_t, 512> table{};
    for (int i = 0; i < 512; ++i) { table.words[i] = ops::iq::kIq2xsGrid[i]; }
    return table;
}

constexpr IqGridTable<std::uint64_t, 64> mxb3_book_table() {
    IqGridTable<std::uint64_t, 64> table{};
    for (int i = 0; i < 64; ++i) { table.words[i] = ops::iq::kMxb3Books[i]; }
    return table;
}

constexpr IqGridTable<std::uint32_t, 2048> iq1m_grid_table() {
    IqGridTable<std::uint32_t, 2048> table{};
    for (int i = 0; i < 2048; ++i) {
        std::uint32_t word = 0;
        for (int b = 0; b < 4; ++b) {
            // A grid byte is 0xFF, 0x00 or 0x01 (-1, 0, +1); + 1 maps it to 0, 1, 2.
            const auto low =
                static_cast<std::uint32_t>((ops::iq::kIq1sGrid[i] >> (8 * b)) + 1U) & 0xFFU;
            const auto high =
                static_cast<std::uint32_t>((ops::iq::kIq1sGrid[i] >> (8 * (b + 4))) + 1U) & 0xFFU;
            word |= (low | (high << 4)) << (8 * b);
        }
        table.words[i] = word;
    }
    return table;
}

// Constant initialization from constexpr functions: nothing runs, so nothing can throw.
// NOLINTBEGIN(bugprone-throwing-static-initialization)
__device__ const IqGridTable<std::uint64_t, 256> kIq2XxsDeviceGrid = iq2xxs_grid_table();
__device__ const IqGridTable<std::uint64_t, 512> kIq2XsDeviceGrid  = iq2xs_grid_table();
__device__ const IqGridTable<std::uint32_t, 2048> kIq1MDeviceGrid  = iq1m_grid_table();
__device__ const IqGridTable<std::uint64_t, 64> kMxb3DeviceBooks   = mxb3_book_table();

// NOLINTEND(bugprone-throwing-static-initialization)

// --- Lane codecs ----------------------------------------------------------------------------
//
// Each codec provides, for one chunk and one lane:
//   Raw                       the lane's chunk bytes in registers;
//   load<Stream>(chunk, lane) reads them (Stream: evict-first loads for records read once);
//   scale_word / quad_scales  the lane's share of its quad's sub-block scales and their gather
//                             from the four lanes t = 0..3 of the quad (kQuadScales codecs);
//   decode(raw, ib, grid, w)  the lane's group of sub-block ib as int8 (w[r][0] weights 0..3,
//                             w[r][1] weights 4..7 of row r, byte i = weight i);
// and either (kSubBlockScales false, the GGUF codecs and MXB3_BOOK64: an integer level per
// sub-block or half times one FP32 scale per row and chunk)
//   level(raw, q, r, ib, h)   the integer level (2 s + 1, or 8 >> o for MXB3_BOOK64) of row r,
//                             sub-block ib, 16-K half h;
//   d8(raw, r)                the row's scale, exact in FP32 (FP16 d / 8, or 2^(B - 134));
// or (kSubBlockScales true, MXFP4: one FP32 scale per row and sub-block)
//   sub_scale(raw, r, ib)     the scale of row r, sub-block ib, exact in FP32.

template <bool Stream, class V>
__device__ __forceinline__ V iq_record_load(const std::uint8_t* address) {
    if constexpr (Stream) {
        return __ldcs(reinterpret_cast<const V*>(address));
    } else {
        return __ldg(reinterpret_cast<const V*>(address));
    }
}

__device__ __forceinline__ std::uint32_t iq_word(const std::uint8_t* address) {
    return __ldg(reinterpret_cast<const unsigned int*>(address));
}

__device__ __forceinline__ std::uint32_t word_at(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// IQ2_XXS chunk: [0, 512) grid indices, lane L's 16 bytes at 16 L, byte e = 2 ib + r;
// [512, 1024) signs and scales, lane L's 16 bytes as two 64-bit halves: half ib / 4 holds the
// 7-bit sign index of entry (r, ib) at bit 7 (2 (ib % 4) + r), and its byte 7 the 4-bit scales of
// sub-block 2 t (low half) or 2 t + 1 (high half), row r in nibble r; [1024, 1056) FP16 d of rows
// g, g + 8 as one word at 1024 + 4 g. Level per 32 K.
struct IqLaneIq2Xxs {
    using Layout                          = ops::iq::Iq2XxsChunk;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = false;
    static constexpr bool kQuadScales     = true;
    static constexpr bool kSubBlockScales = false;
    static constexpr int kGridWords       = 256;
    using GridWord                        = std::uint64_t;
    using QuadScales                      = std::uint64_t; // nibble (r, ib) at bit 8 ib + 4 r
    static_assert(sizeof(kIq2XxsDeviceGrid.words) == kGridWords * sizeof(GridWord));

    struct Raw {
        uint4 idx;
        uint4 sgn;
        std::uint32_t d;
    };

    __device__ static const GridWord* device_grid() { return kIq2XxsDeviceGrid.words; }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        Raw raw;
        raw.idx = iq_record_load<Stream, uint4>(chunk + 16 * lane);
        raw.sgn = iq_record_load<Stream, uint4>(chunk + Layout::kSignOffset + 16 * lane);
        raw.d   = iq_word(chunk + Layout::kDOffset + 4 * (lane >> 2));
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& raw) {
        return (raw.sgn.y >> 24) | ((raw.sgn.w >> 24) << 8);
    }

    __device__ static QuadScales quad_scales(const std::uint32_t (&words)[4]) {
        return static_cast<std::uint64_t>(words[0]) | (static_cast<std::uint64_t>(words[1]) << 16) |
               (static_cast<std::uint64_t>(words[2]) << 32) |
               (static_cast<std::uint64_t>(words[3]) << 48);
    }

    __device__ static int level(const Raw& /*raw*/, QuadScales q, int r, int ib, int /*h*/) {
        return 2 * static_cast<int>((q >> (8 * ib + 4 * r)) & 15U) + 1;
    }

    __device__ static float d8(const Raw& raw, int r) {
        return half_to_float(raw.d >> (16 * r)) * 0.125F;
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* grid,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e             = 2 * ib + r;
            const std::uint32_t idx = (word_at(raw.idx, e >> 2) >> (8 * (e & 3))) & 0xFFU;
            const std::uint32_t lo  = ib < 4 ? raw.sgn.x : raw.sgn.z;
            const std::uint32_t hi  = ib < 4 ? raw.sgn.y : raw.sgn.w;
            const std::uint64_t half =
                static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
            const auto s7 = static_cast<std::uint32_t>(half >> (7 * (2 * (ib & 3) + r))) & 0x7FU;
            const std::uint32_t signs = ksign_byte(s7);
            const std::uint64_t value = grid[idx];
            w[r][0] = apply_signs(static_cast<std::uint32_t>(value), sign_mask4(signs));
            w[r][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), sign_mask4(signs >> 4));
        }
    }
};

// IQ2_XS chunk: [0, 512) and [512, 1024) the GGUF 16-bit codes (9-bit grid index, 7-bit sign
// index) of entries with ib < 4 and ib >= 4, lane L's 16 bytes at 16 L of each, halfword e % 8;
// [1024, 1152) scales, lane L's word at 1024 + 4 L holding the GGUF scale bytes of sub-blocks 2 t
// and 2 t + 1 (byte 2 (ib % 2) + r; low nibble half 0, high nibble half 1); [1152, 1184) FP16 d as
// for IQ2_XXS. Level per 16 K.
struct IqLaneIq2Xs {
    using Layout                          = ops::iq::Iq2XsChunk;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = true;
    static constexpr bool kQuadScales     = true;
    static constexpr bool kSubBlockScales = false;
    static constexpr int kGridWords       = 512;
    using GridWord                        = std::uint64_t;
    static_assert(sizeof(kIq2XsDeviceGrid.words) == kGridWords * sizeof(GridWord));

    struct QuadScales {
        std::uint32_t w[4]; // word of lane t of the quad
    };

    struct Raw {
        uint4 code_low;
        uint4 code_high;
        std::uint32_t sc;
        std::uint32_t d;
    };

    __device__ static const GridWord* device_grid() { return kIq2XsDeviceGrid.words; }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        Raw raw;
        raw.code_low  = iq_record_load<Stream, uint4>(chunk + 16 * lane);
        raw.code_high = iq_record_load<Stream, uint4>(chunk + Layout::kCodeHighOffset + 16 * lane);
        raw.sc        = iq_word(chunk + Layout::kScaleOffset + 4 * lane);
        raw.d         = iq_word(chunk + Layout::kDOffset + 4 * (lane >> 2));
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& raw) { return raw.sc; }

    __device__ static QuadScales quad_scales(const std::uint32_t (&words)[4]) {
        return QuadScales{{words[0], words[1], words[2], words[3]}};
    }

    __device__ static int level(const Raw& /*raw*/, const QuadScales& q, int r, int ib, int h) {
        return 2 * static_cast<int>((q.w[ib >> 1] >> (16 * (ib & 1) + 8 * r + 4 * h)) & 15U) + 1;
    }

    __device__ static float d8(const Raw& raw, int r) {
        return half_to_float(raw.d >> (16 * r)) * 0.125F;
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* grid,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e               = (2 * ib + r) & 7;
            const uint4& codes        = ib < 4 ? raw.code_low : raw.code_high;
            const std::uint32_t code  = (word_at(codes, e >> 1) >> (16 * (e & 1))) & 0xFFFFU;
            const std::uint32_t signs = ksign_byte(code >> 9);
            const std::uint64_t value = grid[code & 511U];
            w[r][0] = apply_signs(static_cast<std::uint32_t>(value), sign_mask4(signs));
            w[r][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), sign_mask4(signs >> 4));
        }
    }
};

// IQ1_M chunk: [0, 512) low index bytes, lane L's 16 bytes at 16 L, byte e; [512, 768) the GGUF
// qh nibbles (index bits 8..10, delta sign in bit 3), lane L's 8 bytes at 512 + 8 L, nibble e;
// [768, 864) 3-bit scales, the 12 bytes of quad g at 768 + 12 g as one 96-bit value with field
// (r, ib, h) at bit 3 (16 r + 2 ib + h); [864, 896) the FP16 d extracted from the GGUF scale words,
// as for IQ2_XXS. Codes decode to q8 = 8 (g + delta). Level per 16 K.
struct IqLaneIq1M {
    using Layout                          = ops::iq::Iq1MChunk;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = true;
    static constexpr bool kQuadScales     = false;
    static constexpr bool kSubBlockScales = false;
    static constexpr int kGridWords       = 2048;
    using GridWord                        = std::uint32_t;
    static_assert(sizeof(kIq1MDeviceGrid.words) == kGridWords * sizeof(GridWord));

    struct QuadScales {};

    struct Raw {
        uint4 qs;
        uint2 qh;
        std::uint32_t sc[3];
        std::uint32_t d;
    };

    __device__ static const GridWord* device_grid() { return kIq1MDeviceGrid.words; }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        const int g = lane >> 2;
        Raw raw;
        raw.qs = iq_record_load<Stream, uint4>(chunk + 16 * lane);
        raw.qh = iq_record_load<Stream, uint2>(chunk + Layout::kQhOffset + 8 * lane);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            raw.sc[i] = iq_word(chunk + Layout::kScaleOffset + 12 * g + 4 * i);
        }
        raw.d = iq_word(chunk + Layout::kDOffset + 4 * g);
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& /*raw*/) { return 0; }

    __device__ static QuadScales quad_scales(const std::uint32_t (& /*words*/)[4]) { return {}; }

    __device__ static int level(const Raw& raw, QuadScales /*q*/, int r, int ib, int h) {
        // Both halves at constant bit positions (r and ib are unrolled constants; h may be a lane
        // value), so the three words stay in registers.
        const int p           = 3 * (16 * r + 2 * ib);
        const std::uint32_t s = h == 0 ? bits3(raw.sc, p) : bits3(raw.sc, p + 3);
        return 2 * static_cast<int>(s) + 1;
    }

    __device__ static float d8(const Raw& raw, int r) {
        return half_to_float(raw.d >> (16 * r)) * 0.125F;
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* grid,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e               = 2 * ib + r;
            const std::uint32_t low   = (word_at(raw.qs, e >> 2) >> (8 * (e & 3))) & 0xFFU;
            const std::uint32_t qh    = e < 8 ? raw.qh.x : raw.qh.y;
            const std::uint32_t nib   = (qh >> (4 * (e & 7))) & 0xFU;
            const std::uint32_t value = grid[low | ((nib & 7U) << 8)];
            // Per byte 8 (n - 1) + (delta < 0 ? -1 : +1) = 8 n - 9 or 8 n - 7 with n in {0, 1, 2}:
            // 0x80 + 8 n - k stays in [0x77, 0x89] (no byte borrows), and ^ 0x80 maps it to the
            // two's-complement value.
            const std::uint32_t k   = (nib & 8U) != 0 ? 0x09090909U : 0x07070707U;
            const std::uint32_t n03 = value & 0x0F0F0F0FU;
            const std::uint32_t n47 = (value >> 4) & 0x0F0F0F0FU;
            w[r][0]                 = (((n03 << 3) | 0x80808080U) - k) ^ 0x80808080U;
            w[r][1]                 = (((n47 << 3) | 0x80808080U) - k) ^ 0x80808080U;
        }
    }
};

// Four E2M1 codes (nibble i of `codes`, i < 4) as the int8 bytes 2 e2m1 (byte i): the magnitude
// index (bits 0..2) selects from the positive and negative tables, and the sign bit (bit 3, moved
// to the selector's byte-4 bit) selects between them; -0 decodes to 0. Every selector nibble keeps
// bit 3 clear, so each prmt only selects bytes.
__device__ __forceinline__ std::uint32_t e2m1x4_to_s8(std::uint32_t codes) {
    const std::uint32_t index    = codes & 0x7777U;
    const std::uint32_t positive = __byte_perm(0x03020100U, 0x0C080604U, index);
    const std::uint32_t negative = __byte_perm(0xFDFEFF00U, 0xF4F8FAFCU, index);
    const std::uint32_t sign     = __byte_perm(0x00000000U, 0xFFFFFFFFU, (codes >> 1) & 0x4444U);
    return (positive & ~sign) | (negative & sign);
}

// 2^(s - 128) of an admitted UE8M0 word s in [0, 252] (tensor-formats.md Section 3.7) as FP32
// (normal for s >= 2, subnormal 2^-128 and 2^-127 below): the MXFP4 sub-block scale of the int8
// codes 2 e2m1.
__device__ __forceinline__ float ue8m0_half_scale(std::uint32_t s) {
    return __uint_as_float(s >= 2U ? (s - 1U) << 23 : 0x00200000U << s);
}

// MXFP4 chunk: [0, 2048) four streams of 512 bytes, lane L's 16 bytes at 512 j + 16 L holding the
// codes of entries e = 4 j .. 4 j + 3 (word e % 4: the eight E2M1 codes of group t, sub-block ib,
// row g + 8 r, code k in bits 4 k .. 4 k + 3); [2048, 2176) the UE8M0 scales, quad g's 16 bytes
// at 2048 + 16 g (byte 8 r + ib), which the quad's four lanes read alike. One scale per 32 K and
// no grid.
struct IqLaneMxfp4 {
    using Layout                          = ops::iq::Mxfp4Chunk;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = false;
    static constexpr bool kQuadScales     = false;
    static constexpr bool kSubBlockScales = true;
    static constexpr int kGridWords       = 0;
    using GridWord                        = std::uint32_t;

    struct QuadScales {};

    struct Raw {
        uint4 codes[4];
        uint4 scales;
    };

    __device__ static const GridWord* device_grid() { return nullptr; }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        Raw raw;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw.codes[j] = iq_record_load<Stream, uint4>(chunk + 512 * j + 16 * lane);
        }
        raw.scales =
            __ldg(reinterpret_cast<const uint4*>(chunk + Layout::kScaleOffset + 16 * (lane >> 2)));
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& /*raw*/) { return 0; }

    __device__ static QuadScales quad_scales(const std::uint32_t (& /*words*/)[4]) { return {}; }

    __device__ static float sub_scale(const Raw& raw, int r, int ib) {
        const int byte = 8 * r + ib;
        return ue8m0_half_scale((word_at(raw.scales, byte >> 2) >> (8 * (byte & 3))) & 0xFFU);
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* /*grid*/,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e              = 2 * ib + r;
            const std::uint32_t word = word_at(raw.codes[e >> 2], e & 3);
            w[r][0]                  = e2m1x4_to_s8(word & 0xFFFFU);
            w[r][1]                  = e2m1x4_to_s8(word >> 16);
        }
    }
};

// MXB3_BOOK64 chunk: [0, 1536) three code streams of 512 bytes, lane L's 16 bytes at 512 u + 16 L.
// Word 2 q + r of stream u holds, for group t of row g + 8 r, the eight 3-bit codes of sub-block
// 4 q + u in bits 0..2 of its nibbles and bit u of those of sub-block 4 q + 3 in their bit 3;
// [1536, 1664) the descriptors (book in bits 0..5, exponent offset in 6..7), quad g's 16 bytes at
// 1536 + 16 g (byte 8 r + ib), which the quad's four lanes read alike; [1664, 1680) the base words
// of rows g, g + 8 as the halfword at 1664 + 2 g. Level per 32 K, no sign step: a book is the byte
// pair a prmt selects from, and four masked nibbles are its selector.
struct IqLaneMxb3 {
    using Layout                          = ops::iq::Mxb3Chunk;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = false;
    static constexpr bool kQuadScales     = false;
    static constexpr bool kSubBlockScales = false;
    static constexpr int kGridWords       = 64;
    using GridWord                        = std::uint64_t;
    static_assert(sizeof(kMxb3DeviceBooks.words) == kGridWords * sizeof(GridWord));

    struct QuadScales {};

    struct Raw {
        uint4 codes[3];
        uint4 descriptors;
        std::uint32_t base;
    };

    __device__ static const GridWord* device_grid() { return kMxb3DeviceBooks.words; }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        const int g = lane >> 2;
        Raw raw;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            raw.codes[u] =
                iq_record_load<Stream, uint4>(chunk + Layout::kCodeStreamBytes * u + 16 * lane);
        }
        raw.descriptors =
            __ldg(reinterpret_cast<const uint4*>(chunk + Layout::kDescriptorOffset + 16 * g));
        raw.base =
            __ldg(reinterpret_cast<const unsigned short*>(chunk + Layout::kBaseOffset + 2 * g));
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& /*raw*/) { return 0; }

    __device__ static QuadScales quad_scales(const std::uint32_t (& /*words*/)[4]) { return {}; }

    __device__ static std::uint32_t descriptor(const Raw& raw, int r, int ib) {
        return (word_at(raw.descriptors, 2 * r + (ib >> 2)) >> (8 * (ib & 3))) & 0xFFU;
    }

    __device__ static int level(const Raw& raw, QuadScales /*q*/, int r, int ib, int /*h*/) {
        return static_cast<int>(8U >> (descriptor(raw, r, ib) >> 6));
    }

    __device__ static float d8(const Raw& raw, int r) {
        return ops::iq::mxb3_row_scale((raw.base >> (8 * r)) & 0xFFU);
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* grid,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int word = 2 * (ib >> 2) + r;
            std::uint32_t select;
            if ((ib & 3) < 3) {
                select = word_at(raw.codes[ib & 3], word) & 0x77777777U;
            } else {
                select = ((word_at(raw.codes[0], word) >> 3) & 0x11111111U) |
                         ((word_at(raw.codes[1], word) >> 2) & 0x22222222U) |
                         ((word_at(raw.codes[2], word) >> 1) & 0x44444444U);
            }
            // Bit 3 of every selector nibble is clear, so each prmt only selects book bytes; it
            // reads the low 16 selector bits.
            const std::uint64_t book = grid[descriptor(raw, r, ib) & 63U];
            const auto low           = static_cast<std::uint32_t>(book);
            const auto high          = static_cast<std::uint32_t>(book >> 32);
            w[r][0]                  = __byte_perm(low, high, select);
            w[r][1]                  = __byte_perm(low, high, select >> 16);
        }
    }
};

// VQ4B6_BOOK32 and VQ4B7_BOOK16, CodeBits 6 and 7. A row's sixteen codes n = 2 ib + h (h: weights 8
// t
// + 4 h .. + 3) are an entry of the book in the low bits and a complement bit on top. Chunk: lane
// L's u32 code words (u, r) at 16 L + 4 (2 u + r) for u < 2 and at 512 + 8 L + 4 r for u = 2.
//   VQ4B6  code n < 15 is bits 6 (n % 5) .. + 5 of word n / 5, code 15 the top two bits of words 0,
//          1, 2.
//   VQ4B7  the codes are one stream, code n its bits 7 n .. + 6, and its last 16 bits the u16 at
//          768 + 4 L + 2 r.
// Then the descriptors, quad g's 16 bytes (byte 8 r + ib), which the quad's four lanes read alike:
// the book and its twin bits in bits 0 .. 5, the gain in 6 .. 7; and the base bytes of rows g, g +
// 8 as one halfword per g. Level per 32 K.
template <int CodeBits>
struct IqLaneVq4 {
    static_assert(CodeBits == 6 || CodeBits == 7);
    using Layout = std::conditional_t<CodeBits == 6, ops::iq::Vq4b6Chunk, ops::iq::Vq4b7Chunk>;
    static constexpr int kChunkBytes      = Layout::kBytes;
    static constexpr bool kPer16          = false;
    static constexpr bool kQuadScales     = false;
    static constexpr bool kSubBlockScales = false;
    // The grid holds every variant of each book, word E (b + B t) + i entry i of book b (E entries,
    // B books) with twin bits t. Bit 0 complements weights 2 and 3, bit 1 (VQ4B7) weights 1 and 3.
    static constexpr int kVariants        = CodeBits == 6 ? 2 : 4;
    static constexpr int kPlaneTableWords = 1024;
    static constexpr int kGridWords       = kVariants * kPlaneTableWords;
    using GridWord                        = std::uint32_t;
    static_assert(iq_codec_traits(IqExpertCodec::Vq4b6).table_bytes ==
                  kPlaneTableWords * sizeof(GridWord));
    static_assert(iq_codec_traits(IqExpertCodec::Vq4b7).table_bytes ==
                  kPlaneTableWords * sizeof(GridWord));

    struct QuadScales {};

    struct RawVq4b6 {
        uint4 code_low;
        uint2 code_high;
        uint4 descriptors;
        std::uint32_t base;
    };

    struct RawVq4b7 {
        uint4 code_low;
        uint2 code_high;
        std::uint32_t code_tail; // Row g + 8 r's last 16 bits in half r.
        std::uint32_t base;
        uint4 descriptors;
    };

    using Raw = std::conditional_t<CodeBits == 6, RawVq4b6, RawVq4b7>;

    // Copies the 16-byte aligned plane table and its twins, spread over the CTA's threads.
    __device__ static void stage_plane_grid(GridWord* grid, const std::uint8_t* table) {
        constexpr int kUnits = kPlaneTableWords / 4;
        for (int i = static_cast<int>(threadIdx.x); i < kUnits; i += static_cast<int>(blockDim.x)) {
            const uint4 book = __ldg(reinterpret_cast<const uint4*>(table) + i);
            auto* out        = reinterpret_cast<uint4*>(grid);
            out[i]           = book;
#pragma unroll
            for (int t = 1; t < kVariants; ++t) {
                const std::uint32_t twin =
                    ((t & 1) != 0 ? 0xFFFF0000U : 0U) ^ ((t & 2) != 0 ? 0xFF00FF00U : 0U);
                out[t * kUnits + i] =
                    make_uint4(book.x ^ twin, book.y ^ twin, book.z ^ twin, book.w ^ twin);
            }
        }
    }

    template <bool Stream>
    __device__ static Raw load(const std::uint8_t* chunk, int lane) {
        const int g = lane >> 2;
        Raw raw;
        raw.code_low  = iq_record_load<Stream, uint4>(chunk + 16 * lane);
        raw.code_high = iq_record_load<Stream, uint2>(chunk + Layout::kCodeHighOffset + 8 * lane);
        if constexpr (CodeBits == 7) {
            raw.code_tail =
                iq_record_load<Stream, std::uint32_t>(chunk + Layout::kCodeTailOffset + 4 * lane);
        }
        raw.descriptors =
            __ldg(reinterpret_cast<const uint4*>(chunk + Layout::kDescriptorOffset + 16 * g));
        raw.base =
            __ldg(reinterpret_cast<const unsigned short*>(chunk + Layout::kBaseOffset + 2 * g));
        return raw;
    }

    __device__ static std::uint32_t scale_word(const Raw& /*raw*/) { return 0; }

    __device__ static QuadScales quad_scales(const std::uint32_t (& /*words*/)[4]) { return {}; }

    __device__ static int level(const Raw& raw, QuadScales /*q*/, int r, int ib, int /*h*/) {
        return 5 + static_cast<int>(
                       (word_at(raw.descriptors, 2 * r + (ib >> 2)) >> (8 * (ib & 3) + 6)) & 3U);
    }

    __device__ static float d8(const Raw& raw, int r) {
        return ops::iq::vq4_row_scale((raw.base >> (8 * r)) & 0xFFU);
    }

    __device__ static std::uint32_t code_word(const Raw& raw, int r, int u) {
        if (u < 2) { return word_at(raw.code_low, 2 * u + r); }
        if constexpr (CodeBits == 7) {
            if (u == 3) { return r == 0 ? raw.code_tail : raw.code_tail >> 16; }
        }
        return r == 0 ? raw.code_high.x : raw.code_high.y;
    }

    // All ones when bit `bit` of `word` is set, else zero.
    __device__ static std::uint32_t bit_mask(std::uint32_t word, int bit) {
        return static_cast<std::uint32_t>(static_cast<std::int32_t>(word << (31 - bit)) >> 31);
    }

    // Row r's code n: its entry from bit 2 up (a byte offset into the book; higher bits are
    // undefined) and its complement mask.
    __device__ static void code(const Raw& raw, int r, int n, std::uint32_t& entry,
                                std::uint32_t& mask) {
        if constexpr (CodeBits == 7) {
            const int first = 7 * n;
            const int u     = first >> 5;
            const int shift = first & 31;
            if (shift < 2) {
                entry = code_word(raw, r, u) << (2 - shift);
            } else if (shift <= 26) {
                entry = code_word(raw, r, u) >> (shift - 2);
            } else {
                entry = __funnelshift_r(code_word(raw, r, u), code_word(raw, r, u + 1), shift - 2);
            }
            mask = bit_mask(code_word(raw, r, (first + 6) >> 5), (first + 6) & 31);
        } else if (n < 15) {
            const std::uint32_t word = code_word(raw, r, n / 5);
            const int shift          = 6 * (n % 5);
            entry                    = shift < 2 ? word << (2 - shift) : word >> (shift - 2);
            mask                     = bit_mask(word, shift + 5);
        } else {
            const std::uint32_t top = (code_word(raw, r, 0) >> 28) & 0xCU;
            entry                   = top | ((code_word(raw, r, 1) >> 26) & 0x30U) |
                                      ((code_word(raw, r, 2) >> 24) & 0x40U);
            mask                    = bit_mask(code_word(raw, r, 2), 31);
        }
    }

    __device__ static void decode(const Raw& raw, int ib, const GridWord* grid,
                                  std::uint32_t (&w)[2][2]) {
        constexpr int kBookShift           = CodeBits + 1; // A book is 2^(CodeBits - 1) words.
        constexpr std::uint32_t kBookMask  = 63U << kBookShift;
        constexpr std::uint32_t kEntryMask = (1U << kBookShift) - 4;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const std::uint32_t descriptors = word_at(raw.descriptors, 2 * r + (ib >> 2));
            const int byte                  = 8 * (ib & 3);
            const std::uint32_t book = (byte < kBookShift ? descriptors << (kBookShift - byte)
                                                          : descriptors >> (byte - kBookShift)) &
                                       kBookMask;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                std::uint32_t entry;
                std::uint32_t mask;
                code(raw, r, 2 * ib + h, entry, mask);
                const auto* at =
                    reinterpret_cast<const std::uint8_t*>(grid) + (book | (entry & kEntryMask));
                w[r][h] = *reinterpret_cast<const GridWord*>(at) ^ mask;
            }
        }
    }
};

using IqLaneVq4b6 = IqLaneVq4<6>;
using IqLaneVq4b7 = IqLaneVq4<7>;

// The lane codec of an IqExpertCodec.
template <IqExpertCodec>
struct IqLaneOf;

template <>
struct IqLaneOf<IqExpertCodec::Iq1M> {
    using Lane = IqLaneIq1M;
};

template <>
struct IqLaneOf<IqExpertCodec::Iq2Xxs> {
    using Lane = IqLaneIq2Xxs;
};

template <>
struct IqLaneOf<IqExpertCodec::Iq2Xs> {
    using Lane = IqLaneIq2Xs;
};

template <>
struct IqLaneOf<IqExpertCodec::Mxfp4> {
    using Lane = IqLaneMxfp4;
};

template <>
struct IqLaneOf<IqExpertCodec::Mxb3> {
    using Lane = IqLaneMxb3;
};

template <>
struct IqLaneOf<IqExpertCodec::Vq4b6> {
    using Lane = IqLaneVq4b6;
};

template <>
struct IqLaneOf<IqExpertCodec::Vq4b7> {
    using Lane = IqLaneVq4b7;
};

template <IqExpertCodec Codec>
using IqLaneFor = typename IqLaneOf<Codec>::Lane;

// Shared-memory words a codec's grid occupies in a statically sized array: a grid-free codec keeps
// one unused word so the array stays well formed.
template <class Codec>
__host__ __device__ constexpr int iq_grid_array_words() {
    return Codec::kGridWords > 0 ? Codec::kGridWords : 1;
}

// Whether a codec's grid table is a device constant; otherwise each plane ends with a table.
template <class Codec>
concept IqDeviceGrid = requires { Codec::device_grid(); };

// Copies a codec's constant grid table into shared memory (16-byte units; every table is a multiple
// of 16 bytes); nothing for a grid-free codec or one whose planes hold the table. The caller
// synchronizes before the first decode, as after iq_stage_plane_grid.
template <class Codec>
__device__ __forceinline__ void iq_stage_grid(typename Codec::GridWord* grid) {
    constexpr int kBytes = Codec::kGridWords * static_cast<int>(sizeof(typename Codec::GridWord));
    static_assert(kBytes % 16 == 0);
    if constexpr (kBytes > 0 && IqDeviceGrid<Codec>) {
        const auto* source = reinterpret_cast<const uint4*>(Codec::device_grid());
        for (int i = static_cast<int>(threadIdx.x); i < kBytes / 16;
             i += static_cast<int>(blockDim.x)) {
            reinterpret_cast<uint4*>(grid)[i] = __ldg(source + i);
        }
    }
}

// Stages the grid from the table that follows the `Chunks` chunks of `plane`, for a codec without
// a device table.
template <class Codec, int Chunks>
__device__ __forceinline__ void iq_stage_plane_grid(typename Codec::GridWord* grid,
                                                    const std::uint8_t* plane) {
    Codec::stage_plane_grid(grid, plane + std::int64_t{Chunks} * Codec::kChunkBytes);
}

// The quad's scales of the lane's chunk, gathered from its four lanes (every lane must call it).
template <class Codec>
__device__ __forceinline__ typename Codec::QuadScales iq_quad_scales(const typename Codec::Raw& raw,
                                                                     int lane) {
    if constexpr (Codec::kQuadScales) {
        const std::uint32_t word = Codec::scale_word(raw);
        std::uint32_t words[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { words[i] = __shfl_sync(0xFFFFFFFFU, word, (lane & ~3) | i); }
        return Codec::quad_scales(words);
    } else {
        return {};
    }
}

// --- Per-16-scale token mapping -------------------------------------------------------------
//
// Per-16-scale codecs (IQ2_XS, IQ1_M) cannot mix the two 16-K halves (groups t = 0, 1 and 2, 3)
// in one int32 sum. MmaMode chooses how the eight B columns of an m16n8k32 step carry them:
//   Plain           per-32 levels: B column n is token n; one MMA per sub-block.
//   SplitHalves     per-16 levels, at most four tokens: B column n is token n % 4 restricted to
//                   the K of half n / 4 (zero elsewhere), so one MMA yields both halves' sums; each
//                   lane scales its half's sums by that half's level, and a final exchange with
//                   lane t ^ 2 adds the two halves' FP32 accumulators, leaving tokens 2 t + j in
//                   lanes t < 2.
//   AdjacentHalves  per-16 levels, at most four tokens: B column n is token n / 2 restricted to
//                   half n % 2, so one MMA leaves both halves' sums of token t in lane t's adjacent
//                   D columns 2 t and 2 t + 1; the lane combines them with their levels in int32,
//                   exactly as MaskedHalves does, so a column's result is bit-identical to it.
//   MaskedHalves    per-16 levels, up to eight tokens: two MMAs per sub-block, pass p restricting B
//                   to half p; B column n is token n.
enum class MmaMode { Plain, SplitHalves, AdjacentHalves, MaskedHalves };

// Tokens one SplitHalves or AdjacentHalves step carries.
inline constexpr int kHalvesMaxTokens = 4;

// The mode of a decode kernel instantiated for jobs of at most TMax tokens. At TMax > 4 a
// per-16-scale codec's job of at most kHalvesMaxTokens tokens takes AdjacentHalves instead
// (with_job_mode in ops/kernel/iq_clamped_experts.cuh); SplitHalves stays the mode of the
// TMax <= 4 kernels.
template <class Codec, int TMax>
__host__ __device__ constexpr MmaMode mma_mode() {
    static_assert(TMax >= 1 && TMax <= 8);
    if constexpr (!Codec::kPer16) { return MmaMode::Plain; }
    if constexpr (TMax <= kHalvesMaxTokens) { return MmaMode::SplitHalves; }
    return MmaMode::MaskedHalves;
}

// Token of lane (g, t)'s B column for pass `pass`, or -1 when the column is zero.
__device__ __forceinline__ int mma_b_token(MmaMode mode, int g, int t, int pass, int tokens) {
    int token = g;
    if (mode == MmaMode::SplitHalves) {
        token = g & 3;
        if ((g >> 2) != (t >> 1)) { return -1; }
    } else if (mode == MmaMode::AdjacentHalves) {
        token = g >> 1;
        if ((g & 1) != (t >> 1)) { return -1; }
    } else if (mode == MmaMode::MaskedHalves) {
        if ((t >> 1) != pass) { return -1; }
    }
    return token < tokens ? token : -1;
}

// Token columns a lane's D fragment holds per row: one (both of AdjacentHalves' D columns are
// halves of token t) or two.
__host__ __device__ constexpr int mma_lane_tokens(MmaMode mode) {
    return mode == MmaMode::AdjacentHalves ? 1 : 2;
}

// Token of lane t's j-th D token column, j < mma_lane_tokens(mode) (before the SplitHalves
// exchange).
__device__ __forceinline__ int mma_d_token(MmaMode mode, int t, int j) {
    return mode == MmaMode::SplitHalves      ? 2 * (t & 1) + j
           : mode == MmaMode::AdjacentHalves ? t
                                             : 2 * t + j;
}

} // namespace ninfer::ops::detail::iq_mma
