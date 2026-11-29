#pragma once

// DeepSeek-V4.1-Flash M0.6 kernel prototypes (plans/deepseek-v4.1-flash.md §8.1): the candidate
// joint expert record layout (plan finding M6) and the lane decode shared by the sm_120a kernels,
// the gfx1201 kernels and their CPU emulation. Every function here compiles for the host, CUDA
// and HIP, so the CPU check (m0_cpu_check.cpp) runs the exact decode the GPU kernels run.
//
// --- Record layout (one contract for both devices) ----------------------------------------------
//
// An expert record is its gate|up plane, then its down plane, each in its own codec (the layer's
// codec pair). A plane is a sequence of tiles of 16 local rows; tile m holds KB chunks, one per
// GGUF super-block (256 K) of its rows, chunk (m, kb) at byte (m KB + kb) * kChunkBytes:
//
//   gate|up plane: 288 tiles, KB = 20 (K = 5120). Local row rho < 8 of tile m is gate row
//                  8 m + rho, rho >= 8 is up row 8 m + rho - 8, so one tile yields eight complete
//                  intermediate rows.
//   down plane:    320 tiles, KB = 9 (K = 2304). Local row rho of tile m is down row 16 m + rho.
//
// A chunk holds the 16 rows' GGUF super-blocks bit for bit (the same bytes: 16 x 66, 74 or 56),
// rearranged into lane streams. Lane L = 4 g + t of a 32-lane warp or wave owns local rows
// g (r = 0) and g + 8 (r = 1) and, in every 32-K sub-block ib = 0..7, the eight-weight group t
// (K offsets 32 ib + 8 t .. + 7, one grid entry). Entry e = 2 ib + r names the lane's
// (row, sub-block) pair. Each stream starts 16-byte aligned; a warp-wide load of a per-lane stream
// (16 or 8 bytes per lane) is one contiguous 512- or 256-byte segment, and the small word streams
// (scale words, d) are read per lane or shared by the four lanes of a quad.
//
// Why this ownership. An int8 MMA sums its K step exactly in int32, so one K step must not mix
// weight scales: the sm_120 m16n8k32 step covers one sub-block (32 K) of 16 rows, and a lane's A
// fragment holds rows g and g + 8 at eight K, which (after a K permutation applied to A and B
// alike) is exactly one grid group of each row. The gfx1201 kernels read the same chunks with
// column ownership (lane 16 kh + c takes row c in groups kh and 2 + kh from two source lanes'
// streams), which is the 16x16x16 iu8 WMMA B layout, so decoded registers feed the WMMA directly;
// each WMMA K step is one 16-K half. Flash-Next's 32-K-per-lane layout would mix four sub-blocks
// in one int8 K step.
//
// --- Numerics -----------------------------------------------------------------------------------
//
// Decode is exact: IQ2 codes are +-{8, 25, 43}; IQ1_M codes are q8 = 8 (g + delta) in
// {+-1, +-7, +-9} with the group scale d (2 s + 1) / 8; Q5_K codes are q in [0, 31]. Every scale
// d (2 s + 1) / 8 and d sc, dmin m is exact in FP32. Activations are int8 per 32 with an FP32
// scale (the A8 profile of plan §1.4 and §5.2).

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#    include <hip/hip_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define M0_HD           __host__ __device__ __forceinline__
#    define M0_HD_CONSTEXPR __host__ __device__ constexpr
#else
#    define M0_HD           inline
#    define M0_HD_CONSTEXPR constexpr
#endif

// Unrolling hint for the device passes only (a host compiler warns on the pragma).
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#    define M0_UNROLL _Pragma("unroll")
#else
#    define M0_UNROLL
#endif

namespace m0 {

// --- Geometry -----------------------------------------------------------------------------------

constexpr int kSuperK        = 256; // weights per GGUF super-block
constexpr int kSubK          = 32;  // weights per sub-block (activation quantization group)
constexpr int kTileRows      = 16;
constexpr int kLanes         = 32;
constexpr int kHidden        = 5120;
constexpr int kInter         = 2304;
constexpr int kGateUpTiles   = 2 * kInter / kTileRows; // 288
constexpr int kGateUpKb      = kHidden / kSuperK;      // 20
constexpr int kDownTiles     = kHidden / kTileRows;    // 320
constexpr int kDownKb        = kInter / kSuperK;       // 9
constexpr float kSwigluLimit = 10.0F;

// --- Portable bit primitives --------------------------------------------------------------------

struct alignas(16) U32x4 {
    std::uint32_t x, y, z, w;
};

struct alignas(8) U32x2 {
    std::uint32_t x, y;
};

M0_HD std::uint32_t word_at(const U32x4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

M0_HD std::uint64_t low64(const U32x4& v) {
    return static_cast<std::uint64_t>(v.x) | (static_cast<std::uint64_t>(v.y) << 32);
}

M0_HD std::uint64_t high64(const U32x4& v) {
    return static_cast<std::uint64_t>(v.z) | (static_cast<std::uint64_t>(v.w) << 32);
}

M0_HD int popcount32(std::uint32_t v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __popc(v);
#else
    return __builtin_popcount(v);
#endif
}

M0_HD float bits_to_float(std::uint32_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

// Exact IEEE binary16 -> binary32 of the low 16 bits of `h` (one conversion instruction on the
// devices; subnormals are exact since the builds do not flush them).
M0_HD float half_to_float(std::uint32_t h) {
#if defined(__CUDA_ARCH__)
    float value;
    // NOLINTNEXTLINE(portability-no-assembler): cvt.f32.f16 is exact for every binary16 value
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(static_cast<unsigned short>(h)));
    return value;
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h)));
#else
    const std::uint32_t sign     = (h & 0x8000U) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0) {
        // Zero or subnormal: mantissa * 2^-24, exact in FP32.
        const float magnitude = static_cast<float>(mantissa) * 5.9604644775390625e-8F;
        return sign != 0 ? -magnitude : magnitude;
    }
    if (exponent == 31) { return bits_to_float(sign | 0x7F800000U | (mantissa << 13)); }
    return bits_to_float(sign | ((exponent + 112U) << 23) | (mantissa << 13));
#endif
}

// The GGUF ksigns_iq2xs entry of a 7-bit sign index: bit 7 makes the number of negative signs of
// the eight-weight group even.
M0_HD std::uint32_t ksign_byte(std::uint32_t s7) {
    return s7 | ((static_cast<std::uint32_t>(popcount32(s7)) & 1U) << 7);
}

// 0xFF in byte j of the result where bit j (j = 0..3) of `bits` is set, else 0x00.
M0_HD std::uint32_t sign_mask4(std::uint32_t bits) {
    // Byte j keeps bit j alone (0 or 2^j <= 8); adding 0x7F sets the byte's MSB iff the bit was
    // set, without a carry into the next byte.
    const std::uint32_t msb = (((bits & 0xFU) * 0x01010101U) & 0x08040201U) + 0x7F7F7F7FU;
    const std::uint32_t top = msb & 0x80808080U;
    return top | (top - (top >> 7)); // 0x80 -> 0xFF per byte; no byte borrows
}

// Bytes of `magnitudes` (each < 128) negated where `mask` bytes are 0xFF: ~v + 1 = -v per byte,
// and ~v + 1 <= 0xFF for v >= 1, so no carry crosses a byte.
M0_HD std::uint32_t apply_signs(std::uint32_t magnitudes, std::uint32_t mask) {
    return (magnitudes ^ mask) + (mask & 0x01010101U);
}

// A 3-bit field at bit `p` (p <= 93) of the 96-bit little-endian value {w[0], w[1], w[2]}.
M0_HD std::uint32_t bits3(const std::uint32_t (&w)[3], int p) {
    const int i     = p >> 5;
    const int shift = p & 31;
    std::uint32_t v = w[i] >> shift;
    if (shift > 29) { v |= w[i + 1] << (32 - shift); }
    return v & 7U;
}

// --- GGUF blocks (ggml-common.h) ----------------------------------------------------------------

struct BlockIq2Xxs {
    std::uint16_t d;
    std::uint16_t qs[32];
};

struct BlockIq2Xs {
    std::uint16_t d;
    std::uint16_t qs[32];
    std::uint8_t scales[8];
};

struct BlockIq1M {
    std::uint8_t qs[32];
    std::uint8_t qh[16];
    std::uint8_t scales[8];
};

struct BlockQ5K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};

static_assert(sizeof(BlockIq2Xxs) == 66 && sizeof(BlockIq2Xs) == 74 && sizeof(BlockIq1M) == 56 &&
              sizeof(BlockQ5K) == 176);

// The FP16 super-block scale of an IQ1_M block, scattered over the top nibbles of its four
// little-endian scale words (ggml-quants.c dequantize_row_iq1_m).
inline std::uint16_t iq1m_block_d(const BlockIq1M& block) {
    std::uint16_t sc[4];
    std::memcpy(sc, block.scales, sizeof(sc));
    return static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                      ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
}

// --- Codecs -------------------------------------------------------------------------------------
//
// Each codec provides, for one chunk and one lane:
//   Raw                 the lane's chunk bytes in registers;
//   load(loader, lane)  reads them through a device- or host-specific loader (stream16/stream8 for
//                       record streams, word for the small shared streams);
//   scale_word(raw)     the lane's share of its quad's sub-block scales (kQuadScales codecs), which
//                       a device gathers from the four lanes of the quad (t = 0..3) into
//                       quad_scales(words[4]);
//   scale(raw, q, r, ib, h)  the exact FP32 weight scale of row r, sub-block ib, 16-K half h;
//   decode(raw, ib, grid, w) the lane's group of sub-block ib as int8: w[r][0] holds weights
//                       0..3 and w[r][1] weights 4..7 of row r (byte i = weight i).
// The device grid table (GridWord[kGridWords]) is built on the host by make_grid().

// IQ2_XXS chunk (1056 B): [0, 512) grid indices, lane L's 16 bytes at 16 L, byte e;
// [512, 1024) signs and scales, lane L's 16 bytes at 512 + 16 L as two 64-bit halves: half
// ib / 4 holds the 7-bit sign index of entry (r, ib) at bit 7 (2 (ib % 4) + r) (bits 0..55), and
// its byte 7 holds the 4-bit scales of sub-block 2 t (low half) or 2 t + 1 (high half), row r in
// nibble r; [1024, 1056) FP16 d of rows g, g + 8 as one 32-bit word at 1024 + 4 g.
struct Iq2Xxs {
    static constexpr const char* kName = "IQ2_XXS";
    static constexpr int kBlockBytes   = 66;
    static constexpr int kChunkBytes   = kTileRows * kBlockBytes;
    static constexpr int kSignOffset   = 512;
    static constexpr int kDOffset      = 1024;
    static constexpr bool kScalePer16  = false;
    static constexpr bool kQuadScales  = true;
    static constexpr int kGridWords    = 256;
    using GridWord                     = std::uint64_t;
    using Block                        = BlockIq2Xxs;
    using QuadScales                   = std::uint64_t; // nibble (r, ib) at bit 8 ib + 4 r

    struct Raw {
        U32x4 idx;
        U32x4 sgn;
        std::uint32_t d;
    };

    template <class Loader>
    M0_HD static Raw load(const Loader& loader, int lane) {
        Raw raw;
        raw.idx = loader.stream16(16 * lane);
        raw.sgn = loader.stream16(kSignOffset + 16 * lane);
        raw.d   = loader.word(kDOffset + 4 * (lane >> 2));
        return raw;
    }

    M0_HD static std::uint32_t scale_word(const Raw& raw) {
        return (raw.sgn.y >> 24) | ((raw.sgn.w >> 24) << 8);
    }

    M0_HD static QuadScales quad_scales(const std::uint32_t (&words)[4]) {
        return static_cast<std::uint64_t>(words[0]) | (static_cast<std::uint64_t>(words[1]) << 16) |
               (static_cast<std::uint64_t>(words[2]) << 32) |
               (static_cast<std::uint64_t>(words[3]) << 48);
    }

    M0_HD static float scale(const Raw& raw, QuadScales q, int r, int ib, int /*h*/) {
        const auto ls = static_cast<std::uint32_t>(q >> (8 * ib + 4 * r)) & 15U;
        return half_to_float(raw.d >> (16 * r)) * static_cast<float>(2 * ls + 1) * 0.125F;
    }

    M0_HD static void decode(const Raw& raw, int ib, const GridWord* grid,
                             std::uint32_t (&w)[2][2]) {
        M0_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int e              = 2 * ib + r;
            const std::uint32_t idx  = (word_at(raw.idx, e >> 2) >> (8 * (e & 3))) & 0xFFU;
            const std::uint64_t half = ib < 4 ? low64(raw.sgn) : high64(raw.sgn);
            const auto s7 = static_cast<std::uint32_t>(half >> (7 * (2 * (ib & 3) + r))) & 0x7FU;
            const std::uint32_t signs = ksign_byte(s7);
            const std::uint64_t value = grid[idx];
            w[r][0] = apply_signs(static_cast<std::uint32_t>(value), sign_mask4(signs));
            w[r][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), sign_mask4(signs >> 4));
        }
    }
};

// IQ2_XS chunk (1184 B): [0, 512) and [512, 1024) the GGUF 16-bit codes (9-bit grid index, 7-bit
// sign index) of entries with ib < 4 and ib >= 4, lane L's 16 bytes at 16 L of each, halfword
// e % 8; [1024, 1152) scales, lane L's word at 1024 + 4 L holding the GGUF scale bytes of
// sub-blocks 2 t and 2 t + 1 (byte 2 (ib % 2) + r; low nibble half 0, high nibble half 1);
// [1152, 1184) FP16 d as for IQ2_XXS.
struct Iq2Xs {
    static constexpr const char* kName   = "IQ2_XS";
    static constexpr int kBlockBytes     = 74;
    static constexpr int kChunkBytes     = kTileRows * kBlockBytes;
    static constexpr int kCodeHighOffset = 512;
    static constexpr int kScaleOffset    = 1024;
    static constexpr int kDOffset        = 1152;
    static constexpr bool kScalePer16    = true;
    static constexpr bool kQuadScales    = true;
    static constexpr int kGridWords      = 512;
    using GridWord                       = std::uint64_t;
    using Block                          = BlockIq2Xs;

    struct QuadScales {
        std::uint32_t w[4]; // word of lane t of the quad
    };

    struct Raw {
        U32x4 code_low;
        U32x4 code_high;
        std::uint32_t sc;
        std::uint32_t d;
    };

    template <class Loader>
    M0_HD static Raw load(const Loader& loader, int lane) {
        Raw raw;
        raw.code_low  = loader.stream16(16 * lane);
        raw.code_high = loader.stream16(kCodeHighOffset + 16 * lane);
        raw.sc        = loader.word(kScaleOffset + 4 * lane);
        raw.d         = loader.word(kDOffset + 4 * (lane >> 2));
        return raw;
    }

    M0_HD static std::uint32_t scale_word(const Raw& raw) { return raw.sc; }

    M0_HD static QuadScales quad_scales(const std::uint32_t (&words)[4]) {
        return QuadScales{{words[0], words[1], words[2], words[3]}};
    }

    M0_HD static float scale(const Raw& raw, const QuadScales& q, int r, int ib, int h) {
        const std::uint32_t s = (q.w[ib >> 1] >> (16 * (ib & 1) + 8 * r + 4 * h)) & 15U;
        return half_to_float(raw.d >> (16 * r)) * static_cast<float>(2 * s + 1) * 0.125F;
    }

    M0_HD static void decode(const Raw& raw, int ib, const GridWord* grid,
                             std::uint32_t (&w)[2][2]) {
        M0_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int e               = (2 * ib + r) & 7;
            const U32x4& codes        = ib < 4 ? raw.code_low : raw.code_high;
            const std::uint32_t code  = (word_at(codes, e >> 1) >> (16 * (e & 1))) & 0xFFFFU;
            const std::uint32_t signs = ksign_byte(code >> 9);
            const std::uint64_t value = grid[code & 511U];
            w[r][0] = apply_signs(static_cast<std::uint32_t>(value), sign_mask4(signs));
            w[r][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), sign_mask4(signs >> 4));
        }
    }
};

// IQ1_M chunk (896 B): [0, 512) low index bytes, lane L's 16 bytes at 16 L, byte e;
// [512, 768) the GGUF qh nibbles (index bits 8..10, delta sign in bit 3), lane L's 8 bytes at
// 512 + 8 L, nibble e; [768, 864) 3-bit scales, the 12 bytes of quad g at 768 + 12 g as one
// 96-bit value with field (r, ib, h) at bit 3 (16 r + 2 ib + h); [864, 896) the FP16 d
// extracted from the GGUF scale words, as for IQ2_XXS. Codes decode to q8 = 8 (g + delta); the
// grid table holds g + 1 of weight b in the low nibble of byte b and of weight b + 4 in its high
// nibble.
struct Iq1M {
    static constexpr const char* kName = "IQ1_M";
    static constexpr int kBlockBytes   = 56;
    static constexpr int kChunkBytes   = kTileRows * kBlockBytes;
    static constexpr int kQhOffset     = 512;
    static constexpr int kScaleOffset  = 768;
    static constexpr int kDOffset      = 864;
    static constexpr bool kScalePer16  = true;
    static constexpr bool kQuadScales  = false;
    static constexpr int kGridWords    = 2048;
    using GridWord                     = std::uint32_t;
    using Block                        = BlockIq1M;

    struct QuadScales {};

    struct Raw {
        U32x4 qs;
        U32x2 qh;
        std::uint32_t sc[3];
        std::uint32_t d;
    };

    template <class Loader>
    M0_HD static Raw load(const Loader& loader, int lane) {
        const int g = lane >> 2;
        Raw raw;
        raw.qs = loader.stream16(16 * lane);
        raw.qh = loader.stream8(kQhOffset + 8 * lane);
        M0_UNROLL
        for (int i = 0; i < 3; ++i) { raw.sc[i] = loader.word(kScaleOffset + 12 * g + 4 * i); }
        raw.d = loader.word(kDOffset + 4 * g);
        return raw;
    }

    M0_HD static std::uint32_t scale_word(const Raw& /*raw*/) { return 0; }

    M0_HD static QuadScales quad_scales(const std::uint32_t (& /*words*/)[4]) { return {}; }

    M0_HD static float scale(const Raw& raw, QuadScales /*q*/, int r, int ib, int h) {
        // Both halves at constant bit positions (r and ib are unrolled constants; h may be a lane
        // value), so the three words stay in registers.
        const int p           = 3 * (16 * r + 2 * ib);
        const std::uint32_t s = h == 0 ? bits3(raw.sc, p) : bits3(raw.sc, p + 3);
        return half_to_float(raw.d >> (16 * r)) * static_cast<float>(2 * s + 1) * 0.125F;
    }

    M0_HD static void decode(const Raw& raw, int ib, const GridWord* grid,
                             std::uint32_t (&w)[2][2]) {
        M0_UNROLL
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

// Q5_K (dense, GGUF row-major super-blocks, no relayout): lane (g, t) reads, per row, the 16-byte
// head (d, dmin, 12 scale bytes), qh bytes 8 t .. 8 t + 7 and qs bytes 32 c + 8 t .. + 7 of each
// 64-weight chunk c, i.e. weights 8 t .. 8 t + 7 of every sub-block j.
struct Q5k {
    static constexpr int kBlockBytes = 176;

    struct RowRaw {
        U32x4 head;
        U32x2 qh;
        U32x2 qs[4];
    };

    template <class Loader>
    M0_HD static RowRaw load_row(const Loader& loader, int block_offset, int t) {
        RowRaw raw;
        raw.head = loader.stream16(block_offset);
        raw.qh   = loader.stream8(block_offset + 16 + 8 * t);
        M0_UNROLL
        for (int c = 0; c < 4; ++c) {
            raw.qs[c] = loader.stream8(block_offset + 48 + 32 * c + 8 * t);
        }
        return raw;
    }

    M0_HD static std::uint32_t scale_byte(const RowRaw& raw, int i) {
        return (word_at(raw.head, 1 + (i >> 2)) >> (8 * (i & 3))) & 0xFFU;
    }

    // get_scale_min_k4 of sub-block j.
    M0_HD static void scale_min(const RowRaw& raw, int j, std::uint32_t& sc, std::uint32_t& m) {
        if (j < 4) {
            sc = scale_byte(raw, j) & 63U;
            m  = scale_byte(raw, j + 4) & 63U;
        } else {
            sc = (scale_byte(raw, j + 4) & 0xFU) | ((scale_byte(raw, j - 4) >> 6) << 4);
            m  = (scale_byte(raw, j + 4) >> 4) | ((scale_byte(raw, j) >> 6) << 4);
        }
    }

    // d sc and dmin m of sub-block j, each exact in FP32.
    M0_HD static void scales(const RowRaw& raw, int j, float& dsc, float& dm) {
        std::uint32_t sc = 0;
        std::uint32_t m  = 0;
        scale_min(raw, j, sc, m);
        dsc = half_to_float(raw.head.x) * static_cast<float>(sc);
        dm  = half_to_float(raw.head.x >> 16) * static_cast<float>(m);
    }

    // q in [0, 31] of weights 8 t .. 8 t + 7 of sub-block j: w[0] weights 0..3, w[1] 4..7.
    M0_HD static void decode(const RowRaw& raw, int j, std::uint32_t (&w)[2]) {
        const U32x2& ql = raw.qs[j >> 1];
        const int shift = 4 * (j & 1);
        w[0]            = ((ql.x >> shift) & 0x0F0F0F0FU) | (((raw.qh.x >> j) & 0x01010101U) << 4);
        w[1]            = ((ql.y >> shift) & 0x0F0F0F0FU) | (((raw.qh.y >> j) & 0x01010101U) << 4);
    }
};

// --- sm_120 m16n8k32 token mapping --------------------------------------------------------------
//
// The MMA's B column n of lane (g, t) is g, its D columns are 2 t and 2 t + 1, and its K step is
// one sub-block (A and B take the K permutation slot 4 t + i -> 8 t + i, 16 + 4 t + i ->
// 8 t + 4 + i, so a lane's A registers are its decoded group). Per-16-scale codecs (IQ2_XS,
// IQ1_M) cannot mix the two 16-K halves (groups 0, 1 and 2, 3) in one int32 sum:
//   Plain         per-32 scales: B column n is token n; one MMA per sub-block.
//   SplitHalves   per-16 scales, T <= 4: B column n is token n % 4 restricted to the K of half
//                 n / 4 (zero elsewhere), so one MMA yields both halves' sums; a final exchange
//                 with lane t ^ 2 adds them, leaving tokens 2 t + j in lanes t < 2.
//   MaskedHalves  per-16 scales, 4 < T <= 8: two MMAs per sub-block, pass p restricting B to half
//                 p; B column n is token n.
enum class MmaMode { Plain, SplitHalves, MaskedHalves };

template <class Codec, int TMax>
M0_HD_CONSTEXPR MmaMode mma_mode() {
    static_assert(TMax >= 1 && TMax <= 8);
    if constexpr (!Codec::kScalePer16) { return MmaMode::Plain; }
    if constexpr (TMax <= 4) { return MmaMode::SplitHalves; }
    return MmaMode::MaskedHalves;
}

M0_HD_CONSTEXPR int mma_passes(MmaMode mode) { return mode == MmaMode::MaskedHalves ? 2 : 1; }

// Token of lane (g, t)'s B column for pass `pass`, or -1 when the column is zero.
M0_HD int mma_b_token(MmaMode mode, int g, int t, int pass, int tokens) {
    int token = g;
    if (mode == MmaMode::SplitHalves) {
        token = g & 3;
        if ((g >> 2) != (t >> 1)) { return -1; }
    } else if (mode == MmaMode::MaskedHalves) {
        if ((t >> 1) != pass) { return -1; }
    }
    return token < tokens ? token : -1;
}

// Token of lane t's D column 2 t + j (before the SplitHalves exchange).
M0_HD int mma_d_token(MmaMode mode, int t, int j) {
    return mode == MmaMode::SplitHalves ? 2 * (t & 1) + j : 2 * t + j;
}

// Scale half of lane t's D columns for pass `pass`.
M0_HD int mma_d_half(MmaMode mode, int t, int pass) {
    return mode == MmaMode::SplitHalves ? (t >> 1) : mode == MmaMode::MaskedHalves ? pass : 0;
}

// --- Shared epilogue math -----------------------------------------------------------------------

M0_HD float silu(float z) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return z / (1.0F + expf(-z));
#else
    return z / (1.0F + std::exp(-z));
#endif
}

// h = SiLU(min(g, 10)) * clamp(u, -10, 10) (plan §5.1, iq_clamped_experts).
M0_HD float clamped_swiglu(float gate, float up) {
    const float g = gate < kSwigluLimit ? gate : kSwigluLimit;
    const float u = up < -kSwigluLimit ? -kSwigluLimit : (up > kSwigluLimit ? kSwigluLimit : up);
    return silu(g) * u;
}

// The A8 activation quantizer of one 32-value group with absolute maximum `amax`: scale =
// amax / 127 and code = rint(v / scale) (round to nearest even; |code| <= 127). A zero group
// has scale 0 and codes 0.
M0_HD float a8_scale(float amax) { return amax / 127.0F; }

M0_HD int a8_code(float v, float scale) {
    if (scale == 0.0F) { return 0; }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float q = rintf(v / scale);
#else
    const float q = std::nearbyint(v / scale);
#endif
    return static_cast<int>(q < -127.0F ? -127.0F : (q > 127.0F ? 127.0F : q));
}

} // namespace m0
