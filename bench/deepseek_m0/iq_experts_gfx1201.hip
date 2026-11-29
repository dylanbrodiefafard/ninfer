// M0.6 IQ expert prototype for the R9700 (gfx1201, wave32): the same layer and record layout as
// iq_experts_sm120.cu (m0_codecs.h), read with column ownership (see "Column ownership" below):
// each lane decodes its two groups of a sub-block once into registers, which serve all T tokens.
//   T = 1   SIMT: four v_dot4_i32_iu8 per token and sub-block, the integer level product and one
//           FP32 FMA with the activation scale; the two K halves of a row are summed at the end.
//   T >= 2  iu8 WMMA (16x16x16): the decoded registers are the B operand as they stand; the
//           tokens are A rows read from LDS. Per token and sub-block the epilogue is the level
//           product, one conversion and one FMA.
// The expert's activations (int8, T x K) are staged once per workgroup into LDS; their FP32 scales
// are read with scalar loads. The decode tables (grid; IQ2 sign masks) are staged in LDS. The
// gate|up kernel (grid (36, E), 16 waves) fuses the clamped SwiGLU and the A8 quantizer over its
// 64 intermediate rows (two A8 groups); the down kernel (grid (80, E), 12 waves) applies the route
// weight. Record streams use non-temporal loads through global-address-space pointers (flat loads
// would also count on the LDS wait counter).

#include "m0_codecs.h"
#include "m0_host.h"
#include "m0_iq_driver.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace m0;
using namespace m0::bench;

namespace {

// Workgroup geometry: tiles of 16 rows x K-split waves. gate|up: 8 x 2 = 16 waves over 64 rows,
// so the expert's T x 5120 staged activations serve twice the rows of a 4-tile group (half the
// staging traffic and LDS per wave); down: 4 x 3 = 12 waves (K = 2304, three super-blocks each).
constexpr int kGateUpTiles  = 8;
constexpr int kGateUpKSplit = 2;
constexpr int kDownTiles    = 4;
constexpr int kDownKSplit   = 3;
// The SIMT path serves T = 1; T >= 2 takes the WMMA path, whose two WMMAs per sub-block cost
// about what one SIMT token's four dots and level products cost.
constexpr int kSimtMaxTokens = 1;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

struct DeviceFree {
    // A deleter cannot propagate a failure; a failed free surfaces at the next checked call.
    void operator()(void* p) const { static_cast<void>(hipFree(p)); }
};

using DeviceBytes = std::unique_ptr<void, DeviceFree>;

using GlobalBytes = const __attribute__((address_space(1))) std::uint8_t*;
using V4          = std::uint32_t __attribute__((ext_vector_type(4)));
using V2          = std::uint32_t __attribute__((ext_vector_type(2)));
using WmmaI8      = int __attribute__((ext_vector_type(2)));
using WmmaI32     = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ GlobalBytes global_bytes(const std::uint8_t* p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device allocations are global-address-space
    return reinterpret_cast<GlobalBytes>(reinterpret_cast<std::uintptr_t>(p));
}

// The constant address space: loads are invariant for the kernel's lifetime, so wave-uniform
// addresses become scalar loads (a global pointer read after a barrier, which clobbers memory for
// the compiler, stays a vector load and waits behind the record prefetch on the in-order load
// counter). For data written before the launch only.
using ConstantFloats = const __attribute__((address_space(4))) float*;

__device__ __forceinline__ ConstantFloats constant_floats(const float* p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device allocations are addressable as constant
    return reinterpret_cast<ConstantFloats>(reinterpret_cast<std::uintptr_t>(p));
}

struct DeviceLoader {
    GlobalBytes base;

    __device__ U32x4 stream16(int offset) const {
        const V4 v = __builtin_nontemporal_load(
            reinterpret_cast<const __attribute__((address_space(1))) V4*>(base + offset));
        return U32x4{v.x, v.y, v.z, v.w};
    }

    __device__ U32x2 stream8(int offset) const {
        const V2 v = __builtin_nontemporal_load(
            reinterpret_cast<const __attribute__((address_space(1))) V2*>(base + offset));
        return U32x2{v.x, v.y};
    }

    __device__ std::uint32_t word(int offset) const {
        return *reinterpret_cast<const __attribute__((address_space(1))) std::uint32_t*>(base +
                                                                                         offset);
    }
};

__device__ __forceinline__ int dot4(std::uint32_t a, std::uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

// Bytes `select` (v_perm_b32 selectors 0..7) of the 64-bit value {high, low}.
__device__ __forceinline__ std::uint32_t perm(std::uint32_t high, std::uint32_t low,
                                              std::uint32_t select) {
    return __builtin_amdgcn_perm(high, low, select);
}

// Hides a register's value from the optimizer at this point: work feeding it cannot move below
// the point (volatile asm keeps program order). The WMMA path places one after every four
// sub-blocks' accumulation; without them the compiler issues all eight sub-blocks' WMMAs first and
// holds their results (190 VGPRs, against 80 to 100 with them).
__device__ __forceinline__ void launder(float& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

// LDS decode tables of a codec: its grid and, for the IQ2 codecs, the byte masks of the 128 GGUF
// sign indices (byte b = 0xFF where weight b of the group is negative, the parity bit included),
// which replace sign_mask4's two quarter-rate multiplies and their shifts per group with one
// 8-byte LDS read.
template <class Codec>
constexpr bool kSignTable = !std::is_same_v<Codec, Iq1M>;

// IQ1_M has two LDS grid forms. Compact (4 bytes per entry; the SIMT path, whose T = 1 kernel is
// bound by DRAM and keeps the smaller LDS): byte b holds 8 (g + 1) of weight b in bits 3..4 and
// (g + 1) of weight b + 4 in bits 0..1 (both at most 2). Wide (8 bytes per entry; the WMMA path,
// bound by vector-ALU issue): eight biased bytes 8 (g + 1) + 0x79, weights 0..3 in .x and 4..7 in .y,
// so a group decodes with one subtraction and one XOR per word.
template <class Codec, bool Wmma>
constexpr bool kWideGrid = std::is_same_v<Codec, Iq1M> && Wmma;

template <class Codec, bool Wide>
struct DecodeTables {
    using Word = std::conditional_t<Wide, uint2, typename Codec::GridWord>;
    Word grid[Codec::kGridWords];
    uint2 signs[kSignTable<Codec> ? 128 : 1];
};

// Fills the tables with Threads threads in two steps, so the caller can issue other loads between
// them: load() reads the grid words (global), store() writes them in the LDS form and the computed
// sign masks.
template <class Codec, int Threads, bool Wide>
struct TableStage {
    static constexpr int kWords =
        Codec::kGridWords * static_cast<int>(sizeof(typename Codec::GridWord)) / 4;
    static constexpr int kIters = (kWords + Threads - 1) / Threads;
    static_assert(!kSignTable<Codec> || Threads >= 128);

    std::uint32_t words[kIters];

    __device__ void load(const void* source) {
        const auto* src = static_cast<const std::uint32_t*>(source);
        const int tid   = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            if (tid + j * Threads < kWords) { words[j] = src[tid + j * Threads]; }
        }
    }

    __device__ void store(DecodeTables<Codec, Wide>& tables) const {
        const int tid = static_cast<int>(threadIdx.x);
        if constexpr (kSignTable<Codec>) {
            if (tid < 128) {
                const std::uint32_t signs = ksign_byte(static_cast<std::uint32_t>(tid));
                tables.signs[tid]         = make_uint2(sign_mask4(signs), sign_mask4(signs >> 4));
            }
        }
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i = tid + j * Threads;
            if (i < kWords) {
                const std::uint32_t word = words[j];
                if constexpr (Wide) {
                    tables.grid[i] = make_uint2(((word & 0x0F0F0F0FU) << 3) + 0x79797979U,
                                                (((word >> 4) & 0x0F0F0F0FU) << 3) + 0x79797979U);
                } else if constexpr (std::is_same_v<Codec, Iq1M>) {
                    tables.grid[i] = ((word & 0x0F0F0F0FU) << 3) | ((word >> 4) & 0x0F0F0F0FU);
                } else {
                    reinterpret_cast<std::uint32_t*>(tables.grid)[i] = word;
                }
            }
        }
    }
};

// --- Column ownership ---------------------------------------------------------------------------
//
// The kernels read the record layout of m0_codecs.h with a different lane mapping: lane
// L = 16 kh + c owns tile row c (row r = c / 8 of quad g = c % 8) in the two groups
// t_s = 2 s + kh, s = 0, 1, i.e. K offsets 32 ib + 16 s + 8 kh .. + 7 of every sub-block ib. This
// is the B operand layout of the 16x16x16 iu8 WMMA (column c, K half kh of K step s), so the WMMA
// path consumes the decoded registers directly, and the SIMT path's lane holds one row over 16 K,
// so a token costs one FP32 accumulation per lane (not one per row of two, four lanes per row).
// The lane loads the per-lane streams of its two source lanes 4 g + t_s (two 16-byte loads where
// the quad mapping has one; lanes c and c + 8 load the same addresses) and keeps row r's entries.
// Per-16-scale codecs: group t_s lies in 16-K half t_s / 2 = s.
//
// Column<Codec>::Raw is the loaded chunk share, Column<Codec>::Rows its row-r entries prepared
// once per super-block; decode() yields w[s][0..1] (weights 0..3, 4..7 of group t_s) bit for bit
// as Codec::decode yields them for row r of lane 4 g + t_s, and level(ib, h) the integer weight
// scale 2 s + 1 of sub-block ib, half h, of row c (the FP32 scale is d level / 8).

// v_perm_b32 selector of bytes r, 2 + r, 4 + r, 6 + r of {high, low}: row r's entries of four
// sub-blocks from two words of interleaved (row 0, row 1) byte entries.
__device__ __forceinline__ std::uint32_t row_bytes_selector(int r) {
    return r != 0 ? 0x07050301U : 0x06040200U;
}

template <class Codec, bool Wide>
struct Column;

// IQ2_XXS (per-32 scales): the 4-bit scales of sub-blocks 2 t and 2 t + 1 live in the sign stream
// of lane (g, t), so the lane holds four of the row's eight and takes the other four from lane
// L ^ 16 (the other kh).
template <bool Wide>
struct Column<Iq2Xxs, Wide> {
    struct Raw {
        U32x4 idx[2];
        U32x4 sgn[2];
        std::uint32_t d;
    };

    struct Rows {
        std::uint32_t idx[2][2];  // [s][ib / 4]: byte ib % 4 = grid index of sub-block ib
        std::uint64_t sgn[2][2];  // [s][ib / 4]: sign index of sub-block ib at bit 14 (ib % 4)
        std::uint32_t scales;     // nibble ib: 4-bit scale of sub-block ib
        float d8;                 // d / 8
    };

    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        Raw raw;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int source = 4 * g + 2 * s + kh;
            raw.idx[s]       = loader.stream16(16 * source);
            raw.sgn[s]       = loader.stream16(Iq2Xxs::kSignOffset + 16 * source);
        }
        raw.d = loader.word(Iq2Xxs::kDOffset + 4 * g);
        return raw;
    }

    __device__ static Rows prepare(const Raw& raw, int r, int kh) {
        Rows rows;
        const std::uint32_t select = row_bytes_selector(r);
        std::uint32_t own          = 0; // nibbles: sub-blocks 2 kh, 2 kh + 1, 4 + 2 kh, 5 + 2 kh
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            rows.idx[s][0] = perm(raw.idx[s].y, raw.idx[s].x, select);
            rows.idx[s][1] = perm(raw.idx[s].w, raw.idx[s].z, select);
            rows.sgn[s][0] = low64(raw.sgn[s]) >> (7 * r);
            rows.sgn[s][1] = high64(raw.sgn[s]) >> (7 * r);
            own |= ((raw.sgn[s].y >> (24 + 4 * r)) & 15U) << (8 * s);
            own |= ((raw.sgn[s].w >> (24 + 4 * r)) & 15U) << (8 * s + 4);
        }
        const auto other     = static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(own), 16));
        const std::uint32_t lo = kh != 0 ? other : own; // sub-blocks 0, 1, 4, 5
        const std::uint32_t hi = kh != 0 ? own : other; // sub-blocks 2, 3, 6, 7
        rows.scales = (lo & 0xFFU) | ((hi & 0xFFU) << 8) | ((lo & 0xFF00U) << 8) |
                      ((hi & 0xFF00U) << 16);
        rows.d8 = half_to_float(raw.d >> (16 * r)) * 0.125F;
        return rows;
    }

    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<Iq2Xxs, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t idx = (rows.idx[s][ib >> 2] >> (8 * (ib & 3))) & 0xFFU;
            const auto s7 =
                static_cast<std::uint32_t>(rows.sgn[s][ib >> 2] >> (14 * (ib & 3))) & 0x7FU;
            const std::uint64_t value = tables.grid[idx];
            const uint2 mask          = tables.signs[s7];
            w[s][0] = apply_signs(static_cast<std::uint32_t>(value), mask.x);
            w[s][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), mask.y);
        }
    }

    __device__ static int level(const Rows& rows, int ib, int /*h*/) {
        return static_cast<int>(2 * ((rows.scales >> (4 * ib)) & 15U) + 1);
    }
};

// IQ2_XS (per-16 scales): the quad's four scale words are contiguous (one 16-byte load).
template <bool Wide>
struct Column<Iq2Xs, Wide> {
    struct Raw {
        U32x4 low[2];  // codes of sub-blocks 0..3
        U32x4 high[2]; // codes of sub-blocks 4..7
        U32x4 sc;      // scale words of lanes 4 g .. 4 g + 3
        std::uint32_t d;
    };

    struct Rows {
        std::uint32_t code[2][4]; // [s][ib / 2]: halfword ib % 2 = 16-bit code of sub-block ib
        std::uint32_t scales[2];  // [ib / 4]: byte ib % 4 = scale byte (half 0 low nibble)
        float d8;
    };

    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        Raw raw;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int source = 4 * g + 2 * s + kh;
            raw.low[s]       = loader.stream16(16 * source);
            raw.high[s]      = loader.stream16(Iq2Xs::kCodeHighOffset + 16 * source);
        }
        raw.sc = loader.stream16(Iq2Xs::kScaleOffset + 16 * g);
        raw.d  = loader.word(Iq2Xs::kDOffset + 4 * g);
        return raw;
    }

    __device__ static Rows prepare(const Raw& raw, int r, int /*kh*/) {
        Rows rows;
        // Halfword r of words 2 j and 2 j + 1.
        const std::uint32_t halves = r != 0 ? 0x07060302U : 0x05040100U;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            rows.code[s][0] = perm(raw.low[s].y, raw.low[s].x, halves);
            rows.code[s][1] = perm(raw.low[s].w, raw.low[s].z, halves);
            rows.code[s][2] = perm(raw.high[s].y, raw.high[s].x, halves);
            rows.code[s][3] = perm(raw.high[s].w, raw.high[s].z, halves);
        }
        // Sub-block ib's byte is byte 2 (ib % 2) + r of word ib / 2.
        const std::uint32_t select = row_bytes_selector(r);
        rows.scales[0]             = perm(raw.sc.y, raw.sc.x, select);
        rows.scales[1]             = perm(raw.sc.w, raw.sc.z, select);
        rows.d8                    = half_to_float(raw.d >> (16 * r)) * 0.125F;
        return rows;
    }

    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<Iq2Xs, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t code  = (rows.code[s][ib >> 1] >> (16 * (ib & 1))) & 0xFFFFU;
            const std::uint64_t value = tables.grid[code & 511U];
            const uint2 mask          = tables.signs[code >> 9];
            w[s][0] = apply_signs(static_cast<std::uint32_t>(value), mask.x);
            w[s][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), mask.y);
        }
    }

    __device__ static int level(const Rows& rows, int ib, int h) {
        return static_cast<int>(
            2 * ((rows.scales[ib >> 2] >> (8 * (ib & 3) + 4 * h)) & 15U) + 1);
    }
};

// IQ1_M (per-16 scales): the quad's 96-bit scale field is read whole; row r's 48 bits start at
// bit 48 r.
template <bool Wide>
struct Column<Iq1M, Wide> {
    struct Raw {
        U32x4 qs[2];
        U32x2 qh[2];
        std::uint32_t sc[3];
        std::uint32_t d;
    };

    struct Rows {
        std::uint32_t index[2][4]; // [s][ib / 2]: halfword ib % 2 = LDS byte offset of the entry
        std::uint32_t delta[2][2]; // [s][ib / 4]: byte ib % 4: Wide 2 (delta < 0) or 0,
                                   // compact 0x80 - 9 (delta < 0) or 0x80 - 7
        std::uint32_t sc[3];       // 3-bit field (ib, h) at bit 3 (2 ib + h)
        float d8;
    };

    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        Raw raw;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int source = 4 * g + 2 * s + kh;
            raw.qs[s]        = loader.stream16(16 * source);
            raw.qh[s]        = loader.stream8(Iq1M::kQhOffset + 8 * source);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) { raw.sc[i] = loader.word(Iq1M::kScaleOffset + 12 * g + 4 * i); }
        raw.d = loader.word(Iq1M::kDOffset + 4 * g);
        return raw;
    }

    // Per source: row r's index bytes (entry e = 2 ib + r) and qh nibbles to bytes ib % 4 of two
    // words each, then each sub-block's LDS grid byte offset (low | (nibble & 7) << 8) times the
    // entry size (at most 16376, a halfword) and its delta byte.
    __device__ static Rows prepare(const Raw& raw, int r, int /*kh*/) {
        Rows rows;
        const std::uint32_t select = row_bytes_selector(r);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t low[2] = {perm(raw.qs[s].y, raw.qs[s].x, select),
                                          perm(raw.qs[s].w, raw.qs[s].z, select)};
            // Nibble e = 2 ib + r of each word: nibbles r, 2 + r, 4 + r, 6 + r to bytes 0..3.
            const std::uint32_t nib[2] = {(raw.qh[s].x >> (4 * r)) & 0x0F0F0F0FU,
                                          (raw.qh[s].y >> (4 * r)) & 0x0F0F0F0FU};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint32_t high = nib[j] & 0x07070707U;
                // Bytes {low_i, high_i, low_i+1, high_i+1}: two 11-bit indices as halfwords.
                constexpr int kShift     = Wide ? 3 : 2;
                rows.index[s][2 * j]     = perm(high, low[j], 0x05010400U) << kShift;
                rows.index[s][2 * j + 1] = perm(high, low[j], 0x07030602U) << kShift;
                const std::uint32_t neg  = (nib[j] >> 2) & 0x02020202U;
                rows.delta[s][j]         = Wide ? neg : 0x79797979U - neg;
            }
        }
        rows.sc[0] = r != 0 ? ((raw.sc[1] >> 16) | (raw.sc[2] << 16)) : raw.sc[0];
        rows.sc[1] = r != 0 ? (raw.sc[2] >> 16) : (raw.sc[1] & 0xFFFFU);
        rows.sc[2] = 0;
        rows.d8    = half_to_float(raw.d >> (16 * r)) * 0.125F;
        return rows;
    }

    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<Iq1M, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
        // v_perm_b32 selector replicating byte ib % 4.
        const std::uint32_t replicate = 0x01010101U * static_cast<std::uint32_t>(ib & 3);
        const auto* grid              = reinterpret_cast<const std::uint8_t*>(tables.grid);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t offset = (rows.index[s][ib >> 1] >> (16 * (ib & 1))) & 0xFFFFU;
            const std::uint32_t delta =
                perm(rows.delta[s][ib >> 2], rows.delta[s][ib >> 2], replicate);
            // As Iq1M::decode: per byte 8 (g + 1) + 0x80 - 7 or - 9 lies in [0x77, 0x89], so the
            // word-wide arithmetic has no carries or borrows; ^ 0x80 maps it to two's complement.
            if constexpr (Wide) {
                const uint2 value = *reinterpret_cast<const uint2*>(grid + offset);
                w[s][0]           = (value.x - delta) ^ 0x80808080U;
                w[s][1]           = (value.y - delta) ^ 0x80808080U;
            } else {
                const std::uint32_t value = *reinterpret_cast<const std::uint32_t*>(grid + offset);
                w[s][0] = ((value & 0x18181818U) + delta) ^ 0x80808080U;
                w[s][1] = (((value & 0x03030303U) << 3) + delta) ^ 0x80808080U;
            }
        }
    }

    __device__ static int level(const Rows& rows, int ib, int h) {
        return static_cast<int>(2 * bits3(rows.sc, 3 * (2 * ib + h)) + 1);
    }
};

// LDS copy of the expert's int8 activations, row n = token n, with the two middle eight-byte words
// of every 32-byte sub-block swapped: byte 32 j + 16 (t % 2) + 8 (t / 2) + i holds activation
// k = 32 j + 8 t + i, so a column lane's two groups t = kh and 2 + kh of sub-block j are one
// 16-byte read at 32 j + 16 kh. The row stride K + 16 keeps those reads 16-byte aligned and puts
// the tokens of a WMMA A read in different banks.
template <int KTotal>
constexpr int x_lds_stride() {
    static_assert(KTotal % 128 == 0);
    return KTotal + 16;
}

// All LDS of one workgroup of a kernel instantiation (static, below the 64 KB workgroup limit: at
// most about 57.5 KB, IQ1_M gate|up at T = 8 with the 16 KB wide grid). The activations are read only inside the K loop and the K-split
// partial sums written only after it, so they share storage (the workgroup synchronizes between).
template <class Codec, int KTotal, int T, int Tiles, int KSplit, bool Wmma>
struct KernelLds {
    static_assert(T >= 1 && T <= 8); // D rows 0..7 and the partial stride of 8 tokens
    DecodeTables<Codec, kWideGrid<Codec, Wmma>> tables;
    union {
        alignas(16) std::uint8_t x[T][x_lds_stride<KTotal>()];
        float partial[KSplit][Tiles][kTileRows * 8];
    } u;
};

// Stages the expert's activations x [T][KTotal] (global) into the permuted LDS rows with Threads
// threads in two steps: load() issues every global load of the thread (two 16-byte loads per
// 32-byte sub-block), store() writes each sub-block with its middle eight-byte words swapped as
// two 16-byte stores.
template <int KTotal, int T, int Threads>
struct ActivationStage {
    static constexpr int kUnits = KTotal / kSubK; // sub-blocks per token
    static constexpr int kIters = (T * kUnits + Threads - 1) / Threads;

    uint4 words[kIters][2];

    __device__ void load(const std::int8_t* x) {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i = tid + j * Threads;
            if (i < T * kUnits) {
                const auto* p = reinterpret_cast<const __attribute__((address_space(1))) V4*>(
                    global_bytes(reinterpret_cast<const std::uint8_t*>(x)) +
                    kSubK * static_cast<std::size_t>(i));
                const V4 lo = p[0];
                const V4 hi = p[1];
                words[j][0] = make_uint4(lo.x, lo.y, hi.x, hi.y); // groups 0, 2
                words[j][1] = make_uint4(lo.z, lo.w, hi.z, hi.w); // groups 1, 3
            }
        }
    }

    __device__ void store(std::uint8_t (*x_lds)[x_lds_stride<KTotal>()]) const {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i = tid + j * Threads;
            if (i < T * kUnits) {
                auto* dst = reinterpret_cast<uint4*>(&x_lds[i / kUnits][kSubK * (i % kUnits)]);
                dst[0]    = words[j][0];
                dst[1]    = words[j][1];
            }
        }
    }
};

// One wave's share of a tile: `kb_count` chunks from `chunks` (super-blocks kb_first..), against
// the LDS activations of T tokens. Writes partial[rho * 8 + n] for n < T.
//
// Both paths decode the lane's two groups of a sub-block once into registers and accumulate, per
// token, the exact integer e = sum_s level(ib, s) dot_s (per-32 codecs: level(ib) times the 32-K
// dot) times the activation scale in FP32; the row's d / 8 is applied once per super-block.
//   SIMT  per token: one 16-byte LDS read, four v_dot4_i32_iu8, the level product and one FMA;
//         lanes c and c + 16 (the two K halves of row c) are summed at the end.
//   WMMA  two 16x16x16 iu8 WMMA per sub-block with the tokens as A rows (lane c reads token c's
//         16 bytes) and the decoded registers as B; D row m, column c is token m of row c, so
//         lanes 0..15 (D rows v = 0..7) hold every result and rows >= T are never read.
// |e| <= 32 x 43 x 127 x 31 < 2^23: the products are exact 24-bit multiplies (v_mul_i32_i24,
// full rate) and e is exact in FP32.
template <class Codec, int KTotal, int T, bool Wmma>
__device__ __forceinline__ void
wave_tile(const typename Column<Codec, kWideGrid<Codec, Wmma>>::Raw& first, const std::uint8_t* chunks_generic,
          int kb_first, int kb_count, const std::uint8_t (*x_lds)[x_lds_stride<KTotal>()],
          const float* xs, const DecodeTables<Codec, kWideGrid<Codec, Wmma>>& tables, int lane,
          float (&acc)[T]) {
    using Col                = Column<Codec, kWideGrid<Codec, Wmma>>;
    const int c              = lane & 15;
    const int kh             = lane >> 4;
    const int g              = c & 7;
    const int r              = c >> 3;
    const GlobalBytes chunks = global_bytes(chunks_generic);
    // WMMA A row c is token c; rows c >= T feed only D rows >= T, which are discarded, so they
    // read token 0.
    const std::uint8_t* xa  = x_lds[Wmma && c < T ? c : 0] + 16 * kh;
#pragma unroll
    for (int n = 0; n < T; ++n) { acc[n] = 0.0F; }
    typename Col::Raw cur = first;
    for (int q = 0; q < kb_count; ++q) {
        typename Col::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Col::load(DeviceLoader{chunks + (q + 1) * Codec::kChunkBytes}, g, kh);
        }
        const typename Col::Rows rows = Col::prepare(cur, r, kh);
        const int kb                  = kb_first + q;
        // The super-block's activation scales: wave-uniform addresses (scalar loads).
        const ConstantFloats xs_kb = constant_floats(xs) + kb * 8;
        float xsb[T][8];
#pragma unroll
        for (int n = 0; n < T; ++n) {
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) { xsb[n][ib] = xs_kb[n * (KTotal / kSubK) + ib]; }
        }
        float sb[T]                   = {};
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            std::uint32_t w[2][2];
            Col::decode(rows, ib, tables, w);
            const int level0 = Col::level(rows, ib, 0);
            const int level1 = Codec::kScalePer16 ? Col::level(rows, ib, 1) : 0;
            const int koff   = kSuperK * kb + kSubK * ib;
            if constexpr (Wmma) {
                const uint4 a = *reinterpret_cast<const uint4*>(xa + koff);
                const WmmaI8 a0{static_cast<int>(a.x), static_cast<int>(a.y)};
                const WmmaI8 a1{static_cast<int>(a.z), static_cast<int>(a.w)};
                const WmmaI8 b0{static_cast<int>(w[0][0]), static_cast<int>(w[0][1])};
                const WmmaI8 b1{static_cast<int>(w[1][0]), static_cast<int>(w[1][1])};
                const WmmaI32 d0 =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0,
                                                                     WmmaI32{}, false);
                if constexpr (Codec::kScalePer16) {
                    const WmmaI32 d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a1, true, b1, WmmaI32{}, false);
#pragma unroll
                    for (int v = 0; v < T; ++v) {
                        const int e = __mul24(d0[v], level0) + __mul24(d1[v], level1);
                        sb[v] = fmaf(static_cast<float>(e), xsb[v][ib], sb[v]);
                    }
                } else {
                    const WmmaI32 d =
                        __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d0,
                                                                         false);
#pragma unroll
                    for (int v = 0; v < T; ++v) {
                        sb[v] = fmaf(static_cast<float>(__mul24(d[v], level0)), xsb[v][ib],
                                     sb[v]);
                    }
                }
                // Every fourth sub-block (see launder): bounds the WMMA results in flight.
                if (ib % 4 == 3) {
#pragma unroll
                    for (int v = 0; v < T; ++v) { launder(sb[v]); }
                }
            } else {
#pragma unroll
                for (int n = 0; n < T; ++n) {
                    const uint4 a = *reinterpret_cast<const uint4*>(x_lds[n] + 16 * kh + koff);
                    const int s0  = dot4(w[0][0], a.x, dot4(w[0][1], a.y, 0));
                    int e         = 0;
                    if constexpr (Codec::kScalePer16) {
                        const int s1 = dot4(w[1][0], a.z, dot4(w[1][1], a.w, 0));
                        e            = __mul24(s0, level0) + __mul24(s1, level1);
                    } else {
                        e = __mul24(dot4(w[1][0], a.z, dot4(w[1][1], a.w, s0)), level0);
                    }
                    sb[n] = fmaf(static_cast<float>(e), xsb[n][ib], sb[n]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < T; ++n) { acc[n] = fmaf(sb[n], rows.d8, acc[n]); }
        cur = next;
    }
}

// Writes a wave's results partial[rho * 8 + n], n < T: WMMA lanes 0..15 hold row c complete; SIMT
// lanes c and c + 16 hold its two K halves.
template <int T, bool Wmma>
__device__ __forceinline__ void write_partial(const float (&acc)[T], int lane, float* partial) {
    const int c  = lane & 15;
    const int kh = lane >> 4;
#pragma unroll
    for (int n = 0; n < T; ++n) {
        const float sum = Wmma ? acc[n] : acc[n] + __shfl_xor(acc[n], 16);
        if (kh == 0) { partial[c * 8 + n] = sum; }
    }
}

// The body shared by both kernels: workgroup blockIdx.x holds tiles Tiles blockIdx.x .. + Tiles - 1
// of the expert's plane `plane` (KB = KTotal / 256 chunks per tile), wave w tile w % Tiles over
// super-blocks [ks KB / KSplit, (ks + 1) KB / KSplit), ks = w / Tiles. The wave's
// first chunk load is issued between the staging loads and stores, so its latency overlaps the
// staging. Leaves the K-split partial sums in lds.u.partial, synchronized.
template <class Codec, int KTotal, int T, int Tiles, int KSplit, bool Wmma>
__device__ __forceinline__ void expert_tiles(KernelLds<Codec, KTotal, T, Tiles, KSplit, Wmma>& lds,
                                             const void* grid, const std::int8_t* x,
                                             const float* xs, const std::uint8_t* plane) {
    constexpr int kThreads = 32 * Tiles * KSplit;
    constexpr int kKb      = KTotal / kSuperK;
    // The wave index is wave-uniform: scalar K-range bounds and loop control.
    const int wave  = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int local = wave % Tiles;
    const int ks    = wave / Tiles;
    const int tile  = static_cast<int>(blockIdx.x) * Tiles + local;
    const int kb0   = ks * kKb / KSplit;
    const int kb1   = (ks + 1) * kKb / KSplit;
    const std::uint8_t* chunks =
        plane + (static_cast<std::size_t>(tile) * kKb + kb0) * Codec::kChunkBytes;

    using Col              = Column<Codec, kWideGrid<Codec, Wmma>>;
    TableStage<Codec, kThreads, kWideGrid<Codec, Wmma>> tables;
    ActivationStage<KTotal, T, kThreads> activations;
    tables.load(grid);
    activations.load(x);
    const typename Col::Raw first =
        Col::load(DeviceLoader{global_bytes(chunks)}, (lane & 15) & 7, lane >> 4);
    tables.store(lds.tables);
    activations.store(lds.u.x);
    __syncthreads();

    float acc[T];
    wave_tile<Codec, KTotal, T, Wmma>(first, chunks, kb0, kb1 - kb0, lds.u.x, xs, lds.tables, lane,
                                      acc);
    __syncthreads(); // the last activation read precedes the first (aliased) partial write
    write_partial<T, Wmma>(acc, lane, lds.u.partial[ks][local]);
    __syncthreads();
}

template <class Codec, int T, bool Wmma>
__global__ void __launch_bounds__(32 * kGateUpTiles * kGateUpKSplit)
    gate_up_kernel(LayerArgs args) {
    static_assert(kGateUpTiles % 4 == 0); // whole A8 groups of 32 intermediate rows
    __shared__ KernelLds<Codec, kHidden, T, kGateUpTiles, kGateUpKSplit, Wmma> lds;

    const int expert         = static_cast<int>(blockIdx.y);
    const std::size_t token0 = static_cast<std::size_t>(expert) * T;
    expert_tiles<Codec, kHidden, T, kGateUpTiles, kGateUpKSplit, Wmma>(lds, args.gate_up_grid,
                                                         args.x + token0 * kHidden,
                                                         args.xs + token0 * (kHidden / kSubK),
                                                         args.records[expert]);

    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Epilogue item (token n, A8 group a) per wave: lane j computes intermediate row 32 group + j
    // of the workgroup's kGateUpTiles / 4 groups (tile 4 a + j / 8, local rows j % 8 and + 8).
    constexpr int kGroups = kGateUpTiles / 4;
    for (int item = wave; item < T * kGroups; item += kGateUpTiles * kGateUpKSplit) {
        const int n     = item / kGroups;
        const int a     = item % kGroups;
        const int rho   = lane & 7;
        const int tl    = 4 * a + (lane >> 3);
        const int group = static_cast<int>(blockIdx.x) * kGroups + a;
        float gate      = 0.0F;
        float up        = 0.0F;
#pragma unroll
        for (int s = 0; s < kGateUpKSplit; ++s) {
            gate += lds.u.partial[s][tl][rho * 8 + n];
            up += lds.u.partial[s][tl][(rho + 8) * 8 + n];
        }
        const float h = clamped_swiglu(gate, up);
        float amax    = fabsf(h);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { amax = fmaxf(amax, __shfl_xor(amax, off, 32)); }
        const float scale     = a8_scale(amax);
        const std::size_t row = (token0 + n) * kInter + kSubK * group + lane;
        args.hq[row]          = static_cast<std::int8_t>(a8_code(h, scale));
        if (lane == 0) { args.hs[(token0 + n) * (kInter / kSubK) + group] = scale; }
        if (args.debug_h != nullptr) {
            args.debug_gate[row] = gate;
            args.debug_up[row]   = up;
            args.debug_h[row]    = h;
        }
    }
}

template <class Codec, int T, bool Wmma>
__global__ void __launch_bounds__(32 * kDownTiles * kDownKSplit) down_kernel(LayerArgs args) {
    __shared__ KernelLds<Codec, kInter, T, kDownTiles, kDownKSplit, Wmma> lds;

    const int expert         = static_cast<int>(blockIdx.y);
    const std::size_t token0 = static_cast<std::size_t>(expert) * T;
    expert_tiles<Codec, kInter, T, kDownTiles, kDownKSplit, Wmma>(
        lds, args.down_grid, args.hq + token0 * kInter, args.hs + token0 * (kInter / kSubK),
        args.records[expert] + args.down_offset);

    constexpr int kRows = kDownTiles * kTileRows;
    for (int i = static_cast<int>(threadIdx.x); i < kRows * T; i += static_cast<int>(blockDim.x)) {
        const int row = i % kRows;
        const int n   = i / kRows;
        float sum     = 0.0F;
#pragma unroll
        for (int s = 0; s < kDownKSplit; ++s) {
            sum += lds.u.partial[s][row / kTileRows][(row % kTileRows) * 8 + n];
        }
        args.y[(token0 + n) * kHidden + kRows * blockIdx.x + row] = sum * args.weights[token0 + n];
    }
}

// Path per token count (kSimtMaxTokens above).
template <int T>
constexpr bool kUseWmma = T > kSimtMaxTokens;

template <class GateUp, class Down, int T>
void launch_layer(const LayerArgs& args, bool gate_up, bool down, hipStream_t stream) {
    if (gate_up) {
        const dim3 grid(kInter / (kGateUpTiles * 8), args.experts);
        constexpr int kThreads = 32 * kGateUpTiles * kGateUpKSplit;
        gate_up_kernel<GateUp, T, kUseWmma<T>><<<grid, kThreads, 0, stream>>>(args);
        hip_check(hipGetLastError(), "gate_up_kernel launch");
    }
    if (down) {
        const dim3 grid(kHidden / (kDownTiles * kTileRows), args.experts);
        constexpr int kThreads = 32 * kDownTiles * kDownKSplit;
        down_kernel<Down, T, kUseWmma<T>><<<grid, kThreads, 0, stream>>>(args);
        hip_check(hipGetLastError(), "down_kernel launch");
    }
}

// --- Backend ------------------------------------------------------------------------------------

class HipBackend {
public:
    using Buffer = DeviceBytes;

    HipBackend() {
        hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
        hip_check(hipEventCreate(&start_), "hipEventCreate");
        hip_check(hipEventCreate(&stop_), "hipEventCreate");
    }

    HipBackend(const HipBackend&)            = delete;
    HipBackend& operator=(const HipBackend&) = delete;

    ~HipBackend() {
        static_cast<void>(hipEventDestroy(start_));
        static_cast<void>(hipEventDestroy(stop_));
        static_cast<void>(hipStreamDestroy(stream_));
    }

    Buffer alloc(std::size_t bytes) {
        void* p = nullptr;
        hip_check(hipMalloc(&p, bytes), "hipMalloc");
        return Buffer(p);
    }

    void upload(void* device, const void* host, std::size_t bytes) {
        hip_check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "upload");
    }

    void download(void* host, const void* device, std::size_t bytes) {
        hip_check(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost), "download");
    }

    void synchronize() { hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize"); }

    template <class GateUp, class Down>
    void launch(const LayerArgs& args, bool gate_up, bool down) {
        switch (args.tokens) {
        case 1: return launch_layer<GateUp, Down, 1>(args, gate_up, down, stream_);
        case 2: return launch_layer<GateUp, Down, 2>(args, gate_up, down, stream_);
        case 3: return launch_layer<GateUp, Down, 3>(args, gate_up, down, stream_);
        case 4: return launch_layer<GateUp, Down, 4>(args, gate_up, down, stream_);
        case 5: return launch_layer<GateUp, Down, 5>(args, gate_up, down, stream_);
        case 6: return launch_layer<GateUp, Down, 6>(args, gate_up, down, stream_);
        case 7: return launch_layer<GateUp, Down, 7>(args, gate_up, down, stream_);
        case 8: return launch_layer<GateUp, Down, 8>(args, gate_up, down, stream_);
        default: throw std::invalid_argument("tokens per expert: 1..8");
        }
    }

    template <class Body>
    double time_us(int iterations, Body body) {
        hip_check(hipEventRecord(start_, stream_), "hipEventRecord");
        for (int i = 0; i < iterations; ++i) { body(); }
        hip_check(hipEventRecord(stop_, stream_), "hipEventRecord");
        hip_check(hipEventSynchronize(stop_), "hipEventSynchronize");
        float ms = 0.0F;
        hip_check(hipEventElapsedTime(&ms, start_, stop_), "hipEventElapsedTime");
        return 1000.0 * ms / iterations;
    }

    std::string describe() {
        int device = 0;
        hip_check(hipGetDevice(&device), "hipGetDevice");
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
        return std::string(prop.name) + " (" + prop.gcnArchName + ", PCI bus " +
               std::to_string(prop.pciBusID) + "), L2 " + std::to_string(prop.l2CacheSize >> 20) +
               " MB, warp " + std::to_string(prop.warpSize);
    }

private:
    hipStream_t stream_{};
    hipEvent_t start_{};
    hipEvent_t stop_{};
};

} // namespace

int main(int argc, char** argv) {
    try {
        // --device N, or the first gfx1201 device (the host may expose other AMD GPUs).
        const Options opt(argc, argv);
        int device = static_cast<int>(opt.integer("device", -1));
        if (device < 0) {
            int count = 0;
            hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
            for (int i = 0; i < count && device < 0; ++i) {
                hipDeviceProp_t prop{};
                hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
                if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) { device = i; }
            }
            if (device < 0) { throw std::runtime_error("no gfx1201 device"); }
        }
        hip_check(hipSetDevice(device), "hipSetDevice");
        HipBackend gpu;
        return run_iq_bench(gpu, argc, argv, 640.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
