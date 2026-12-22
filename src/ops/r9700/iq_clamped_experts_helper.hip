// iq_clamped_experts_helper (ninfer/ops/iq_clamped_experts_helper.h) on the R9700 (gfx1201,
// wave32), over the joint IQ expert record (ninfer/ops/iq_expert_record.h).
//
// --- Call structure ---------------------------------------------------------------------------
//
// Each grid is fixed by max_tokens (a captured graph keeps it). The mapped mailbox route runs
// group in the import leader workgroup; calls over staged inputs launch group separately:
//
//   group    one workgroup: counts the active route entries per expert and per token, lays the
//            entries out grouped by expert (`order`, positions in [0, 6N)), and splits each
//            expert's entries into *items* of at most k = item_cap(max_tokens) columns (1 to 8, or
//            64; evenly: an expert of c entries gets ceil(c / k) items whose sizes differ by at
//            most one), and for item caps up to 8 gathers x's scales by sorted position.
//   gate_up  grid (36 row blocks, S slots, S = min(kItemSlots, max_items(max_tokens))):
//            workgroup (r, s) computes row block r (64 intermediate rows, eight tiles) of items
//            s, s + S, ...; its epilogue applies the clamped SwiGLU and the A8 quantizer and
//            writes the down input by sorted position.
//   down     grid (80 row blocks, S slots): row block r (64 output rows, four tiles) of the
//            same items; each column's FP32 contribution w_j E_e(x_t) is stored by entry
//            e = 6 t + j. The workgroup that completes a token's last active contribution for its
//            row block sums them in slot order and writes the BF16 output (merge counters, no
//            float atomics); tokens with no active entry get zero rows; the last workgroup to
//            finish publishes the completion signal. A Simt or W8 item pulls the first record
//            chunk of its workgroup's next item into the L2 (down_item_ksplit).
//
// --- Paths ------------------------------------------------------------------------------------
//
// Every item runs one of three paths, chosen by its column count T (the kernels instantiate W8 at
// one width, min(cap, 8), and pass T at run time), all over the same chunk decode (column
// ownership, below), which happens once per chunk per wave (per pass in Wb):
//
//   Simt   T = 1: four v_dot4_i32_iu8 per sub-block and lane; the two lanes of a row exchange
//          their exact integer partial (v_permlanex16), so both hold the sub-block's full sum.
//   W8     2 <= T <= 8: two iu8 WMMA 16x16x16 per sub-block with the columns as A rows (staged in
//          LDS) and the decoded registers as B; D rows 0..T-1 (lanes 0..15) hold the results.
//   Wb     9 <= T <= 64: in passes of up to 32 columns, two blocks of 16: per sub-block and block
//          two iu8 WMMA against the same decoded registers, with the pass's activations staged
//          one super-block per K range at a time in LDS, every range's wave advancing in lock
//          step; D rows 8 kh + v of lane (c, kh) hold columns 16 b + 8 kh + v of block b.
//
// Every path splits each tile's K over KSplit waves (gate|up 8 tiles x 2, down 4 tiles x 3,
// equal super-block ranges) and adds the range sums through LDS in range order. So every path
// evaluates the same FP32 operations for a column: per sub-block the exact integer sum e
// (per-16-scale codecs: e = level0 d0 + level1 d1), sb = fma(e, xs, sb) over the eight sub-blocks
// of a super-block from sb = 0, acc = fma(sb, d / 8, acc) over the range's super-blocks from acc =
// 0, and the ranges' sums added in range order. A column's result therefore depends only on its own
// inputs, so the order assigned by the LDS cursors within an expert does not affect the output
// bits. For MXFP4, whose scales are powers of two, e is the plain integer sum and the range sum is
// acc = fma(e, 2^(s - 128) xs, acc) over all of the range's sub-blocks. MXB3's levels are powers of
// two, e = d0 << level, and its row factor takes the place of d / 8. |e| <= 32 x 43 x 128 x 31 < 2^23
// (MXB3: 32 x 96 x 128 x 8): the integer products are exact 24-bit multiplies and e is exact in
// FP32.
//
// --- Column ownership -------------------------------------------------------------------------
//
// The kernels read the record's quad-lane streams with a different lane mapping: lane
// L = 16 kh + c owns tile row c (row r = c / 8 of quad g = c % 8) in the two groups t_s = 2 s + kh,
// s = 0, 1, i.e. K offsets 32 ib + 16 s + 8 kh .. + 7 of every sub-block ib. This is the B operand
// layout of the 16x16x16 iu8 WMMA (column c, K half kh of K step s), so the WMMA paths consume the
// decoded registers directly, and a Simt lane holds one row over 16 K. The lane loads the per-lane
// streams of its two source lanes 4 g + t_s (two 16-byte loads where the quad mapping has one;
// lanes c and c + 8 load the same addresses) and keeps row r's entries. Per-16-scale codecs: group
// t_s lies in 16-K half s. The codes of MXFP4 and MXB3 take four and three 16-byte streams per
// source lane, so their lanes load one source lane each and exchange words instead
// (ops/r9700/mxfp4_lane.h, ops/r9700/mxb3_lane.h).
//
// Record streams use non-temporal loads through global-address-space pointers (flat loads would
// also count on the LDS wait counter); a call reads each record byte once per item.

#include "ninfer/ops/iq_clamped_experts_helper.h"

#include "core/expert_mailbox_import_hip.cuh"
#include "ops/kernel/iq_expert_common.h"
#include "ops/kernel/iq_grids.h"
#include "ops/r9700/iq_clamped_experts_mailbox.h"
#include "ops/r9700/moe_helper_common.h"
#include "ops/r9700/mxb3_lane.h"
#include "ops/r9700/mxfp4_lane.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

using detail::bf16_round;
using detail::lds_barrier;
using iq::a8_code;
using iq::a8_scale;
using iq::apply_signs;
using iq::bits3;
using iq::clamped_swiglu;
using iq::half_to_float;
using iq::ksign_byte;
using iq::sign_mask4;

// --- Geometry ------------------------------------------------------------------------------------

constexpr int kWave         = 32;
constexpr int kRoutes       = kIqExpertRoutesPerToken;
constexpr int kExperts      = kIqExpertsPerLayer;
constexpr int kHidden       = kIqExpertHidden;
constexpr int kInter        = kIqExpertIntermediate;
constexpr int kTileRows     = kIqTileRows;
constexpr int kSuperK       = kIqSuperK;
constexpr int kSubK         = iq::kSubK;
constexpr int kSubBlocks    = kSuperK / kSubK; // 8 per super-block
constexpr int kInterGroups  = kInter / kSubK;  // 72 A8 groups of the down input
constexpr int kHiddenGroups = kIqActivationGroups;

// Columns of one Wb item, in blocks of 16 (the WMMA M extent).
constexpr int kItemMaxTokens = 64;
constexpr int kBlockTokens   = 16;
constexpr int kW8MaxTokens   = 8;

// Calls of at most this many columns (decode and verification rounds up to 96 columns) keep items
// of at most kW8MaxTokens columns; wider calls (mailbox rounds of 97 to kExpertMailboxMaxTokens
// columns and prefill sub-chunks) take Wb items.
constexpr int kW8CallTokens = 96;

// The item cap of a call, the widest item its kernels carry: max_tokens itself up to 8 (Simt and
// W8 at that width), 8 up to kW8CallTokens (per-expert counts in decode and verification rounds
// are mostly 1 to 3; the few wider experts take several items and reread their records), else 64
// (Wb). The kernels are specialized by it, so a call does not pay the registers and LDS of paths
// it cannot take: a kernel's allocation is the maximum over its paths (about 90 VGPRs and 5-13 KB
// of LDS with Simt alone, up to about 240 VGPRs and 58 KB with every path). A token naming one
// expert several times can give an expert more columns than max_tokens; its items stay capped.
constexpr int item_cap(int max_tokens) {
    return max_tokens <= kW8MaxTokens
               ? max_tokens
               : (max_tokens <= kW8CallTokens ? kW8MaxTokens : kItemMaxTokens);
}

// The occupancy target (waves per SIMD, so at most 1536 / waves VGPRs) of each kernel per codec
// and item cap 1..8, then the wide cap 64 (gate|up 8, the bound of its LDS). Without it the
// allocator's choice varies by codec and cap (from 86 to 163 VGPRs for the same Simt code). Each
// entry is the highest target at which the kernel does not spill VGPRs (the down entries stop at
// 12, the most its 12-wave workgroups reach); the kernels take the lower of it and the occupancy
// their LDS allows (lds_waves). Rows are in IqExpertCodec order; a codec without kernels here has
// zeros.
constexpr int kWaveCaps                      = kW8MaxTokens + 1;
constexpr int kGateUpWavesTable[][kWaveCaps] = {
    {16, 12, 12, 12, 12, 16, 16, 16, 8}, // IQ1_M
    {16, 16, 16, 16, 12, 16, 16, 16, 8}, // IQ2_XXS
    {16, 16, 16, 12, 12, 16, 16, 16, 8}, // IQ2_XS
    {16, 16, 16, 16, 16, 16, 16, 16, 8}, // MXFP4
    {16, 16, 16, 16, 12, 12, 16, 16, 8}, // MXB3
};
constexpr int kDownWavesTable[][kWaveCaps] = {
    {12, 12, 12, 12, 12, 10, 10, 12, 6}, // IQ1_M
    {12, 12, 12, 12, 12, 12, 12, 12, 7}, // IQ2_XXS
    {12, 12, 12, 12, 12, 12, 12, 12, 6}, // IQ2_XS
    {12, 12, 12, 12, 12, 12, 12, 12, 8}, // MXFP4
    {12, 12, 12, 12, 12, 12, 12, 12, 7}, // MXB3
};

template <std::size_t Rows>
constexpr bool waves_cover_codecs(const int (&table)[Rows][kWaveCaps]) {
    if (Rows != kIqExpertCodecCount) { return false; }
    for (std::size_t c = 0; c < Rows; ++c) {
        for (const int waves : table[c]) {
            if ((waves > 0) != kIqExpertCodecs[c].helper) { return false; }
        }
    }
    return true;
}

static_assert(waves_cover_codecs(kGateUpWavesTable) && waves_cover_codecs(kDownWavesTable));

constexpr int wave_cap(int cap) { return cap <= kW8MaxTokens ? cap - 1 : kW8MaxTokens; }

constexpr int gate_up_waves(IqExpertCodec codec, int cap) {
    return kGateUpWavesTable[static_cast<int>(codec)][wave_cap(cap)];
}

constexpr int down_waves(IqExpertCodec codec, int cap) {
    return kDownWavesTable[static_cast<int>(codec)][wave_cap(cap)];
}

// Most workgroups per row block (fewer when a call's extent bounds its items lower): each takes
// every S-th item. Eight keep a decode call's workgroups (at most 36 x 8 gate|up, 80 x 8 down)
// within about two waves of the R9700's 64 CUs at the kernels' occupancy, while a prefill call's
// hundreds of items loop in each.
constexpr int kItemSlots = 8;

static_assert(kHidden % (8 * kTileRows) == 0 && kInter % 64 == 0);

// The kernel shapes: Tiles tiles of 16 rows x KSplit K ranges, one wave each, in every path; Wb
// runs an item in passes of at most Pass_ columns (the LDS bound of its staging).
template <int Tiles_, int KSplit_, int Kb_, int Pass_>
struct Shape {
    static constexpr int kTiles   = Tiles_;
    static constexpr int kKSplit  = KSplit_;
    static constexpr int kKb      = Kb_;
    static constexpr int kK       = Kb_ * kSuperK;
    static constexpr int kWaves   = Tiles_ * KSplit_;
    static constexpr int kThreads = kWaves * kWave;

    // First super-block of K range ks (equal ranges; KB divides evenly in both shapes).
    static constexpr int kb_begin(int ks) { return ks * Kb_ / KSplit_; }

    static constexpr int kSteps      = Kb_ / KSplit_; // super-blocks per K range
    static constexpr int kPassTokens = Pass_;
    static constexpr int kPassBlocks = Pass_ / kBlockTokens;
    static_assert(Kb_ % KSplit_ == 0 && Pass_ % kBlockTokens == 0 && kItemMaxTokens % Pass_ == 0);
};

// gate|up: 8 tiles (64 intermediate rows, two A8 groups) x 2 K ranges of 10 super-blocks; Wb
// passes of 32 columns.
using GateUpShape = Shape<8, 2, kIqGateUpKb, 32>;
// down: 4 tiles (64 output rows) x 3 K ranges of 3 super-blocks; Wb passes of 32 columns.
using DownShape = Shape<4, 3, kIqDownKb, 32>;

constexpr int kGateUpRowBlocks = kInter / (GateUpShape::kTiles * 8); // 36
constexpr int kDownRowBlocks   = kHidden / (DownShape::kTiles * 16); // 80
static_assert(GateUpShape::kTiles % 4 == 0); // whole A8 groups of 32 intermediate rows

// An upper bound on the items of a call of max_tokens columns with cap k = item_cap(M):
// sum_e ceil(c_e / k) is at most the 6 M entries and at most floor(6 M / k) + (experts with an
// entry). It sizes a call's launch; it is not monotone in M (the cap grows with M), so the
// workspace, which serves every call up to its own max_tokens, sizes items by the 6 M entries.
constexpr int max_items(int max_tokens, int eligible = kExperts) {
    const int entries = kRoutes * max_tokens;
    return std::min(entries, entries / item_cap(max_tokens) + std::min(eligible, entries));
}

// The most items of any call, which bounds a packed per-codec item count (group_items).
constexpr int kMostItems = [] {
    int most = 0;
    for (int tokens = 1; tokens <= kIqHelperMaxTokens; ++tokens) {
        most = std::max(most, max_items(tokens));
    }
    return most;
}();

// --- Device types
// ---------------------------------------------------------------------------------

using GlobalBytes = const __attribute__((address_space(1))) std::uint8_t*;
using V4          = std::uint32_t __attribute__((ext_vector_type(4)));
using V2          = std::uint32_t __attribute__((ext_vector_type(2)));
using WmmaI8      = int __attribute__((ext_vector_type(2)));
using WmmaI32     = int __attribute__((ext_vector_type(8)));

struct alignas(16) U32x4 {
    std::uint32_t x, y, z, w;
};

struct alignas(8) U32x2 {
    std::uint32_t x, y;
};

__device__ __forceinline__ std::uint64_t low64(const U32x4& v) {
    return static_cast<std::uint64_t>(v.x) | (static_cast<std::uint64_t>(v.y) << 32);
}

__device__ __forceinline__ std::uint64_t high64(const U32x4& v) {
    return static_cast<std::uint64_t>(v.z) | (static_cast<std::uint64_t>(v.w) << 32);
}

__device__ __forceinline__ GlobalBytes global_bytes(const void* p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device allocations are global-address-space
    return reinterpret_cast<GlobalBytes>(reinterpret_cast<std::uintptr_t>(p));
}

// The constant address space: loads are invariant for the kernel's lifetime, so wave-uniform
// addresses become scalar loads (a global pointer read after a barrier, which clobbers memory for
// the compiler, stays a vector load and waits behind the record prefetch on the in-order load
// counter). For data written before the launch only: operands and the outputs of the call's
// earlier launches, which every dispatch's acquire (scalar and vector cache invalidation, also for
// graph kernel nodes) makes visible.
template <class T>
using Constant = const __attribute__((address_space(4))) T*;

template <class T>
__device__ __forceinline__ Constant<T> constant(const T* p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device allocations are addressable as constant
    return reinterpret_cast<Constant<T>>(reinterpret_cast<std::uintptr_t>(p));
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

    __device__ std::uint32_t half(int offset) const {
        return *reinterpret_cast<const __attribute__((address_space(1))) std::uint16_t*>(base +
                                                                                         offset);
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

// The value of lane L ^ 16 (the same lane of the other 16-lane row): one v_permlanex16_b32 with
// the identity lane selects.
__device__ __forceinline__ int other_row(int value) {
    return static_cast<int>(__builtin_amdgcn_permlanex16(static_cast<unsigned>(value),
                                                         static_cast<unsigned>(value), 0x76543210U,
                                                         0xFEDCBA98U, false, false));
}

// Hides a register's value from the optimizer at this point: work feeding it cannot move below
// the point (volatile asm keeps program order). The WMMA paths place one after every
// kLaunderInterval sub-blocks' accumulation; without them the compiler issues all eight sub-blocks' WMMAs first and
// holds their results.
__device__ __forceinline__ void launder(float& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

// --- Codec decode tables
// --------------------------------------------------------------------------
//
// The LDS form of each codec's grid, built on the device from the constant-memory tables below,
// and for the IQ2 codecs the byte masks of the 128 GGUF sign indices (byte b = 0xFF where weight b
// of the group is negative, the parity bit included), which replace sign_mask4's multiplies per
// group with one 8-byte LDS read. IQ1_M has two forms. Wide (8 bytes per entry, the kernels with
// WMMA paths, whose decode issue rate matters): eight biased bytes 8 (g + 1) + 0x79, weights 0..3
// in .x and 4..7 in .y, so a group decodes with one subtraction and one XOR per word. Compact
// (4 bytes per entry, the Simt-only kernels of max_tokens = 1, bound by DRAM: half the LDS and
// staging, and one 4-byte LDS read per group): byte b holds 8 (g + 1) of weight b in bits 3..4 and
// (g + 1) of weight b + 4 in bits 0..1. MXB3's table is its 64 books unchanged (512 bytes), read once
// per sub-block.

template <std::size_t N>
struct GridTable {
    std::uint64_t word[N];
};

template <std::size_t N>
constexpr GridTable<N> copy_grid(const std::uint64_t (&source)[N]) {
    GridTable<N> table{};
    for (std::size_t i = 0; i < N; ++i) { table.word[i] = source[i]; }
    return table;
}

constexpr GridTable<2048> iq1m_biased_grid() {
    GridTable<2048> table{};
    for (std::size_t i = 0; i < 2048; ++i) {
        std::uint64_t word = 0;
        for (int b = 0; b < 8; ++b) {
            const int g =
                static_cast<std::int8_t>(static_cast<std::uint8_t>(iq::kIq1sGrid[i] >> (8 * b)));
            word |= static_cast<std::uint64_t>(8 * (g + 1) + 0x79) << (8 * b);
        }
        table.word[i] = word;
    }
    return table;
}

__constant__ GridTable<256> kIq2XxsGrid = copy_grid(iq::kIq2xxsGrid);
__constant__ GridTable<512> kIq2XsGrid  = copy_grid(iq::kIq2xsGrid);

__constant__ GridTable<64> kMxb3Books   = copy_grid(iq::kMxb3Books);

constexpr GridTable<1024> iq1m_compact_grid() {
    GridTable<1024> table{}; // two 32-bit entries per word, entry i in word i / 2
    for (std::size_t i = 0; i < 2048; ++i) {
        std::uint64_t entry = 0;
        for (int b = 0; b < 4; ++b) {
            const auto byte = [&](int j) {
                return static_cast<std::int8_t>(
                           static_cast<std::uint8_t>(iq::kIq1sGrid[i] >> (8 * j))) +
                       1;
            };
            entry |= static_cast<std::uint64_t>((byte(b) << 3) | byte(b + 4)) << (8 * b);
        }
        table.word[i / 2] |= entry << (32 * (i % 2));
    }
    return table;
}

__constant__ GridTable<2048> kIq1MGrid        = iq1m_biased_grid();
__constant__ GridTable<1024> kIq1MCompactGrid = iq1m_compact_grid();

template <IqExpertCodec C>
struct Codec;

template <>
struct Codec<IqExpertCodec::Iq2Xxs> : iq::Iq2XxsChunk {
    static constexpr bool kScalePer16 = false;
    static constexpr bool kSignTable  = true;
    static constexpr int kGridWords   = 256;
    template <bool Wide>
    using GridWord = std::uint64_t;

    static __device__ const void* grid(bool /*wide*/) { return &kIq2XxsGrid; }
};

template <>
struct Codec<IqExpertCodec::Iq2Xs> : iq::Iq2XsChunk {
    static constexpr bool kScalePer16 = true;
    static constexpr bool kSignTable  = true;
    static constexpr int kGridWords   = 512;
    template <bool Wide>
    using GridWord = std::uint64_t;

    static __device__ const void* grid(bool /*wide*/) { return &kIq2XsGrid; }
};

template <>
struct Codec<IqExpertCodec::Iq1M> : iq::Iq1MChunk {
    static constexpr bool kScalePer16 = true;
    static constexpr bool kSignTable  = false;
    static constexpr int kGridWords   = 2048;
    template <bool Wide>
    using GridWord = std::conditional_t<Wide, uint2, std::uint32_t>;

    static __device__ const void* grid(bool wide) {
        return wide ? static_cast<const void*>(&kIq1MGrid)
                    : static_cast<const void*>(&kIq1MCompactGrid);
    }
};

// MXFP4 decodes from registers alone, without a grid.
template <>
struct Codec<IqExpertCodec::Mxfp4> : iq::Mxfp4Chunk {
    static constexpr bool kScalePer16 = false;
    static constexpr int kGridWords   = 0;
};

template <>
struct Codec<IqExpertCodec::Mxb3> : iq::Mxb3Chunk {
    static constexpr bool kScalePer16 = false;
    static constexpr bool kSignTable  = false;
    static constexpr int kGridWords   = 64;
    template <bool Wide>
    using GridWord = iq::mxb3::Book;

    static __device__ const void* grid(bool /*wide*/) { return &kMxb3Books; }
};

// MXFP4 differs from the GGUF codecs in two ways the shared loops see. Its scale is one power of
// two per row and sub-block (Column::sub_scale) instead of an integer level per sub-block and a d
// per row, and its lanes hold a group's weights in the order 0, 2, 4, 6, 1, 3, 5, 7, in which the
// activations are staged (staged_groups). MXB3 shares the second, and its levels are powers of two
// that Column::level gives as their logarithms (kShiftLevels).
template <class C>
inline constexpr bool kFloatScales = std::is_same_v<C, Codec<IqExpertCodec::Mxfp4>>;
template <class C>
inline constexpr bool kEvenOddWeights = std::is_same_v<C, Codec<IqExpertCodec::Mxfp4>> ||
                                        std::is_same_v<C, Codec<IqExpertCodec::Mxb3>>;
template <class C>
inline constexpr bool kShiftLevels = std::is_same_v<C, Codec<IqExpertCodec::Mxb3>>;

// The sub-blocks from one launder point of a WMMA path to the next. With the other codecs' four,
// MXB3's gate|up kernels of caps 4, 8 and 64 spill VGPRs at their occupancy targets.
template <class C>
inline constexpr int kLaunderInterval = std::is_same_v<C, Codec<IqExpertCodec::Mxb3>> ? 2 : 4;

// Wide selects IQ1_M's grid form (the other codecs have one form).
template <class C, bool Wide>
struct DecodeTables {
    typename C::template GridWord<Wide> grid[C::kGridWords];
    uint2 signs[C::kSignTable ? 128 : 1];
};

template <class C, bool Wide>
    requires(C::kGridWords == 0)
struct DecodeTables<C, Wide> {};

// Stages the tables with Threads threads in two steps, so a workgroup issues its first record loads
// between them: load() reads the grid words into registers, store() writes them and the computed
// sign masks to LDS.
template <class C, int Threads, bool Wide>
struct TableStage {
    static constexpr int kWords =
        C::kGridWords * static_cast<int>(sizeof(typename C::template GridWord<Wide>)) / 4;
    static constexpr int kIters = (kWords + Threads - 1) / Threads;

    std::uint32_t words[kIters];

    __device__ void load() {
        const auto* source = static_cast<const std::uint32_t*>(C::grid(Wide));
        const int tid      = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            if (tid + j * Threads < kWords) { words[j] = source[tid + j * Threads]; }
        }
    }

    __device__ void store(DecodeTables<C, Wide>& tables) const {
        auto* target  = reinterpret_cast<std::uint32_t*>(tables.grid);
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            if (tid + j * Threads < kWords) { target[tid + j * Threads] = words[j]; }
        }
        if constexpr (C::kSignTable) {
            static_assert(Threads >= 128);
            if (tid < 128) {
                const std::uint32_t signs = ksign_byte(static_cast<std::uint32_t>(tid));
                tables.signs[tid]         = make_uint2(sign_mask4(signs), sign_mask4(signs >> 4));
            }
        }
    }
};

template <class C, int Threads, bool Wide>
    requires(C::kGridWords == 0)
struct TableStage<C, Threads, Wide> {
    __device__ void load() {}

    __device__ void store(DecodeTables<C, Wide>& /*tables*/) const {}
};

// --- Column ownership decode
// ----------------------------------------------------------------------
//
// Column<C>::Raw is the lane's loaded chunk share, Column<C>::Rows its row-r entries prepared once
// per super-block; decode() yields w[s][0..1] (weights 0..3, 4..7 of group t_s) and level(ib, h)
// the integer scale 2 s + 1 of sub-block ib, half h, of row c (the FP32 scale is d level / 8).

// v_perm_b32 selector of bytes r, 2 + r, 4 + r, 6 + r of {high, low}: row r's entries of four
// sub-blocks from two words of interleaved (row 0, row 1) byte entries.
__device__ __forceinline__ std::uint32_t row_bytes_selector(int r) {
    return r != 0 ? 0x07050301U : 0x06040200U;
}

template <IqExpertCodec C>
struct Column;

// IQ2_XXS (per-32 scales): the 4-bit scales of sub-blocks 2 t and 2 t + 1 live in the sign stream
// of quad lane (g, t), so the lane holds four of the row's eight and takes the other four from
// lane L ^ 16 (the other kh).
template <>
struct Column<IqExpertCodec::Iq2Xxs> {
    using C = Codec<IqExpertCodec::Iq2Xxs>;

    struct Raw {
        U32x4 idx[2];
        U32x4 sgn[2];
        std::uint32_t d;
    };

    struct Rows {
        std::uint32_t idx[2][2]; // [s][ib / 4]: byte ib % 4 = grid index of sub-block ib
        std::uint64_t sgn[2][2]; // [s][ib / 4]: sign index of sub-block ib at bit 14 (ib % 4)
        std::uint32_t scales;    // nibble ib: 4-bit scale of sub-block ib
        float d8;                // d / 8
    };

    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        Raw raw;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int source = 4 * g + 2 * s + kh;
            raw.idx[s]       = loader.stream16(16 * source);
            raw.sgn[s]       = loader.stream16(C::kSignOffset + 16 * source);
        }
        raw.d = loader.word(C::kDOffset + 4 * g);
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
        const auto other       = static_cast<std::uint32_t>(other_row(static_cast<int>(own)));
        const std::uint32_t lo = kh != 0 ? other : own; // sub-blocks 0, 1, 4, 5
        const std::uint32_t hi = kh != 0 ? own : other; // sub-blocks 2, 3, 6, 7
        rows.scales =
            (lo & 0xFFU) | ((hi & 0xFFU) << 8) | ((lo & 0xFF00U) << 8) | ((hi & 0xFF00U) << 16);
        rows.d8 = half_to_float(raw.d >> (16 * r)) * 0.125F;
        return rows;
    }

    template <bool Wide>
    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<C, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t idx = (rows.idx[s][ib >> 2] >> (8 * (ib & 3))) & 0xFFU;
            const auto s7 =
                static_cast<std::uint32_t>(rows.sgn[s][ib >> 2] >> (14 * (ib & 3))) & 0x7FU;
            const std::uint64_t value = tables.grid[idx];
            const uint2 mask          = tables.signs[s7];
            w[s][0]                   = apply_signs(static_cast<std::uint32_t>(value), mask.x);
            w[s][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), mask.y);
        }
    }

    __device__ static int level(const Rows& rows, int ib, int /*h*/) {
        return static_cast<int>(2 * ((rows.scales >> (4 * ib)) & 15U) + 1);
    }
};

// IQ2_XS (per-16 scales): the quad's four scale words are contiguous (one 16-byte load).
template <>
struct Column<IqExpertCodec::Iq2Xs> {
    using C = Codec<IqExpertCodec::Iq2Xs>;

    struct Raw {
        U32x4 low[2];  // codes of sub-blocks 0..3
        U32x4 high[2]; // codes of sub-blocks 4..7
        U32x4 sc;      // scale words of quad lanes 4 g .. 4 g + 3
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
            raw.high[s]      = loader.stream16(C::kCodeHighOffset + 16 * source);
        }
        raw.sc = loader.stream16(C::kScaleOffset + 16 * g);
        raw.d  = loader.word(C::kDOffset + 4 * g);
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

    template <bool Wide>
    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<C, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t code  = (rows.code[s][ib >> 1] >> (16 * (ib & 1))) & 0xFFFFU;
            const std::uint64_t value = tables.grid[code & 511U];
            const uint2 mask          = tables.signs[code >> 9];
            w[s][0]                   = apply_signs(static_cast<std::uint32_t>(value), mask.x);
            w[s][1] = apply_signs(static_cast<std::uint32_t>(value >> 32), mask.y);
        }
    }

    __device__ static int level(const Rows& rows, int ib, int h) {
        return static_cast<int>(2 * ((rows.scales[ib >> 2] >> (8 * (ib & 3) + 4 * h)) & 15U) + 1);
    }
};

// IQ1_M (per-16 scales): the quad's 96-bit scale field is read whole; row r's 48 bits start at
// bit 48 r.
template <>
struct Column<IqExpertCodec::Iq1M> {
    using C = Codec<IqExpertCodec::Iq1M>;

    struct Raw {
        U32x4 qs[2];
        U32x2 qh[2];
        std::uint32_t sc[3];
        std::uint32_t d;
    };

    struct Rows {
        std::uint32_t index[2][4]; // [s][ib / 2]: halfword ib % 2 = LDS byte offset of the entry
        std::uint32_t delta[2][2]; // [s][ib / 4]: byte ib % 4 = 2 (delta < 0) or 0
        std::uint32_t sc[3];       // 3-bit field (ib, h) at bit 3 (2 ib + h)
        float d8;
    };

    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        Raw raw;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int source = 4 * g + 2 * s + kh;
            raw.qs[s]        = loader.stream16(16 * source);
            raw.qh[s]        = loader.stream8(C::kQhOffset + 8 * source);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) { raw.sc[i] = loader.word(C::kScaleOffset + 12 * g + 4 * i); }
        raw.d = loader.word(C::kDOffset + 4 * g);
        return raw;
    }

    // Per source: row r's index bytes (entry e = 2 ib + r) and qh nibbles to bytes ib % 4 of two
    // words each, then each sub-block's grid index (low | (nibble & 7) << 8) times 4, the byte
    // offset of a compact entry (at most 8188, a halfword; a wide entry is at twice it), and its
    // delta byte.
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
                rows.index[s][2 * j]     = perm(high, low[j], 0x05010400U) << 2;
                rows.index[s][2 * j + 1] = perm(high, low[j], 0x07030602U) << 2;
                rows.delta[s][j]         = (nib[j] >> 2) & 0x02020202U;
            }
        }
        rows.sc[0] = r != 0 ? ((raw.sc[1] >> 16) | (raw.sc[2] << 16)) : raw.sc[0];
        rows.sc[1] = r != 0 ? (raw.sc[2] >> 16) : (raw.sc[1] & 0xFFFFU);
        rows.sc[2] = 0;
        rows.d8    = half_to_float(raw.d >> (16 * r)) * 0.125F;
        return rows;
    }

    template <bool Wide>
    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<C, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
        // v_perm_b32 selector replicating byte ib % 4.
        const std::uint32_t replicate = 0x01010101U * static_cast<std::uint32_t>(ib & 3);
        const auto* grid              = reinterpret_cast<const std::uint8_t*>(tables.grid);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t offset = (rows.index[s][ib >> 1] >> (16 * (ib & 1))) & 0xFFFFU;
            const std::uint32_t delta =
                perm(rows.delta[s][ib >> 2], rows.delta[s][ib >> 2], replicate);
            // Per byte 8 (g + 1) + 0x79 - delta lies in [0x77, 0x89] (no borrows), and ^ 0x80 maps
            // it to 8 (g + 1) - 7 - delta = 8 (g + delta / 8) in two's complement: 8 g + 1 for
            // delta = +1/8 (delta byte 0), 8 g - 1 for delta = -1/8 (delta byte 2). The compact
            // form adds 8 (g + 1) to 0x79 - delta.
            if constexpr (Wide) {
                const uint2 value = *reinterpret_cast<const uint2*>(grid + 2 * offset);
                w[s][0]           = (value.x - delta) ^ 0x80808080U;
                w[s][1]           = (value.y - delta) ^ 0x80808080U;
            } else {
                const std::uint32_t value = *reinterpret_cast<const std::uint32_t*>(grid + offset);
                const std::uint32_t bias  = 0x79797979U - delta;
                w[s][0]                   = ((value & 0x18181818U) + bias) ^ 0x80808080U;
                w[s][1]                   = (((value & 0x03030303U) << 3) + bias) ^ 0x80808080U;
            }
        }
    }

    __device__ static int level(const Rows& rows, int ib, int h) {
        return static_cast<int>(2 * bits3(rows.sc, 3 * (2 * ib + h)) + 1);
    }
};

// MXFP4 (one UE8M0 scale per 32): a lane loads one of its row's two groups for both rows of the
// quad and trades words with lane c ^ 8 (ops/r9700/mxfp4_lane.h), 72 bytes per lane.
template <>
struct Column<IqExpertCodec::Mxfp4> {
    using C    = Codec<IqExpertCodec::Mxfp4>;
    using Raw  = iq::mxfp4::Raw;
    using Rows = iq::mxfp4::Rows;

    // Unlike the other codecs', the loads depend on the lane's row half r.
    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        const int r = (static_cast<int>(threadIdx.x) >> 3) & 1;
        Raw raw;
#pragma unroll
        for (int j = 0; j < iq::mxfp4::kCodeStreams; ++j) {
            const U32x4 v  = loader.stream16(iq::mxfp4::code_offset(g, r, kh, j));
            raw.code[j][0] = v.x;
            raw.code[j][1] = v.y;
            raw.code[j][2] = v.z;
            raw.code[j][3] = v.w;
        }
        const U32x2 scale = loader.stream8(iq::mxfp4::scale_offset(g, r));
        raw.scale[0]      = scale.x;
        raw.scale[1]      = scale.y;
        return raw;
    }

    __device__ static Rows prepare(const Raw& raw, int /*r*/, int /*kh*/) {
        return iq::mxfp4::exchange(raw);
    }

    template <bool Wide>
    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<C, Wide>& /*tables*/,
                                  std::uint32_t (&w)[2][2]) {
#pragma unroll
        for (int s = 0; s < 2; ++s) { iq::mxfp4::decode_word(rows.code[s][ib], w[s][0], w[s][1]); }
    }

    // The integer sums carry no level: the scale is sub_scale's.
    __device__ static int level(const Rows& /*rows*/, int /*ib*/, int /*h*/) { return 1; }

    // 2^(s - 128) of row c's sub-block ib.
    __device__ static float sub_scale(const Rows& rows, int ib) {
        return iq::mxfp4::sub_scale(rows.scale, ib);
    }
};

// MXB3 (one power-of-two level per 32 and one row factor): the loads and the exchange of MXFP4 over
// three code streams (ops/r9700/mxb3_lane.h), 58 bytes per lane.
template <>
struct Column<IqExpertCodec::Mxb3> {
    using C    = Codec<IqExpertCodec::Mxb3>;
    using Raw  = iq::mxb3::Raw;
    using Rows = iq::mxb3::Rows;

    // The loads depend on the lane's row half r, as MXFP4's do.
    __device__ static Raw load(const DeviceLoader& loader, int g, int kh) {
        const int r = (static_cast<int>(threadIdx.x) >> 3) & 1;
        Raw raw;
#pragma unroll
        for (int u = 0; u < iq::mxb3::kCodeStreams; ++u) {
            const U32x4 v  = loader.stream16(iq::mxb3::code_offset(g, r, kh, u));
            raw.code[u][0] = v.x;
            raw.code[u][1] = v.y;
            raw.code[u][2] = v.z;
            raw.code[u][3] = v.w;
        }
        const U32x2 descriptors = loader.stream8(iq::mxb3::descriptor_offset(g, r));
        raw.descriptors[0]      = descriptors.x;
        raw.descriptors[1]      = descriptors.y;
        raw.bases               = loader.half(iq::mxb3::base_offset(g));
        return raw;
    }

    __device__ static Rows prepare(const Raw& raw, int r, int /*kh*/) {
        return iq::mxb3::exchange(raw, r);
    }

    template <bool Wide>
    __device__ static void decode(const Rows& rows, int ib, const DecodeTables<C, Wide>& tables,
                                  std::uint32_t (&w)[2][2]) {
        const iq::mxb3::Book book = tables.grid[iq::mxb3::book_index(rows.descriptors, ib)];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            iq::mxb3::decode_word(book, iq::mxb3::code_word(rows.code[s][ib >> 2], ib & 3), w[s][0],
                                  w[s][1]);
        }
    }

    // log2 of the level (kShiftLevels).
    __device__ static int level(const Rows& rows, int ib, int /*h*/) {
        return iq::mxb3::level_shift(rows.descriptors, ib);
    }
};

// --- Sub-block scales

// sum + e x for a sub-block's exact integer sum e, which holds the integer levels of the GGUF
// codecs, and its activation scale x. MXFP4's e is unscaled and `power` its FP32 power of two:
// sum + e (power x), where power x is exact unless it leaves the normal range.
template <class C>
__device__ __forceinline__ float add_sub_block(float sum, int e, float x, float power) {
    if constexpr (kFloatScales<C>) {
        return fmaf(static_cast<float>(e), power * x, sum);
    } else {
        return fmaf(static_cast<float>(e), x, sum);
    }
}

// The FP32 scale of sub-block ib (add_sub_block), 1 for the GGUF codecs.
template <class Col>
__device__ __forceinline__ float sub_block_power(const typename Col::Rows& rows, int ib) {
    if constexpr (kFloatScales<typename Col::C>) {
        return Col::sub_scale(rows, ib);
    } else {
        return 1.0F;
    }
}

// The range sum after a super-block whose sub-blocks add up to `sum`: the GGUF codecs sum a
// super-block from zero and scale it by the row's d / 8, MXFP4 continues the range sum itself.
template <class Col>
__device__ __forceinline__ float close_super_block(float sum, const typename Col::Rows& rows,
                                                   float range) {
    if constexpr (kFloatScales<typename Col::C>) {
        return sum;
    } else {
        return fmaf(sum, rows.d8, range);
    }
}

// --- Activation staging
// ---------------------------------------------------------------------------
//
// LDS copies of int8 activation rows have the two middle eight-byte words of every 32-byte
// sub-block swapped: byte 32 j + 16 (t % 2) + 8 (t / 2) + i holds activation k = 32 j + 8 t + i,
// so a column lane's two groups t = kh and 2 + kh of sub-block j are one 16-byte read at
// 32 j + 16 kh. For MXFP4 and MXB3 each eight-byte word also holds its codes in the order of the
// decoded weights (kEvenOddWeights). A row stride of K + 16 keeps those reads 16-byte aligned and puts the
// columns of a WMMA A read in different banks.

__device__ __forceinline__ void load_sub_block(GlobalBytes p, uint4& lo_pair, uint4& hi_pair) {
    const auto* v = reinterpret_cast<const __attribute__((address_space(1))) V4*>(p);
    const V4 lo   = v[0];
    const V4 hi   = v[1];
    lo_pair       = make_uint4(lo.x, lo.y, hi.x, hi.y); // groups 0, 2
    hi_pair       = make_uint4(lo.z, lo.w, hi.z, hi.w); // groups 1, 3
}

// The staged form of two activation groups. The stages reorder at the LDS store, not at the load: a
// permute after each load would wait for its data before the thread's next load issues.
template <class C>
__device__ __forceinline__ uint4 staged_groups(uint4 v) {
    if constexpr (kEvenOddWeights<C>) {
        iq::mxfp4::activation_pair(v.x, v.y);
        iq::mxfp4::activation_pair(v.z, v.w);
    }
    return v;
}

// Simt and W8: the item's first `columns` (at most T) rows of K activations, whole, into
// x[T][K + 16], with Threads threads in two steps (load(): every global load of the thread,
// store(): the permuted LDS stores), so the caller can issue its first record loads between them.
template <class C, int KTotal, int T, int Threads>
struct RowStage {
    static constexpr int kUnits  = KTotal / kSubK; // sub-blocks per row
    static constexpr int kStride = KTotal + 16;
    static constexpr int kIters  = (T * kUnits + Threads - 1) / Threads;

    uint4 words[kIters][2];

    // row_of(n): the activation row of column n < columns.
    template <class RowOf>
    __device__ void load(const std::int8_t* rows, int columns, RowOf row_of) {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i = tid + j * Threads;
            if (i < T * kUnits && i < columns * kUnits) {
                const std::int8_t* row =
                    rows + static_cast<std::size_t>(row_of(i / kUnits)) * KTotal;
                load_sub_block(global_bytes(row + kSubK * (i % kUnits)), words[j][0], words[j][1]);
            }
        }
    }

    __device__ void store(std::uint8_t* x, int columns) const {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i = tid + j * Threads;
            if (i < T * kUnits && i < columns * kUnits) {
                auto* dst =
                    reinterpret_cast<uint4*>(x + (i / kUnits) * kStride + kSubK * (i % kUnits));
                dst[0] = staged_groups<C>(words[j][0]);
                dst[1] = staged_groups<C>(words[j][1]);
            }
        }
    }
};

// Wb: one step's activations and scales of a pass's columns, for every K range at once (range ks
// at super-block kb_begin(ks) + step): a[ks][P][272] (permuted rows of 256 K) and
// scales[ks][8][P] (sub-block-major, so the eight columns of a lane's D rows are two 16-byte
// reads). Columns at or past the pass's count are not staged (their D rows are discarded).
constexpr int kWbRowStride = kSuperK + 16;

template <class Sh>
struct WbEntry {
    std::uint8_t a[Sh::kKSplit][Sh::kPassTokens][kWbRowStride];
    float scales[Sh::kKSplit][kSubBlocks][Sh::kPassTokens];
};

// The register stage of one WbEntry: load() issues every global load of the thread for a step,
// store() writes the entry, so a step's loads overlap the previous step's compute.
template <class C, class Sh>
struct WbStageLoad {
    static constexpr int kUnits = Sh::kKSplit * Sh::kPassTokens * kSubBlocks; // (ks, column, ib)
    static constexpr int kIters = (kUnits + Sh::kThreads - 1) / Sh::kThreads;

    uint4 words[kIters][2];
    float scale[kIters];

    // Step `step` of the pass's first `columns` columns; row_of(col) is column col's activation
    // row of `rows` (K = Sh::kK int8 codes) and of `row_scales` (K / 32 FP32 scales).
    template <class RowOf>
    __device__ void load(const std::int8_t* rows, const float* row_scales, RowOf row_of,
                         int columns, int step) {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i      = tid + j * Sh::kThreads;
            const int ks     = i / (Sh::kPassTokens * kSubBlocks);
            const int column = (i / kSubBlocks) % Sh::kPassTokens;
            const int ib     = i % kSubBlocks;
            if (i < kUnits && column < columns) {
                const auto row = static_cast<std::size_t>(row_of(column));
                const int kb   = Sh::kb_begin(ks) + step;
                load_sub_block(global_bytes(rows + row * Sh::kK + kSuperK * kb + kSubK * ib),
                               words[j][0], words[j][1]);
                scale[j] = row_scales[row * (Sh::kK / kSubK) + kSubBlocks * kb + ib];
            }
        }
    }

    __device__ void store(WbEntry<Sh>& entry, int columns) const {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kIters; ++j) {
            const int i      = tid + j * Sh::kThreads;
            const int ks     = i / (Sh::kPassTokens * kSubBlocks);
            const int column = (i / kSubBlocks) % Sh::kPassTokens;
            const int ib     = i % kSubBlocks;
            if (i < kUnits && column < columns) {
                auto* dst = reinterpret_cast<uint4*>(&entry.a[ks][column][kSubK * ib]);
                dst[0]    = staged_groups<C>(words[j][0]);
                dst[1]    = staged_groups<C>(words[j][1]);
                entry.scales[ks][ib][column] = scale[j];
            }
        }
    }
};

// --- Wave K loops
// ---------------------------------------------------------------------------------

enum class Path { Simt, W8 };

// One sub-block's integer sums of a WMMA path: d0 (and d1 for the per-16 codecs) per D row.
template <class C>
__device__ __forceinline__ void wmma_sub_block(const uint4& a, const std::uint32_t (&w)[2][2],
                                               WmmaI32& d0, WmmaI32& d1) {
    const WmmaI8 a0{static_cast<int>(a.x), static_cast<int>(a.y)};
    const WmmaI8 a1{static_cast<int>(a.z), static_cast<int>(a.w)};
    const WmmaI8 b0{static_cast<int>(w[0][0]), static_cast<int>(w[0][1])};
    const WmmaI8 b1{static_cast<int>(w[1][0]), static_cast<int>(w[1][1])};
    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, WmmaI32{}, false);
    if constexpr (C::kScalePer16) {
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, WmmaI32{}, false);
    } else {
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d0, false);
    }
}

// An exact partial sum times its level (Column::level): a 24-bit product, or for a kShiftLevels codec
// a left shift, which needs no sign extension of the sum's low 24 bits.
template <class C>
__device__ __forceinline__ int apply_level(int sum, int level) {
    if constexpr (kShiftLevels<C>) {
        return sum << level;
    } else {
        return __mul24(sum, level);
    }
}

// The exact sub-block sum of D row v: level0 d0 + level1 d1 (per-16), level0 d0 (per-32) or d0
// (MXFP4).
template <class C>
__device__ __forceinline__ int sub_block_sum(const WmmaI32& d0, const WmmaI32& d1, int v,
                                             int level0, int level1) {
    if constexpr (C::kScalePer16) { return apply_level<C>(d0[v], level0) + apply_level<C>(d1[v], level1); }
    if constexpr (kFloatScales<C>) { return d0[v]; }
    return apply_level<C>(d0[v], level0);
}

// The FP32 activation scales of a Simt or W8 item's T columns, read with scalar loads: (n, g) is
// group g of column n.
//   ColumnScales  the columns' rows at a fixed stride from one base: the down input's scales by
//                 sorted position, or x's scales gathered by sorted position (calls of item cap
//                 <= 8). Columns past the item's read the following rows, which exist (both planes
//                 hold kW8MaxTokens rows past the last position) and whose results are discarded.
//                 One base pointer keeps the scalar registers of the widest W8 path few.
//   TokenScales   one row pointer per column: x's scales by token (item caps above 8).
template <int Groups>
struct ColumnScales {
    Constant<float> base;

    __device__ float operator()(int n, int g) const { return base[n * Groups + g]; }
};

template <int T>
struct TokenScales {
    Constant<float> row[T];

    __device__ float operator()(int n, int g) const { return row[n][g]; }
};

// Simt and W8: one wave's K range of a tile, `kb_count` chunks from `chunks` (super-blocks
// kb_first..), against the LDS rows x (stride K + 16; rows below `tokens` staged) and the
// columns' scales xs (a Scales accessor above). acc[v] is column v's range sum (lanes 0..15, row
// c; Simt also lanes 16..31 with the same value); columns at or past `tokens` are discarded.
template <IqExpertCodec CodecId, int KTotal, int T, Path P, bool Wide, class Scales>
__device__ __forceinline__ void
wave_range(const typename Column<CodecId>::Raw& first, GlobalBytes chunks, int kb_first,
           int kb_count, const std::uint8_t* x, int tokens, const Scales& xs,
           const DecodeTables<Codec<CodecId>, Wide>& tables, int lane, float (&acc)[T]) {
    using Col             = Column<CodecId>;
    using C               = Codec<CodecId>;
    constexpr int kStride = KTotal + 16;
    const int c           = lane & 15;
    const int kh          = lane >> 4;
    const int g           = c & 7;
    const int r           = c >> 3;
    // WMMA A row c is column c; rows c >= tokens feed only D rows >= tokens, which are discarded,
    // so they read column 0.
    const std::uint8_t* xa = x + (P == Path::W8 && c < tokens ? c : 0) * kStride + 16 * kh;
#pragma unroll
    for (int n = 0; n < T; ++n) { acc[n] = 0.0F; }
    typename Col::Raw cur = first;
    for (int q = 0; q < kb_count; ++q) {
        typename Col::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Col::load(DeviceLoader{chunks + (q + 1) * C::kBytes}, g, kh);
        }
        const typename Col::Rows rows = Col::prepare(cur, r, kh);
        const int kb                  = kb_first + q;
        float xsb[T][kSubBlocks];
#pragma unroll
        for (int n = 0; n < T; ++n) {
#pragma unroll
            for (int ib = 0; ib < kSubBlocks; ++ib) { xsb[n][ib] = xs(n, kSubBlocks * kb + ib); }
        }
        float sb[T] = {};
        if constexpr (kFloatScales<C>) {
#pragma unroll
            for (int n = 0; n < T; ++n) { sb[n] = acc[n]; }
        }
#pragma unroll
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::uint32_t w[2][2];
            Col::decode(rows, ib, tables, w);
            const int level0  = Col::level(rows, ib, 0);
            const int level1  = C::kScalePer16 ? Col::level(rows, ib, 1) : 0;
            const float power = sub_block_power<Col>(rows, ib);
            const int koff    = kSuperK * kb + kSubK * ib;
            if constexpr (P == Path::W8) {
                const uint4 a = *reinterpret_cast<const uint4*>(xa + koff);
                WmmaI32 d0;
                WmmaI32 d1;
                wmma_sub_block<C>(a, w, d0, d1);
#pragma unroll
                for (int v = 0; v < T; ++v) {
                    const int e = sub_block_sum<C>(d0, d1, v, level0, level1);
                    sb[v]       = add_sub_block<C>(sb[v], e, xsb[v][ib], power);
                }
                // See launder: bounds the WMMA results in flight.
                if (ib % kLaunderInterval<C> == kLaunderInterval<C> - 1) {
#pragma unroll
                    for (int v = 0; v < T; ++v) { launder(sb[v]); }
                }
            } else {
                static_assert(T == 1);
                const uint4 a = *reinterpret_cast<const uint4*>(x + 16 * kh + koff);
                int e         = 0;
                if constexpr (C::kScalePer16) {
                    const int s0 = dot4(w[0][0], a.x, dot4(w[0][1], a.y, 0));
                    const int s1 = dot4(w[1][0], a.z, dot4(w[1][1], a.w, 0));
                    e            = apply_level<C>(s0, level0) + apply_level<C>(s1, level1);
                } else if constexpr (kFloatScales<C>) {
                    e = dot4(w[1][0], a.z,
                             dot4(w[1][1], a.w, dot4(w[0][0], a.x, dot4(w[0][1], a.y, 0))));
                } else {
                    e = apply_level<C>(
                        dot4(w[1][0], a.z,
                             dot4(w[1][1], a.w, dot4(w[0][0], a.x, dot4(w[0][1], a.y, 0)))),
                        level0);
                }
                // The other K half of the row's sub-block lives in lane L ^ 16; the sum is the
                // sub-block's exact integer total in both lanes.
                e += other_row(e);
                sb[0] = add_sub_block<C>(sb[0], e, xsb[0][ib], power);
            }
        }
#pragma unroll
        for (int n = 0; n < T; ++n) { acc[n] = close_super_block<Col>(sb[n], rows, acc[n]); }
        cur = next;
    }
}

// Wb: one pass of `columns` (at most Sh::kPassTokens) columns over one wave's K range ks of its
// tile: kSteps chunks from `chunks` (super-block kb_begin(ks) onward), every chunk decoded once for
// the pass's ceil(columns / 16) blocks of 16 columns. The staged entry serves every range's wave at
// once: step 0 is staged first; each step's loads of the next are issued before its compute and
// stored after it, between two LDS barriers. acc[b][v] is the range sum of column 16 b + 8 kh + v
// (lane (c, kh), row c). Every wave of the workgroup calls it (it contains barriers).
template <IqExpertCodec CodecId, class Sh, class RowOf>
__device__ __forceinline__ void
wave_blocks(GlobalBytes chunks, int ks, int columns, WbEntry<Sh>& entry, const std::int8_t* rows,
            const float* row_scales, RowOf row_of, const DecodeTables<Codec<CodecId>, true>& tables,
            int lane, float (&acc)[Sh::kPassBlocks][8]) {
    using Col    = Column<CodecId>;
    using C      = Codec<CodecId>;
    const int c  = lane & 15;
    const int kh = lane >> 4;
    const int g  = c & 7;
    const int r  = c >> 3;
    const int nb = (columns + kBlockTokens - 1) / kBlockTokens;
#pragma unroll
    for (int b = 0; b < Sh::kPassBlocks; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) { acc[b][v] = 0.0F; }
    }
    typename Col::Raw cur = Col::load(DeviceLoader{chunks}, g, kh);
    WbStageLoad<C, Sh> stage;
    stage.load(rows, row_scales, row_of, columns, 0);
    stage.store(entry, columns);
    lds_barrier();
    for (int step = 0; step < Sh::kSteps; ++step) {
        const bool more = step + 1 < Sh::kSteps;
        if (more) { stage.load(rows, row_scales, row_of, columns, step + 1); }
        typename Col::Raw next = cur;
        if (more) { next = Col::load(DeviceLoader{chunks + (step + 1) * C::kBytes}, g, kh); }
        // The super-block's decode, once for every block of the pass.
        const typename Col::Rows rr = Col::prepare(cur, r, kh);
        std::uint32_t w[kSubBlocks][2][2];
        int level0[kSubBlocks];
        int level1[kSubBlocks];
        float power[kSubBlocks];
#pragma unroll
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            Col::decode(rr, ib, tables, w[ib]);
            level0[ib] = Col::level(rr, ib, 0);
            level1[ib] = C::kScalePer16 ? Col::level(rr, ib, 1) : 0;
            power[ib]  = sub_block_power<Col>(rr, ib);
        }
#pragma unroll
        for (int b = 0; b < Sh::kPassBlocks; ++b) {
            if (b < nb) {
                const int col  = kBlockTokens * b + c; // WMMA A row c
                const auto* xa = &entry.a[ks][col < columns ? col : 0][16 * kh];
                float sb[8]    = {};
                if constexpr (kFloatScales<C>) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) { sb[v] = acc[b][v]; }
                }
#pragma unroll
                for (int ib = 0; ib < kSubBlocks; ++ib) {
                    const uint4 a     = *reinterpret_cast<const uint4*>(xa + kSubK * ib);
                    const float* sc   = &entry.scales[ks][ib][kBlockTokens * b + 8 * kh];
                    const float4 s03  = *reinterpret_cast<const float4*>(sc);
                    const float4 s47  = *reinterpret_cast<const float4*>(sc + 4);
                    const float sv[8] = {s03.x, s03.y, s03.z, s03.w, s47.x, s47.y, s47.z, s47.w};
                    WmmaI32 d0;
                    WmmaI32 d1;
                    wmma_sub_block<C>(a, w[ib], d0, d1);
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int e = sub_block_sum<C>(d0, d1, v, level0[ib], level1[ib]);
                        sb[v]       = add_sub_block<C>(sb[v], e, sv[v], power[ib]);
                    }
                    if (ib % kLaunderInterval<C> == kLaunderInterval<C> - 1) {
#pragma unroll
                        for (int v = 0; v < 8; ++v) { launder(sb[v]); }
                    }
                }
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    acc[b][v] = close_super_block<Col>(sb[v], rr, acc[b][v]);
                }
            }
        }
        cur = next;
        lds_barrier(); // every wave's reads of the entry precede its next store
        if (more) {
            stage.store(entry, columns);
            lds_barrier();
        }
    }
}

// Wb: the K ranges' sums of one pass, added in range order into the ks = 0 wave of each tile
// (total[b][v], valid on that wave), through `partial` [KSplit - 1][Tiles][16][Sh::kPassTokens],
// which may alias the pass's entry (wave_blocks ends with a barrier). Contains one barrier.
template <class Sh>
__device__ __forceinline__ void
wb_ranges(const float (&acc)[Sh::kPassBlocks][8], int nb, int local, int ks, int lane,
          float (&partial)[Sh::kKSplit - 1][Sh::kTiles][kTileRows][Sh::kPassTokens],
          float (&total)[Sh::kPassBlocks][8]) {
    const int c  = lane & 15;
    const int kh = lane >> 4;
    if (ks > 0) {
#pragma unroll
        for (int b = 0; b < Sh::kPassBlocks; ++b) {
            if (b < nb) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    partial[ks - 1][local][c][kBlockTokens * b + 8 * kh + v] = acc[b][v];
                }
            }
        }
    }
    lds_barrier();
#pragma unroll
    for (int b = 0; b < Sh::kPassBlocks; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            total[b][v] = acc[b][v];
            if (ks == 0 && b < nb) {
#pragma unroll
                for (int s = 1; s < Sh::kKSplit; ++s) {
                    total[b][v] += partial[s - 1][local][c][kBlockTokens * b + 8 * kh + v];
                }
            }
        }
    }
}

// --- Shared item machinery
// ------------------------------------------------------------------------

// One item: `tokens` columns at sorted positions [first, first + tokens) of one expert. Grouping
// embeds the bank entry's device address so a projection reaches the item's chunks in one
// dependent load.
struct alignas(16) Item {
    std::uint64_t record;
    std::int32_t first;
    std::int32_t tokens;
};

// Scalar loads fetch an item descriptor that grouping wrote.
__device__ __forceinline__ Item load_item(Constant<Item> item) {
    return Item{item->record, item->first, item->tokens};
}

// Device workspace for max_tokens M (offsets from the base, 256-byte aligned):
//   control        U32 [4]: item count, finished down workgroups
//   active         U32 [M]: active entries per token
//   merge          U32 [M][80]: completed contributions per (token, down row block)
//   items          Item [6 M]
//   order          I32 [6 M]: entry index e = 6 t + j by sorted position
//   gated          int8 [6 M][2304]: the A8 down input by sorted position
//   gated_scales   FP32 [6 M + 8][72] (8 rows past the last position, see ColumnScales)
//   x_gathered     FP32 [6 min(M, kW8CallTokens) + 8][160]: x's scales by sorted position, for
//                  calls of item cap <= 8
//   contributions  FP32 [6 M][5120]: route contributions by entry index
struct WorkspaceLayout {
    std::size_t active, merge, items, down_items, order, gated, gated_scales, x_gathered,
        contributions, bytes;
};

constexpr std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

constexpr WorkspaceLayout workspace_layout(std::int32_t max_tokens, IqExpertSchedule schedule) {
    const auto m       = static_cast<std::size_t>(max_tokens);
    const auto entries = m * kRoutes;
    WorkspaceLayout l{};
    l.active = 256;
    l.merge  = l.active + align256(m * 4);
    l.items  = l.merge + align256(m * kDownRowBlocks * 4);
    if (schedule == IqExpertSchedule::Mixed) {
        const auto item_bound = static_cast<std::size_t>(
            std::max(max_items(max_tokens), max_items(std::min(max_tokens, kW8CallTokens))));
        const auto item_bytes = align256(item_bound * sizeof(Item));
        l.down_items          = l.items + item_bytes;
        l.order               = l.down_items + item_bytes;
    } else {
        l.order = l.items + align256(entries * sizeof(Item));
    }
    l.gated        = l.order + align256(entries * 4);
    l.gated_scales = l.gated + align256(entries * kInter);
    l.x_gathered   = l.gated_scales + align256((entries + kW8MaxTokens) * kInterGroups * 4);
    l.contributions =
        l.x_gathered + align256((std::min(m, std::size_t{kW8CallTokens}) * kRoutes + kW8MaxTokens) *
                                kHiddenGroups * 4);
    l.bytes = l.contributions + align256(entries * kHidden * 4);
    return l;
}

struct Params {
    const std::int32_t* tokens;
    std::int32_t max_tokens;
    std::int32_t item_tokens; // item_cap(max_tokens)
    const std::int8_t* x_codes;
    const float* x_scales;
    const std::int32_t* experts;
    const float* weights;
    const std::uint64_t* records;
    std::int32_t width;
    std::int64_t down_offset; // bytes of the gate|up plane
    std::uint16_t* y;
    std::uint64_t* signal_flag; // null: no completion signal
    const std::uint64_t* signal_value;
    std::uint32_t* control;
    std::uint32_t* active;
    std::uint32_t* merge;
    Item* items;
    std::int32_t* order;
    std::int8_t* gated;
    float* gated_scales;
    float* x_gathered;
    float* contributions;
    const std::int32_t* row_codecs;
    Item* down_items;
    std::int32_t bucket;
};

// Two lists of one bucket per codec. A mixed call uses stream-ordered projection and merge,
// so these controls do not need the legacy completion counter.
constexpr int kIqBuckets    = static_cast<int>(kIqExpertCodecCount);
constexpr int kMixedCounts  = 2 * kIqBuckets;
constexpr int kMixedControl = 2 * kMixedCounts;
// A mixed-capable workspace can alternate schedules. Preserve the legacy completion counter
// at control[1] when writing mixed counts or clearing them on a skipped packet.
constexpr int kMixedOffset = 4;
static_assert((kMixedOffset + kMixedControl) * sizeof(std::uint32_t) <= 256);

__device__ __forceinline__ int call_tokens(const Params& p) {
    return min(max(*constant(p.tokens), 0), p.max_tokens);
}

__device__ __forceinline__ bool entry_active(std::int32_t expert, std::int32_t width) {
    return expert >= 0 && expert < width;
}

// --- group
// ----------------------------------------------------------------------------------------

constexpr int kGroupThreads = 1024;

// One workgroup counts entries per expert and token. Wave 0 scans the expert counts and item
// counts (lane l owns ten consecutive experts at 320 capacity). Both the 256-thread
// fused import and the standalone workgroup stride over the expert arrays; Split48 DMA
// and compact Mapped calls use the same grouping without narrowing the I32 wire IDs.
// Threads write item descriptors in a workgroup-strided loop over the experts. Each active entry
// takes a position within its expert's range from an LDS cursor, so the order within an expert is
// arbitrary (see "Paths").
template <int Threads, bool Mixed>
__device__ __forceinline__ void group_items(const Params& p, int n, const float* scales,
                                            bool gather) {
    __shared__ int s_count[kExperts];
    __shared__ int s_base[kExperts];
    __shared__ int s_item_base[kExperts];
    __shared__ int s_down_base[Mixed ? kExperts : 1];
    __shared__ int s_cursor[kExperts];
    __shared__ int s_order[kRoutes * kW8CallTokens]; // order, for the gather of item cap <= 8

    const int tid     = static_cast<int>(threadIdx.x);
    const int entries = kRoutes * n;
    for (int e = tid; e < kExperts; e += Threads) {
        s_count[e]  = 0;
        s_cursor[e] = 0;
    }
    __syncthreads();
    for (int e = tid; e < entries; e += Threads) {
        const std::int32_t expert = p.experts[e];
        if (entry_active(expert, p.width)) { atomicAdd(&s_count[expert], 1); }
    }
    if constexpr (!Mixed) {
        for (int t = tid; t < n; t += Threads) {
            std::uint32_t active = 0;
#pragma unroll
            for (int j = 0; j < kRoutes; ++j) {
                active += entry_active(p.experts[kRoutes * t + j], p.width) ? 1U : 0U;
            }
            p.active[t] = active;
        }
    }
    __syncthreads();
    if (tid < kWave) {
        constexpr int kPerLane = kExperts / kWave;
        static_assert(kExperts % kWave == 0);
        // One packed item total per codec takes one wave scan per projection.
        using Counts = iq::PackedCodecCounts<kIqExpertCodecCount>;
        using Packed = typename Counts::Word;
        static_assert(kMostItems < (1 << Counts::kBits));
        int entries_sum = 0;
        int items_sum   = 0;
        Packed gate_sum = 0, down_sum = 0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int expert = kPerLane * tid + i;
            const int count  = s_count[expert];
            const int items  = (count + p.item_tokens - 1) / p.item_tokens;
            entries_sum += count;
            if constexpr (Mixed) {
                const int pair = expert < p.width ? p.row_codecs[expert] : 0;
                gate_sum += Counts::field(items, iq::tag_codec(pair, 0));
                down_sum += Counts::field(items, iq::tag_codec(pair, 1));
            } else {
                items_sum += items;
            }
        }
        // Inclusive wave scans of both sums, then the lane's exclusive bases.
        int entries_scan = entries_sum;
        int items_scan   = items_sum;
        Packed gate_scan = gate_sum, down_scan = down_sum;
#pragma unroll
        for (int offset = 1; offset < kWave; offset *= 2) {
            const int e_up = __shfl_up(entries_scan, offset, kWave);
            if constexpr (Mixed) {
                const auto gate_up = __shfl_up(gate_scan, offset, kWave);
                const auto down_up = __shfl_up(down_scan, offset, kWave);
                if (tid >= offset) {
                    gate_scan += gate_up;
                    down_scan += down_up;
                }
            } else {
                const int i_up = __shfl_up(items_scan, offset, kWave);
                if (tid >= offset) { items_scan += i_up; }
            }
            if (tid >= offset) { entries_scan += e_up; }
        }
        int entry_base     = entries_scan - entries_sum;
        int item_base      = items_scan - items_sum;
        Packed gate_prefix = gate_scan - gate_sum, down_prefix = down_scan - down_sum;
        Packed gate_total = 0, down_total = 0;
        if constexpr (Mixed) {
            gate_total = __shfl(gate_scan, kWave - 1, kWave);
            down_total = __shfl(down_scan, kWave - 1, kWave);
        }
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int expert = kPerLane * tid + i;
            const int count  = s_count[expert];
            s_base[expert]   = entry_base;
            const int items  = (count + p.item_tokens - 1) / p.item_tokens;
            entry_base += count;
            if constexpr (Mixed) {
                const int pair = expert < p.width ? p.row_codecs[expert] : 0;
                const int gate = iq::tag_codec(pair, 0), down = iq::tag_codec(pair, 1);
                s_item_base[expert] =
                    Counts::before(gate_total, gate) + Counts::count(gate_prefix, gate);
                s_down_base[expert] =
                    Counts::before(down_total, down) + Counts::count(down_prefix, down);
                gate_prefix += Counts::field(items, gate);
                down_prefix += Counts::field(items, down);
            } else {
                s_item_base[expert] = item_base;
                item_base += items;
            }
        }
        if constexpr (Mixed) {
            if (tid < kIqBuckets) {
                p.control[tid] = static_cast<std::uint32_t>(Counts::count(gate_total, tid));
                p.control[tid + kIqBuckets] =
                    static_cast<std::uint32_t>(Counts::count(down_total, tid));
                p.control[tid + kMixedCounts] =
                    static_cast<std::uint32_t>(Counts::before(gate_total, tid));
                p.control[tid + kMixedCounts + kIqBuckets] =
                    static_cast<std::uint32_t>(Counts::before(down_total, tid));
            }
        } else if (tid == kWave - 1) {
            p.control[0] = static_cast<std::uint32_t>(items_scan);
        }
    }
    __syncthreads();
    for (int expert = tid; expert < kExperts; expert += Threads) {
        // ceil(c / cap) items of floor or ceil(c / items) columns, the larger ones first.
        const int count = s_count[expert];
        const int items = (count + p.item_tokens - 1) / p.item_tokens;
        if (items == 0) { continue; }
        int first         = s_base[expert];
        const auto record = p.records[expert];
        auto down_plane   = record;
        if constexpr (Mixed) {
            constexpr auto chunks = iq::kCodecChunks<kIqExpertCodecCount>;
            down_plane += std::uint64_t{kIqGateUpTiles} * kIqGateUpKb *
                          chunks.bytes[iq::tag_codec(p.row_codecs[expert], 0)];
        }
        for (int k = 0; k < items; ++k) {
            const int size                   = count / items + (k < count % items ? 1 : 0);
            p.items[s_item_base[expert] + k] = Item{record, first, size};
            if constexpr (Mixed) {
                p.down_items[s_down_base[expert] + k] = Item{down_plane, first, size};
            }
            first += size;
        }
    }
    for (int e = tid; e < entries; e += Threads) {
        const std::int32_t expert = p.experts[e];
        if (entry_active(expert, p.width)) {
            const int position = s_base[expert] + atomicAdd(&s_cursor[expert], 1);
            p.order[position]  = e;
            if (gather) { s_order[position] = e; }
        }
    }
    if (!gather) { return; }
    // Calls of item cap <= 8 (at most 6 kW8CallTokens active entries): x's scale rows by sorted
    // position, so a Simt or W8 item reads its columns' scales from one base (ColumnScales).
    __syncthreads();
    constexpr int kQuads = kHiddenGroups / 4;
    const int active     = s_base[kExperts - 1] + s_count[kExperts - 1];
    for (int i = tid; i < active * kQuads; i += Threads) {
        const int position = i / kQuads;
        const int quad     = i % kQuads;
        const auto token   = static_cast<std::size_t>(s_order[position] / kRoutes);
        reinterpret_cast<float4*>(p.x_gathered)[i] =
            reinterpret_cast<const float4*>(scales + token * kHiddenGroups)[quad];
    }
}

template <bool Mixed>
__global__ void __launch_bounds__(kGroupThreads) group_kernel(const Params p) {
    group_items<kGroupThreads, Mixed>(p, call_tokens(p), p.x_scales, p.item_tokens <= kW8MaxTokens);
}

constexpr auto kIqScaleBytes = kHiddenGroups * sizeof(float);
static_assert(kExpertActivationBytes == kHidden && kExpertMailboxDmaTokens - 1 <= kW8CallTokens);
// Five mixed group arrays, the gather order, and the packed scale rows in dynamic LDS must
// fit one gfx1201 workgroup, including in the fused compact import at 320 experts.
static_assert(sizeof(int) * (5 * kExperts + kRoutes * kW8CallTokens) +
                  (kExpertMailboxDmaTokens - 1) * kIqScaleBytes <=
              64 * 1024);

// Below the request-DMA threshold, CTA 0 imports the route planes and stages the compact scale
// rows in aligned dynamic LDS. Its workgroup barrier orders the route and scale writes before
// grouping reads them. The remaining CTAs copy up to four code rows each: in Split48 their
// leaders acquire the request independently; in Mapped they acquire CTA 0's tagged VRAM handoff.
// Grouping does not depend on their copies. Stream order joins the grid before gate/up. Skip and
// failure reset the item count without reading any mapped payload.
template <ExpertImportRoute Route, bool Mixed>
__global__ void __launch_bounds__(mailbox_hip::kImportThreads)
    import_group_kernel(ExpertMailboxView view, std::uint32_t layer, IqHelperDecodeStaging staging,
                        std::uint64_t deadline_ticks, const Params p) {
    extern __shared__ float4 scale_rows[];
    constexpr auto kThreads = mailbox_hip::kImportThreads;
    const auto n =
        mailbox_hip::import_count<Route>(view, layer, staging.count, staging.publication,
                                         static_cast<std::uint32_t>(p.max_tokens), deadline_ticks);
    if (blockIdx.x != 0) {
        constexpr auto kTokens = mailbox_hip::kImportTokens;
        const auto first       = (blockIdx.x - 1) * kTokens;
        if (first < n) {
            mailbox_hip::import_codes(view.slots[layer],
                                      reinterpret_cast<std::byte*>(staging.codes), first,
                                      min(n - first, kTokens));
        }
        return;
    }
    if (n == 0) {
        if (threadIdx.x < (Mixed ? kMixedControl : 1)) { p.control[threadIdx.x] = 0; }
        return;
    }
    const auto& slot = view.slots[layer];
    mailbox_hip::copy_route_planes(staging.ids, staging.weights, slot.ids, slot.weights, n,
                                   kRoutes * 4);
    // Issue a single batch of mapped loads per wave, without fetching the tail unit repeatedly
    // at narrow widths. All threads in the workgroup select the same batch size.
    constexpr auto kBatchBytes = kThreads * 16;
    static_assert(8 * std::size_t{kBatchBytes} >= (kExpertMailboxDmaTokens - 1) * kIqScaleBytes);
    const auto scale_bytes   = n * static_cast<std::uint32_t>(kIqScaleBytes);
    const auto* const source = expert_slot_scales(slot.activations, view.capacity);
    if (scale_bytes <= kBatchBytes) {
        mailbox_hip::copy_rows<kThreads, 1>(scale_rows, source, scale_bytes);
    } else if (scale_bytes <= 2 * kBatchBytes) {
        mailbox_hip::copy_rows<kThreads, 2>(scale_rows, source, scale_bytes);
    } else if (scale_bytes <= 4 * kBatchBytes) {
        mailbox_hip::copy_rows<kThreads, 4>(scale_rows, source, scale_bytes);
    } else {
        mailbox_hip::copy_rows<kThreads, 8>(scale_rows, source, scale_bytes);
    }
    __syncthreads();
    group_items<kThreads, Mixed>(p, static_cast<int>(n), reinterpret_cast<const float*>(scale_rows),
                                 true);
}

// --- gate|up
// --------------------------------------------------------------------------------------

// The Wb entry and range partials of a kernel with item cap Cap, or placeholders where Wb is not
// compiled.
template <class Sh, int Cap>
using WbEntryFor = std::conditional_t<(Cap > kW8MaxTokens), WbEntry<Sh>, std::uint8_t[16]>;
template <class Sh, int Cap>
using WbPartialFor =
    std::conditional_t<(Cap > kW8MaxTokens),
                       float[Sh::kKSplit - 1][Sh::kTiles][kTileRows][Sh::kPassTokens],
                       std::uint8_t[16]>;

template <class C, int Cap>
struct GateUpLds {
    using Sh                = GateUpShape;
    static constexpr int kX = Cap < kW8MaxTokens ? Cap : kW8MaxTokens; // Simt and W8 rows
    DecodeTables<C, (Cap > 1)> tables;
    int row_index[Cap > kW8MaxTokens ? Cap : 1]; // Wb: the column's token (activation row)
    float amax[Sh::kTiles][Cap];

    // The item's inputs during its K loop, then the K-split partial sums in the same bytes (the
    // workgroup synchronizes between).
    union {
        alignas(16) std::uint8_t x[kX][Sh::kK + 16];
        float partial[Sh::kKSplit - 1][Sh::kTiles][kTileRows][kX];
        WbEntryFor<Sh, Cap> entry;
        WbPartialFor<Sh, Cap> wb_partial;
    } u;
};

// The gate|up epilogue of one holder wave of tile `tile`: lane (c, kh) holds total[v], v < V,
// the full sum of tile row c for column col0 + v (valid when below `tokens`, and `holder`), whose
// sorted position is first + col0 + v. Lanes c < 8 hold gate rows and c >= 8 the matching up
// rows. Writes h's A8 codes and the group scales. Every wave of the workgroup calls it (it
// contains a barrier).
template <int V, class C, int Cap>
__device__ __forceinline__ void
gate_up_epilogue(GateUpLds<C, Cap>& lds, const Params& p, bool holder, int tile, int col0,
                 int first, int tokens, int row_block, const float (&total)[8]) {
    using Sh       = GateUpShape;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c    = lane & 15;
    float h[V];
#pragma unroll
    for (int v = 0; v < V; ++v) {
        const float up = __shfl_xor(total[v], 8, kWave);
        h[v]           = clamped_swiglu(total[v], up);
        float amax     = c < 8 ? fabsf(h[v]) : 0.0F;
        amax           = fmaxf(amax, __shfl_xor(amax, 1, kWave));
        amax           = fmaxf(amax, __shfl_xor(amax, 2, kWave));
        amax           = fmaxf(amax, __shfl_xor(amax, 4, kWave));
        const int col  = col0 + v;
        if (holder && c == 0 && col < tokens) { lds.amax[tile][col] = amax; }
    }
    lds_barrier();
    if (holder && c < 8) {
        const int group = tile / 4;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int col = col0 + v;
            if (col < tokens) {
                float amax = lds.amax[4 * group][col];
#pragma unroll
                for (int i = 1; i < 4; ++i) { amax = fmaxf(amax, lds.amax[4 * group + i][col]); }
                const float scale   = a8_scale(amax);
                const auto position = static_cast<std::size_t>(first + col);
                const int inter_row = Sh::kTiles * 8 * row_block + 8 * tile + c;
                p.gated[position * kInter + inter_row] =
                    static_cast<std::int8_t>(a8_code(h[v], scale));
                if (c == 0 && tile % 4 == 0) {
                    p.gated_scales[position * kInterGroups + inter_row / kSubK] = scale;
                }
            }
        }
    }
}

// Simt or W8 over one gate|up item of `tokens` columns (at most the width T) at sorted positions
// [first, first + tokens). Columns tokens .. T - 1 compute on column 0's activation row (and the
// scales of the following positions or of column 0's token) and are not stored; a column's
// arithmetic is the same at every width. The wave's first record chunk is loaded before the
// column lookup and the activation staging, so its latency overlaps them; the table store of a
// workgroup's first item and one LDS barrier follow.
template <IqExpertCodec CodecId, int Cap, int T, Path P>
__device__ __forceinline__ void
gate_up_item_ksplit(GateUpLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first,
                    int tokens, GlobalBytes plane,
                    const TableStage<Codec<CodecId>, GateUpShape::kThreads, (Cap > 1)>& tables,
                    bool store_tables) {
    using Sh                 = GateUpShape;
    using Col                = Column<CodecId>;
    using C                  = Codec<CodecId>;
    const int tid            = static_cast<int>(threadIdx.x);
    const int wave           = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane           = tid & 31;
    const int local          = wave % Sh::kTiles;
    const int ks             = wave / Sh::kTiles;
    const int tile           = row_block * Sh::kTiles + local;
    const int kb0            = Sh::kb_begin(ks);
    const int kb1            = Sh::kb_begin(ks + 1);
    const GlobalBytes chunks = plane + (static_cast<std::size_t>(tile) * Sh::kKb + kb0) * C::kBytes;
    const typename Col::Raw raw = Col::load(DeviceLoader{chunks}, (lane & 15) & 7, lane >> 4);

    // Recover each column's token with a scalar load from the grouped entry order.
    int token[T];
#pragma unroll
    for (int n = 0; n < T; ++n) {
        token[n] = n < tokens ? constant(p.order)[first + n] / kRoutes : token[0];
    }
    const auto xs = [&] {
        if constexpr (Cap <= kW8MaxTokens) {
            return ColumnScales<kHiddenGroups>{constant(p.x_gathered) +
                                               static_cast<std::size_t>(first) * kHiddenGroups};
        } else {
            TokenScales<T> scales{};
#pragma unroll
            for (int n = 0; n < T; ++n) {
                scales.row[n] =
                    constant(p.x_scales) + static_cast<std::size_t>(token[n]) * kHiddenGroups;
            }
            return scales;
        }
    }();
    RowStage<C, Sh::kK, T, Sh::kThreads> stage;
    stage.load(p.x_codes, tokens, [&](int n) {
        int row = token[0];
#pragma unroll
        for (int m = 1; m < T; ++m) { row = n == m ? token[m] : row; }
        return row;
    });
    if (store_tables) { tables.store(lds.tables); }
    stage.store(&lds.u.x[0][0], tokens);
    lds_barrier();

    float acc[T];
    wave_range<CodecId, Sh::kK, T, P, (Cap > 1)>(raw, chunks, kb0, kb1 - kb0, &lds.u.x[0][0],
                                                 tokens, xs, lds.tables, lane, acc);
    lds_barrier(); // the last activation read precedes the first (aliased) partial write
    const int c  = lane & 15;
    const int kh = lane >> 4;
    if (ks > 0 && kh == 0) {
#pragma unroll
        for (int v = 0; v < T; ++v) { lds.u.partial[ks - 1][local][c][v] = acc[v]; }
    }
    lds_barrier();
    float total[8] = {};
    if (ks == 0) {
#pragma unroll
        for (int v = 0; v < T; ++v) {
            total[v] = acc[v];
#pragma unroll
            for (int s = 1; s < Sh::kKSplit; ++s) { total[v] += lds.u.partial[s - 1][local][c][v]; }
        }
    }
    // Column v of lane (c, kh) is col0 + v = 8 kh + v: lanes 16..31 name columns >= 8 >= T.
    gate_up_epilogue<T>(lds, p, ks == 0, local, 8 * kh, first, tokens, row_block, total);
}

// Wb over one gate|up item of 9..64 columns, in passes of 32: wave (tile w % 8, range w / 8) as
// in W8, each chunk decoded once per pass for its blocks of 16 columns. A second pass rereads the
// workgroup's 8 x 20 chunks (185 KiB at most) from the L2.
template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void
gate_up_item_blocks(GateUpLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first,
                    int tokens, GlobalBytes plane,
                    const TableStage<Codec<CodecId>, GateUpShape::kThreads, (Cap > 1)>& tables,
                    bool store_tables) {
    using Sh        = GateUpShape;
    using C         = Codec<CodecId>;
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane  = tid & 31;
    const int local = wave % Sh::kTiles;
    const int ks    = wave / Sh::kTiles;
    const int tile  = row_block * Sh::kTiles + local;
    const GlobalBytes chunks =
        plane + (static_cast<std::size_t>(tile) * Sh::kKb + Sh::kb_begin(ks)) * C::kBytes;

    if (tid < tokens) { lds.row_index[tid] = p.order[first + tid] / kRoutes; }
    if (store_tables) { tables.store(lds.tables); }
    lds_barrier();
    const int kh = lane >> 4;
    for (int pass = 0; pass < tokens; pass += Sh::kPassTokens) {
        const int columns = min(Sh::kPassTokens, tokens - pass);
        const int nb      = (columns + kBlockTokens - 1) / kBlockTokens;
        float acc[Sh::kPassBlocks][8];
        wave_blocks<CodecId, Sh>(
            chunks, ks, columns, lds.u.entry, p.x_codes, p.x_scales,
            [&](int col) { return lds.row_index[pass + col]; }, lds.tables, lane, acc);
        float total[Sh::kPassBlocks][8];
        wb_ranges<Sh>(acc, nb, local, ks, lane, lds.u.wb_partial, total);
#pragma unroll
        for (int b = 0; b < Sh::kPassBlocks; ++b) {
            if (b < nb) {
                gate_up_epilogue<8>(lds, p, ks == 0, local, pass + kBlockTokens * b + 8 * kh, first,
                                    tokens, row_block, total[b]);
            }
        }
        lds_barrier(); // the partial reads precede the next pass's entry stores
    }
}

// W8 uses one instantiation at min(Cap, 8), so narrower items compute unused columns.
// A single width limits code and register pressure but does not eliminate scalar spills:
// on gfx1201 the cap-8 kernel spills SGPRs into VGPR lanes without using private scratch.
template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void
gate_up_w8(GateUpLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first,
           int tokens, GlobalBytes plane,
           const TableStage<Codec<CodecId>, GateUpShape::kThreads, (Cap > 1)>& tables,
           bool store_tables) {
    constexpr int kWidest = Cap < kW8MaxTokens ? Cap : kW8MaxTokens;
    gate_up_item_ksplit<CodecId, Cap, kWidest, Path::W8>(lds, p, row_block, first, tokens, plane,
                                                         tables, store_tables);
}

// The waves per SIMD that a workgroup's LDS allows: a WGP's 128 KiB of LDS holds
// floor(131072 / lds_bytes) workgroups, whose waves spread over its four SIMDs.
constexpr int lds_waves(std::size_t lds_bytes, int group_waves) {
    return std::min(16, static_cast<int>(131072 / lds_bytes) * group_waves / 4);
}

template <IqExpertCodec CodecId, int Cap>
inline constexpr int kGateUpWaves =
    std::min(gate_up_waves(CodecId, Cap),
             lds_waves(sizeof(GateUpLds<Codec<CodecId>, Cap>), GateUpShape::kWaves));

template <IqExpertCodec CodecId, int Cap, bool Mixed>
__global__ void __launch_bounds__(GateUpShape::kThreads)
    __attribute__((amdgpu_waves_per_eu(kGateUpWaves<CodecId, Cap>, kGateUpWaves<CodecId, Cap>)))
    gate_up_kernel(const Params p) {
    using C = Codec<CodecId>;
    __shared__ GateUpLds<C, Cap> lds;

    const int row_block = static_cast<int>(blockIdx.x);
    const auto* list    = constant(p.items);
    // Legacy issues independent table and item loads together. Mixed rejects the empty
    // tail before loading either, and uses only its part of the compact projection list.
    TableStage<C, GateUpShape::kThreads, (Cap > 1)> tables;
    int items;
    Item next;
    if constexpr (Mixed) {
        items = static_cast<int>(*constant(p.control + p.bucket));
        if (blockIdx.y >= static_cast<unsigned>(items)) { return; }
        list += *constant(p.control + kMixedCounts + p.bucket);
        next = load_item(list + blockIdx.y);
        tables.load();
    } else {
        tables.load();
        next  = load_item(list + blockIdx.y);
        items = static_cast<int>(*constant(p.control));
    }
    bool pending = true;
    for (int i = static_cast<int>(blockIdx.y); i < items; i += static_cast<int>(gridDim.y)) {
        const Item item = next;
        if (i + static_cast<int>(gridDim.y) < items) {
            next = load_item(list + i + static_cast<int>(gridDim.y));
        }
        const int first  = item.first;
        const int tokens = item.tokens;
        const GlobalBytes plane =
            global_bytes(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(item.record)));
        // Grouping caps item sizes at Cap, which bounds the compiled projection paths.
        if (tokens == 1) {
            gate_up_item_ksplit<CodecId, Cap, 1, Path::Simt>(lds, p, row_block, first, 1, plane,
                                                             tables, pending);
        } else if constexpr (Cap > 1) {
            if (tokens <= kW8MaxTokens) {
                gate_up_w8<CodecId, Cap>(lds, p, row_block, first, tokens, plane, tables, pending);
            } else if constexpr (Cap > kW8MaxTokens) {
                gate_up_item_blocks<CodecId, Cap>(lds, p, row_block, first, tokens, plane, tables,
                                                  pending);
            }
        }
        pending = false;
        lds_barrier(); // the item's LDS reads precede the next item's writes
    }
}

// --- down
// -----------------------------------------------------------------------------------------

template <class C, int Cap>
struct DownLds {
    using Sh                = DownShape;
    static constexpr int kX = Cap < kW8MaxTokens ? Cap : kW8MaxTokens;
    DecodeTables<C, (Cap > 1)> tables;
    int entry[Cap]; // the column's route entry e = 6 t + j
    int merge[Cap]; // nonzero: this workgroup merges the column's token
    int last;

    union {
        alignas(16) std::uint8_t x[kX][Sh::kK + 16];
        float partial[Sh::kKSplit - 1][Sh::kTiles][kTileRows][kX];
        WbEntryFor<Sh, Cap> entry;
        WbPartialFor<Sh, Cap> wb_partial;
    } u;
};

__device__ __forceinline__ std::uint32_t atomic_add_agent(std::uint32_t* p, int order) {
    return __hip_atomic_fetch_add(p, 1U, order, __HIP_MEMORY_SCOPE_AGENT);
}

// Contribution store of one holder wave of local tile `local`: lane (c, kh) holds total[v], v < V,
// the full down sum of tile row c for column col0 + v (valid below `tokens` and when `holder`).
template <int V, class C, int Cap>
__device__ __forceinline__ void down_store(const DownLds<C, Cap>& lds, const Params& p, bool holder,
                                           int local, int col0, int tokens, int row_block,
                                           const float (&total)[8]) {
    using Sh       = DownShape;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c    = lane & 15;
    if (!holder) { return; }
#pragma unroll
    for (int v = 0; v < V; ++v) {
        const int col = col0 + v;
        if (col < tokens) {
            const auto e  = static_cast<std::size_t>(lds.entry[col]);
            const int row = Sh::kTiles * kTileRows * row_block + kTileRows * local + c;
            p.contributions[e * kHidden + row] = total[v] * p.weights[e];
        }
    }
}

// One thread sums four consecutive rows of a compact token in original route slot order.
__device__ __forceinline__ void merge_rows(const Params& p, int token, int row) {
    float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int j = 0; j < kRoutes; ++j) {
        const std::size_t e = static_cast<std::size_t>(kRoutes) * token + j;
        if (entry_active(p.experts[e], p.width)) {
            const float4 v = *reinterpret_cast<const float4*>(p.contributions + e * kHidden + row);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }
    const std::uint32_t lo =
        bf16_round(sum.x) | (static_cast<std::uint32_t>(bf16_round(sum.y)) << 16);
    const std::uint32_t hi =
        bf16_round(sum.z) | (static_cast<std::uint32_t>(bf16_round(sum.w)) << 16);
    *reinterpret_cast<uint2*>(p.y + static_cast<std::size_t>(token) * kHidden + row) =
        make_uint2(lo, hi);
}

// Merge of the item's columns for this row block (64 output rows): every thread fences its
// contribution stores (release, agent scope), the workgroup synchronizes, and thread n counts
// column n on its token's merge counter (acq_rel). The arrival that completes the token's active
// entries (on any workgroup of the row block) merges: after the workgroup synchronizes, every
// thread fences (acquire, agent scope), so the other workgroups' contributions are visible, and
// sums them per output element in slot order. The counter returns to zero for the next call.
//
// Correctness of the fence-barrier-RMW publication relies on the gfx12 lowering: the agent-scope
// release fence makes each wave wait for its own stores (s_wait_storecnt 0) before the barrier, so
// the RMW follows every wave's stores, and the acquire fence lowers to global_inv, so no merging
// wave reads a stale cache line (checked in this kernel's gfx1201 ISA, ROCm core-10.0, AMD clang
// 23: s_wait_storecnt 0 before the barrier, global_inv scope:SCOPE_DEV after the RMW and after the
// second barrier; a toolchain that weakens either breaks the publication).
template <class C, int Cap>
__device__ __forceinline__ void down_merge(DownLds<C, Cap>& lds, const Params& p, int tokens,
                                           int row_block) {
    using Sh             = DownShape;
    constexpr int kRows  = Sh::kTiles * kTileRows; // 64
    constexpr int kQuads = kRows / 4;
    const int tid        = static_cast<int>(threadIdx.x);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid < tokens) {
        const int token = lds.entry[tid] / kRoutes;
        std::uint32_t* counter =
            p.merge + static_cast<std::size_t>(token) * kDownRowBlocks + row_block;
        const std::uint32_t arrived = atomic_add_agent(counter, __ATOMIC_ACQ_REL) + 1U;
        const bool completes        = arrived == p.active[token];
        lds.merge[tid]              = completes ? 1 : 0;
        if (completes) {
            __hip_atomic_store(counter, 0U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    for (int i = tid; i < tokens * kQuads; i += Sh::kThreads) {
        const int col = i / kQuads;
        if (lds.merge[col] == 0) { continue; }
        const int token = lds.entry[col] / kRoutes;
        const int row   = kRows * row_block + 4 * (i % kQuads);
        merge_rows(p, token, row);
    }
}

// The down plane of an item's record.
__device__ __forceinline__ GlobalBytes down_plane(const Item& item, std::int64_t down_offset) {
    return global_bytes(reinterpret_cast<const void*>(
        static_cast<std::uintptr_t>(item.record + static_cast<std::uint64_t>(down_offset))));
}

// The byte offset in a down plane of the calling wave's first chunk: wave w of row block
// `row_block` computes tile row_block DownShape::kTiles + w % kTiles over K range w / kTiles.
template <IqExpertCodec CodecId>
__device__ __forceinline__ std::size_t wave_chunk_offset(int row_block) {
    using Sh       = DownShape;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int tile = row_block * Sh::kTiles + wave % Sh::kTiles;
    return (static_cast<std::size_t>(tile) * Sh::kKb + Sh::kb_begin(wave / Sh::kTiles)) *
           Codec<CodecId>::kBytes;
}

// The cache line the follow touch (down_item_ksplit) steps by: the R9700's L2 line.
constexpr int kL2LineBytes = 128;

// Simt or W8 over one down item of `tokens` columns (at most the width T, as for gate|up) at sorted
// positions [first, first + tokens) (also their activation rows), with the record load first.
//
// `follow` (wave-uniform, may be null) is the wave's first chunk of the workgroup's next item.
// Down's K = 2,304 gives each wave three super-blocks, so the K loop's one-chunk lookahead leaves
// an item's first-chunk DRAM latency exposed at its start; gate|up's ten super-blocks per wave
// amortize it. Each item therefore touches every L2 line of `follow` (one 4-byte load per lane,
// lane L at byte 128 L, the last at the chunk's last word) next to its own first-chunk load, so
// the two DRAM fetches overlap and the next item's first-chunk loads hit the L2. The touch costs
// one register until the staging, whose wait for the activation rows (loaded after it; loads
// return in order) covers it. Holding the next chunk itself in registers instead spills the
// cap-6..8 IQ2 kernels at their 12-wave targets. Bytes used, K ranges and every sum are unchanged.
template <IqExpertCodec CodecId, int Cap, int T, Path P>
__device__ __forceinline__ void
down_item_ksplit(DownLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first,
                 int tokens, GlobalBytes plane, GlobalBytes follow,
                 const TableStage<Codec<CodecId>, DownShape::kThreads, (Cap > 1)>& tables,
                 bool store_tables) {
    using Sh                    = DownShape;
    using Col                   = Column<CodecId>;
    using C                     = Codec<CodecId>;
    const int tid               = static_cast<int>(threadIdx.x);
    const int wave              = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane              = tid & 31;
    const int local             = wave % Sh::kTiles;
    const int ks                = wave / Sh::kTiles;
    const int kb0               = Sh::kb_begin(ks);
    const int kb1               = Sh::kb_begin(ks + 1);
    const GlobalBytes chunks    = plane + wave_chunk_offset<CodecId>(row_block);
    const typename Col::Raw raw = Col::load(DeviceLoader{chunks}, (lane & 15) & 7, lane >> 4);
    std::uint32_t touched       = 0;
    if (follow != nullptr && kL2LineBytes * lane < C::kBytes + kL2LineBytes - 1) {
        touched = DeviceLoader{follow}.word(min(kL2LineBytes * lane, C::kBytes - 4));
    }

    RowStage<C, Sh::kK, T, Sh::kThreads> stage;
    stage.load(p.gated, tokens, [first](int n) { return first + n; });
    const ColumnScales<kInterGroups> xs{constant(p.gated_scales) +
                                        static_cast<std::size_t>(first) * kInterGroups};
    if (tid < tokens) { lds.entry[tid] = p.order[first + tid]; }
    if (store_tables) { tables.store(lds.tables); }
    stage.store(&lds.u.x[0][0], tokens);
    // NOLINTNEXTLINE(portability-no-assembler): keeps the touch load, whose value is unused
    asm volatile("" ::"v"(touched));
    lds_barrier();

    float acc[T];
    wave_range<CodecId, Sh::kK, T, P, (Cap > 1)>(raw, chunks, kb0, kb1 - kb0, &lds.u.x[0][0],
                                                 tokens, xs, lds.tables, lane, acc);
    lds_barrier();
    const int c  = lane & 15;
    const int kh = lane >> 4;
    if (ks > 0 && kh == 0) {
#pragma unroll
        for (int v = 0; v < T; ++v) { lds.u.partial[ks - 1][local][c][v] = acc[v]; }
    }
    lds_barrier();
    float total[8] = {};
    if (ks == 0) {
#pragma unroll
        for (int v = 0; v < T; ++v) {
            total[v] = acc[v];
#pragma unroll
            for (int s = 1; s < Sh::kKSplit; ++s) { total[v] += lds.u.partial[s - 1][local][c][v]; }
        }
    }
    down_store<T>(lds, p, ks == 0, local, 8 * kh, tokens, row_block, total);
}

// Wb over one down item of 9..64 columns, in passes of 32: wave (tile w % 4, range w / 4) as in
// W8. Each pass rereads the workgroup's 4 x 9 chunks (42 KiB at most), which the previous pass
// left in the caches.
template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void
down_item_blocks(DownLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first,
                 int tokens, GlobalBytes plane,
                 const TableStage<Codec<CodecId>, DownShape::kThreads, (Cap > 1)>& tables,
                 bool store_tables) {
    using Sh                 = DownShape;
    const int tid            = static_cast<int>(threadIdx.x);
    const int wave           = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane           = tid & 31;
    const int local          = wave % Sh::kTiles;
    const int ks             = wave / Sh::kTiles;
    const GlobalBytes chunks = plane + wave_chunk_offset<CodecId>(row_block);

    if (tid < tokens) { lds.entry[tid] = p.order[first + tid]; }
    if (store_tables) { tables.store(lds.tables); }
    lds_barrier();
    const int kh = lane >> 4;
    for (int pass = 0; pass < tokens; pass += Sh::kPassTokens) {
        const int columns = min(Sh::kPassTokens, tokens - pass);
        const int nb      = (columns + kBlockTokens - 1) / kBlockTokens;
        float acc[Sh::kPassBlocks][8];
        wave_blocks<CodecId, Sh>(
            chunks, ks, columns, lds.u.entry, p.gated, p.gated_scales,
            [&](int col) { return first + pass + col; }, lds.tables, lane, acc);
        float total[Sh::kPassBlocks][8];
        wb_ranges<Sh>(acc, nb, local, ks, lane, lds.u.wb_partial, total);
#pragma unroll
        for (int b = 0; b < Sh::kPassBlocks; ++b) {
            if (b < nb) {
                down_store<8>(lds, p, ks == 0, local, pass + kBlockTokens * b + 8 * kh, tokens,
                              row_block, total[b]);
            }
        }
        lds_barrier(); // the partial reads precede the next pass's entry stores
    }
}

// W8 over a down item, as gate_up_w8.
template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void
down_w8(DownLds<Codec<CodecId>, Cap>& lds, const Params& p, int row_block, int first, int tokens,
        GlobalBytes plane, GlobalBytes follow,
        const TableStage<Codec<CodecId>, DownShape::kThreads, (Cap > 1)>& tables,
        bool store_tables) {
    constexpr int kWidest = Cap < kW8MaxTokens ? Cap : kW8MaxTokens;
    down_item_ksplit<CodecId, Cap, kWidest, Path::W8>(lds, p, row_block, first, tokens, plane,
                                                      follow, tables, store_tables);
}

template <IqExpertCodec CodecId, int Cap>
inline constexpr int kDownWaves = std::min(
    down_waves(CodecId, Cap), lds_waves(sizeof(DownLds<Codec<CodecId>, Cap>), DownShape::kWaves));

template <IqExpertCodec CodecId, int Cap, bool Mixed>
__global__ void __launch_bounds__(DownShape::kThreads)
    __attribute__((amdgpu_waves_per_eu(kDownWaves<CodecId, Cap>, kDownWaves<CodecId, Cap>)))
    down_kernel(const Params p) {
    using C = Codec<CodecId>;
    __shared__ DownLds<C, Cap> lds;

    const int tid       = static_cast<int>(threadIdx.x);
    const int row_block = static_cast<int>(blockIdx.x);
    auto* list          = constant(Mixed ? p.down_items : p.items);
    TableStage<C, DownShape::kThreads, (Cap > 1)> tables;
    const int slots = static_cast<int>(gridDim.y);
    int items;
    Item next;
    if constexpr (Mixed) {
        items = static_cast<int>(*constant(p.control + p.bucket));
        if (blockIdx.y >= static_cast<unsigned>(items)) { return; }
        list += *constant(p.control + kMixedCounts + p.bucket);
        next = load_item(list + blockIdx.y);
        tables.load();
    } else {
        tables.load();
        next  = load_item(list + blockIdx.y);
        items = static_cast<int>(*constant(p.control));
    }
    // The slot's item after `next`, loaded an item ahead so that the touch of `next`'s first chunk
    // (down_item_ksplit) does not wait for its descriptor.
    Item after{};
    if (static_cast<int>(blockIdx.y) + slots < items) {
        after = load_item(list + blockIdx.y + slots);
    }
    // Down items of the mixed schedule address their down plane directly.
    const std::int64_t down_offset = Mixed ? 0 : p.down_offset;
    bool pending                   = true;
    for (int i = static_cast<int>(blockIdx.y); i < items; i += slots) {
        const Item item = next;
        const bool more = i + slots < items;
        next            = after;
        if (i + 2 * slots < items) { after = load_item(list + i + 2 * slots); }
        const int first         = item.first;
        const int tokens        = item.tokens;
        const GlobalBytes plane = down_plane(item, down_offset);
        // The wave's first chunk of the slot's next item (down_item_ksplit touches it).
        const GlobalBytes follow =
            more ? down_plane(next, down_offset) + wave_chunk_offset<CodecId>(row_block) : nullptr;
        // Grouping caps item sizes at Cap, which bounds the compiled projection paths.
        if (tokens == 1) {
            down_item_ksplit<CodecId, Cap, 1, Path::Simt>(lds, p, row_block, first, 1, plane,
                                                          follow, tables, pending);
        } else if constexpr (Cap > 1) {
            if (tokens <= kW8MaxTokens) {
                down_w8<CodecId, Cap>(lds, p, row_block, first, tokens, plane, follow, tables,
                                      pending);
            } else if constexpr (Cap > kW8MaxTokens) {
                down_item_blocks<CodecId, Cap>(lds, p, row_block, first, tokens, plane, tables,
                                               pending);
            }
        }
        pending = false;
        if constexpr (!Mixed) { down_merge(lds, p, tokens, row_block); }
        lds_barrier(); // the item's LDS reads precede the next item's writes
    }

    if constexpr (!Mixed) {
        // Zero rows of tokens without an active entry: token t by slot t mod S.
        constexpr int kRows = DownShape::kTiles * kTileRows;
        const int n         = call_tokens(p);
        for (int t = static_cast<int>(blockIdx.y); t < n; t += static_cast<int>(gridDim.y)) {
            if (p.active[t] == 0 && tid < kRows / 4) {
                *reinterpret_cast<uint2*>(p.y + static_cast<std::size_t>(t) * kHidden +
                                          kRows * row_block + 4 * tid) = make_uint2(0U, 0U);
            }
        }

        // Exit: the last workgroup to count itself publishes the completion signal and resets the
        // count. The barrier orders every thread's stores of this workgroup, y included, before
        // thread 0's agent-scope acq_rel count; the counter's release sequence carries every
        // workgroup's stores to the last one, whose system-scope release store of the signal then
        // follows all of them and every store that preceded the call in stream order. In the
        // gfx1201 lowering the release store is global_wb scope:SCOPE_SYS, s_wait_storecnt 0, then
        // the store, so the writeback of the device L2 that mapped y stores may occupy precedes the
        // flag.
        __syncthreads();
        if (tid == 0) {
            const std::uint32_t done = atomic_add_agent(p.control + 1, __ATOMIC_ACQ_REL) + 1U;
            lds.last                 = done == gridDim.x * gridDim.y ? 1 : 0;
        }
        __syncthreads();
        if (lds.last != 0 && tid == 0) {
            __hip_atomic_store(p.control + 1, 0U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (p.signal_flag != nullptr) {
                __hip_atomic_store(p.signal_flag, *p.signal_value, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// Grid (H / 512, max_tokens), 128 threads. Each thread merges four rows in one compact
// token. No LDS or atomics: the stream completes all projection grids before this grid.
constexpr int kMixedMergeThreads = 128;
constexpr int kMixedMergeRows    = 4 * kMixedMergeThreads;
static_assert(kHidden % kMixedMergeRows == 0);

__global__ void __launch_bounds__(kMixedMergeThreads) mixed_merge_kernel(const Params p) {
    const int token = static_cast<int>(blockIdx.y);
    if (token >= call_tokens(p)) { return; }
    const int row =
        kMixedMergeRows * static_cast<int>(blockIdx.x) + 4 * static_cast<int>(threadIdx.x);
    merge_rows(p, token, row);
}

// One thread signals after the whole reduction is complete in stream order, including the
// mapped payload's system-scope visibility. Skip/failure has no result rows to publish.
__global__ void mixed_publish_kernel(const Params p) {
    __hip_atomic_store(p.signal_flag, *p.signal_value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// --- Host
// -----------------------------------------------------------------------------------------

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("iq_clamped_experts_helper: " + what);
}

void check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("iq_clamped_experts_helper: ") + what + ": " +
                                 hipGetErrorString(status));
    }
}

void check_extent(std::int32_t max_tokens, const char* what) {
    if (max_tokens < 1 || max_tokens > kIqHelperMaxTokens) {
        reject(std::string(what) + " must be in [1, " + std::to_string(kIqHelperMaxTokens) + "]");
    }
}

bool aligned(const void* p, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

struct Span {
    const void* base;
    std::size_t bytes;
};

bool overlaps(const Span& a, const Span& b) {
    if (a.base == nullptr || b.base == nullptr || a.bytes == 0 || b.bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.base);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.base);
    return a0 < b0 + b.bytes && b0 < a0 + a.bytes;
}

bool valid_codec(IqExpertCodec codec) {
    return static_cast<std::size_t>(codec) < kIqExpertCodecCount && iq_codec_traits(codec).helper;
}

template <IqExpertCodec CodecId, int Cap, bool Down, bool Mixed>
const void* projection_entry() {
    if constexpr (Down) {
        return reinterpret_cast<const void*>(&down_kernel<CodecId, Cap, Mixed>);
    } else {
        return reinterpret_cast<const void*>(&gate_up_kernel<CodecId, Cap, Mixed>);
    }
}

template <IqExpertCodec CodecId, bool Down, bool Mixed>
const void* projection_for_cap(int cap) {
    switch (cap) {
    case 1:
        return projection_entry<CodecId, 1, Down, Mixed>();
    case 2:
        return projection_entry<CodecId, 2, Down, Mixed>();
    case 3:
        return projection_entry<CodecId, 3, Down, Mixed>();
    case 4:
        return projection_entry<CodecId, 4, Down, Mixed>();
    case 5:
        return projection_entry<CodecId, 5, Down, Mixed>();
    case 6:
        return projection_entry<CodecId, 6, Down, Mixed>();
    case 7:
        return projection_entry<CodecId, 7, Down, Mixed>();
    case 8:
        return projection_entry<CodecId, 8, Down, Mixed>();
    default:
        return projection_entry<CodecId, kItemMaxTokens, Down, Mixed>();
    }
}

// valid_codec() admits only the codecs with kernels here; records of the others stay on the 5090.
template <bool Down, bool Mixed, std::size_t Index = 0>
const void* projection_kernel_for(IqExpertCodec codec, int cap) {
    if constexpr (Index == kIqExpertCodecCount) {
        return nullptr;
    } else {
        constexpr auto kCodec = static_cast<IqExpertCodec>(Index);
        if constexpr (iq_codec_traits(kCodec).helper) {
            if (codec == kCodec) { return projection_for_cap<kCodec, Down, Mixed>(cap); }
        }
        return projection_kernel_for<Down, Mixed, Index + 1>(codec, cap);
    }
}

} // namespace

IqClampedExpertsHelperWorkspace::IqClampedExpertsHelperWorkspace(std::int32_t max_tokens,
                                                                 IqExpertSchedule schedule)
    : max_tokens_(max_tokens), schedule_(schedule) {
    check_extent(max_tokens, "workspace max_tokens");
    check(hipGetDevice(&device_), "hipGetDevice");
    void* base = nullptr;
    check(hipMalloc(&base, workspace_layout(max_tokens, schedule).bytes), "workspace allocation");
    base_ = static_cast<std::byte*>(base);
    try {
        reset(nullptr);
        check(hipStreamSynchronize(nullptr), "workspace zeroing");
    } catch (...) {
        static_cast<void>(hipFree(base_));
        throw;
    }
}

IqClampedExpertsHelperWorkspace::~IqClampedExpertsHelperWorkspace() {
    // A failed free surfaces at the owner's next checked call; a destructor cannot propagate it.
    static_cast<void>(hipFree(base_));
}

std::size_t IqClampedExpertsHelperWorkspace::device_bytes(std::int32_t max_tokens,
                                                          IqExpertSchedule schedule) {
    check_extent(max_tokens, "workspace max_tokens");
    return workspace_layout(max_tokens, schedule).bytes;
}

void IqClampedExpertsHelperWorkspace::reset(hipStream_t stream) {
    // control, active and merge are contiguous from the base, ending where the items start.
    check(hipMemsetAsync(base_, 0, workspace_layout(max_tokens_, schedule_).items, stream),
          "workspace counter reset");
}

namespace {
enum class InputStorage { Staged, Mapped };

[[nodiscard]] Params prepare(const IqClampedExpertsHelperArgs& args,
                             IqClampedExpertsHelperWorkspace& workspace, InputStorage storage) {
    const std::int32_t max_tokens = args.max_tokens;
    check_extent(max_tokens, "max_tokens");
    if (max_tokens > workspace.max_tokens()) {
        reject("max_tokens " + std::to_string(max_tokens) + " exceeds the workspace's " +
               std::to_string(workspace.max_tokens()));
    }
    if (args.tokens == nullptr || args.x.codes == nullptr ||
        (storage == InputStorage::Staged && args.x.scales == nullptr) ||
        args.routes.experts == nullptr || args.routes.weights == nullptr ||
        args.bank.records == nullptr || args.bank.width < kIqCoreExpertsPerLayer ||
        args.bank.width > kExperts || args.y == nullptr) {
        reject("null operand");
    }
    if (args.bank.row_codecs != nullptr) {
        if (workspace.schedule() != IqExpertSchedule::Mixed || !aligned(args.bank.row_codecs, 4)) {
            reject("mixed dispatch requires typed row tags and mixed workspace");
        }
        const auto count = [&](const auto& buckets) {
            int total = 0;
            for (const auto n : buckets) {
                if (n < 0 || n > args.bank.width - total) { reject("invalid mixed bucket bound"); }
                total += n;
            }
            for (std::size_t c = 0; c < kIqExpertCodecCount; ++c) {
                if (buckets[c] > 0 && !kIqExpertCodecs[c].helper) {
                    reject("a mixed bucket names a codec without gfx1201 kernels");
                }
            }
            return total;
        };
        if (count(args.bank.gate_up_eligible) != count(args.bank.down_eligible)) {
            reject("mixed projections must cover the same eligible rows");
        }
    } else if (!valid_codec(args.bank.codecs.gate_up) || !valid_codec(args.bank.codecs.down)) {
        reject("invalid codec");
    }
    if (!aligned(args.tokens, 4) || !aligned(args.x.codes, 16) || !aligned(args.x.scales, 16) ||
        !aligned(args.routes.experts, 4) || !aligned(args.routes.weights, 4) ||
        !aligned(args.bank.records, 8) || !aligned(args.y, 16)) {
        reject("misaligned operand");
    }
    if (args.completion.flag != nullptr &&
        (args.completion.value == nullptr || !aligned(args.completion.flag, 8) ||
         !aligned(args.completion.value, 8))) {
        reject("a completion signal requires an aligned flag and value");
    }
    const auto rows = static_cast<std::size_t>(max_tokens);
    const Span y{args.y, rows * kHidden * sizeof(std::uint16_t)};
    const Span inputs[] = {
        {args.tokens, sizeof(std::int32_t)},
        {args.x.codes, rows * kHidden},
        {args.x.scales, rows * kHiddenGroups * sizeof(float)},
        {args.routes.experts, rows * kRoutes * sizeof(std::int32_t)},
        {args.routes.weights, rows * kRoutes * sizeof(float)},
        {args.bank.records, static_cast<std::size_t>(args.bank.width) * sizeof(std::uint64_t)},
        {args.bank.row_codecs, static_cast<std::size_t>(args.bank.width) * sizeof(std::int32_t)},
    };
    for (const Span& input : inputs) {
        if (overlaps(y, input)) { reject("y overlaps an input"); }
    }
    if (args.completion.flag != nullptr) {
        const Span flag{args.completion.flag, sizeof(std::uint64_t)};
        const Span value{args.completion.value, sizeof(std::uint64_t)};
        if (overlaps(value, y)) { reject("the completion value overlaps y"); }
        if (overlaps(flag, y) || overlaps(flag, value)) {
            reject("the completion flag overlaps an operand");
        }
        for (const Span& input : inputs) {
            if (overlaps(flag, input)) { reject("the completion flag overlaps an operand"); }
        }
    }
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    if (device != workspace.device()) { reject("workspace belongs to another device"); }

    const WorkspaceLayout layout = workspace_layout(workspace.max_tokens(), workspace.schedule());
    std::byte* base              = workspace.base();
    Params params{};
    params.tokens        = args.tokens;
    params.max_tokens    = max_tokens;
    params.item_tokens   = item_cap(max_tokens);
    params.x_codes       = args.x.codes;
    params.x_scales      = args.x.scales;
    params.experts       = args.routes.experts;
    params.weights       = args.routes.weights;
    params.records       = args.bank.records;
    params.width         = args.bank.width;
    params.down_offset   = iq_gate_up_plane_bytes(args.bank.codecs.gate_up);
    params.y             = args.y;
    params.signal_flag   = args.completion.flag;
    params.signal_value  = args.completion.value;
    params.control       = reinterpret_cast<std::uint32_t*>(base);
    params.active        = reinterpret_cast<std::uint32_t*>(base + layout.active);
    params.merge         = reinterpret_cast<std::uint32_t*>(base + layout.merge);
    params.items         = reinterpret_cast<Item*>(base + layout.items);
    params.order         = reinterpret_cast<std::int32_t*>(base + layout.order);
    params.gated         = reinterpret_cast<std::int8_t*>(base + layout.gated);
    params.gated_scales  = reinterpret_cast<float*>(base + layout.gated_scales);
    params.x_gathered    = reinterpret_cast<float*>(base + layout.x_gathered);
    params.contributions = reinterpret_cast<float*>(base + layout.contributions);
    params.row_codecs    = args.bank.row_codecs;
    if (params.row_codecs != nullptr) {
        params.control += kMixedOffset;
        params.down_items = reinterpret_cast<Item*>(base + layout.down_items);
    }
    return params;
}

void launch_projections(Params params, const IqHelperExpertBank& bank, hipStream_t stream) {
    // hipLaunchKernel returns this launch's status, not an earlier error still latched in the
    // runtime's last-error state.
    void* kernel_args[] = {&params};
    if (bank.row_codecs != nullptr) {
        const auto project = [&](const auto& eligible, int projection, auto kernel, int rows,
                                 int threads) {
            for (int c = 0; c < kIqBuckets; ++c) {
                if (eligible[c] == 0) { continue; }
                const auto slots = std::min(kItemSlots, max_items(params.max_tokens, eligible[c]));
                params.bucket    = c + projection * kIqBuckets;
                check(hipLaunchKernel(kernel(static_cast<IqExpertCodec>(c), params.item_tokens),
                                      dim3(rows, slots), dim3(threads), kernel_args, 0, stream),
                      "mixed projection launch");
            }
        };
        project(bank.gate_up_eligible, 0, projection_kernel_for<false, true>, kGateUpRowBlocks,
                GateUpShape::kThreads);
        project(bank.down_eligible, 1, projection_kernel_for<true, true>, kDownRowBlocks,
                DownShape::kThreads);
        check(hipLaunchKernel(reinterpret_cast<const void*>(&mixed_merge_kernel),
                              dim3(kHidden / kMixedMergeRows, params.max_tokens),
                              dim3(kMixedMergeThreads), kernel_args, 0, stream),
              "mixed merge launch");
        if (params.signal_flag != nullptr) {
            check(hipLaunchKernel(reinterpret_cast<const void*>(&mixed_publish_kernel), dim3(1),
                                  dim3(1), kernel_args, 0, stream),
                  "mixed completion launch");
        }
        return;
    }
    const auto slots = static_cast<unsigned>(std::min(kItemSlots, max_items(params.max_tokens)));
    check(hipLaunchKernel(
              projection_kernel_for<false, false>(bank.codecs.gate_up, params.item_tokens),
              dim3(kGateUpRowBlocks, slots), dim3(GateUpShape::kThreads), kernel_args, 0, stream),
          "gate|up launch");
    check(hipLaunchKernel(projection_kernel_for<true, false>(bank.codecs.down, params.item_tokens),
                          dim3(kDownRowBlocks, slots), dim3(DownShape::kThreads), kernel_args, 0,
                          stream),
          "down launch");
}
} // namespace

void iq_clamped_experts_helper(const IqClampedExpertsHelperArgs& args,
                               IqClampedExpertsHelperWorkspace& workspace, hipStream_t stream) {
    auto params         = prepare(args, workspace, InputStorage::Staged);
    void* kernel_args[] = {&params};
    check(hipLaunchKernel(params.row_codecs == nullptr
                              ? reinterpret_cast<const void*>(&group_kernel<false>)
                              : reinterpret_cast<const void*>(&group_kernel<true>),
                          dim3(1), dim3(kGroupThreads), kernel_args, 0, stream),
          "group launch");
    launch_projections(params, args.bank, stream);
}

void validate_iq_mixed_import(ExpertImportRoute route, std::uint32_t max_tokens) {
    int device = 0, max_lds = 0;
    check(hipGetDevice(&device), "mixed importer device");
    check(hipDeviceGetAttribute(&max_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, device),
          "mixed importer LDS limit");
    hipFuncAttributes attributes{};
    const auto* kernel =
        route == ExpertImportRoute::Mapped
            ? reinterpret_cast<const void*>(&import_group_kernel<ExpertImportRoute::Mapped, true>)
            : reinterpret_cast<const void*>(&import_group_kernel<ExpertImportRoute::Split48, true>);
    check(hipFuncGetAttributes(&attributes, kernel), "mixed importer static LDS");
    const auto dynamic = std::min(max_tokens, kExpertMailboxDmaTokens - 1) * kIqScaleBytes;
    if (max_lds <= 0 || attributes.sharedSizeBytes + dynamic > static_cast<std::size_t>(max_lds)) {
        reject("mixed importer static and dynamic LDS exceed the device limit");
    }
}

void iq_clamped_experts_mailbox(const ExpertMailboxView& view, std::uint32_t layer,
                                std::uint32_t tokens, const IqHelperDecodeStaging& staging,
                                IqHelperExpertBank bank, IqClampedExpertsHelperWorkspace& workspace,
                                const HipStream& stream) {
    if (tokens >= kExpertMailboxDmaTokens || view.geometry.routes != kRoutes ||
        view.geometry.scale_bytes != kIqScaleBytes || view.geometry.result_bytes != kHidden * 2) {
        reject("invalid mapped IQ mailbox geometry or width");
    }
    const auto ticks = mailbox_hip::import_deadline_ticks(view, layer, tokens, stream);
    const auto& slot = view.slots[layer];
    auto params =
        prepare({.tokens     = reinterpret_cast<const std::int32_t*>(staging.count),
                 .max_tokens = static_cast<std::int32_t>(tokens),
                 .x          = {.codes = staging.codes},
                 .routes     = {.experts = staging.ids, .weights = staging.weights},
                 .bank       = bank,
                 .y          = static_cast<std::uint16_t*>(slot.partial),
                 .completion = {.flag = &slot.response->word, .value = staging.publication}},
                workspace, InputStorage::Mapped);
    const auto queue    = static_cast<hipStream_t>(stream.get());
    auto packet         = view;
    auto buffers        = staging;
    auto deadline_ticks = ticks;
    void* kernel_args[] = {&packet, &layer, &buffers, &deadline_ticks, &params};
    const auto importer = [&]<bool Mixed>() {
        return view.import_route == ExpertImportRoute::Mapped
                   ? reinterpret_cast<const void*>(
                         &import_group_kernel<ExpertImportRoute::Mapped, Mixed>)
                   : reinterpret_cast<const void*>(
                         &import_group_kernel<ExpertImportRoute::Split48, Mixed>);
    };
    const auto* kernel =
        params.row_codecs == nullptr ? importer.operator()<false>() : importer.operator()<true>();
    check(hipLaunchKernel(kernel, dim3(mailbox_hip::import_blocks(view.import_route, tokens)),
                          dim3(mailbox_hip::kImportThreads), kernel_args, tokens * kIqScaleBytes,
                          queue),
          "mapped import and group launch");
    launch_projections(params, bank, queue);
}

} // namespace ninfer::ops
