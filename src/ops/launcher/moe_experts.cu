#include "ops/launcher/moe_experts.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/launcher/moe_geometry.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_w4a8_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

// --- Shared geometry ---------------------------------------------------------------------------
//
// Both projections run the same tile computation: a work item is one job (up to C assignments of
// one expert) and RW tiles of 32 weight rows, multiplied over the full K with FP32 accumulators.
// K is processed in chunks of 128, the unit of the record layout (ninfer/ops/moe_experts.h). Every
// kernel is instantiated per registered MoeGeometry G (hidden width H, intermediate width I, E
// experts, k per token); only the chunk and tile counts below and the table sizes depend on it.
// Device functions take G as a value; kernels take its type (moe_geometry.h) and forward the value.
// In each chunk, lane L = 4 g + c of a warp loads the record bytes of weight rows rho_k = g + 8 k
// (k = 0..3; MMA fragment f covers units 2f and 2f+1, i.e. rows 16f + g and 16f + g + 8) and K
// offsets 32 c .. 32 c + 31. The two activation profiles consume them differently:
//
//   A16  BF16 m16n8k16 MMAs. Eight steps per chunk: step s maps the fragment's k slots {2c, 2c+1,
//        2c+8, 2c+9} to chunk K offsets 32 c + 4 s + {0,1,2,3}. The B operand (activations) uses
//        the same permutation, so every product pairs a weight with the activation of its own K
//        and each dot product is unchanged; the permutation lets one F3 unit or two NVFP4 scale
//        groups belong to a single lane, whose scales fold into the BF16 weights exactly.
//   A8   E4M3 MMAs, one per weight block, since a block scale multiplies the FP32 partial of its
//        block. The block's K must spread over the four lanes c of a quad (an MMA row's K slots
//        come from all four), so each chunk's codes are first transposed across the quad
//        (quad_transpose); see F3A8Codec and Nvfp4A8Codec for the step-to-K maps.

constexpr int kChunkK        = static_cast<int>(kMoeChunkK);
constexpr int kStepsPerChunk = 8; // A16 m16n8k16 steps of one lane's 32 K offsets
constexpr int kTileRows      = static_cast<int>(kMoeChunkRows);
constexpr auto kA16          = MoeActivationProfile::A16;
constexpr auto kA8           = MoeActivationProfile::A8;

enum class Matrix : std::uint8_t {
    GateUp, // gated = SiLU(G x) * U x, or act(U x) without a gate; K = H
    Down,   // contribution = weight * D gated, K = I
};

template <MoeGeometry G, Matrix M>
struct MatrixShape;

// Facts of a geometry as class constants device code can read (it cannot call MoeGeometry's host
// functions): the assignment slots per token (k routed, then any shared expert), the shared
// expert's job id and whether there is one, whether records mix in F3G32, whether the expert has a
// gate, and the chunk bytes of the base codec.
template <MoeGeometry G>
struct GeometryFacts {
    static constexpr int kSlots                   = moe_experts_slots(G);
    static constexpr int kSharedExpert            = moe_experts_shared_expert(G);
    static constexpr bool kShared                 = G.has_shared_expert();
    static constexpr bool kF3                     = G.f3_records();
    static constexpr bool kGated                  = G.gated();
    static constexpr std::int64_t kBaseChunkBytes = moe_expert_chunk_bytes(G.base_codec());
};

// Flash-Next: K = 2560 in 20 chunks over 40 tiles; Qwen4: K = 2048 in 16 chunks over 32 tiles;
// Nano (no gate): K = 768 in 6 chunks over 128 tiles.
template <MoeGeometry G>
struct MatrixShape<G, Matrix::GateUp> {
    static constexpr int kK          = G.hidden;
    static constexpr int kChunks     = static_cast<int>(G.gate_up_k_chunks());
    static constexpr int kTiles      = static_cast<int>(G.gate_up_tiles());
    static constexpr int kFirstChunk = 0;
};

// Flash-Next: K = 640 in 5 chunks over 80 tiles; Qwen4: K = 512 in 4 chunks over 64 tiles; Nano:
// K = 4096 in 32 chunks over 24 tiles.
template <MoeGeometry G>
struct MatrixShape<G, Matrix::Down> {
    static constexpr int kK          = G.intermediate;
    static constexpr int kChunks     = static_cast<int>(G.down_k_chunks());
    static constexpr int kTiles      = static_cast<int>(G.down_tiles());
    static constexpr int kFirstChunk = static_cast<int>(G.gate_up_chunks());
};

// Warp arrangement of one CTA: KW warps split each stage's KW chunks of K (their partial sums are
// added in ascending warp order), RW warps own distinct 32-row tiles and share the staged
// activations. Stages counts the activation buffers of the cp.async pipeline. Small token tiles
// split K so a single token still spreads one expert over 2I/32 (gate|up: Flash-Next 40, Qwen4 32)
// or H/32 (down: 80, 64) CTAs of enough warps; wide tiles give each warp whole tiles so a staged
// activation feeds four warps. MinCtas is the CTAs per SM the register budget must admit
// (__launch_bounds__): the down projection at C = 16 gives each of its I/128 chunks (Flash-Next 5,
// Qwen4 4) its own warp, so it has a single unbuffered stage per CTA and hides its latency with
// three. The gate|up projection at C = 16 splits its H/128 chunks (20, 16) over four warps.
template <MoeGeometry G, Matrix M, int C>
struct Schedule;

template <int KW, int RW, int Stages, int MinCtas = 1>
struct ScheduleShape {
    static constexpr int kWarpsK    = KW;
    static constexpr int kWarpsRows = RW;
    static constexpr int kStages    = Stages;
    static constexpr int kMinCtas   = MinCtas;
};

template <MoeGeometry G>
struct Schedule<G, Matrix::GateUp, 16> : ScheduleShape<4, 1, 3> {};

template <MoeGeometry G>
struct Schedule<G, Matrix::GateUp, 32> : ScheduleShape<1, 4, 4> {};

template <MoeGeometry G>
struct Schedule<G, Matrix::GateUp, 64> : ScheduleShape<1, 4, 3> {};

template <MoeGeometry G>
struct Schedule<G, Matrix::Down, 16>
    : ScheduleShape<MatrixShape<G, Matrix::Down>::kChunks, 1, 1, 3> {};

template <MoeGeometry G>
struct Schedule<G, Matrix::Down, 32> : ScheduleShape<1, 4, 3> {};

template <MoeGeometry G>
struct Schedule<G, Matrix::Down, 64> : ScheduleShape<1, 4, 3> {};

// Nano's C = 16 plans. Gate|up (6 chunks of K over 128 tiles, already 1280 warp tiles at one
// token): four warps own distinct tiles and share each staged activation, as at the wide tiles;
// splitting K over two or six warps measured 2-6% slower from T = 1 to 256. Down (32 chunks over
// 24 tiles): one warp per chunk would take 1024 threads, so four warps split each stage's K over
// eight stages, two CTAs per SM; eight or two K warps were no faster.
template <>
struct Schedule<kNanoMoe, Matrix::GateUp, 16> : ScheduleShape<1, 4, 3> {};

template <>
struct Schedule<kNanoMoe, Matrix::Down, 16> : ScheduleShape<4, 1, 3, 2> {};

// The A8 profile's only token tile, C = 64: whole 32-row tiles per warp sharing staged E4M3
// activations, four stages deep (an E4M3 chunk stage is half the bytes of a BF16 one, and an F3
// chunk takes half the MMA time of A16, so more chunks are kept in flight).
template <Matrix M>
struct A8Schedule : ScheduleShape<1, 4, 4> {};

// Derived launch facts of one (geometry, matrix, token tile, activation profile) instantiation.
template <MoeGeometry G, Matrix M, int C, MoeActivationProfile A>
struct Plan {
    using Shape                  = MatrixShape<G, M>;
    using Sched                  = std::conditional_t<A == kA8, A8Schedule<M>, Schedule<G, M, C>>;
    static constexpr int kWarpsK = Sched::kWarpsK;
    static constexpr int kWarpsRows       = Sched::kWarpsRows;
    static constexpr int kMinCtas         = Sched::kMinCtas;
    static constexpr int kThreads         = kWarpsK * kWarpsRows * kWarpSize;
    static constexpr int kStages          = Shape::kChunks / kWarpsK;
    static constexpr int kBuffers         = std::min(Sched::kStages, kStages);
    static constexpr int kChunkRowBytes   = kChunkK * (A == kA8 ? 1 : 2); // one token, one chunk
    static constexpr int kChunkUnits      = kChunkRowBytes / 16;          // 16-byte copy units
    static constexpr int kRowBytes        = kWarpsK * kChunkRowBytes;     // one token's staged K
    static constexpr int kStagedSlotMask  = -1;                           // every slot is staged
    static constexpr int kStageBytes      = C * kRowBytes;
    static constexpr int kTileGroups      = Shape::kTiles / kWarpsRows;
    static constexpr int kReductionStride = kWarpsRows * kTileRows + 4; // floats per token
    static constexpr int kReductionBytes =
        kWarpsK * C * kReductionStride * static_cast<int>(sizeof(float));
    // A KW = 1 down plan stores each contribution straight from the MMA accumulators.
    static constexpr bool kDirectStore = M == Matrix::Down && kWarpsK == 1;
    static constexpr int kStagingBytes =
        kDirectStore ? kBuffers * kStageBytes : std::max(kBuffers * kStageBytes, kReductionBytes);
    // Column table: C source rows; then the epilogue's slot table: for A8 the C activation row
    // scales, and for Down the C sorted assignments and their weights.
    static constexpr int kColumnBytes =
        C * static_cast<int>(sizeof(int) + (A == kA8 ? sizeof(float) : 0) +
                             (M == Matrix::Down ? sizeof(int) + sizeof(float) : 0));
    static constexpr int kSharedBytes = kStagingBytes + kColumnBytes;

    static_assert(Shape::kChunks % kWarpsK == 0 && Shape::kTiles % kWarpsRows == 0);
    static_assert(Shape::kTiles * Shape::kChunks ==
                  (M == Matrix::GateUp ? G.gate_up_chunks() : G.down_chunks()));
    static_assert(kStages == 1 || kBuffers >= 2);
    static_assert(C % 8 == 0 && C <= kThreads && kSharedBytes <= 99 * 1024);
    static_assert(A == kA16 || C == 64);
};

// --- Weight codecs ---------------------------------------------------------------------------
//
// A codec loads one lane's part of a 32-row x 128-K chunk directly into registers (each warp-wide
// code load is 512 contiguous bytes of the chunk record), prepares the loaded chunk (Prepared)
// and expands the A fragment of one MMA step from it.
//
// A16 codecs: rows rho_{2f} (a0, a2) and rho_{2f+1} (a1, a3), K offsets 32 c + 4 s + {0,1} (a0,
// a1) and + {2,3} (a2, a3). Every expanded value is the exact BF16 product of a code and its E4M3
// scale (at most six significant bits, see nvfp4_codes_to_bf16x2).

// Byte-permute tables of one F3 codebook: byte v of {lo[1]:lo[0]} and {hi[1]:hi[0]} is the low and
// high byte of the BF16 value of book entry v.
struct F3Lut {
    unsigned lo[2];
    unsigned hi[2];
};

// Four 3-bit book indices (bits 0..2 of nibbles 0..3 of selectors; the nibble high bits and bits
// 16..31 are ignored) to BF16 pairs {index 0, 1} and {2, 3}, each scaled by the E4M3 scale.
__device__ __forceinline__ void f3_codes_to_bf16x2(unsigned selectors, const F3Lut& lut,
                                                   const __nv_bfloat162& scale, unsigned& low,
                                                   unsigned& high) {
    const unsigned index         = selectors & 0x7777U;
    const unsigned lo            = __byte_perm(lut.lo[0], lut.lo[1], index);
    const unsigned hi            = __byte_perm(lut.hi[0], lut.hi[1], index);
    unsigned pair0               = __byte_perm(lo, hi, 0x5140U);
    unsigned pair1               = __byte_perm(lo, hi, 0x7362U);
    const __nv_bfloat162 scaled0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&pair0), scale);
    const __nv_bfloat162 scaled1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&pair1), scale);
    low                          = *reinterpret_cast<const unsigned*>(&scaled0);
    high                         = *reinterpret_cast<const unsigned*>(&scaled1);
}

__device__ __forceinline__ void unpack(const uint4& value, unsigned (&words)[4]) {
    words[0] = value.x;
    words[1] = value.y;
    words[2] = value.z;
    words[3] = value.w;
}

// F3G32 record chunks: per lane one scale byte and three code words per unit (see the header).
struct F3Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeF3ChunkBytes);
    static constexpr int kCodeOffset = 128;
    const std::uint8_t* tile_chunks  = nullptr; // chunk 0 of this warp's tile
    int lane                         = 0;
    F3Lut books[2]{}; // fragment 0 and fragment 1 rows

    struct Chunk {
        unsigned scales;
        unsigned words[3][4]; // [code word j][unit k]
        __nv_bfloat162 scale[4];
        unsigned high[4]; // codes 24..31 of each unit, gathered from the nibble high bits
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        chunk.scales               = __ldcg(reinterpret_cast<const unsigned*>(source + 4 * lane));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    using Prepared = Chunk;

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk = loaded;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            chunk.scale[k] = nvfp4_scale_bf16x2(static_cast<std::uint8_t>(chunk.scales >> (8 * k)));
            chunk.high[k]  = ((chunk.words[0][k] >> 3) & 0x11111111U) |
                             ((chunk.words[1][k] >> 2) & 0x22222222U) |
                             ((chunk.words[2][k] >> 1) & 0x44444444U);
        }
    }

    __device__ __forceinline__ void fragment(const Chunk& chunk, int step, int frag,
                                             unsigned (&a)[4]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int unit      = 2 * frag + r;
            const unsigned word = step < 6 ? chunk.words[step / 2][unit] : chunk.high[unit];
            f3_codes_to_bf16x2(word >> (16 * (step & 1)), books[frag], chunk.scale[unit], a[r],
                               a[r + 2]);
        }
    }
};

// NVFP4G16 record chunks: per lane two scale bytes and four code words per row (see the header).
struct Nvfp4Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeNvfp4ChunkBytes);
    static constexpr int kCodeOffset = 256;
    const std::uint8_t* tile_chunks  = nullptr;
    int lane                         = 0;

    struct Chunk {
        uint2 scales;
        unsigned words[4][4]; // [code word j][unit k]
        __nv_bfloat162 scale[4][2];
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        chunk.scales               = __ldcg(reinterpret_cast<const uint2*>(source + 8 * lane));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    using Prepared = Chunk;

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk = loaded;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned word = k < 2 ? chunk.scales.x : chunk.scales.y;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                chunk.scale[k][h] =
                    nvfp4_scale_bf16x2(static_cast<std::uint8_t>(word >> (16 * (k & 1) + 8 * h)));
            }
        }
    }

    __device__ __forceinline__ void fragment(const Chunk& chunk, int step, int frag,
                                             unsigned (&a)[4]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int unit = 2 * frag + r;
            nvfp4_codes_to_bf16x2(chunk.words[step / 2][unit] >> (16 * (step & 1)),
                                  chunk.scale[unit][step / 4], a[r], a[r + 2]);
        }
    }
};

// UE8M0 scale byte s as the BF16 2^(s - 127) in both halves: BF16 has FP32's eight exponent bits,
// so its bits are s << 7, a normal value for s in [1, 254].
__device__ __forceinline__ __nv_bfloat162 ue8m0_scale_bf16x2(unsigned s) {
    const unsigned bits = (s << 7) * 0x10001U;
    return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

// MXFP4G32 record chunks: per lane one UE8M0 scale byte and four code words per unit (see the
// header). The codes sit as in an NVFP4G16 chunk, so a fragment expands as Nvfp4Codec's with the
// unit's single scale: a code times 2^(s - 127), s in [2, 252], is a normal BF16, exact.
struct Mxfp4Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeMxfp4ChunkBytes);
    static constexpr int kCodeOffset = 128;
    const std::uint8_t* tile_chunks  = nullptr;
    int lane                         = 0;

    struct Chunk {
        unsigned scales;      // byte k: the scale of unit k
        unsigned words[4][4]; // [code word j][unit k]
        __nv_bfloat162 scale[4];
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        chunk.scales               = __ldcg(reinterpret_cast<const unsigned*>(source + 4 * lane));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    using Prepared = Chunk;

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk = loaded;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            chunk.scale[k] = ue8m0_scale_bf16x2((chunk.scales >> (8 * k)) & 0xFFU);
        }
    }

    __device__ __forceinline__ void fragment(const Chunk& chunk, int step, int frag,
                                             unsigned (&a)[4]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int unit = 2 * frag + r;
            nvfp4_codes_to_bf16x2(chunk.words[step / 2][unit] >> (16 * (step & 1)),
                                  chunk.scale[unit], a[r], a[r + 2]);
        }
    }
};

// A8 codecs. Each MMA step multiplies one weight block, so its 16 rows x MMA-K codes share one
// E4M3 scale per row; the four lanes c of a quad supply the MMA's K slots of a row (lane c: slots
// 4c..4c+3, and for K32 also 16+4c..16+4c+3), while the record gives lane c the 32 K of its own
// unit (F3) or groups (NVFP4). prepare therefore transposes each row's code words across the quad
// so that lane c holds part c of every block, and keeps the quad's scale bytes. The expanded A
// values are the exact E4M3 encodings of the E2M1 codes (every E2M1 value is an E4M3 value); the
// block scale and the matrix scale stay outside the MMA in FP32.

// 4x4 transpose of 32-bit words across the four lanes of a quad: on entry lane c holds row c
// (m[0..3]); on return it holds column c, m[s] = the entry m[c] of lane 4 (L / 4) + s. Two
// butterfly stages (shfl_xor 2 swaps the off-diagonal 2x2 blocks, shfl_xor 1 transposes within
// each block), four shuffles in all; every lane of the warp must call it.
__device__ __forceinline__ void quad_transpose(unsigned (&m)[4], int c) {
    const bool low_half = (c & 2) == 0; // lanes 0, 1 send columns 2, 3; lanes 2, 3 columns 0, 1
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned sent     = low_half ? m[2 + j] : m[j];
        const unsigned received = __shfl_xor_sync(kFullWarpMask, sent, 2);
        if (low_half) {
            m[2 + j] = received;
        } else {
            m[j] = received;
        }
    }
    const bool even = (c & 1) == 0; // even lanes send columns 1, 3; odd lanes columns 0, 2
#pragma unroll
    for (int block = 0; block < 2; ++block) {
        const unsigned sent     = even ? m[2 * block + 1] : m[2 * block];
        const unsigned received = __shfl_xor_sync(kFullWarpMask, sent, 1);
        if (even) {
            m[2 * block + 1] = received;
        } else {
            m[2 * block] = received;
        }
    }
}

// E4M3 bytes of the eight entries of one F3 codebook: entry v in byte v of {hi:lo}.
struct F3Fp8Lut {
    unsigned lo;
    unsigned hi;
};

// Staged E4M3 activations: 16-byte unit u (chunk K offsets 16 u .. 16 u + 15) of token slot n is
// stored at unit position u ^ x(n), x(n) = ((n << 1) | ((n >> 2) & 1)) & 7, of its 128-byte chunk
// row. x maps slots 0..7 to 0,2,4,6,1,3,5,7: the eight slots of one B load hit eight distinct
// units for the four-byte NVFP4 loads (unit G), and for the eight-byte F3 loads (units 2s and
// 2s + 1) each half-warp of four slots hits eight distinct units, so neither load conflicts.
__device__ __forceinline__ int staged_unit_a8(int unit, int slot) {
    return unit ^ (((slot << 1) | ((slot >> 2) & 1)) & 7);
}

// F3G32 chunks, one m16n8k32 step per unit: step s multiplies unit (rho, s) of every row, with
// lane c supplying its codes 8c..8c+7, i.e. MMA slot 4c+i <- code 8c+i and slot 16+4c+i <-
// code 8c+4+i (i < 4), at chunk K offset 32 s + 8 c + i (+4). Before the transpose a lane's
// four blocks of a row are its unit's code words 0..2 (codes 8j..8j+7, low three bits of each
// nibble) and the high-bit word (codes 24..31, gathered as in F3Codec).
struct F3A8Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeF3ChunkBytes);
    static constexpr int kCodeOffset = 128;
    static constexpr int kSteps      = 4;
    static constexpr int kARegs      = 4;       // m16n8k32 E4M3 A fragment
    const std::uint8_t* tile_chunks  = nullptr; // chunk 0 of this warp's tile
    int lane                         = 0;
    F3Fp8Lut books[2]{}; // fragment 0 and fragment 1 rows

    struct Chunk {
        uint4 scales;         // the quad's scale bytes: word s = lane 4 g + s's, byte k = row rho_k
        unsigned words[3][4]; // [code word j][unit k]
    };

    struct Prepared {
        unsigned scales[4];   // [step s]: the E4M3 scales of unit (rho_k, s) in byte k
        unsigned codes[4][4]; // [row k][step s]: codes 8c..8c+7 of unit (rho_k, s), one per nibble
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        chunk.scales = __ldcg(reinterpret_cast<const uint4*>(source + 16 * (lane / 4)));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk.scales[0] = loaded.scales.x;
        chunk.scales[1] = loaded.scales.y;
        chunk.scales[2] = loaded.scales.z;
        chunk.scales[3] = loaded.scales.w;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned blocks[4] = {loaded.words[0][k] & 0x77777777U,
                                  loaded.words[1][k] & 0x77777777U,
                                  loaded.words[2][k] & 0x77777777U,
                                  ((loaded.words[0][k] >> 3) & 0x11111111U) |
                                      ((loaded.words[1][k] >> 2) & 0x22222222U) |
                                      ((loaded.words[2][k] >> 1) & 0x44444444U)};
            quad_transpose(blocks, lane % 4);
#pragma unroll
            for (int step = 0; step < kSteps; ++step) { chunk.codes[k][step] = blocks[step]; }
        }
    }

    // Rows rho_{2f} (a0, a2) and rho_{2f+1} (a1, a3); a0, a1 hold codes 8c..8c+3 and a2, a3 codes
    // 8c+4..8c+7 of unit `step`; scale[r] is the block scale of row rho_{2f+r}.
    __device__ __forceinline__ void fragment(const Prepared& chunk, int step, int frag,
                                             unsigned (&a)[kARegs], float (&scale)[2]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int k         = 2 * frag + r;
            const unsigned word = chunk.codes[k][step]; // nibble bit 3 clear: plain byte selects
            a[r]                = __byte_perm(books[frag].lo, books[frag].hi, word);
            a[r + 2]            = __byte_perm(books[frag].lo, books[frag].hi, word >> 16);
            scale[r] = decode_nvfp4_e4m3(static_cast<std::uint8_t>(chunk.scales[step] >> (8 * k)));
        }
    }

    // B operand of `step` for the token slot whose staged chunk row starts at `row`: chunk K
    // offsets 32 step + 8 c .. + 7.
    using Activation = uint2;

    __device__ __forceinline__ Activation activation(const std::uint8_t* row, int step,
                                                     int slot) const {
        const int c = lane % 4;
        return load_vec<uint2>(row + staged_unit_a8(2 * step + c / 2, slot) * 16 + 8 * (c % 2));
    }

    __device__ __forceinline__ static void mma(float (&d)[4], const unsigned (&a)[kARegs],
                                               const Activation& b) {
        mma_fp8_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.x, b.y);
    }
};

// NVFP4G16 chunks, one m16n8k16 step per scale group: step G (0..7) multiplies chunk K offsets
// 16 G .. 16 G + 15 of every row, lane c supplying K 16 G + 4 c .. + 3 (MMA slots 4c..4c+3).
// Before the transpose a lane's block p of a row packs the four codes of piece p of its two
// groups (K 32 c + 4 p and 32 c + 16 + 4 p, + 0..3) as two 16-bit halves; after it, lane c holds
// piece c of groups 2 o and 2 o + 1 in block o.
struct Nvfp4A8Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeNvfp4ChunkBytes);
    static constexpr int kCodeOffset = 256;
    static constexpr int kSteps      = 8;
    static constexpr int kARegs      = 2; // m16n8k16 E4M3 A fragment
    const std::uint8_t* tile_chunks  = nullptr;
    int lane                         = 0;

    struct Chunk {
        uint4 scales[2];      // the quad's 32 scale bytes: byte 8 o + 2 k + h of lane 4 g + o
        unsigned words[4][4]; // [code word j][row k]
    };

    struct Prepared {
        unsigned scales[8];   // the quad's scale bytes, word w = bytes 4w..4w+3
        unsigned codes[4][4]; // [row k][owner o]: piece c of groups 2o (low half), 2o+1 (high)
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        const auto* scales         = reinterpret_cast<const uint4*>(source + 32 * (lane / 4));
        chunk.scales[0]            = __ldcg(scales);
        chunk.scales[1]            = __ldcg(scales + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            chunk.scales[4 * i]     = loaded.scales[i].x;
            chunk.scales[4 * i + 1] = loaded.scales[i].y;
            chunk.scales[4 * i + 2] = loaded.scales[i].z;
            chunk.scales[4 * i + 3] = loaded.scales[i].w;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned blocks[4];
#pragma unroll
            for (int piece = 0; piece < 4; ++piece) {
                // Piece p of group h is the 16-bit half p % 2 of code word 2 h + p / 2.
                blocks[piece] =
                    __byte_perm(loaded.words[piece / 2][k], loaded.words[2 + piece / 2][k],
                                piece % 2 == 0 ? 0x5410U : 0x7632U);
            }
            quad_transpose(blocks, lane % 4);
#pragma unroll
            for (int owner = 0; owner < 4; ++owner) { chunk.codes[k][owner] = blocks[owner]; }
        }
    }

    // Rows rho_{2f} (a0) and rho_{2f+1} (a1), codes of K 16 step + 4 c .. + 3; scale[r] is the
    // group's E4M3 scale of row rho_{2f+r} (byte 8 o + 2 k + h of the quad's scales).
    __device__ __forceinline__ void fragment(const Prepared& chunk, int step, int frag,
                                             unsigned (&a)[kARegs], float (&scale)[2]) const {
        const int owner = step / 2;
        const int half  = step % 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int k         = 2 * frag + r;
            a[r]                = nvfp4_codes_to_fp8(chunk.codes[k][owner] >> (16 * half));
            const unsigned word = chunk.scales[2 * owner + k / 2];
            scale[r] =
                decode_nvfp4_e4m3(static_cast<std::uint8_t>(word >> (16 * (k % 2) + 8 * half)));
        }
    }

    using Activation = unsigned;

    __device__ __forceinline__ Activation activation(const std::uint8_t* row, int step,
                                                     int slot) const {
        return load_vec<unsigned>(row + staged_unit_a8(step, slot) * 16 + 4 * (lane % 4));
    }

    __device__ __forceinline__ static void mma(float (&d)[4], const unsigned (&a)[kARegs],
                                               const Activation& b) {
        mma_fp8_e4m3_k16(d, a[0], a[1], b);
    }
};

// MXFP4G32 chunks, one m16n8k32 step per unit as F3A8Codec: step s multiplies unit (rho, s) of
// every row, lane c supplying its codes 8c..8c+7 (MMA slot 4c+i <- code 8c+i, slot 16+4c+i <-
// code 8c+4+i, i < 4). Before the transpose a lane's four blocks of a row are its unit's code
// words 0..3 (codes 8j..8j+7, one nibble each); the block scale is the unit's UE8M0 byte s as the
// FP32 2^(s - 127), exact.
struct Mxfp4A8Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeMxfp4ChunkBytes);
    static constexpr int kCodeOffset = 128;
    static constexpr int kSteps      = 4;
    static constexpr int kARegs      = 4;       // m16n8k32 E4M3 A fragment
    const std::uint8_t* tile_chunks  = nullptr; // chunk 0 of this warp's tile
    int lane                         = 0;

    struct Chunk {
        uint4 scales;         // the quad's scale bytes: word s = lane 4 g + s's, byte k = row rho_k
        unsigned words[4][4]; // [code word j][unit k]
    };

    struct Prepared {
        unsigned scales[4];   // [step s]: the UE8M0 scales of unit (rho_k, s) in byte k
        unsigned codes[4][4]; // [row k][step s]: codes 8c..8c+7 of unit (rho_k, s), one per nibble
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
        const std::uint8_t* source = tile_chunks + static_cast<std::int64_t>(q) * kChunkBytes;
        chunk.scales = __ldcg(reinterpret_cast<const uint4*>(source + 16 * (lane / 4)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unpack(__ldcg(reinterpret_cast<const uint4*>(source + kCodeOffset +
                                                         16 * (kWarpSize * j + lane))),
                   chunk.words[j]);
        }
    }

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk.scales[0] = loaded.scales.x;
        chunk.scales[1] = loaded.scales.y;
        chunk.scales[2] = loaded.scales.z;
        chunk.scales[3] = loaded.scales.w;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned blocks[4] = {loaded.words[0][k], loaded.words[1][k], loaded.words[2][k],
                                  loaded.words[3][k]};
            quad_transpose(blocks, lane % 4);
#pragma unroll
            for (int step = 0; step < kSteps; ++step) { chunk.codes[k][step] = blocks[step]; }
        }
    }

    // Rows rho_{2f} (a0, a2) and rho_{2f+1} (a1, a3); a0, a1 hold codes 8c..8c+3 and a2, a3 codes
    // 8c+4..8c+7 of unit `step`; scale[r] is the block scale of row rho_{2f+r}.
    __device__ __forceinline__ void fragment(const Prepared& chunk, int step, int frag,
                                             unsigned (&a)[kARegs], float (&scale)[2]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int k         = 2 * frag + r;
            const unsigned word = chunk.codes[k][step];
            a[r]                = nvfp4_codes_to_fp8(word);
            a[r + 2]            = nvfp4_codes_to_fp8(word >> 16);
            scale[r]            = __uint_as_float(((chunk.scales[step] >> (8 * k)) & 0xFFU) << 23);
        }
    }

    // B operand of `step` for the token slot whose staged chunk row starts at `row`: chunk K
    // offsets 32 step + 8 c .. + 7.
    using Activation = uint2;

    __device__ __forceinline__ Activation activation(const std::uint8_t* row, int step,
                                                     int slot) const {
        const int c = lane % 4;
        return load_vec<uint2>(row + staged_unit_a8(2 * step + c / 2, slot) * 16 + 8 * (c % 2));
    }

    __device__ __forceinline__ static void mma(float (&d)[4], const unsigned (&a)[kARegs],
                                               const Activation& b) {
        mma_fp8_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.x, b.y);
    }
};

// FP8_E4M3FN_ROW_BF16S row-major matrices (a MoeSharedCodec::Fp8RowScale shared expert). Chunk
// (r, q) of the record layout is read from the matrices themselves: the lane's local rows rho_k =
// g + 8 k are the matrix rows fp8_shared_rows names, K offsets 128 q + kappa. Expanded A values
// are the exact E4M3 codes (widened exactly to BF16 for A16); the BF16 row multipliers stay
// outside the MMAs and scale each row's FP32 sum in matmul_item's epilogue.

// A16: as the record codecs, lane c supplies K 32 c .. 32 c + 31 of each of its rows; step s takes
// bytes 4 s .. 4 s + 3 (K 32 c + 4 s + {0,1} for a0/a1, + {2,3} for a2/a3).
struct Fp8RowCodec {
    const std::uint8_t* rows[4]{}; // row rho_k at K offset 32 c of chunk 0

    struct Chunk {
        uint4 words[4][2]; // [row k][half]: K 32 c + 16 half .. + 15
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const auto* source = reinterpret_cast<const uint4*>(rows[k] + kChunkK * q);
            chunk.words[k][0]  = __ldcg(source);
            chunk.words[k][1]  = __ldcg(source + 1);
        }
    }

    using Prepared = Chunk;

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk = loaded;
    }

    __device__ __forceinline__ void fragment(const Chunk& chunk, int step, int frag,
                                             unsigned (&a)[4]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            unsigned words[4];
            unpack(chunk.words[2 * frag + r][step / 4], words);
            const unsigned word = words[step % 4];
            a[r]                = fp8_e4m3x2_to_bf16x2_bits(word);
            a[r + 2]            = fp8_e4m3x2_to_bf16x2_bits(word >> 16);
        }
    }
};

// A8: one m16n8k32 step per 32 K as F3A8Codec (lane c supplies chunk K 32 s + 8 c .. + 7, slots
// 4c..4c+3 then 16+4c..16+4c+3); the codes are the A operand unchanged and every block scale is 1.
struct Fp8RowA8Codec {
    static constexpr int kSteps = 4;
    static constexpr int kARegs = 4;
    const std::uint8_t* rows[4]{}; // row rho_k at K offset 8 c of chunk 0
    int lane = 0;

    struct Chunk {
        uint2 codes[4][kSteps]; // [row k][step s]
    };

    __device__ __forceinline__ void load(Chunk& chunk, int q) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int step = 0; step < kSteps; ++step) {
                chunk.codes[k][step] =
                    __ldcg(reinterpret_cast<const uint2*>(rows[k] + kChunkK * q + 32 * step));
            }
        }
    }

    using Prepared = Chunk;

    __device__ __forceinline__ void prepare(const Chunk& loaded, Prepared& chunk) const {
        chunk = loaded;
    }

    __device__ __forceinline__ void fragment(const Prepared& chunk, int step, int frag,
                                             unsigned (&a)[kARegs], float (&scale)[2]) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            a[r]     = chunk.codes[2 * frag + r][step].x;
            a[r + 2] = chunk.codes[2 * frag + r][step].y;
            scale[r] = 1.0F;
        }
    }

    using Activation = uint2;

    __device__ __forceinline__ Activation activation(const std::uint8_t* row, int step,
                                                     int slot) const {
        const int c = lane % 4;
        return load_vec<uint2>(row + staged_unit_a8(2 * step + c / 2, slot) * 16 + 8 * (c % 2));
    }

    __device__ __forceinline__ static void mma(float (&d)[4], const unsigned (&a)[kARegs],
                                               const Activation& b) {
        mma_fp8_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.x, b.y);
    }
};

// The expert table holds record addresses as integers by contract.
__device__ __forceinline__ std::uint8_t* table_address(std::uint64_t bits) {
    return reinterpret_cast<std::uint8_t*>(bits); // NOLINT(performance-no-int-to-ptr)
}

// --- Expert matmul kernel ----------------------------------------------------------------------

// The jobs one matmul launch serves, as ranges of the job table: every job, the jobs before the
// deferred ones (job_count[0]), or the deferred ones [job_count[0], job_count[1]).
enum class JobRange : std::uint8_t { All, Resident, Deferred };

// Activations of a launch: A16 reads `activations`; A8 reads `activation_codes` (E4M3, same row
// layout) and `activation_scales` (one FP32 per row): GateUp x_codes/x_scales, Down
// gated_codes/gated_scales.
struct MatmulParams {
    const std::uint16_t* activations     = nullptr; // GateUp: x [T][H]; Down: gated [ST][I]
    const std::uint8_t* activation_codes = nullptr;
    const float* activation_scales       = nullptr;
    const std::uint8_t* shared_record    = nullptr; // NVFP4G16 record, 256-byte aligned
    const float* shared_matrix_scales    = nullptr; // [3]
    const std::uint64_t* expert_table    = nullptr;
    const std::uint64_t* deferred = nullptr; // Deferred range: untagged slot or span addresses
    JobRange range                = JobRange::All;
    const float* matrix_scales    = nullptr;
    const std::int32_t* sorted    = nullptr;
    const MoeJob* jobs            = nullptr;
    MoeJobSchedule* schedule      = nullptr;
    int launch                    = 0;       // index of this launch's next_item counter
    const float* route_weights    = nullptr; // GateUp only
    const float* shared_scale     = nullptr; // GateUp only
    float* weights                = nullptr; // [ST] by sorted position: GateUp output, Down input
    std::uint16_t* gated          = nullptr; // GateUp output
    // Down output, exactly one non-null: FP32 rows for calls of at most 48 tokens, else BF16 rows
    // (moe_bf16_contributions).
    float* contributions              = nullptr;
    std::uint16_t* contributions_bf16 = nullptr;
    F3Lut books[2]{};        // A16 GateUp: gate, up; Down: down twice
    F3Fp8Lut fp8_books[2]{}; // A8, as books
    // MoeSharedCodec::Fp8RowScale shared expert: gate, up, down.
    MoeSharedFp8Matrix shared_fp8[3]{};
};

// The matrix rows of the lane's local rows rho_k = g + 8 k (k in [0,4)) of 32-row tile `tile` of
// an Fp8RowScale shared expert, and their BF16 row multipliers as FP32. GateUp: rho < 16 (k < 2) is
// gate row 16 tile + rho, rho >= 16 up row 16 tile + rho - 16; Down: down row 32 tile + rho. The
// row offsets are I64 (rows x K stays below 2^31 at registered shapes, but costs nothing).
template <MoeGeometry G, Matrix M>
__device__ __forceinline__ void fp8_shared_rows(const MoeSharedFp8Matrix (&shared)[3], int tile,
                                                int g, const std::uint8_t* (&rows)[4],
                                                float (&multipliers)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int rho                   = g + 8 * k;
        const MoeSharedFp8Matrix matrix = M == Matrix::Down ? shared[2] : shared[rho < 16 ? 0 : 1];
        const int row  = M == Matrix::Down ? kTileRows * tile + rho : 16 * tile + rho % 16;
        rows[k]        = matrix.codes + static_cast<std::int64_t>(row) * MatrixShape<G, M>::kK;
        multipliers[k] = __bfloat162float(__ushort_as_bfloat16(__ldg(matrix.multipliers + row)));
    }
}

// Activation unit u (8 BF16 at chunk K offset 8u) of token slot n is stored at unit position
// u ^ ((u >> 2) & 2) ^ (n & 1) of its chunk row. A B-fragment load (below) has the eight lanes of
// one shared-memory phase read units 4c + h (c = 0..3) of two adjacent slots; the swizzle maps
// them to eight distinct 16-byte bank groups.
__device__ __forceinline__ int staged_unit(int unit, int slot) {
    return unit ^ ((unit >> 2) & 2) ^ (slot & 1);
}

// Multiplies one prepared weight chunk with the staged activations of the first Blocks column
// blocks (buffer: this warp's chunk in the current stage; slot n's row at (n & P::kStagedSlotMask)
// * P::kRowBytes, a mask that keeps bit 0, so the swizzle parity of a slot and its row agree) into
// acc. A16: BF16 m16n8k16 steps accumulate in place. A8: each step's MMA starts from zero and its
// FP32 partial is added to acc times the row's block scale, in ascending step (K) order.
template <class P, MoeActivationProfile A, int C, int Blocks, class Codec>
__device__ __forceinline__ void
multiply_chunk(const Codec& codec, const typename Codec::Prepared& chunk,
               const std::uint8_t* buffer, float (&acc)[2][C / 8][4]) {
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int g    = lane / 4;
    if constexpr (A == kA16) {
        const int c = lane % 4;
#pragma unroll
        for (int pair = 0; pair < kStepsPerChunk / 2; ++pair) {
            uint4 b[Blocks];
#pragma unroll
            for (int n = 0; n < Blocks; ++n) {
                const int slot = n * 8 + g;
                b[n] = load_vec<uint4>(buffer + (slot & P::kStagedSlotMask) * P::kRowBytes +
                                       staged_unit(4 * c + pair, slot) * 16);
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int step = 2 * pair + half;
#pragma unroll
                for (int frag = 0; frag < 2; ++frag) {
                    unsigned a[4];
                    codec.fragment(chunk, step, frag, a);
#pragma unroll
                    for (int n = 0; n < Blocks; ++n) {
                        mma_bf16(acc[frag][n][0], acc[frag][n][1], acc[frag][n][2], acc[frag][n][3],
                                 a[0], a[1], a[2], a[3], half != 0 ? b[n].z : b[n].x,
                                 half != 0 ? b[n].w : b[n].y);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int step = 0; step < Codec::kSteps; ++step) {
            typename Codec::Activation b[Blocks];
#pragma unroll
            for (int n = 0; n < Blocks; ++n) {
                const int slot = n * 8 + g;
                b[n] = codec.activation(buffer + (slot & P::kStagedSlotMask) * P::kRowBytes, step,
                                        slot);
            }
#pragma unroll
            for (int frag = 0; frag < 2; ++frag) {
                unsigned a[Codec::kARegs];
                float scale[2];
                codec.fragment(chunk, step, frag, a, scale);
#pragma unroll
                for (int n = 0; n < Blocks; ++n) {
                    float partial[4] = {};
                    Codec::mma(partial, a, b[n]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[frag][n][j] = fmaf(partial[j], scale[j / 2], acc[frag][n][j]);
                    }
                }
            }
        }
    }
}

// Runs the K loop of one CTA for one codec over the first Blocks eight-token column blocks and
// leaves each warp's partial sums in acc[.][0, Blocks) (the other blocks stay zero).
//
// Pipeline: the CTA's threads stage the activations (A16 BF16 x or gated, A8 their E4M3 codes) of
// KW chunks for the first 8 * Blocks token slots per stage with 16-byte cp.async copies into
// kBuffers rotating buffers (zero-filled for empty slots); each iteration waits for its stage,
// then a block barrier publishes it and retires the buffer the previous iteration read before the
// next stage is issued into it. Warp (kw, rw) computes chunk stage * KW + kw of tile
// tile_group * RW + rw; its weights come straight from global memory into registers, one chunk
// ahead. With more than one stage, thread 0 claims the CTA's next work item into `ticket` at the
// last stage (moe_expert_matmul_kernel), so the atomic's latency overlaps that stage's MMAs; a
// single-stage plan claims after the K loop instead, so that a CTA stalled on a slow record does
// not hold its next item.
template <MoeGeometry G, Matrix M, int C, MoeActivationProfile A, int Blocks, class Codec>
__device__ __forceinline__ void accumulate(const Codec& codec, const MatmulParams& p,
                                           std::uint8_t* stages, const int* columns,
                                           float (&acc)[2][C / 8][4], int& ticket) {
    using P       = Plan<G, M, C, A>;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw  = (tid / kWarpSize) % P::kWarpsK;
    static_assert(Blocks >= 1 && Blocks <= C / 8);
    // Only the first 8 * Blocks token slots are staged and multiplied.
    constexpr int kStageTasks = Blocks * 8 * P::kWarpsK * P::kChunkUnits;
    const auto* source_rows   = [&] {
        if constexpr (A == kA16) {
            return reinterpret_cast<const std::uint8_t*>(p.activations);
        } else {
            return p.activation_codes;
        }
    }();
    constexpr std::int64_t kSourceRowBytes =
        static_cast<std::int64_t>(P::Shape::kK) * (A == kA16 ? sizeof(std::uint16_t) : 1);

    const auto load_stage = [&](int buffer, int stage) {
        std::uint8_t* base = stages + buffer * P::kStageBytes;
#pragma unroll
        for (int task = tid; task < kStageTasks; task += P::kThreads) {
            const int slot   = task / (P::kWarpsK * P::kChunkUnits);
            const int within = task % (P::kWarpsK * P::kChunkUnits);
            const int chunk  = within / P::kChunkUnits;
            const int unit   = within % P::kChunkUnits;
            const int column = columns[slot];
            const std::uint8_t* source =
                source_rows + static_cast<std::int64_t>(column < 0 ? 0 : column) * kSourceRowBytes +
                (stage * P::kWarpsK + chunk) * P::kChunkRowBytes + unit * 16;
            const int position = A == kA16 ? staged_unit(unit, slot) : staged_unit_a8(unit, slot);
            cp_async_zfill<16, Cache::cg>(base + slot * P::kRowBytes + chunk * P::kChunkRowBytes +
                                              position * 16,
                                          source, column < 0 ? 0 : 16);
        }
    };

    typename Codec::Prepared current;
    typename Codec::Chunk next;
    codec.load(next, kw);
    if constexpr (P::kBuffers == 1) {
        load_stage(0, 0);
        cp_commit();
    } else {
#pragma unroll
        for (int stage = 0; stage < P::kBuffers - 1; ++stage) {
            load_stage(stage, stage);
            cp_commit();
        }
    }

#pragma unroll 1
    for (int stage = 0; stage < P::kStages; ++stage) {
        const int q = stage * P::kWarpsK + kw;
        if constexpr (P::kBuffers == 1) {
            cp_wait<0>();
            __syncthreads();
        } else {
            cp_wait<P::kBuffers - 2>();
            __syncthreads();
            const int ahead = stage + P::kBuffers - 1;
            if (ahead < P::kStages) { load_stage(ahead % P::kBuffers, ahead); }
            cp_commit();
        }
        // The next chunk's loads are issued before this one is prepared, so their latency
        // overlaps the preparation and the MMAs.
        const typename Codec::Chunk loaded = next;
        if (stage + 1 < P::kStages) {
            codec.load(next, q + P::kWarpsK);
        } else if (P::kStages > 1 && tid == 0) {
            ticket = atomicAdd(&p.schedule->next_item[p.launch], 1);
        }
        codec.prepare(loaded, current);

        multiply_chunk<P, A, C, Blocks>(
            codec, current,
            stages + (stage % P::kBuffers) * P::kStageBytes + kw * P::kChunkRowBytes, acc);
    }
    cp_wait<0>();
    if constexpr (P::kStages == 1) {
        if (tid == 0) { ticket = atomicAdd(&p.schedule->next_item[p.launch], 1); }
    }
}

// Runs body.template operator()<Blocks>() with the fewest eight-token column blocks that cover
// count tokens, a power of two up to C / 8: MMAs and activation staging of empty blocks are
// skipped.
template <int C, class Body>
__device__ __forceinline__ void with_column_blocks(int count, Body&& body) {
    const int blocks = (count + 7) / 8;
    if constexpr (C >= 64) {
        if (blocks > 4) {
            body.template operator()<8>();
            return;
        }
    }
    if constexpr (C >= 32) {
        if (blocks > 2) {
            body.template operator()<4>();
            return;
        }
    }
    if (blocks > 1) {
        body.template operator()<2>();
        return;
    }
    body.template operator()<1>();
}

// One work item: job job_index (up to C assignments of one expert) and the RW 32-row tiles of tile
// group tile_group, on a CTA of KW * RW warps (P::kThreads). A deferred job reads its record at
// deferred[expert] with the codec of its table entry. Dynamic shared memory: kBuffers activation
// stages of C slots x KW chunks x 256 (A16) or 128 (A8) bytes (reused after the K loop, except by
// KW = 1 Down plans, as the FP32 reduction buffer [KW][C][RW*32 + 4]), the column table (C ints of
// source rows, -1 for an empty slot), then the slot table read by the epilogue: for A8 the C
// activation row scales, for Down the C sorted assignments and their weights (zero for an empty
// slot). Thread `slot`
// (C <= P::kThreads) loads its slot's table entries into registers before the K loop and stores
// them after it, so their global latency overlaps the K loop. Barriers: after the column table,
// one per stage, after the slot table, and unless the item stores directly one more after the
// reduction buffer is filled. The next item may start without a barrier: before its column-table
// barrier it writes only the column table, which this item last reads in the K loop's final
// activation staging; the slot table and the staging area are next written after that barrier,
// which every thread passes only after this item's epilogue. Each output of the job is written by
// exactly one thread.
//
// GateUp writes gated[begin + slot][16 tile + i] = BF16(SiLU(s_g g) * (s_u u)) for the 16
// intermediate rows of each tile (without a gate gated[begin + slot][32 tile + i] =
// BF16(act(s_u u)) for its 32), and in tile group 0 the slot's assignment weight (route_weights
// or shared_scale of its token and slot) to weights[begin + slot]; its setup waits for the sorted
// assignment anyway, and the weight load it then issues completes under the K loop. Down writes
// contributions[a][32 tile + row] = (s_d * acc) * w for sorted assignment a (s = the expert's
// matrix scales, the shared ones for the shared expert; w = weights[begin + slot]; for A8, acc is
// the sum already multiplied by its activation row scale), evaluated in FP32 and stored as FP32
// or, when the call stores BF16 contributions, rounded once to BF16 (round to nearest even). A
// KW = 1 Down plan (kDirectStore) stores each contribution from the thread whose MMA accumulators
// hold it, a BF16 one as a pair of adjacent rows after one shuffle; the other plans add the KW
// partial sums of an output (in ascending kw) through the reduction buffer, which also brings a
// GateUp tile's gate and up rows of one intermediate row to one thread.
//
// Thread 0 claims the CTA's next work item in the K loop's last stage and stores it to *claimed
// before the slot-table barrier, which publishes it.
template <MoeGeometry G, Matrix M, int C, MoeActivationProfile A>
__device__ __forceinline__ void matmul_item(const MatmulParams& p, int job_index, int tile_group,
                                            std::uint8_t* shared, int* claimed) {
    using P              = Plan<G, M, C, A>;
    constexpr int kSlots = GeometryFacts<G>::kSlots;
    const MoeJob job     = p.jobs[job_index];
    std::uint8_t* stages = shared;
    int* columns         = reinterpret_cast<int*>(shared + P::kStagingBytes);
    auto* row_scales     = reinterpret_cast<float*>(columns + C);                   // A8 only
    auto* assignments    = reinterpret_cast<int*>(row_scales + (A == kA8 ? C : 0)); // Down only
    auto* weights        = reinterpret_cast<float*>(assignments + C);               // Down only
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid % kWarpSize;
    const int warp       = tid / kWarpSize;
    const int kw         = warp % P::kWarpsK;
    const int rw         = warp / P::kWarpsK;
    const int tile       = tile_group * P::kWarpsRows + rw;
    const int g          = lane / 4;
    const int c          = lane % 4;

    float slot_row_scale = 0.0F;
    int slot_assignment  = 0;
    float slot_weight    = 0.0F;
    if (tid < C) {
        int column = -1;
        if (tid < job.count) {
            const int position = job.begin + tid;
            if constexpr (M == Matrix::GateUp) {
                const int assignment = p.sorted[position];
                const int token      = assignment / kSlots;
                const int token_slot = assignment % kSlots;
                column               = token;
                if (tile_group == 0) {
                    slot_weight = GeometryFacts<G>::kShared && token_slot == G.top_k
                                      ? p.shared_scale[token]
                                      : p.route_weights[token * G.top_k + token_slot];
                }
            } else {
                column          = position;
                slot_assignment = p.sorted[position];
                slot_weight     = p.weights[position];
            }
            if constexpr (A == kA8) { slot_row_scale = p.activation_scales[column]; }
        }
        columns[tid] = column;
    }
    __syncthreads();

    float acc[2][C / 8][4] = {};
    int ticket             = 0; // thread 0's claim
    // An Nvfp4Record shared expert is an NVFP4G16 record outside the table; a deferred record keeps
    // the codec tag of its table entry. Without F3 records in the geometry every record is read in
    // the geometry's base codec. An Fp8RowScale shared expert is read by the FP8 row codecs; its
    // row multipliers (1 for routed jobs) scale the sums in the epilogue.
    const bool shared_expert =
        GeometryFacts<G>::kShared && job.expert == GeometryFacts<G>::kSharedExpert;
    constexpr bool kFp8Shared = G.shared_codec == MoeSharedCodec::Fp8RowScale;
    float row_multipliers[4]  = {1.0F, 1.0F, 1.0F, 1.0F}; // rows rho_k, Fp8RowScale only
    std::uint64_t entry       = reinterpret_cast<std::uintptr_t>(p.shared_record);
    if (!shared_expert) {
        entry = p.expert_table[job.expert];
        if (p.range == JobRange::Deferred) { entry = p.deferred[job.expert] | (entry & 1U); }
    }
    const bool f3            = GeometryFacts<G>::kF3 && (entry & 1U) != 0;
    const std::int64_t chunk = f3 ? kMoeF3ChunkBytes : GeometryFacts<G>::kBaseChunkBytes;
    const std::int64_t first =
        (P::Shape::kFirstChunk + static_cast<std::int64_t>(tile) * P::Shape::kChunks) * chunk;
    // Integer address arithmetic: an Fp8RowScale shared job has no record (entry 0) and never
    // reads source.
    const std::uint8_t* source =
        table_address((entry & ~std::uint64_t{1}) + static_cast<std::uint64_t>(first));
    const auto run_codec = [&](const auto& codec) {
        with_column_blocks<C>(job.count, [&]<int Blocks>() {
            accumulate<G, M, C, A, Blocks>(codec, p, stages, columns, acc, ticket);
        });
    };
    if constexpr (kFp8Shared) {
        if (shared_expert) {
            const std::uint8_t* rows[4];
            fp8_shared_rows<G, M>(p.shared_fp8, tile, g, rows, row_multipliers);
            if constexpr (A == kA16) {
                run_codec(Fp8RowCodec{
                    {rows[0] + 32 * c, rows[1] + 32 * c, rows[2] + 32 * c, rows[3] + 32 * c}});
            } else {
                run_codec(Fp8RowA8Codec{
                    {rows[0] + 8 * c, rows[1] + 8 * c, rows[2] + 8 * c, rows[3] + 8 * c}, lane});
            }
        } else {
            run_codec(std::conditional_t<A == kA16, Nvfp4Codec, Nvfp4A8Codec>{source, lane});
        }
    } else if constexpr (G.record_codecs == MoeRecordCodecs::Mxfp4G32) {
        run_codec(std::conditional_t<A == kA16, Mxfp4Codec, Mxfp4A8Codec>{source, lane});
    } else if constexpr (A == kA16) {
        if constexpr (GeometryFacts<G>::kF3) {
            if (f3) {
                run_codec(F3Codec{source, lane, {p.books[0], p.books[1]}});
            } else {
                run_codec(Nvfp4Codec{source, lane});
            }
        } else {
            run_codec(Nvfp4Codec{source, lane});
        }
    } else {
        if constexpr (GeometryFacts<G>::kF3) {
            if (f3) {
                run_codec(F3A8Codec{source, lane, {p.fp8_books[0], p.fp8_books[1]}});
            } else {
                run_codec(Nvfp4A8Codec{source, lane});
            }
        } else {
            run_codec(Nvfp4A8Codec{source, lane});
        }
    }

    if (tid == 0) { *claimed = ticket; }
    if constexpr (M == Matrix::GateUp) {
        if (tile_group == 0 && tid < job.count) { p.weights[job.begin + tid] = slot_weight; }
    }
    if (tid < C) {
        if constexpr (A == kA8) { row_scales[tid] = slot_row_scale; }
        if constexpr (M == Matrix::Down) {
            assignments[tid] = slot_assignment;
            weights[tid]     = slot_weight;
        }
    }
    __syncthreads();

    const float* scales = shared_expert
                              ? p.shared_matrix_scales
                              : p.matrix_scales + static_cast<std::int64_t>(job.expert) * 3;
    // Thread (g, c) holds rows 16 frag + g (+8 for j >= 2), i.e. rho_k for k = 2 frag + j / 2, and
    // slots 8 n + 2 c (+1 for odd j).
    const auto scaled_sum = [&](int frag, int n, int j) {
        float sum = acc[frag][n][j];
        if constexpr (kFp8Shared) { sum *= row_multipliers[2 * frag + j / 2]; }
        return A == kA8 ? sum * row_scales[8 * n + 2 * c + (j & 1)] : sum;
    };
    if constexpr (P::kDirectStore) {
        const float down_scale = scales[2];
        if (p.contributions_bf16 != nullptr) {
            // Lanes g and g ^ 1 (lane ^ 4) hold adjacent rows of the same slots. Even g keeps rows
            // g and 16 + g and receives g + 1 and 17 + g; odd g keeps 8 + g and 24 + g and
            // receives 7 + g and 23 + g. Each lane then stores two BF16 row pairs, at first_row
            // and first_row + 16, so one warp store writes rows 0..15 or 16..31 (32 bytes) of each
            // of four slots. The shuffle runs for every slot; empty slots hold zero (zero-filled
            // activations, weight zero) and are not stored.
            const bool odd      = (g & 1) != 0;
            const int first_row = (g & ~1) + (odd ? 8 : 0);
#pragma unroll
            for (int n = 0; n < C / 8; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int slot     = 8 * n + 2 * c + h;
                    const float weight = weights[slot];
                    unsigned bits[2][2]; // [frag][half]: row 16 frag + g + 8 half
#pragma unroll
                    for (int frag = 0; frag < 2; ++frag) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            bits[frag][half] = __bfloat16_as_ushort(__float2bfloat16_rn(
                                scaled_sum(frag, n, 2 * half + h) * down_scale * weight));
                        }
                    }
                    const unsigned sent =
                        odd ? bits[0][0] | (bits[1][0] << 16) : bits[0][1] | (bits[1][1] << 16);
                    const unsigned received = __shfl_xor_sync(kFullWarpMask, sent, 4);
                    const unsigned low      = received & 0xFFFFU;
                    const unsigned high     = received >> 16;
                    if (slot < job.count) {
                        std::uint16_t* out =
                            p.contributions_bf16 +
                            static_cast<std::int64_t>(assignments[slot]) * G.hidden +
                            tile * kTileRows + first_row;
                        store_vec(out, odd ? low | (bits[0][1] << 16) : bits[0][0] | (low << 16));
                        store_vec(out + 16,
                                  odd ? high | (bits[1][1] << 16) : bits[1][0] | (high << 16));
                    }
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < C / 8; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int slot = 8 * n + 2 * c + h;
                    if (slot < job.count) {
                        float* out = p.contributions +
                                     static_cast<std::int64_t>(assignments[slot]) * G.hidden +
                                     tile * kTileRows;
                        const float weight = weights[slot];
#pragma unroll
                        for (int frag = 0; frag < 2; ++frag) {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                out[16 * frag + g + 8 * half] =
                                    scaled_sum(frag, n, 2 * half + h) * down_scale * weight;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Partial sums to the reduction buffer. The 4-float row padding keeps these stores
        // conflict-free.
        auto* reduction = reinterpret_cast<float*>(stages);
#pragma unroll
        for (int frag = 0; frag < 2; ++frag) {
#pragma unroll
            for (int n = 0; n < C / 8; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row  = 16 * frag + g + 8 * (j / 2);
                    const int slot = 8 * n + 2 * c + (j & 1);
                    reduction[(kw * C + slot) * P::kReductionStride + rw * kTileRows + row] =
                        scaled_sum(frag, n, j);
                }
            }
        }
        __syncthreads();

        const auto reduced = [&](int slot, int local_row) {
            float sum = reduction[slot * P::kReductionStride + local_row];
#pragma unroll
            for (int part = 1; part < P::kWarpsK; ++part) {
                sum += reduction[(part * C + slot) * P::kReductionStride + local_row];
            }
            return sum;
        };
        if constexpr (M == Matrix::GateUp && GeometryFacts<G>::kGated) {
            const float gate_scale = scales[0];
            const float up_scale   = scales[1];
            constexpr int kRows    = P::kWarpsRows * 16;
            for (int task = tid; task < C * kRows; task += P::kThreads) {
                const int slot = task / kRows;
                if (slot >= job.count) { break; }
                const int row       = task % kRows;
                const int local_row = (row / 16) * kTileRows + row % 16;
                const float gate    = reduced(slot, local_row) * gate_scale;
                const float up      = reduced(slot, local_row + 16) * up_scale;
                p.gated[static_cast<std::int64_t>(job.begin + slot) * G.intermediate +
                        tile_group * kRows + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(silu(gate) * up));
            }
        } else if constexpr (M == Matrix::GateUp) {
            // Without a gate every tile row is an up row: local row r of warp rw is intermediate
            // row 32 (tile_group RW + rw) + r.
            const float up_scale = scales[1];
            constexpr int kRows  = P::kWarpsRows * kTileRows;
            for (int task = tid; task < C * kRows; task += P::kThreads) {
                const int slot = task / kRows;
                if (slot >= job.count) { break; }
                const int row = task % kRows;
                p.gated[static_cast<std::int64_t>(job.begin + slot) * G.intermediate +
                        tile_group * kRows + row] =
                    __bfloat16_as_ushort(
                        __float2bfloat16_rn(clamped_relu2(reduced(slot, row) * up_scale)));
            }
        } else {
            const float down_scale = scales[2];
            constexpr int kRows    = P::kWarpsRows * kTileRows;
            if (p.contributions_bf16 != nullptr) {
                // One BF16 pair of adjacent rows per task.
                constexpr int kPairs = kRows / 2;
                for (int task = tid; task < C * kPairs; task += P::kThreads) {
                    const int slot = task / kPairs;
                    if (slot >= job.count) { break; }
                    const int row      = 2 * (task % kPairs);
                    const float weight = weights[slot];
                    store_vec(p.contributions_bf16 +
                                  static_cast<std::int64_t>(assignments[slot]) * G.hidden +
                                  tile_group * kRows + row,
                              __floats2bfloat162_rn(reduced(slot, row) * down_scale * weight,
                                                    reduced(slot, row + 1) * down_scale * weight));
                }
            } else {
                for (int task = tid; task < C * kRows; task += P::kThreads) {
                    const int slot = task / kRows;
                    if (slot >= job.count) { break; }
                    const int row = task % kRows;
                    p.contributions[static_cast<std::int64_t>(assignments[slot]) * G.hidden +
                                    tile_group * kRows + row] =
                        reduced(slot, row) * down_scale * weights[slot];
                }
            }
        }
    }
}

// Grid: at most the CTAs resident at once (launch_matmul), block P::kThreads. The launch's work
// items are (job, tile group) pairs of its job range, w = (job - first) * kTileGroups + tile group
// for first = job_count[0] in the deferred range, else 0. Every item is claimed from the launch's
// next_item counter (a claim returning w < items takes item w): a CTA claims its first item on
// entry and each next one in its current item's last K stage (after the K loop for a single-stage
// plan), and exits once a claim passes the range's end, or on entry, before any claim or barrier,
// when the range is empty. Claims follow the K work, so a CTA held up by a slow record (mapped
// host memory) takes fewer items, and a CTA that starts
// late, behind a concurrent kernel's CTAs, finds the items already taken instead of owning any, as
// the hardware scheduler balances a grid of one CTA per item. The claim is broadcast through the
// shared `claimed`: thread 0 writes it before a barrier that precedes every thread's read, and the
// next write follows the next item's column-table barrier, after every thread's read.
template <class Geometry, Matrix M, int C, MoeActivationProfile A>
__global__ void __launch_bounds__(Plan<Geometry::kValue, M, C, A>::kThreads,
                                  Plan<Geometry::kValue, M, C, A>::kMinCtas)
    moe_expert_matmul_kernel(const __grid_constant__ MatmulParams p) {
    constexpr MoeGeometry G       = Geometry::kValue;
    using P                       = Plan<G, M, C, A>;
    const std::int32_t* job_count = p.schedule->job_count;
    const int first_job           = p.range == JobRange::Deferred ? job_count[0] : 0;
    const int end_job             = p.range == JobRange::Resident ? job_count[0] : job_count[1];
    const int items               = (end_job - first_job) * P::kTileGroups;
    if (items == 0) { return; }
    extern __shared__ __align__(16) std::uint8_t moe_shared[];
    __shared__ int claimed;
    if (threadIdx.x == 0) { claimed = atomicAdd(&p.schedule->next_item[p.launch], 1); }
    __syncthreads();
    for (int item = claimed; item < items; item = claimed) {
        matmul_item<G, M, C, A>(p, first_job + item / P::kTileGroups, item % P::kTileGroups,
                                moe_shared, &claimed);
    }
}

// --- Grouping kernel ---------------------------------------------------------------------------

// Exclusive prefix sum over the Warps * 32 threads of the block (Warps <= 32); total receives the
// block sum. scratch holds Warps + 1 ints. Contains three block barriers; every thread must call
// it.
template <int Warps>
__device__ int block_exclusive_sum(int value, int* scratch, int& total) {
    static_assert(Warps >= 1 && Warps <= kWarpSize);
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    int inclusive  = value;
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset *= 2) {
        const int lower = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += lower; }
    }
    if (lane == kWarpSize - 1) { scratch[warp] = inclusive; }
    __syncthreads();
    if (warp == 0) {
        const int warp_total = lane < Warps ? scratch[lane] : 0;
        int prefix           = warp_total;
#pragma unroll
        for (int offset = 1; offset < kWarpSize; offset *= 2) {
            const int lower = __shfl_up_sync(kFullWarpMask, prefix, offset);
            if (lane >= offset) { prefix += lower; }
        }
        if (lane < Warps) { scratch[lane] = prefix - warp_total; }
        if (lane == Warps - 1) { scratch[Warps] = prefix; }
    }
    __syncthreads();
    const int exclusive = scratch[warp] + inclusive - value;
    total               = scratch[Warps];
    __syncthreads();
    return exclusive;
}

// Expert e is local (or every expert is, with no bitset); bit e % 32 of word e / 32.
__device__ __forceinline__ bool is_local(const std::uint32_t* local_experts, int expert) {
    return local_experts == nullptr || ((local_experts[expert / 32] >> (expert % 32)) & 1U) != 0;
}

// Grid: one CTA of E threads (Flash-Next and Nano 512, Qwen4 256), W = E / 32 warps. Builds the
// stable expert grouping and the job table; with S slots (moe_experts_slots), assignment ids are
// a = S t + slot.
//
// Warp w walks the routed assignments r = k t + j of tokens [w * ceil(T/W), (w+1) * ceil(T/W)) in
// ascending r, 32 at a time; __match_any_sync groups the lanes holding one expert, so a lane's
// rank among earlier assignments of its expert in the warp is the running count plus the number of
// lower matching lanes. Shared memory counts[W][E] (Flash-Next 32 KiB, Qwen4 8 KiB) holds
// per-warp counts after the first walk and per-warp bases (exclusive over warps) after the plan
// phase, in which thread e owns routed expert e; the second walk scatters assignment S t + j to
// sorted[B + offset_e + base_{w,e} + rank], B = T with a shared expert, whose assignments S t + k
// occupy sorted[0, T) in token order, else 0. Jobs: the shared expert's ceil(T/C) first (if any),
// then each routed
// expert's ceil(n_e/C) in ascending expert order, those of deferred experts (deferred non-null and
// deferred[e] != 0) after all others; job_count[0] counts the jobs before the deferred ones and
// job_count[1] all jobs. The matmul launches' next_item counters are zeroed. With a local-expert
// bitset, routed assignments of non-local experts are not walked: they get no sorted position,
// job or contribution. The sorted order is a function of the ids alone, whatever W.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_group_kernel(const std::int32_t* __restrict__ expert_ids,
                     const std::uint64_t* __restrict__ deferred,
                     const std::uint32_t* __restrict__ local_experts, int tokens, int token_tile,
                     std::int32_t* __restrict__ sorted, MoeJob* __restrict__ jobs,
                     MoeJobSchedule* __restrict__ schedule) {
    constexpr MoeGeometry G     = Geometry::kValue;
    constexpr int kExperts      = G.experts;
    constexpr int kGroupThreads = kExperts;
    constexpr int kGroupWarps   = kGroupThreads / kWarpSize;
    constexpr int kSlots        = GeometryFacts<G>::kSlots;
    constexpr bool kShared      = GeometryFacts<G>::kShared;
    __shared__ int counts[kGroupWarps][G.experts];
    __shared__ int routed_offset[G.experts];
    __shared__ int scratch[kGroupWarps + 1];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
#pragma unroll
    for (int w = 0; w < kGroupWarps; ++w) { counts[w][tid] = 0; }
    __syncthreads();

    const int warp_tokens = (tokens + kGroupWarps - 1) / kGroupWarps;
    const int first       = min(tokens, warp * warp_tokens) * G.top_k;
    const int last        = min(tokens, (warp + 1) * warp_tokens) * G.top_k;
    const unsigned lower  = (1U << lane) - 1U;
    const int routed_base = kShared ? tokens : 0;
    const auto walk       = [&](bool scatter) {
        for (int base = first; base < last; base += kWarpSize) {
            const int r = base + lane;
            // Ids are promised in [0,E); the clamp only keeps a violation inside the tables.
            const int id         = r < last ? min(max(expert_ids[r], 0), kExperts - 1) : -1;
            const bool valid     = id >= 0 && is_local(local_experts, id);
            const int expert     = valid ? id : -1;
            const unsigned peers = __match_any_sync(kFullWarpMask, expert);
            if (valid && scatter) {
                const int rank = counts[warp][expert] + __popc(peers & lower);
                sorted[routed_base + routed_offset[expert] + rank] =
                    (r / G.top_k) * kSlots + r % G.top_k;
            }
            __syncwarp();
            if (valid && lane == kWarpSize - 1 - __clz(peers)) {
                counts[warp][expert] += __popc(peers);
            }
            __syncwarp();
        }
    };
    walk(false);
    __syncthreads();

    int assignments = 0;
#pragma unroll
    for (int w = 0; w < kGroupWarps; ++w) {
        const int count = counts[w][tid];
        counts[w][tid]  = assignments;
        assignments += count;
    }
    int unused            = 0;
    routed_offset[tid]    = block_exclusive_sum<kGroupWarps>(assignments, scratch, unused);
    const int expert_jobs = (assignments + token_tile - 1) / token_tile;
    const int shared_jobs = kShared ? (tokens + token_tile - 1) / token_tile : 0;
    const bool late       = deferred != nullptr && expert_jobs > 0 && deferred[tid] != 0;
    int resident_jobs     = 0;
    int late_jobs         = 0;
    const int resident_offset =
        block_exclusive_sum<kGroupWarps>(late ? 0 : expert_jobs, scratch, resident_jobs);
    const int late_offset =
        block_exclusive_sum<kGroupWarps>(late ? expert_jobs : 0, scratch, late_jobs);
    const int job_base = shared_jobs + (late ? resident_jobs + late_offset : resident_offset);
    for (int i = 0; i < expert_jobs; ++i) {
        jobs[job_base + i] = MoeJob{tid, routed_base + routed_offset[tid] + i * token_tile,
                                    min(token_tile, assignments - i * token_tile)};
    }
    for (int i = tid; i < shared_jobs; i += kGroupThreads) {
        jobs[i] = MoeJob{GeometryFacts<G>::kSharedExpert, i * token_tile,
                         min(token_tile, tokens - i * token_tile)};
    }
    if constexpr (kShared) {
        for (int t = tid; t < tokens; t += kGroupThreads) { sorted[t] = t * kSlots + G.top_k; }
    }
    if (tid == 0) {
        schedule->job_count[0] = shared_jobs + resident_jobs;
        schedule->job_count[1] = shared_jobs + resident_jobs + late_jobs;
    }
    if (tid < kMoeMatmulLaunches) { schedule->next_item[tid] = 0; }
    __syncthreads();
    walk(true);
}

// --- A8 activation quantization ----------------------------------------------------------------

constexpr int kQuantizeThreads = 256; // eight warps, one row per warp at a time
constexpr int kQuantizeWarps   = kQuantizeThreads / kWarpSize;

// Encodes one row of K BF16 values by moe_activation_quantize's codec on one warp: lane L reads the
// four-value groups i * 32 + L (8-byte loads, a warp covers 256 contiguous bytes per load) and
// keeps them in registers, the warp reduces max |x|, and the lane writes the four codes of each
// group. scale = max / 448 and x / scale are IEEE FP32 divisions (__fdiv_rn, independent of
// compiler flags); the conversion is cvt.rn.satfinite to E4M3, which rounds to nearest even,
// keeps the sign of a zero result and saturates to +-448. An all-zero row writes +0 codes and
// scale +0 without dividing.
template <int K>
__device__ __forceinline__ void quantize_row_a8(const std::uint16_t* row, std::uint8_t* codes,
                                                float* scale) {
    static_assert(K % (4 * kWarpSize) == 0);
    constexpr int kGroups = K / (4 * kWarpSize);
    const int lane        = static_cast<int>(threadIdx.x) % kWarpSize;
    uint2 raw[kGroups];
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        raw[i]            = load_vec<uint2>(row + (i * kWarpSize + lane) * 4);
        const float2 low  = bf16x2_bits_to_float2(raw[i].x);
        const float2 high = bf16x2_bits_to_float2(raw[i].y);
        maximum           = fmaxf(maximum, fmaxf(fabsf(low.x), fabsf(low.y)));
        maximum           = fmaxf(maximum, fmaxf(fabsf(high.x), fabsf(high.y)));
    }
    maximum           = warp_max(maximum);
    const float ratio = __fdiv_rn(maximum, 448.0F);
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        unsigned packed = 0;
        if (maximum > 0.0F) {
            const float2 low  = bf16x2_bits_to_float2(raw[i].x);
            const float2 high = bf16x2_bits_to_float2(raw[i].y);
            const auto pair0  = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                make_float2(__fdiv_rn(low.x, ratio), __fdiv_rn(low.y, ratio)), __NV_SATFINITE,
                __NV_E4M3));
            const auto pair1  = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                make_float2(__fdiv_rn(high.x, ratio), __fdiv_rn(high.y, ratio)), __NV_SATFINITE,
                __NV_E4M3));
            packed            = pair0 | (pair1 << 16);
        }
        store_vec(codes + (i * kWarpSize + lane) * 4, packed);
    }
    if (lane == 0) { *scale = ratio; }
}

// Grid ceil(T / 8), block 256: warp w of block b encodes x row 8 b + w of K = H values (rows past T
// are skipped).
template <int K>
__global__ void __launch_bounds__(kQuantizeThreads)
    moe_activation_quantize_kernel(const std::uint16_t* __restrict__ x,
                                   std::uint8_t* __restrict__ codes, float* __restrict__ scales,
                                   int tokens) {
    const int row =
        static_cast<int>(blockIdx.x) * kQuantizeWarps + static_cast<int>(threadIdx.x) / kWarpSize;
    if (row >= tokens) { return; }
    const auto offset = static_cast<std::int64_t>(row) * K;
    quantize_row_a8<K>(x + offset, codes + offset, scales + row);
}

// Grid: the range's job bound (launch_gated_quantize), block 256. Block b encodes the gated rows
// (K = I values each) of job first + b of the range (as moe_expert_matmul_kernel resolves it) when
// that job exists: warp w takes the job's positions begin + w, begin + w + 8, ... Runs after the
// range's gate|up launch, so exactly the rows the range's down launch reads are encoded.
template <int K>
__global__ void __launch_bounds__(kQuantizeThreads)
    moe_gated_quantize_kernel(const MoeJob* __restrict__ jobs,
                              const MoeJobSchedule* __restrict__ schedule, JobRange range,
                              const std::uint16_t* __restrict__ gated,
                              std::uint8_t* __restrict__ codes, float* __restrict__ scales) {
    const int first_job = range == JobRange::Deferred ? schedule->job_count[0] : 0;
    const int end_job =
        range == JobRange::Resident ? schedule->job_count[0] : schedule->job_count[1];
    const int job_index = first_job + static_cast<int>(blockIdx.x);
    if (job_index >= end_job) { return; }
    const MoeJob job = jobs[job_index];
    for (int slot = static_cast<int>(threadIdx.x) / kWarpSize; slot < job.count;
         slot += kQuantizeWarps) {
        const auto position = static_cast<std::int64_t>(job.begin + slot);
        quantize_row_a8<K>(gated + position * K, codes + position * K, scales + position);
    }
}

// --- Merge kernel ------------------------------------------------------------------------------

constexpr int kMergeThreads      = 128;
constexpr int kMergeRowsPerBlock = kMergeThreads * 4;

// Four consecutive contribution rows of one slot as FP32: one float4 load of FP32 rows (16-byte
// aligned), or one 8-byte load of BF16 rows widened exactly.
__device__ __forceinline__ float4 load_contribution_rows(const float* rows) {
    return load_vec<float4>(rows);
}

__device__ __forceinline__ float4 load_contribution_rows(const std::uint16_t* rows) {
    const uint2 bits  = load_vec<uint2>(rows);
    const float2 low  = bf16x2_bits_to_float2(bits.x);
    const float2 high = bf16x2_bits_to_float2(bits.y);
    return make_float4(low.x, low.y, high.x, high.y);
}

// The FP32 sum of four rows of one token's contributions, added in slot order. It starts as the
// first added value (not 0 + it, which would turn a -0 sum +0).
struct SlotOrderSum {
    float4 sum   = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    bool started = false;

    __device__ __forceinline__ void add(const float4& value) {
        if (!started) {
            sum     = value;
            started = true;
            return;
        }
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    }
};

// Grid: (ceil(H / 512), T) (Flash-Next 5, Qwen4 4, Nano 2 row blocks); block 128. Thread i of
// block (b, t) sums rows 512 b + 4 i .. +3 (when below H) of the contributions of token t
// (Contribution float or BF16 bits, the call's store) in FP32 in slot order: every routed slot, or
// with a local-expert bitset only the slots of local experts, then any shared slot. An ordinary
// call rounds each sum once to BF16 into y; a local-partial call stores it as FP32.
template <class Geometry, class Contribution>
__global__ void __launch_bounds__(kMergeThreads)
    moe_merge_kernel(const Contribution* __restrict__ contributions,
                     const std::int32_t* __restrict__ expert_ids,
                     const std::uint32_t* __restrict__ local_experts, std::uint16_t* __restrict__ y,
                     float* __restrict__ partial) {
    constexpr MoeGeometry G = Geometry::kValue;
    static_assert(G.hidden % 4 == 0);
    const int token = static_cast<int>(blockIdx.y);
    const int row =
        static_cast<int>(blockIdx.x) * kMergeRowsPerBlock + static_cast<int>(threadIdx.x) * 4;
    if (row >= G.hidden) { return; }
    const Contribution* source =
        contributions + static_cast<std::int64_t>(token) * GeometryFacts<G>::kSlots * G.hidden +
        row;
    SlotOrderSum total;
    const auto add = [&](int slot) { total.add(load_contribution_rows(source + slot * G.hidden)); };
#pragma unroll
    for (int slot = 0; slot < G.top_k; ++slot) {
        if (local_experts == nullptr) {
            add(slot);
        } else {
            // The same clamp as moe_group_kernel, so a slot is added exactly when it was computed.
            const int id = min(max(expert_ids[token * G.top_k + slot], 0), G.experts - 1);
            if (is_local(local_experts, id)) { add(slot); }
        }
    }
    if constexpr (GeometryFacts<G>::kShared) { add(G.top_k); }
    const float4 sum = total.sum;
    if (partial != nullptr) {
        store_vec(partial + static_cast<std::int64_t>(token) * G.hidden + row, sum);
        return;
    }
    const __nv_bfloat162 low  = __floats2bfloat162_rn(sum.x, sum.y);
    const __nv_bfloat162 high = __floats2bfloat162_rn(sum.z, sum.w);
    store_vec(y + static_cast<std::int64_t>(token) * G.hidden + row,
              make_uint2(*reinterpret_cast<const unsigned*>(&low),
                         *reinterpret_cast<const unsigned*>(&high)));
}

// --- Decode route ------------------------------------------------------------------------------
//
// Calls that moe_experts_decode_route admits (Qwen4 calls of at most four tokens: decode up to
// four lanes, or verification of up to three drafts at one lane) skip the grouping kernel, the
// work queue and the merge kernel. Their k T routed assignments fit one warp, so every warp
// derives its expert group from expert_ids itself (decode_group), and each CTA serves one (group,
// tile): its warps load all of their weight chunks into registers before the first barrier, so a
// tile's bytes are in flight at once where the queued kernels hold one chunk ahead per warp. The
// arithmetic is the contract's as the queued kernels compute it: the same codecs and BF16 MMA
// steps (multiply_chunk), the gated product rounded once to BF16, and FP32 contributions summed in
// slot order (SlotOrderSum) by the last CTA to finish a down row tile, which rounds y once to
// BF16. Only the K association differs (each warp's chunks, then the warps in ascending order),
// which the contract leaves free between token extents.
//
// Both kernels launch as programmatic dependents and trigger their own dependents only after
// their wait, so a launched down CTA knows that every gate|up CTA passed its wait and therefore
// that everything before gate|up in stream order completed (moe_route included, whatever its own
// trigger): it reads expert_ids and its routed records before waiting for gated. Before its wait a
// gate|up CTA reads only the immutable shared expert.

// MMA columns of a decode tile: token t is column t (see DecodePlan::kStagedSlotMask).
constexpr int kDecodeColumns = 8;
static_assert(kMoeDecodeMaxTokens <= kDecodeColumns &&
              (kMoeDecodeMaxTokens & (kMoeDecodeMaxTokens - 1)) == 0);

// The decode CTA of one matrix: gate|up splits each tile's chunks over eight warps (Qwen4: two
// chunks each), down gives each chunk its own warp (Qwen4: four). Activations are staged once for
// the whole K, kMoeDecodeMaxTokens rows of kRowBytes in multiply_chunk's swizzled unit order (rows
// at or past T zero); the reduction holds each warp's partial sums of the call's tokens.
template <MoeGeometry G, Matrix M>
struct DecodePlan {
    using Shape                         = MatrixShape<G, M>;
    static constexpr int kWarps         = M == Matrix::GateUp ? 8 : Shape::kChunks;
    static constexpr int kThreads       = kWarps * kWarpSize;
    static constexpr int kChunksPerWarp = Shape::kChunks / kWarps;
    // At most 128 registers per thread (64K per SM): two gate|up or four down CTAs per SM, so at
    // T = 1 each grid (9 groups: 288 gate|up, 576 down CTAs) runs in one wave on 170 SMs.
    static constexpr int kMinCtas  = 65536 / (kThreads * 128);
    static constexpr int kRowBytes = Shape::kChunks * kChunkK * 2;
    // Rows of the call's tokens only: MMA column n reads row n & 3, so columns 4..7 repeat
    // columns 0..3, and every column at or past T is computed but never stored.
    static constexpr int kStagedSlotMask  = kMoeDecodeMaxTokens - 1;
    static constexpr int kStageBytes      = kMoeDecodeMaxTokens * kRowBytes;
    static constexpr int kReductionStride = kTileRows + 4; // floats per token; conflict-free stores
    static_assert(moe_experts_decode_geometry(G) &&
                  MatrixShape<G, Matrix::Down>::kTiles <= kMoeMaxRowTiles);
    static_assert(Shape::kChunks % kWarps == 0);
    static_assert(kStageBytes + kWarps * kMoeDecodeMaxTokens * kReductionStride * 4 <= 48 * 1024);
};

// The expert group of one decode CTA: group 0 is the shared expert (every token, slot k), group
// 1 + r the r-th distinct routed expert in the order of its lowest assignment a = k t + j. Token t
// reaches the expert through the slots of bit set slots[t] (empty: the token does not use it).
// A token's k ids are distinct by contract, so a routed set holds at most one slot; a repeated id
// gives it several, each served as its own assignment as the queued route serves it. groups
// counts the call's groups (1 + its distinct routed experts).
struct DecodeGroup {
    int expert   = 0;
    bool present = false;
    int groups   = 0;
    unsigned slots[kMoeDecodeMaxTokens]{};

    // slots[token] for a runtime token: a compare chain keeps the array in registers.
    [[nodiscard]] __device__ __forceinline__ unsigned slots_of(int token) const {
        unsigned result = 0;
#pragma unroll
        for (int t = 0; t < kMoeDecodeMaxTokens; ++t) {
            if (t == token) { result = slots[t]; }
        }
        return result;
    }
};

// Every lane of the warp must call it. Lane a reads assignment a = k t + j; ids are clamped to
// [0,E) as moe_group_kernel clamps them, and lanes past the k T assignments hold distinct negative
// values that match nothing. The leader of an expert is its lowest lane, and group 1 + r's leader
// is the leading lane with r leading lanes below it.
template <MoeGeometry G>
__device__ __forceinline__ DecodeGroup decode_group(const std::int32_t* expert_ids, int tokens,
                                                    int group) {
    static_assert(kMoeDecodeMaxTokens * G.top_k <= kWarpSize && G.top_k < kWarpSize);
    const int lane        = static_cast<int>(threadIdx.x) % kWarpSize;
    const int assignments = tokens * G.top_k;
    const int id = lane < assignments ? min(max(expert_ids[lane], 0), G.experts - 1) : -1 - lane;
    const unsigned peers   = __match_any_sync(kFullWarpMask, id);
    const bool leads       = lane < assignments && __ffs(static_cast<int>(peers)) - 1 == lane;
    const unsigned leaders = __ballot_sync(kFullWarpMask, leads);
    DecodeGroup result;
    result.groups = 1 + __popc(leaders);
    if (group == 0) {
        result.expert  = GeometryFacts<G>::kSharedExpert;
        result.present = true;
#pragma unroll
        for (int t = 0; t < kMoeDecodeMaxTokens; ++t) {
            result.slots[t] = t < tokens ? 1U << G.top_k : 0U;
        }
        return result;
    }
    result.present       = group < result.groups;
    const unsigned below = (1U << lane) - 1U;
    const unsigned target =
        __ballot_sync(kFullWarpMask, leads && __popc(leaders & below) == group - 1);
    const int leader            = target != 0 ? __ffs(static_cast<int>(target)) - 1 : 0;
    result.expert               = __shfl_sync(kFullWarpMask, id, leader);
    const unsigned leader_peers = __shfl_sync(kFullWarpMask, peers, leader);
    const unsigned members      = result.present ? leader_peers : 0U;
#pragma unroll
    for (int t = 0; t < kMoeDecodeMaxTokens; ++t) {
        result.slots[t] = (members >> (G.top_k * t)) & ((1U << G.top_k) - 1U);
    }
    return result;
}

// Operands of the decode route (MoeExpertsOperands and the workspace it uses).
struct DecodeParams {
    const std::uint16_t* x            = nullptr; // [T][H]
    const std::int32_t* expert_ids    = nullptr;
    const float* route_weights        = nullptr;
    const float* shared_scale         = nullptr;
    const std::uint64_t* expert_table = nullptr;
    const float* matrix_scales        = nullptr;
    const float* shared_matrix_scales = nullptr;
    MoeSharedFp8Matrix shared_fp8[3]{}; // MoeSharedCodec::Fp8RowScale
    std::uint16_t* gated     = nullptr; // [ST][I] by assignment
    float* contributions     = nullptr; // [ST][H] by assignment, FP32
    std::uint16_t* y         = nullptr; // [T][H]
    MoeJobSchedule* schedule = nullptr; // arrivals, one per down row tile
    int tokens               = 0;
};

// The tile's work after its warps' chunks are loaded: stage the activations (gate|up: x of every
// token; down: the gated row of each token's assignment to the group, zero for other tokens) with
// one cp.async group and one barrier, multiply the chunks, reduce the warps' partial sums
// (row_multipliers scale each lane's rows rho_k = g + 8 k for an Fp8RowScale shared expert, 1
// otherwise), then write the gated rows (gate|up) or the contributions; the last down CTA of the
// row tile then sums the tile's contributions into y. scales are the group's three matrix scales.
template <MoeGeometry G, Matrix M, class Codec>
__device__ __forceinline__ void
decode_tile(const DecodeParams& p, const Codec& codec,
            const typename Codec::Chunk (&chunks)[DecodePlan<G, M>::kChunksPerWarp],
            const DecodeGroup& group, int tile, const float (&row_multipliers)[4],
            const float* scales, std::uint8_t* stage,
            float (*reduction)[kMoeDecodeMaxTokens][DecodePlan<G, M>::kReductionStride]) {
    using P              = DecodePlan<G, M>;
    using Shape          = typename P::Shape;
    constexpr int kSlots = GeometryFacts<G>::kSlots;
    constexpr int kUnits = kChunkK * 2 / 16; // 16-byte units of one staged chunk row
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid / kWarpSize;
    const int lane       = tid % kWarpSize;
    const int g          = lane / 4;
    const int c          = lane % 4;

    for (int task = tid; task < kMoeDecodeMaxTokens * Shape::kChunks * kUnits;
         task += P::kThreads) {
        const int column = task / (Shape::kChunks * kUnits);
        const int chunk  = task / kUnits % Shape::kChunks;
        const int unit   = task % kUnits;
        // A zero-filled row (column at or past T, or a token without the expert) copies no bytes
        // from x's first row.
        const std::uint16_t* rows = p.x;
        std::int64_t row          = 0;
        int bytes                 = 0;
        if (column < p.tokens) {
            const unsigned slots = group.slots_of(column);
            if constexpr (M == Matrix::GateUp) {
                row   = static_cast<std::int64_t>(column) * G.hidden;
                bytes = 16;
            } else if (slots != 0) {
                // Every slot of the set holds the same gated row; the lowest one is read.
                rows  = p.gated;
                row   = static_cast<std::int64_t>(column * kSlots + __ffs(static_cast<int>(slots)) -
                                                  1) *
                        G.intermediate;
                bytes = 16;
            }
        }
        cp_async_zfill<16, Cache::cg>(stage + column * P::kRowBytes + chunk * kChunkK * 2 +
                                          staged_unit(unit, column) * 16,
                                      rows + row + chunk * kChunkK + unit * 8, bytes);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    float acc[2][1][4] = {};
#pragma unroll
    for (int i = 0; i < P::kChunksPerWarp; ++i) {
        const int chunk = i * P::kWarps + warp;
        typename Codec::Prepared prepared;
        codec.prepare(chunks[i], prepared);
        multiply_chunk<P, kA16, kDecodeColumns, 1>(codec, prepared, stage + chunk * kChunkK * 2,
                                                   acc);
    }
    // Lane (g, c) holds rows 16 frag + g + 8 (j / 2) of columns 2 c + (j & 1).
#pragma unroll
    for (int frag = 0; frag < 2; ++frag) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int column = 2 * c + (j & 1);
            if (column < kMoeDecodeMaxTokens) {
                reduction[warp][column][16 * frag + g + 8 * (j / 2)] =
                    acc[frag][0][j] * row_multipliers[2 * frag + j / 2];
            }
        }
    }
    __syncthreads();
    const auto reduced = [&](int column, int row) {
        float sum = reduction[0][column][row];
#pragma unroll
        for (int part = 1; part < P::kWarps; ++part) { sum += reduction[part][column][row]; }
        return sum;
    };

    if constexpr (M == Matrix::GateUp) {
        // Rows 0..15 of the tile are gate rows 16 tile + r, rows 16..31 the matching up rows.
        if (tid < kMoeDecodeMaxTokens * 16) {
            const int token = tid / 16;
            const int row   = tid % 16;
            unsigned slots  = group.slots_of(token);
            if (slots != 0) {
                const float gate = reduced(token, row) * scales[0];
                const float up   = reduced(token, row + 16) * scales[1];
                const std::uint16_t gated =
                    __bfloat16_as_ushort(__float2bfloat16_rn(silu(gate) * up));
                for (; slots != 0; slots &= slots - 1) {
                    const int slot           = __ffs(static_cast<int>(slots)) - 1;
                    p.gated[static_cast<std::int64_t>(token * kSlots + slot) * G.intermediate +
                            16 * tile + row] = gated;
                }
            }
        }
    } else {
        __shared__ bool last;
        for (int task = tid; task < kMoeDecodeMaxTokens * kTileRows; task += P::kThreads) {
            const int token = task / kTileRows;
            const int row   = task % kTileRows;
            unsigned slots  = group.slots_of(token);
            if (slots != 0) {
                const float scaled = reduced(token, row) * scales[2];
                for (; slots != 0; slots &= slots - 1) {
                    const int slot     = __ffs(static_cast<int>(slots)) - 1;
                    const float weight = slot == G.top_k ? p.shared_scale[token]
                                                         : p.route_weights[token * G.top_k + slot];
                    p.contributions[static_cast<std::int64_t>(token * kSlots + slot) * G.hidden +
                                    kTileRows * tile + row] = scaled * weight;
                }
            }
        }
        // The last CTA of the row tile reads the other groups' contributions: each CTA's stores
        // are fenced before its arrival, and the last one fences again before reading through L2.
        __threadfence();
        __syncthreads();
        if (tid == 0) { last = atomicAdd(p.schedule->arrivals + tile, 1) == group.groups - 1; }
        __syncthreads();
        if (!last) { return; }
        __threadfence();
        constexpr int kQuads = kTileRows / 4;
        if (tid < kMoeDecodeMaxTokens * kQuads) {
            const int token = tid / kQuads;
            const int row   = kTileRows * tile + 4 * (tid % kQuads);
            if (token < p.tokens) {
                const float* source =
                    p.contributions + static_cast<std::int64_t>(token) * kSlots * G.hidden + row;
                SlotOrderSum total;
#pragma unroll
                for (int slot = 0; slot < kSlots; ++slot) {
                    total.add(__ldcg(reinterpret_cast<const float4*>(source + slot * G.hidden)));
                }
                const __nv_bfloat162 low  = __floats2bfloat162_rn(total.sum.x, total.sum.y);
                const __nv_bfloat162 high = __floats2bfloat162_rn(total.sum.z, total.sum.w);
                store_vec(p.y + static_cast<std::int64_t>(token) * G.hidden + row,
                          make_uint2(*reinterpret_cast<const unsigned*>(&low),
                                     *reinterpret_cast<const unsigned*>(&high)));
            }
        }
    }
}

// Grid (1 + min(E, k T)) x tiles (gate|up: I / 16 tiles of 16 gate and 16 up rows, Qwen4 32;
// down: H / 32 row tiles, Qwen4 64), block DecodePlan::kThreads; CTA b serves group b / tiles and
// tile b % tiles. Group 0 (the shared expert, an Fp8RowScale expert at every geometry the route
// admits) loads its chunks before the PDL wait; a routed CTA learns its expert from expert_ids
// (gate|up after the wait, down before it), exits if the call has fewer groups, and loads its
// record's chunks. Gate|up CTA 0 zeroes the down row tiles' arrival counters after its wait, so
// no earlier kernel still uses them; the down kernel touches them only after its own wait.
template <class Geometry, Matrix M>
__global__ void __launch_bounds__(DecodePlan<Geometry::kValue, M>::kThreads,
                                  DecodePlan<Geometry::kValue, M>::kMinCtas)
    moe_decode_kernel(const __grid_constant__ DecodeParams p) {
    constexpr MoeGeometry G             = Geometry::kValue;
    using P                             = DecodePlan<G, M>;
    using Shape                         = typename P::Shape;
    constexpr float kUnitMultipliers[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    __shared__ __align__(16) std::uint8_t stage[P::kStageBytes];
    __shared__ float reduction[P::kWarps][kMoeDecodeMaxTokens][P::kReductionStride];
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid % kWarpSize;
    const int warp  = tid / kWarpSize;
    const int g     = lane / 4;
    const int c     = lane % 4;
    const int group = static_cast<int>(blockIdx.x) / Shape::kTiles;
    const int tile  = static_cast<int>(blockIdx.x) % Shape::kTiles;
    const auto wait = [&] {
        pdl::wait_for_dependencies();
        if (tid == 0) { pdl::trigger_dependents(); }
    };
    const auto load = [&](const auto& codec, auto& chunks) {
#pragma unroll
        for (int i = 0; i < P::kChunksPerWarp; ++i) { codec.load(chunks[i], i * P::kWarps + warp); }
    };

    if (group == 0) {
        const std::uint8_t* rows[4];
        float row_multipliers[4];
        fp8_shared_rows<G, M>(p.shared_fp8, tile, g, rows, row_multipliers);
        const Fp8RowCodec codec{
            {rows[0] + 32 * c, rows[1] + 32 * c, rows[2] + 32 * c, rows[3] + 32 * c}};
        Fp8RowCodec::Chunk chunks[P::kChunksPerWarp];
        load(codec, chunks);
        wait();
        if constexpr (M == Matrix::GateUp) {
            if (blockIdx.x == 0) {
                for (int index = tid; index < kMoeMaxRowTiles; index += P::kThreads) {
                    p.schedule->arrivals[index] = 0;
                }
            }
        }
        decode_tile<G, M>(p, codec, chunks, decode_group<G>(p.expert_ids, p.tokens, 0), tile,
                          row_multipliers, p.shared_matrix_scales, stage, reduction);
        return;
    }
    if constexpr (M == Matrix::GateUp) { wait(); }
    const DecodeGroup routes = decode_group<G>(p.expert_ids, p.tokens, group);
    if (!routes.present) {
        if constexpr (M == Matrix::Down) { wait(); }
        return;
    }
    const std::uint64_t entry = p.expert_table[routes.expert];
    const std::int64_t first =
        (Shape::kFirstChunk + static_cast<std::int64_t>(tile) * Shape::kChunks) *
        kMoeNvfp4ChunkBytes;
    const Nvfp4Codec codec{
        table_address((entry & ~std::uint64_t{1}) + static_cast<std::uint64_t>(first)), lane};
    Nvfp4Codec::Chunk chunks[P::kChunksPerWarp];
    load(codec, chunks);
    if constexpr (M == Matrix::Down) { wait(); }
    decode_tile<G, M>(p, codec, chunks, routes, tile, kUnitMultipliers,
                      p.matrix_scales + static_cast<std::int64_t>(routes.expert) * 3, stage,
                      reduction);
}

// --- Launch ------------------------------------------------------------------------------------

F3Lut make_f3_lut(std::uint32_t book) {
    // BF16 bits of the E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    constexpr std::uint16_t kMagnitudes[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0,
                                              0x4000, 0x4040, 0x4080, 0x40C0};
    F3Lut lut{};
    for (int entry = 0; entry < 8; ++entry) {
        const std::uint32_t nibble = (book >> (4 * entry)) & 0xFU;
        const std::uint32_t bits =
            kMagnitudes[nibble & 0x7U] | ((nibble & 0x8U) != 0 ? 0x8000U : 0U);
        lut.lo[entry / 4] |= (bits & 0xFFU) << (8 * (entry % 4));
        lut.hi[entry / 4] |= (bits >> 8) << (8 * (entry % 4));
    }
    return lut;
}

F3Fp8Lut make_f3_fp8_lut(std::uint32_t book) {
    // E4M3 bits of the E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    constexpr std::uint8_t kMagnitudes[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
    F3Fp8Lut lut{};
    for (int entry = 0; entry < 8; ++entry) {
        const std::uint32_t nibble = (book >> (4 * entry)) & 0xFU;
        const std::uint32_t bits = kMagnitudes[nibble & 0x7U] | ((nibble & 0x8U) != 0 ? 0x80U : 0U);
        (entry < 4 ? lut.lo : lut.hi) |= bits << (8 * (entry % 4));
    }
    return lut;
}

// CTAs of one instantiation resident on the device at once, queried once (after raising its
// dynamic shared-memory limit where it needs more than the default 48 KiB). The product runs on one
// device, the current one at the first call.
template <class Geometry, Matrix M, int C, MoeActivationProfile A>
std::int64_t one_wave_ctas() {
    using P                        = Plan<Geometry::kValue, M, C, A>;
    constexpr auto kernel          = moe_expert_matmul_kernel<Geometry, M, C, A>;
    static const std::int64_t ctas = [] {
        if constexpr (P::kSharedBytes > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            P::kSharedBytes));
        }
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, P::kThreads,
                                                                 P::kSharedBytes));
        if (per_sm < 1) { throw std::logic_error("moe_experts: a matmul CTA does not fit an SM"); }
        int device          = 0;
        int multiprocessors = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(
            cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
        return static_cast<std::int64_t>(per_sm) * multiprocessors;
    }();
    return ctas;
}

// Launches one matmul over a job range of at most max_jobs jobs. The grid is the work-item bound
// or one wave of resident CTAs, whichever is smaller: CTAs find no item past the range's real
// ones and exit, and finished CTAs claim the items past the grid (moe_expert_matmul_kernel), so
// the cost follows the real job count rather than the bound.
template <class Geometry, Matrix M, int C, MoeActivationProfile A>
void launch_matmul(const MatmulParams& params, std::int32_t max_jobs, cudaStream_t stream) {
    using P                  = Plan<Geometry::kValue, M, C, A>;
    const std::int64_t bound = static_cast<std::int64_t>(max_jobs) * P::kTileGroups;
    const auto blocks = static_cast<unsigned>(std::min(bound, one_wave_ctas<Geometry, M, C, A>()));
    moe_expert_matmul_kernel<Geometry, M, C, A>
        <<<blocks, P::kThreads, P::kSharedBytes, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, Matrix M>
void launch_matmul(const MatmulParams& params, MoeActivationProfile profile,
                   std::int32_t token_tile, std::int32_t max_jobs, cudaStream_t stream) {
    if (profile == kA8) {
        launch_matmul<Geometry, M, 64, kA8>(params, max_jobs, stream);
        return;
    }
    switch (token_tile) {
    case 16:
        launch_matmul<Geometry, M, 16, kA16>(params, max_jobs, stream);
        return;
    case 32:
        launch_matmul<Geometry, M, 32, kA16>(params, max_jobs, stream);
        return;
    case 64:
        launch_matmul<Geometry, M, 64, kA16>(params, max_jobs, stream);
        return;
    default:
        throw std::logic_error("moe_experts: unsupported token tile");
    }
}

// Encodes the gated rows of a range's jobs, at most max_jobs of them (moe_gated_quantize_kernel).
template <class Geometry>
void launch_gated_quantize(const MoeExpertsWorkspace& workspace, JobRange range,
                           std::int32_t max_jobs, cudaStream_t stream) {
    moe_gated_quantize_kernel<Geometry::kValue.intermediate>
        <<<static_cast<unsigned>(max_jobs), kQuantizeThreads, 0, stream>>>(
            workspace.jobs, workspace.schedule, range, workspace.gated, workspace.gated_codes,
            workspace.gated_scales);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_activation_quantize(const std::uint16_t* x, std::uint8_t* codes, float* scales,
                                std::int32_t tokens, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>((tokens + kQuantizeWarps - 1) / kQuantizeWarps);
    moe_activation_quantize_kernel<K>
        <<<blocks, kQuantizeThreads, 0, stream>>>(x, codes, scales, tokens);
    CUDA_CHECK(cudaGetLastError());
}

// The decode route's two launches (moe_decode_kernel), each a programmatic dependent of the
// preceding kernel. Every group index below 1 + min(E, k T) gets a CTA per tile; a CTA past the
// call's groups exits after reading expert_ids.
template <class Geometry>
void launch_decode(const MoeExpertsOperands& operands, const MoeExpertsWorkspace& workspace,
                   cudaStream_t stream) {
    constexpr MoeGeometry G = Geometry::kValue;
    DecodeParams params;
    params.x                    = operands.x;
    params.expert_ids           = operands.expert_ids;
    params.route_weights        = operands.route_weights;
    params.shared_scale         = operands.shared_scale;
    params.expert_table         = operands.expert_table;
    params.matrix_scales        = operands.matrix_scales;
    params.shared_matrix_scales = operands.shared_matrix_scales;
    std::copy(operands.shared_fp8.begin(), operands.shared_fp8.end(), params.shared_fp8);
    params.gated         = workspace.gated;
    params.contributions = workspace.contributions;
    params.y             = operands.y;
    params.schedule      = workspace.schedule;
    params.tokens        = operands.tokens;
    const auto groups = static_cast<unsigned>(1 + std::min(G.experts, G.top_k * operands.tokens));
    const auto launch = [&]<Matrix M>() {
        using P = DecodePlan<G, M>;
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dim3(groups * static_cast<unsigned>(MatrixShape<G, M>::kTiles)),
                              dim3(P::kThreads), 0, stream},
            moe_decode_kernel<Geometry, M>, params));
    };
    launch.template operator()<Matrix::GateUp>();
    launch.template operator()<Matrix::Down>();
}

template <class Geometry>
void launch_experts(const MoeExpertsOperands& operands, const MoeExpertsWorkspace& workspace,
                    cudaStream_t stream) {
    constexpr MoeGeometry G      = Geometry::kValue;
    const std::int32_t tokens    = operands.tokens;
    const MoeActivationProfile a = operands.profile;
    if constexpr (moe_experts_decode_geometry(G)) {
        if (moe_experts_decode_route(G, tokens, a, operands.deferred_slots != nullptr,
                                     operands.local_experts != nullptr)) {
            launch_decode<Geometry>(operands, workspace, stream);
            return;
        }
    }
    const std::int32_t token_tile = moe_experts_token_tile(tokens, a);
    const std::int32_t max_jobs   = moe_experts_max_jobs(G, tokens, token_tile);

    moe_group_kernel<Geometry><<<1, G.experts, 0, stream>>>(
        operands.expert_ids, operands.deferred_slots, operands.local_experts, tokens, token_tile,
        workspace.sorted, workspace.jobs, workspace.schedule);
    CUDA_CHECK(cudaGetLastError());
    if (a == kA8) {
        launch_activation_quantize<G.hidden>(operands.x, workspace.x_codes, workspace.x_scales,
                                             tokens, stream);
    }

    MatmulParams params;
    params.expert_table  = operands.expert_table;
    params.deferred      = operands.deferred_slots;
    params.matrix_scales = operands.matrix_scales;
    params.shared_record = operands.shared_record;
    std::copy(operands.shared_fp8.begin(), operands.shared_fp8.end(), params.shared_fp8);
    params.shared_matrix_scales = operands.shared_matrix_scales;
    params.sorted               = workspace.sorted;
    params.jobs                 = workspace.jobs;
    params.schedule             = workspace.schedule;
    params.route_weights        = operands.route_weights;
    params.shared_scale         = operands.shared_scale;
    params.weights              = workspace.weights;
    params.gated                = workspace.gated;
    params.contributions        = workspace.contributions;
    params.contributions_bf16   = workspace.contributions_bf16;

    // Without a deferral one gate|up and one down launch serve every job. With one, the shared and
    // resident experts' jobs run first, overlapping the copies that fill the deferred records on
    // the caller's other stream; the stream then waits for `deferred_ready` and runs the deferred
    // jobs, which are at most the routed jobs. A8 encodes each range's gated rows between its
    // gate|up and down launches. The F3 books are read only by geometries with F3 records.
    const F3Lut gate_up_books[2]        = {make_f3_lut(operands.f3_books[0]),
                                           make_f3_lut(operands.f3_books[1])};
    const F3Lut down_book               = make_f3_lut(operands.f3_books[2]);
    const F3Fp8Lut gate_up_fp8_books[2] = {make_f3_fp8_lut(operands.f3_books[0]),
                                           make_f3_fp8_lut(operands.f3_books[1])};
    const F3Fp8Lut down_fp8_book        = make_f3_fp8_lut(operands.f3_books[2]);
    const auto run_range                = [&](JobRange range, std::int32_t jobs_bound) {
        // Counters 0 and 1 serve the first range's launches, 2 and 3 the deferred range's.
        const int launch         = range == JobRange::Deferred ? 2 : 0;
        params.range             = range;
        params.activations       = operands.x;
        params.activation_codes  = workspace.x_codes;
        params.activation_scales = workspace.x_scales;
        params.books[0]          = gate_up_books[0];
        params.books[1]          = gate_up_books[1];
        params.fp8_books[0]      = gate_up_fp8_books[0];
        params.fp8_books[1]      = gate_up_fp8_books[1];
        params.launch            = launch;
        launch_matmul<Geometry, Matrix::GateUp>(params, a, token_tile, jobs_bound, stream);
        if (a == kA8) { launch_gated_quantize<Geometry>(workspace, range, jobs_bound, stream); }
        params.activations       = workspace.gated;
        params.activation_codes  = workspace.gated_codes;
        params.activation_scales = workspace.gated_scales;
        params.books[0]          = down_book;
        params.books[1]          = down_book;
        params.fp8_books[0]      = down_fp8_book;
        params.fp8_books[1]      = down_fp8_book;
        params.launch            = launch + 1;
        launch_matmul<Geometry, Matrix::Down>(params, a, token_tile, jobs_bound, stream);
    };
    if (operands.deferred_slots == nullptr) {
        run_range(JobRange::All, max_jobs);
    } else {
        run_range(JobRange::Resident, max_jobs);
        CUDA_CHECK(cudaStreamWaitEvent(stream, operands.deferred_ready, 0));
        run_range(JobRange::Deferred, max_jobs - moe_experts_shared_jobs(G, tokens, token_tile));
    }

    const dim3 merge_grid((G.hidden + kMergeRowsPerBlock - 1) / kMergeRowsPerBlock,
                          static_cast<unsigned>(tokens));
    if (workspace.contributions_bf16 != nullptr) {
        moe_merge_kernel<Geometry><<<merge_grid, kMergeThreads, 0, stream>>>(
            workspace.contributions_bf16, operands.expert_ids, operands.local_experts, operands.y,
            operands.partial);
    } else {
        moe_merge_kernel<Geometry><<<merge_grid, kMergeThreads, 0, stream>>>(
            workspace.contributions, operands.expert_ids, operands.local_experts, operands.y,
            operands.partial);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void moe_activation_quantize_launch(const MoeGeometry& geometry, const std::uint16_t* x,
                                    std::uint8_t* codes, float* scales, std::int32_t tokens,
                                    cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertsGeometries, geometry, "moe_activation_quantize", [&]<class Geometry>() {
            launch_activation_quantize<Geometry::kValue.hidden>(x, codes, scales, tokens, stream);
        });
}

void moe_experts_launch(const MoeExpertsOperands& operands, const MoeExpertsWorkspace& workspace,
                        cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertsGeometries, operands.geometry, "moe_experts",
        [&]<class Geometry>() { launch_experts<Geometry>(operands, workspace, stream); });
}

} // namespace ninfer::ops::detail
