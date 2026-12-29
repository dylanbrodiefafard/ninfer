#include "ninfer/ops/moe_helper_experts.h"

#include "ops/r9700/moe_helper_common.h"
#include "ops/r9700/moe_helper_experts_grouped.h"
#include "ops/r9700/moe_mxfp4_decode.h"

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
using detail::e4m3_to_float;
using detail::hip_check;
using detail::lds_barrier;
using detail::record_address;
using detail::RecordBytes;
using detail::silu;
using detail::U32x2;
using detail::U32x4;
using detail::wave_lds_sync;
using detail::wmma;
using detail::WmmaBf16;
using detail::WmmaF32;

// --- Geometry ----------------------------------------------------------------------------------
//
// This file holds the public wrapper and the persistent route of calls with max_tokens <= 48
// (decode and narrow verify rounds); larger calls (wide verify rounds and prefill) take the
// grouped route (moe_helper_experts_grouped.hip). One launch serves the whole call. Its work items
// are (job, row block) pairs, where a job is one expert with every compact-token route entry
// naming it. A workgroup of four wave32 waves computes one item; each wave computes one *slice*:
// one 32-row tile of a record plane over consecutive 128-K chunks, for the job's tokens. The
// prologue, item claims, merges and exit are common to both geometries; FlashNextRoute and
// NanoRoute give each its items.
//
// Flash-Next (H 2560, I 640, gated; slices of five chunks, K = 640):
//   gate|up item (job, tile r in [0,40)): wave w takes chunks 5w..5w+4 of gate|up tile r (gate
//     and up rows 16r..16r+15, K = 640w..640w+639); the four K quarters are summed in the
//     workgroup and the item writes gated = BF16(SiLU(s_g G x) * (s_u U x)) for its 16
//     intermediate rows.
//   down item (job, group d in [0,20)): wave w takes down tile 4d + w (rows 128d + 32w ..+31)
//     over the full K = 640 and writes each route's FP32 contribution s_d w_j (D gated).
//
// Nano (H 768, I 4096, no gate; see "Nano items"):
//
//   up item (job, group u in [0,32)): wave w takes up tile 4u + w (up rows 128u + 32w ..+31) over
//     the full K = 768 (six chunks) and writes gated = BF16(act(s_u U x)) for its 32 rows.
//   down item (job, tile d in [0,24)): wave w takes chunks 8w..8w+7 of down tile d (rows 32d ..+31,
//     K = 1024w..1024w+1023); the four K quarters are summed in the workgroup and the item writes
//     each route's FP32 contribution s_d w_j (D gated).
//
// Items are claimed in order from one counter: every gate|up item (job-major), then every down
// item (job-major), with the jobs ordered by descending token count, so the items that compute
// longest start first and the call ends on one-token items. A down item needs its job's
// gate|up items complete; since those were claimed earlier by running workgroups, which never wait
// on later items, the wait cannot deadlock whatever the residency.
//
// A Flash-Next slice runs one of two paths, chosen per job by its token count (calls with
// max_tokens below kWmmaMinTokens run SIMT only; see moe_helper_experts_kernel):
//   SIMT (fewer than kWmmaMinTokens tokens): the wave holds all five chunks' record bytes in
//     registers and, per token, decodes each row and accumulates v_dot2 products against the
//     token's activations staged in LDS. Decode work scales with the tokens.
//   WMMA (kWmmaMinTokens or more): per 16-token block, each row is decoded once into an LDS tile
//     and multiplied with BF16 WMMA against activations read from global memory (multiply_wmma).
// Both planes run the same multiply code (run_item). A route's contribution is the FP32 down
// output times its weight; contributions are summed per token in route-slot order by the down
// item that completes them (no float atomics).
//
// The call streams its records once (stream_record), while x, the gated rows and the
// contributions it reuses stay in the L2.

constexpr int kWaveSize      = 32;
constexpr int kWaves         = 4;
constexpr int kThreads       = kWaves * kWaveSize;
constexpr int kRoutes        = kMoeHelperRoutesPerToken;
constexpr int kSliceChunks   = 5;
constexpr int kSliceK        = kSliceChunks * 128;  // 640
constexpr int kGateUpTiles   = 40;                  // gate|up items per job
constexpr int kDownGroups    = 20;                  // down items per job, four tiles each
constexpr int kStageRowBytes = kSliceK * 2;         // one token's staged BF16 activations
constexpr int kStageUnits    = kStageRowBytes / 16; // 16-byte units of one staged row
// Jobs of at least this many tokens take the WMMA path, fewer the SIMT path. Measured on the
// R9700 (F3 records, bench/ops/r9700/moe_helper_experts_bench.hip): WMMA wins from three tokens
// per expert when a call's bytes are small (latency-bound), but in throughput-bound calls (T = 48,
// ~240 experts) jobs of three to five tokens run faster on SIMT, whose five-chunk register
// prefetch pipelines memory better than WMMA's two-chunk ring.
constexpr int kWmmaMinTokens = 6;
constexpr int kWmmaTokens    = 16; // tokens of one WMMA block (the M extent)
// WMMA B tile of one 32-K unit: 16 rows of 32 BF16 at an 80-byte stride (16 bytes of padding
// spread the 16 rows a B-fragment read touches over distinct banks), then FP32 scales [16][2].
constexpr int kTileRowBytes    = 80;
constexpr int kTileScaleOffset = 16 * kTileRowBytes;
// Per-wave LDS scratch: the SIMT stage (one token, 1280 bytes) or the WMMA tile (1408 bytes),
// then a gate|up item's FP32 partial sums [16 tokens][32 rows] (2048 bytes) in the same bytes.
constexpr int kWaveScratchBytes = kWmmaTokens * 32 * 4;
static_assert(kStageRowBytes <= kWaveScratchBytes &&
              kTileScaleOffset + 16 * 2 * 4 <= kWaveScratchBytes);
constexpr int kDownPlaneChunk       = static_cast<int>(kMoeGateUpChunks);
constexpr std::uint32_t kInvalidKey = 0xFFFFFFFFU;

static_assert(kGateUpTiles * 20 == kMoeGateUpChunks && kDownGroups * kWaves * 5 == kMoeDownChunks);
static_assert(kWaves * kSliceK == kMoeHidden && kSliceK == kMoeIntermediate);
// Sort key: expert (9 bits) above the route entry index e = 10 t + j (9 bits).
static_assert(kMoeHelperExperts <= 512 && kMoeHelperPersistentMaxTokens * kRoutes <= 512);

// Byte-permute tables of one 8-entry BF16 book: byte v of {lo[1]:lo[0]} and {hi[1]:hi[0]} is the
// low and high byte of entry v.
struct Lut {
    std::uint32_t lo[2];
    std::uint32_t hi[2];
};

// E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 as BF16 bits.
constexpr std::uint16_t kE2m1Bf16[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0,
                                        0x4000, 0x4040, 0x4080, 0x40C0};

constexpr Lut make_lut(std::uint32_t book) {
    Lut lut{};
    for (int v = 0; v < 8; ++v) {
        const std::uint32_t nibble = (book >> (4 * v)) & 0xFU;
        const std::uint32_t bits   = kE2m1Bf16[nibble & 7U] | ((nibble & 8U) != 0 ? 0x8000U : 0U);
        lut.lo[v / 4] |= (bits & 0xFFU) << (8 * (v % 4));
        lut.hi[v / 4] |= (bits >> 8) << (8 * (v % 4));
    }
    return lut;
}

// The identity book (entry v = E2M1 nibble v): its first half is the E2M1 magnitude table.
constexpr Lut kE2m1Magnitudes = make_lut(0x76543210U);

// One job: an expert and its route entries, sorted positions [begin, begin + count).
struct alignas(16) Job {
    std::uint64_t entry; // expert-table entry: record address | codec
    std::int32_t expert;
    std::uint16_t begin;
    std::uint16_t count;
};

// Dynamic LDS of one workgroup, for max_tokens Tm:
//   scratch [kWaves][kWaveScratchBytes]: each wave's SIMT stage or WMMA tile, then a gate|up
//           item's partial sums. During the prologue it holds the sort keys U32 [10 N rounded
//           up to a multiple of four], from byte kJobKeyOffset the job order keys U32 [jobs
//           rounded up to a multiple of four], and from byte kExpertWordOffset one word per
//           expert U64 [512]: its entry count (then its first sorted position) in bits 48..63
//           and the tokens naming it in bits 0..47.
//   jobs    Job [10 Tm]
//   sorted  U16 [10 Tm]: route entry indices e = 10 t + j, grouped by expert, ascending e within
//   mask    U16 [Tm]: bit j set when entry j of token t is active
//   merges  U16 [Tm]: tokens one down item completes
struct LdsLayout {
    int jobs;
    int sorted;
    int mask;
    int merges;
    int bytes;
};

constexpr int align16(int bytes) { return (bytes + 15) / 16 * 16; }

constexpr LdsLayout lds_layout(int max_tokens) {
    const int routes = kRoutes * max_tokens;
    LdsLayout layout{};
    layout.jobs   = kWaves * kWaveScratchBytes;
    layout.sorted = layout.jobs + routes * static_cast<int>(sizeof(Job));
    layout.mask   = layout.sorted + align16(routes * 2);
    layout.merges = layout.mask + align16(max_tokens * 2);
    layout.bytes  = layout.merges + align16(max_tokens * 2);
    return layout;
}

constexpr int kMaxRoutes        = kRoutes * kMoeHelperPersistentMaxTokens;
constexpr int kJobKeyOffset     = 2048;
constexpr int kExpertWordOffset = 4096;
static_assert(kMaxRoutes % 4 == 0 && kMaxRoutes * 4 <= kJobKeyOffset &&
              kJobKeyOffset + kMaxRoutes * 4 <= kExpertWordOffset &&
              kExpertWordOffset + kMoeHelperExperts * 8 <= kWaves * kWaveScratchBytes);
// An expert word: the token mask in bits 0..47, the count or position in bits 48..63.
constexpr int kExpertCountShift = 48;
static_assert(kMoeHelperPersistentMaxTokens <= kExpertCountShift && kMaxRoutes < (1 << 16));

// Device workspace for max_tokens Tm (offsets from the base, 256-byte aligned):
//   control        U32 [3]: work-item claims, workgroup exits, and at Nano 1 while a call runs
//   job_done       U32 [10 Tm]: completed gate|up items per job
//   merge          U32 [Tm][Route::kDownItems]: completed route contributions per (token, down
//                  item index)
//   gated          BF16 [10 Tm][I]: the down projection's inputs by sorted position
//   contributions  FP32 [10 Tm][H]: route contributions by entry index e
struct WorkspaceLayout {
    std::size_t job_done;
    std::size_t merge;
    std::size_t gated;
    std::size_t contributions;
    std::size_t bytes;
};

// The control word MoeHelperExpertsWorkspace::busy() names.
constexpr std::size_t kBusyWord = 2;

constexpr std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

template <class Route>
constexpr WorkspaceLayout workspace_layout(std::int32_t max_tokens) {
    const auto routes = static_cast<std::size_t>(kRoutes) * static_cast<std::size_t>(max_tokens);
    WorkspaceLayout layout{};
    layout.job_done = 256;
    layout.merge    = layout.job_done + align256(routes * 4);
    layout.gated =
        layout.merge + align256(static_cast<std::size_t>(max_tokens) * Route::kDownItems * 4);
    layout.contributions = layout.gated + align256(routes * Route::kGeometry.intermediate * 2);
    layout.bytes         = layout.contributions + align256(routes * Route::kGeometry.hidden * 4);
    return layout;
}

struct Params {
    const std::int32_t* tokens;
    const std::uint16_t* x;
    const std::int32_t* experts;
    const float* weights;
    const std::uint64_t* expert_table;
    const float* matrix_scales;
    void* y;
    MoeHelperOutputDtype output_dtype;
    std::uint64_t* signal_flag; // null: no completion signal
    const std::uint64_t* signal_value;
    std::uint32_t* control;
    std::uint32_t* job_done;
    std::uint32_t* merge;
    std::uint16_t* gated;
    float* contributions;
    Lut books[3]; // gate, up, down
    std::int32_t max_tokens;
    LdsLayout lds;
};

// --- Synchronization -----------------------------------------------------------------------------
//
// Cross-workgroup publication (gated rows before job_done, contributions before the merge
// counters) is an agent-scope release fence in every thread followed by a workgroup barrier,
// after which one thread performs the release (or acq_rel) RMW. That is correct only because the
// gfx12 lowering of the release fence makes each wave wait for its own stores (s_wait_storecnt 0)
// before the barrier, so the RMW follows every wave's stores, not only its own thread's; the
// acquiring side's agent-scope acquire fence lowers to global_inv, so no workgroup reads gated
// rows or contributions from a stale cache line. Both lowerings were checked in the gfx1201 ISA of
// this kernel (ROCm core-10.0, AMD clang 23); a toolchain that weakens either breaks the
// publication.

__device__ __forceinline__ std::uint32_t atomic_add_agent(std::uint32_t* counter, int order) {
    return __hip_atomic_fetch_add(counter, 1U, order, __HIP_MEMORY_SCOPE_AGENT);
}

// --- Codecs ------------------------------------------------------------------------------------
//
// Lane L = 4 g + c of a wave owns, in every chunk, local rows rho_k = g + 8 k (k = 0..3) and K
// offsets 32 c .. 32 c + 31 (ninfer/ops/moe_experts.h). A codec loads the lane's bytes of one chunk
// into registers (each wave-wide load is 512 contiguous bytes) and decodes row k into sixteen
// BF16 pairs in *run order*: K offsets 32 c + 8 j + {0..7} (run j = 0..3) as the pairs
// (0,2), (4,6), (1,3), (5,7). The staged activations use the same order (stage_store), so each
// v_dot2 pairs a weight with the activation of its own K. Every decoded value is a signed E2M1
// value (at most two significant bits), exact in BF16; the E4M3 block scale is applied to the
// FP32 sum of its group's products.

// Record loads are non-temporal: a call reads each record byte once (the WMMA path re-reads a
// slice once per 16-token block), so the record stream, the call's bulk traffic, must not evict
// the x rows, gated rows and contributions every item reuses. Measured on the R9700 with real
// 8-lane DFlash K1 decode route sets (T = 16, ~75 experts, ~159 MB of records per call), temporal
// record loads cost ~6% (309 against 291 us per call).
template <class T>
__device__ __forceinline__ T stream_record(RecordBytes bytes) {
    return __builtin_nontemporal_load(
        reinterpret_cast<const __attribute__((address_space(1))) T*>(bytes));
}

// Eight nibbles (K offsets 0..7 of a run, nibble n at bits 4n..4n+3) through an 8-entry table;
// the nibble's bit 3 is ignored. Returns the high-byte lookups so a caller can set sign bits.
__device__ __forceinline__ void lookup_run(std::uint32_t word, const Lut& lut, std::uint32_t& el,
                                           std::uint32_t& eh, std::uint32_t& ol,
                                           std::uint32_t& oh) {
    const std::uint32_t even = word & 0x07070707U;        // nibbles 0, 2, 4, 6
    const std::uint32_t odd  = (word >> 4) & 0x07070707U; // nibbles 1, 3, 5, 7
    el                       = __builtin_amdgcn_perm(lut.lo[1], lut.lo[0], even);
    eh                       = __builtin_amdgcn_perm(lut.hi[1], lut.hi[0], even);
    ol                       = __builtin_amdgcn_perm(lut.lo[1], lut.lo[0], odd);
    oh                       = __builtin_amdgcn_perm(lut.hi[1], lut.hi[0], odd);
}

// Low/high-byte lookups of a run's even nibbles (el, eh: nibbles 0, 2, 4, 6) and odd nibbles
// (ol, oh: 1, 3, 5, 7) to the run's four BF16 pairs in run order.
__device__ __forceinline__ void pair_run(std::uint32_t el, std::uint32_t eh, std::uint32_t ol,
                                         std::uint32_t oh, std::uint32_t* out) {
    out[0] = __builtin_amdgcn_perm(eh, el, 0x05010400U); // nibbles 0, 2
    out[1] = __builtin_amdgcn_perm(eh, el, 0x07030602U); // nibbles 4, 6
    out[2] = __builtin_amdgcn_perm(oh, ol, 0x05010400U); // nibbles 1, 3
    out[3] = __builtin_amdgcn_perm(oh, ol, 0x07030602U); // nibbles 5, 7
}

// Hides a register's value from the optimizer at this point: work derived from it cannot move
// above the point, work feeding it cannot move below, and volatile asm keeps program order
// (see Slice::multiply).
__device__ __forceinline__ void launder(std::uint32_t& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

__device__ __forceinline__ void launder(float& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

__device__ __forceinline__ void launder(int& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

template <class Vector>
__device__ __forceinline__ void launder_vector(Vector& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR tuple operand
    asm volatile("" : "+v"(value));
}

using Bf16x2 = __bf16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(std::uint32_t w, std::uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Bf16x2, w),
                                           __builtin_bit_cast(Bf16x2, x), acc, false);
}

// Sum of `Pairs` BF16 pair products from index First, in two chains.
template <int First, int Pairs>
__device__ __forceinline__ float dot_pairs(const std::uint32_t (&w)[16],
                                           const std::uint32_t (&x)[16]) {
    float a = 0.0F;
    float b = 0.0F;
#pragma unroll
    for (int i = First; i < First + Pairs; i += 2) {
        a = dot2(w[i], x[i], a);
        b = dot2(w[i + 1], x[i + 1], b);
    }
    return a + b;
}

// Reorders a decoded row from run order (pairs (0,2), (4,6), (1,3), (5,7) per run) to natural K
// order (pairs (0,1), (2,3), (4,5), (6,7)), the order the WMMA B tile holds.
__device__ __forceinline__ void natural_order(std::uint32_t (&w)[16]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t p0 = w[4 * j];
        const std::uint32_t p1 = w[4 * j + 1];
        const std::uint32_t q0 = w[4 * j + 2];
        const std::uint32_t q1 = w[4 * j + 3];
        w[4 * j]               = __builtin_amdgcn_perm(q0, p0, 0x05040100U);
        w[4 * j + 1]           = __builtin_amdgcn_perm(q0, p0, 0x07060302U);
        w[4 * j + 2]           = __builtin_amdgcn_perm(q1, p1, 0x05040100U);
        w[4 * j + 3]           = __builtin_amdgcn_perm(q1, p1, 0x07060302U);
    }
}

// One 32-K unit under one scale per row (F3G32, MXFP4G32): two WMMA K steps, then the scale, into
// acc.
__device__ __forceinline__ void wmma_group32(const WmmaBf16 (&a)[2], const WmmaBf16 (&b)[2],
                                             float scale, WmmaF32& acc) {
    const WmmaF32 sum = wmma(a[1], b[1], wmma(a[0], b[0], WmmaF32{}));
    acc += sum * scale;
}

// F3G32 chunk: per lane one scale byte (unit k) and three code words per unit.
struct F3Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeF3ChunkBytes);

    struct Raw {
        std::uint32_t scales;
        std::uint32_t words[3][4]; // [code word j][unit k]
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, int lane) {
        Raw raw;
        raw.scales = stream_record<std::uint32_t>(chunk + 4 * lane);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const auto value = stream_record<U32x4>(chunk + 128 + 16 * (kWaveSize * j + lane));
            raw.words[j][0]  = value.x;
            raw.words[j][1]  = value.y;
            raw.words[j][2]  = value.z;
            raw.words[j][3]  = value.w;
        }
        return raw;
    }

    // The words row k decodes from (Slice::multiply).
    __device__ __forceinline__ static void launder_row(Raw& raw, int k) {
        if (k == 0) { launder(raw.scales); }
#pragma unroll
        for (int j = 0; j < 3; ++j) { launder(raw.words[j][k]); }
    }

    // Codes 0..23 are the low three bits of the words' nibbles; code 24 + n gathers bit j from the
    // high bit of nibble n of word j.
    __device__ __forceinline__ static void decode(const Raw& raw, int k, const Lut& lut,
                                                  std::uint32_t (&w)[16]) {
        const std::uint32_t w0 = raw.words[0][k];
        const std::uint32_t w1 = raw.words[1][k];
        const std::uint32_t w2 = raw.words[2][k];
        const std::uint32_t high =
            ((w0 >> 3) & 0x11111111U) | ((w1 >> 2) & 0x22222222U) | ((w2 >> 1) & 0x44444444U);
        const std::uint32_t runs[4] = {w0, w1, w2, high};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            std::uint32_t el, eh, ol, oh;
            lookup_run(runs[j], lut, el, eh, ol, oh);
            pair_run(el, eh, ol, oh, w + 4 * j);
        }
    }

    __device__ __forceinline__ static float scale(const Raw& raw, int k, int /*half*/) {
        return e4m3_to_float((raw.scales >> (8 * k)) & 0xFFU);
    }

    __device__ __forceinline__ static float accumulate(const std::uint32_t (&w)[16],
                                                       const std::uint32_t (&x)[16],
                                                       const float (&scales)[2], float acc) {
        return fmaf(dot_pairs<0, 16>(w, x), scales[0], acc);
    }

    __device__ __forceinline__ static void wmma_unit(const WmmaBf16 (&a)[2], const WmmaBf16 (&b)[2],
                                                     const float (&scales)[2], WmmaF32& acc) {
        wmma_group32(a, b, scales[0], acc);
    }
};

// NVFP4G16 chunk: per lane two scale bytes per unit (K halves) and four code words per unit.
struct Nvfp4Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeNvfp4ChunkBytes);

    struct Raw {
        std::uint32_t scales[2];
        std::uint32_t words[4][4]; // [code word j][unit k]
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, int lane) {
        Raw raw;
        const auto scales = stream_record<U32x2>(chunk + 8 * lane);
        raw.scales[0]     = scales.x;
        raw.scales[1]     = scales.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto value = stream_record<U32x4>(chunk + 256 + 16 * (kWaveSize * j + lane));
            raw.words[j][0]  = value.x;
            raw.words[j][1]  = value.y;
            raw.words[j][2]  = value.z;
            raw.words[j][3]  = value.w;
        }
        return raw;
    }

    // The words row k decodes from (Slice::multiply).
    __device__ __forceinline__ static void launder_row(Raw& raw, int k) {
        if (k % 2 == 0) { launder(raw.scales[k / 2]); }
#pragma unroll
        for (int j = 0; j < 4; ++j) { launder(raw.words[j][k]); }
    }

    // Word j holds K offsets 8 j + n in nibble n; nibble bit 3 is the sign, moved to bit 15 of
    // the BF16 value (bit 7 of its high byte).
    __device__ __forceinline__ static void decode(const Raw& raw, int k, const Lut& /*book*/,
                                                  std::uint32_t (&w)[16]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t word = raw.words[j][k];
            std::uint32_t el, eh, ol, oh;
            lookup_run(word, kE2m1Magnitudes, el, eh, ol, oh);
            eh |= (word << 4) & 0x80808080U;
            oh |= word & 0x80808080U;
            pair_run(el, eh, ol, oh, w + 4 * j);
        }
    }

    // Byte 2 k + h of the lane's eight scale bytes: K offsets 32 c + 16 h .. + 15 (runs 2h, 2h+1).
    __device__ __forceinline__ static float scale(const Raw& raw, int k, int half) {
        return e4m3_to_float((raw.scales[k / 2] >> (16 * (k % 2) + 8 * half)) & 0xFFU);
    }

    __device__ __forceinline__ static float accumulate(const std::uint32_t (&w)[16],
                                                       const std::uint32_t (&x)[16],
                                                       const float (&scales)[2], float acc) {
        acc = fmaf(dot_pairs<0, 8>(w, x), scales[0], acc);
        return fmaf(dot_pairs<8, 8>(w, x), scales[1], acc);
    }

    // One 32-K unit: two WMMA K steps, each under its own 16-K scale per row.
    __device__ __forceinline__ static void wmma_unit(const WmmaBf16 (&a)[2], const WmmaBf16 (&b)[2],
                                                     const float (&scales)[2], WmmaF32& acc) {
        acc += wmma(a[0], b[0], WmmaF32{}) * scales[0];
        acc += wmma(a[1], b[1], WmmaF32{}) * scales[1];
    }
};

// The E2M1 magnitudes at scale 1: MXFP4 weights enter this route's products unscaled.
constexpr detail::ScaledE2m1Table kUnscaledE2m1 = detail::scaled_e2m1_table(127);

// MXFP4G32 chunk: per lane one UE8M0 scale byte (unit k) and four code words per unit.
struct Mxfp4Codec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeMxfp4ChunkBytes);

    struct Raw {
        std::uint32_t scales;
        std::uint32_t words[4][4]; // [code word j][unit k]
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, int lane) {
        const auto unit = static_cast<std::uint32_t>(lane);
        Raw raw;
        raw.scales = stream_record<std::uint32_t>(chunk + detail::mxfp4_scales_offset(unit));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto value = stream_record<U32x4>(
                chunk + detail::mxfp4_words_offset(unit, static_cast<std::uint32_t>(j)));
            raw.words[j][0] = value.x;
            raw.words[j][1] = value.y;
            raw.words[j][2] = value.z;
            raw.words[j][3] = value.w;
        }
        return raw;
    }

    // The words row k decodes from (Slice::multiply).
    __device__ __forceinline__ static void launder_row(Raw& raw, int k) {
        if (k == 0) { launder(raw.scales); }
#pragma unroll
        for (int j = 0; j < 4; ++j) { launder(raw.words[j][k]); }
    }

    __device__ __forceinline__ static void decode(const Raw& raw, int k, const Lut& /*book*/,
                                                  std::uint32_t (&w)[16]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            detail::decode_mxfp4_run(raw.words[j][k], kUnscaledE2m1, w + 4 * j);
        }
    }

    __device__ __forceinline__ static float scale(const Raw& raw, int k, int /*half*/) {
        return __uint_as_float(detail::ue8m0_bits((raw.scales >> (8 * k)) & 0xFFU));
    }

    __device__ __forceinline__ static void wmma_unit(const WmmaBf16 (&a)[2], const WmmaBf16 (&b)[2],
                                                     const float (&scales)[2], WmmaF32& acc) {
        wmma_group32(a, b, scales[0], acc);
    }
};

// --- Wave slice ----------------------------------------------------------------------------------

// One token's 640 staged activations as 80 16-byte units; lane L loads units L + 32 i.
constexpr int kStageUnitsPerLane = (kStageUnits + kWaveSize - 1) / kWaveSize;

struct StageRegs {
    uint4 value[kStageUnitsPerLane];
};

// Issues the loads of one token's 640 BF16 activations starting at `row`.
__device__ __forceinline__ void stage_load(StageRegs& regs, int lane, const std::uint16_t* row) {
#pragma unroll
    for (int i = 0; i < kStageUnitsPerLane; ++i) {
        const int unit = lane + kWaveSize * i;
        if (unit < kStageUnits) { regs.value[i] = *reinterpret_cast<const uint4*>(row + 8 * unit); }
    }
}

// Stores the loaded units into the wave's stage, each eight-K run in the decode's pair order:
// source dwords (x0,x1) (x2,x3) (x4,x5) (x6,x7) become (x0,x2) (x4,x6) (x1,x3) (x5,x7).
__device__ __forceinline__ void stage_store(const StageRegs& regs, int lane, std::uint8_t* stage) {
#pragma unroll
    for (int i = 0; i < kStageUnitsPerLane; ++i) {
        const int unit = lane + kWaveSize * i;
        if (unit < kStageUnits) {
            const uint4 s = regs.value[i];
            uint4 d;
            d.x = __builtin_amdgcn_perm(s.y, s.x, 0x05040100U);
            d.y = __builtin_amdgcn_perm(s.w, s.z, 0x05040100U);
            d.z = __builtin_amdgcn_perm(s.y, s.x, 0x07060302U);
            d.w = __builtin_amdgcn_perm(s.w, s.z, 0x07060302U);
            *reinterpret_cast<uint4*>(stage + 16 * unit) = d;
        }
    }
}

// Sum over the four lanes of a quad (the lanes c = 0..3 sharing g); identical in every lane.
__device__ __forceinline__ float quad_sum(float value) {
    // DPP quad_perm [1,0,3,2] (xor 1) and [2,3,0,1] (xor 2).
    value +=
        __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, value),
                                                              0xB1, 0xF, 0xF, false));
    value +=
        __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, value),
                                                              0x4E, 0xF, 0xF, false));
    return value;
}

// One wave's slice: kSliceChunks chunks of one 32-row tile held in registers, multiplied by one
// token's staged activations.
template <class Codec>
struct Slice {
    typename Codec::Raw raw[kSliceChunks];

    __device__ __forceinline__ void load(RecordBytes first_chunk, int lane) {
#pragma unroll
        for (int q = 0; q < kSliceChunks; ++q) {
            raw[q] = Codec::load(first_chunk + q * Codec::kChunkBytes, lane);
        }
    }

    // Returns the full-slice dot product of local row g + 8 c with the staged token (quad-reduced
    // over the four K quarters of each chunk). books[0] decodes local rows 0..15 (k = 0, 1),
    // books[1] rows 16..31 (k = 2, 3).
    //
    // Row order is pinned through data dependencies on empty volatile asm (launder): row k of
    // chunk q launders its raw words when it starts and its accumulator when it ends, so its
    // decode and dot products stay between those points, and chunk q's activations are loaded
    // through an offset laundered at its start. Without them the compiler hoists every row's
    // decode and activation load (also out of a caller's token loop) and sinks every dot product
    // to the end, keeping all five chunks' activations and decoded rows live and spilling.
    // Activation LDS latency is left to the other waves of the SIMD.
    __device__ __forceinline__ float multiply(const std::uint8_t* stage, int lane,
                                              const Lut (&books)[2]) {
        const int c  = lane % 4;
        float acc[4] = {};
#pragma unroll
        for (int q = 0; q < kSliceChunks; ++q) {
            Codec::launder_row(raw[q], 0);
            // The offset, not the pointer, is laundered: the pointer stays provably LDS.
            int offset = 256 * q + 64 * c;
            launder(offset);
            const auto* row = reinterpret_cast<const uint4*>(stage + offset);
            std::uint32_t x[16];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 value = row[v];
                x[4 * v]          = value.x;
                x[4 * v + 1]      = value.y;
                x[4 * v + 2]      = value.z;
                x[4 * v + 3]      = value.w;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k > 0) { Codec::launder_row(raw[q], k); }
                std::uint32_t w[16];
                Codec::decode(raw[q], k, books[k / 2], w);
                const float scales[2] = {Codec::scale(raw[q], k, 0), Codec::scale(raw[q], k, 1)};
                acc[k]                = Codec::accumulate(w, x, scales, acc[k]);
                launder(acc[k]);
            }
        }
        float rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { rows[k] = quad_sum(acc[k]); }
        return c == 0 ? rows[0] : c == 1 ? rows[1] : c == 2 ? rows[2] : rows[3];
    }
};

// Issues the loads of a lane's A fragments of chunk q, eight 16-K steps of its lane half's eight K,
// from its token's slice activations.
__device__ __forceinline__ void load_fragments(const std::uint16_t* activations, int q, int lane,
                                               WmmaBf16 (&a)[8]) {
    int offset = 128 * q + 8 * (lane / 16);
    launder(offset);
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        a[step] = *reinterpret_cast<const WmmaBf16*>(activations + offset + 16 * step);
    }
}

// One 128-K chunk of the WMMA path (multiply_wmma, multiply_wmma_nano): multiplies the lane's A row
// (load_fragments) with the chunk's rows, into acc[h] for row half h (local rows 16 h .. +15, the
// lanes' rows k = 2h, 2h+1). Every lane decodes its two rows of a half once into registers in
// natural K order; then, per 32-K unit c, the eight lanes holding it (lane % 4 == c) write a 16-row
// tile and the rows' scales to the wave's scratch, and the wave runs that unit's two K steps
// (Codec::wmma_unit). Wave syncs bracket each tile; laundering pins the decode per half and the
// accumulators per unit, as in Slice::multiply.
template <class Codec>
__device__ __forceinline__ void wmma_chunk(typename Codec::Raw& raw, const WmmaBf16 (&a)[8],
                                           std::uint8_t* tile, int lane, const Lut (&books)[2],
                                           WmmaF32 (&acc)[2]) {
    const int column = lane % 16; // A row (token) and B column (row of the half)
    const int k_half = lane / 16; // which eight K of each 16-K step
    const int g      = lane / 4;
    const int c_lane = lane % 4;
    auto* scales     = reinterpret_cast<float*>(tile + kTileScaleOffset);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h > 0) { Codec::launder_row(raw, 2 * h); }
        Codec::launder_row(raw, 2 * h + 1);
        std::uint32_t w[2][16];
        float row_scales[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            Codec::decode(raw, 2 * h + r, books[h], w[r]);
            natural_order(w[r]);
            row_scales[r][0] = Codec::scale(raw, 2 * h + r, 0);
            row_scales[r][1] = Codec::scale(raw, 2 * h + r, 1);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c_lane == c) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int tile_row = g + 8 * r;
                    auto* destination  = reinterpret_cast<uint4*>(tile + tile_row * kTileRowBytes);
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        destination[v] = make_uint4(w[r][4 * v], w[r][4 * v + 1], w[r][4 * v + 2],
                                                    w[r][4 * v + 3]);
                    }
                    scales[2 * tile_row]     = row_scales[r][0];
                    scales[2 * tile_row + 1] = row_scales[r][1];
                }
            }
            wave_lds_sync();
            const WmmaBf16 b[2] = {
                *reinterpret_cast<const WmmaBf16*>(tile + column * kTileRowBytes + 16 * k_half),
                *reinterpret_cast<const WmmaBf16*>(tile + column * kTileRowBytes + 32 +
                                                   16 * k_half)};
            const float unit_scales[2] = {scales[2 * column], scales[2 * column + 1]};
            const WmmaBf16 unit_a[2]   = {a[2 * c], a[2 * c + 1]};
            Codec::wmma_unit(unit_a, b, unit_scales, acc[h]);
            launder_vector(acc[h]);
            wave_lds_sync();
        }
    }
}

// WMMA path of one wave's slice (the five chunks from first_chunk): multiplies up to 16 tokens,
// whose slice activations (640 BF16 each) start at row(t), read from global memory as A
// fragments; a lane past `tokens` reads the last token and its results are unused. Returns
// acc[h][e] = dot product of local row 16 h + lane % 16 with token 8 (lane / 16) + e.
//
// The record streams through a two-chunk register ring (chunk q + 1 is requested when chunk q
// starts), which keeps this path's registers within the SIMT path's: a job of more than 16
// tokens reads its record once per 16-token block.
template <class Codec, class Row>
__device__ __forceinline__ void multiply_wmma(RecordBytes first_chunk, const Row& row, int tokens,
                                              std::uint8_t* tile, int lane, const Lut (&books)[2],
                                              WmmaF32 (&acc)[2]) {
    const std::uint16_t* activations = row(min(lane % 16, tokens - 1));
    typename Codec::Raw ring[2];
    ring[0] = Codec::load(first_chunk, lane);
    acc[0]  = WmmaF32{};
    acc[1]  = WmmaF32{};
#pragma unroll
    for (int q = 0; q < kSliceChunks; ++q) {
        typename Codec::Raw& raw = ring[q % 2];
        Codec::launder_row(raw, 0);
        if (q + 1 < kSliceChunks) {
            ring[(q + 1) % 2] = Codec::load(first_chunk + (q + 1) * Codec::kChunkBytes, lane);
        }
        WmmaBf16 a[8];
        load_fragments(activations, q, lane, a);
        wmma_chunk<Codec>(raw, a, tile, lane, books, acc);
    }
}

// --- Items -------------------------------------------------------------------------------------

// The job's record address and expert, uniform across the workgroup.
struct JobView {
    RecordBytes record;
    bool f3;
    int expert;
    int begin;
    int count;
};

__device__ __forceinline__ JobView view_job(const Job* jobs, int job) {
    const Job value = jobs[job];
    const auto lo   = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(value.entry & 0xFFFFFFFFU)));
    const auto hi = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(value.entry >> 32)));
    const std::uint64_t entry = (static_cast<std::uint64_t>(hi) << 32) | lo;
    JobView view;
    view.record = record_address(entry);
    view.f3     = (entry & 1U) != 0;
    view.expert = __builtin_amdgcn_readfirstlane(value.expert);
    view.begin  = __builtin_amdgcn_readfirstlane(value.begin);
    view.count  = __builtin_amdgcn_readfirstlane(value.count);
    return view;
}

// Writes gated rows 16 tile .. +15 of `tokens` tokens from the four waves' partial sums
// [token][32 local rows] in their scratch (local rows 0..15 gate, 16..31 up), published by an LDS
// barrier, and ends with another so the scratch may be reused.
__device__ __forceinline__ void write_gated(const Params& p, const std::uint8_t* lds,
                                            const JobView& job, int tile, int first, int tokens,
                                            float gate_scale, float up_scale) {
    lds_barrier();
    for (int task = static_cast<int>(threadIdx.x); task < 16 * tokens; task += kThreads) {
        const int t = task / 16;
        const int i = task % 16;
        float gate  = 0.0F;
        float up    = 0.0F;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            const auto* sums = reinterpret_cast<const float*>(lds + w * kWaveScratchBytes);
            gate += sums[t * 32 + i];
            up += sums[t * 32 + 16 + i];
        }
        const float product = silu(gate * gate_scale) * (up * up_scale);
        p.gated[static_cast<std::int64_t>(job.begin + first + t) * kMoeIntermediate + 16 * tile +
                i]          = bf16_round(product);
    }
    lds_barrier();
}

// Ends down item `group` of a job, whose contribution rows R group .. +R-1 (R = kHidden / kItems,
// at most one per thread) the workgroup has written: publishes and counts them per (token, group),
// then sums the contributions of each token whose rows are now all present, in route-slot order,
// and stores y's rows. The thread that completes a token's count lists it; the counter is reset by
// its merge, its last use in the call.
template <int kHidden, int kItems, bool kBf16Output>
__device__ __forceinline__ void merge_contributions(const Params& p, std::uint8_t* lds,
                                                    const JobView& job, int group,
                                                    int& merge_count) {
    constexpr int kRows = kHidden / kItems;
    static_assert(kRows * kItems == kHidden && kRows <= kThreads);
    const int tid      = static_cast<int>(threadIdx.x);
    const auto* sorted = reinterpret_cast<const std::uint16_t*>(lds + p.lds.sorted);
    const auto* mask   = reinterpret_cast<const std::uint16_t*>(lds + p.lds.mask);
    auto* merges       = reinterpret_cast<std::uint16_t*>(lds + p.lds.merges);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    for (int i = tid; i < job.count; i += kThreads) {
        const int token = sorted[job.begin + i] / kRoutes;
        const std::uint32_t done =
            atomic_add_agent(p.merge + token * kItems + group, __ATOMIC_ACQ_REL) + 1U;
        if (done == static_cast<std::uint32_t>(__builtin_popcount(mask[token]))) {
            merges[atomicAdd(&merge_count, 1)] = static_cast<std::uint16_t>(token);
        }
    }
    lds_barrier();
    const int count = merge_count;
    if (count == 0) { return; }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    for (int m = 0; m < count; ++m) {
        const int token = merges[m];
        const int bits  = mask[token];
        if constexpr (kRows < kThreads) {
            if (tid >= kRows) { continue; }
        }
        const int column = kRows * group + tid;
        float sum        = 0.0F;
        for (int j = 0; j < kRoutes; ++j) {
            if ((bits >> j) & 1) {
                sum += p.contributions[static_cast<std::int64_t>(token * kRoutes + j) * kHidden +
                                       column];
            }
        }
        const auto out = static_cast<std::int64_t>(token) * kHidden + column;
        if (kBf16Output && p.output_dtype == MoeHelperOutputDtype::Bf16) {
            static_cast<std::uint16_t*>(p.y)[out] = bf16_round(sum);
        } else {
            static_cast<float*>(p.y)[out] = sum;
        }
        if (tid == 0) {
            __hip_atomic_store(p.merge + token * kItems + group, 0U, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// One Flash-Next item of either plane. gate|up item (index = tile r): wave w takes chunks 5w..5w+4
// of gate|up tile r against its K quarter of each token's x and writes the job's gated rows 16 r ..
// +15. down item (index = group d): wave w takes down tile 4d + w over the full K against each
// token's gated row and writes every route's contribution rows 128 d .. +127, then merges each
// token whose contributions for these rows are now all present.
//
// Both planes run the same multiply code (one Slice::multiply and one multiply_wmma per codec):
// the plane only selects the record offset, the books, the activation source and the per-token
// epilogue, so the instruction cache holds one body per codec whichever plane a workgroup of the
// WGP runs. SIMT handles one token at a time; WMMA blocks of 16 tokens. kWmma says whether the
// kernel carries the WMMA path (moe_helper_experts_kernel); without it every job takes SIMT.
template <class Codec, bool kWmma>
__device__ __forceinline__ void run_item(const Params& p, std::uint8_t* lds, const JobView& job,
                                         bool down, int index, int& merge_count) {
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid % kWaveSize;
    const int wave        = tid / kWaveSize;
    const auto* sorted    = reinterpret_cast<const std::uint16_t*>(lds + p.lds.sorted);
    std::uint8_t* scratch = lds + wave * kWaveScratchBytes;
    auto* partial         = reinterpret_cast<float*>(scratch);
    const Lut books[2]    = {p.books[down ? 2 : 0], p.books[down ? 2 : 1]};
    // The job's matrix scales, read once: the contribution stores below may alias them as far as
    // the compiler knows.
    const float* job_scales = p.matrix_scales + 3 * job.expert;
    const float gate_scale  = job_scales[0];
    const float up_scale    = job_scales[1];
    const float down_scale  = job_scales[2];
    // down: this wave's row tile; gate|up: the item's tile, whose K quarter the wave selects.
    const int tile = down ? kWaves * index + wave : index;
    const RecordBytes first_chunk =
        job.record +
        static_cast<std::int64_t>(down ? kDownPlaneChunk + 5 * tile : 20 * tile + 5 * wave) *
            Codec::kChunkBytes;
    // The activations a token's slice multiplies: its gated row (down) or its x quarter.
    const auto source = [&](int token) {
        return down ? p.gated + static_cast<std::int64_t>(job.begin + token) * kMoeIntermediate
                    : p.x +
                          static_cast<std::int64_t>(sorted[job.begin + token] / kRoutes) *
                              kMoeHidden +
                          wave * kSliceK;
    };
    // Route entry e = 10 t + j of the job's token and its contribution row.
    const auto contribute = [&](int token, int row, float sum) {
        const int entry    = sorted[job.begin + token];
        const float weight = p.weights[entry];
        p.contributions[static_cast<std::int64_t>(entry) * kMoeHidden + row] =
            sum * down_scale * weight;
    };
    if (kWmma && job.count >= kWmmaMinTokens) {
        for (int first = 0; first < job.count; first += kWmmaTokens) {
            const int tokens = min(kWmmaTokens, job.count - first);
            WmmaF32 acc[2];
            multiply_wmma<Codec>(
                first_chunk, [&](int t) { return source(first + t); }, tokens, scratch, lane, books,
                acc);
            const int token0 = 8 * (lane / 16);
            if (down) {
                const int row = 32 * tile + lane % 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (token0 + e < tokens) {
                            contribute(first + token0 + e, row + 16 * h, acc[h][e]);
                        }
                    }
                }
            } else {
                // The partial sums replace the tile: [token][local row].
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (token0 + e < tokens) {
                            partial[(token0 + e) * 32 + 16 * h + lane % 16] = acc[h][e];
                        }
                    }
                }
                write_gated(p, lds, job, index, first, tokens, gate_scale, up_scale);
            }
        }
    } else {
        // Instruction prefetch. At wave launch the hardware prefetches at most 255 128-byte lines
        // from the kernel entry (inst_pref_size). The F3 token loop lies past them (it ends about
        // 13.6 KiB after this point, at about 42 KiB of the SIMT-only kernel and 70 KiB of the
        // WMMA kernel); fetched on demand, its consecutive lines miss in turn while the waves on
        // the WGP sit idle (rocprofv3 thread trace). s_prefetch_inst_pc_rel requests length + 1
        // lines at its offset from here: 3 x 32 + 16 lines cover the 14 KiB that follow, which
        // end inside the kernel's code (more than 2 KiB before its end in the SIMT-only kernel,
        // where the loop lies last). The NVFP4 loop lies within the launch prefetch in both
        // kernels. Measured on the R9700 (decode routing): 4-7 us less per call with F3 and mixed
        // records at T1..T16; the same layout with s_nop in place of the prefetches is unchanged.
        if constexpr (std::is_same_v<Codec, F3Codec>) {
            asm volatile("s_prefetch_inst_pc_rel 0x0, null, 31\n\t"
                         "s_prefetch_inst_pc_rel 0x1000, null, 31\n\t"
                         "s_prefetch_inst_pc_rel 0x2000, null, 31\n\t"
                         "s_prefetch_inst_pc_rel 0x3000, null, 15");
        }
        // The first token's activations are requested before the record, so waiting for them
        // does not wait for the record loads (loads return in order).
        StageRegs regs;
        stage_load(regs, lane, source(0));
        __builtin_amdgcn_sched_barrier(0);
        Slice<Codec> slice;
        slice.load(first_chunk, lane);
        __builtin_amdgcn_sched_barrier(0);
        // Local row g + 8 c of the lane's quad-reduced sum (Slice::multiply).
        const int local_row = lane / 4 + 8 * (lane % 4);
        for (int token = 0; token < job.count; ++token) {
            if (token > 0) { stage_load(regs, lane, source(token)); }
            stage_store(regs, lane, scratch);
            wave_lds_sync();
            const float sum = slice.multiply(scratch, lane, books);
            // The scratch the multiply read takes the wave's partial sums (gate|up) or the next
            // token's stage (down).
            wave_lds_sync();
            if (down) {
                contribute(token, 32 * tile + local_row, sum);
            } else {
                partial[local_row] = sum;
                write_gated(p, lds, job, index, token, 1, gate_scale, up_scale);
            }
        }
    }
    if (down) {
        merge_contributions<kMoeHidden, kDownGroups, true>(p, lds, job, index, merge_count);
    }
}

// --- Nano items ----------------------------------------------------------------------------------
//
// A Nano record is 3.34 MB against Flash-Next's 2.0 and 2.8, and a decode round names most experts
// once or twice, so a slice streams its chunks through a register ring instead of holding all of
// them: one chunk is 68 bytes per lane, and a down slice has eight. The loop is chunk-major: each
// weight row is decoded once and multiplied with every token of the job.
//
// SIMT (one to kNanoSimtTokens tokens). A lane owns rows rho_k = g + 8 k (k < 4) over K offsets
// 32 c .. +31 of each chunk. It loads those 32 activations of each token directly from global
// memory (x or the gated row; eight lanes share an address and the lines stay in L0), right behind
// the chunk's record words, so one wait covers both. v_dot2 products of a unit are summed in FP32
// and scaled once by the unit's UE8M0 scale; the four lanes c of a quad then hold the K parts of
// the same rows (quad_sum). No LDS is used up to that point.
//
// WMMA (more tokens). Blocks of 16 tokens over a two-chunk record ring (wmma_chunk). Loads return
// in order, so a chunk's activation fragments are requested before the record of the chunk after
// it: waiting for them never waits for a record that is not needed yet, and only one chunk's
// fragments are held.

// Largest token block of the SIMT path. A job of up to this many tokens runs as one block; a longer
// one takes WMMA, or, in the kernel without WMMA, several SIMT blocks (the record is read once per
// block). It follows from instruction counts of the gfx1201 code, not from a measurement: a chunk
// costs a SIMT wave about 320 vector issue cycles with one token and 80 more per further token, and
// a WMMA wave about 640 for up to 16 (380 vector instructions and 16 WMMAs of 16 cycles). At the
// memory's rate a SIMD has about 1050 cycles per chunk, so none of them bounds a large call.
constexpr int kNanoSimtTokens = 2;

// Four 16-byte units of BF16 activations (32 K) to the decode's pair order: dwords (x0,x1) (x2,x3)
// (x4,x5) (x6,x7) of each unit become (x0,x2) (x4,x6) (x1,x3) (x5,x7), as in stage_store.
__device__ __forceinline__ void activation_pairs(const U32x4 (&units)[4], std::uint32_t (&x)[16]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const U32x4 s = units[v];
        x[4 * v]      = __builtin_amdgcn_perm(s.y, s.x, 0x05040100U);
        x[4 * v + 1]  = __builtin_amdgcn_perm(s.w, s.z, 0x05040100U);
        x[4 * v + 2]  = __builtin_amdgcn_perm(s.y, s.x, 0x07060302U);
        x[4 * v + 3]  = __builtin_amdgcn_perm(s.w, s.z, 0x07060302U);
    }
}

// Both multiply functions stream the `chunks` (even, at least four) chunks from first_chunk through
// a ring of two and refill a slot as soon as its chunk is done. Every round but the last refills
// unconditionally and the last has its own copy of the code: after a refill the compiler cannot
// prove, it would wait for all outstanding loads (s_wait_loadcnt 0) and empty the ring. The
// scheduling barriers keep the loads in chunk order, which those wait counts rely on. Two chunks
// suffice: with all 896 waves of the card busy they are 3.9 MB in flight, several times what the
// memory's bandwidth and latency need.

// Multiplies `Tokens` tokens' slice activations, starting at row(t), with one 32-row tile. sums[t]
// receives the dot product of local row lane / 4 + 8 (lane % 4) with token t.
template <int Tokens, class Row>
__device__ __forceinline__ void multiply_simt_nano(RecordBytes first_chunk, int chunks,
                                                   const Row& row, int lane,
                                                   float (&sums)[Tokens]) {
    struct Slot {
        Mxfp4Codec::Raw raw;
        U32x4 x[Tokens][4];
    };

    const int c = lane % 4;
    const std::uint16_t* activations[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) { activations[t] = row(t) + 32 * c; }
    Slot ring[2];
    const auto load = [&](Slot& slot, int q) {
        __builtin_amdgcn_sched_barrier(0);
        slot.raw = Mxfp4Codec::load(first_chunk + q * Mxfp4Codec::kChunkBytes, lane);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto* units = reinterpret_cast<const U32x4*>(activations[t] + 128 * q);
#pragma unroll
            for (int v = 0; v < 4; ++v) { slot.x[t][v] = units[v]; }
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    float acc[Tokens][4] = {};
    const auto multiply  = [&](Slot& slot) {
        std::uint32_t x[Tokens][16];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) { activation_pairs(slot.x[t], x[t]); }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            Mxfp4Codec::launder_row(slot.raw, k);
            std::uint32_t w[16];
            Mxfp4Codec::decode(slot.raw, k, kE2m1Magnitudes, w);
            const float scale = Mxfp4Codec::scale(slot.raw, k, 0);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                acc[t][k] = fmaf(dot_pairs<0, 16>(w, x[t]), scale, acc[t][k]);
                launder(acc[t][k]);
            }
        }
    };
    load(ring[0], 0);
    load(ring[1], 1);
    int q = 0;
    do {
        multiply(ring[0]);
        load(ring[0], q + 2);
        multiply(ring[1]);
        load(ring[1], q + 3);
        q += 2;
    } while (q + 2 < chunks);
    multiply(ring[0]);
    multiply(ring[1]);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { rows[k] = quad_sum(acc[t][k]); }
        sums[t] = c == 0 ? rows[0] : c == 1 ? rows[1] : c == 2 ? rows[2] : rows[3];
    }
}

// The WMMA path of a Nano slice: up to 16 tokens; results and token padding as multiply_wmma.
template <class Row>
__device__ __forceinline__ void multiply_wmma_nano(RecordBytes first_chunk, int chunks,
                                                   const Row& row, int tokens, std::uint8_t* tile,
                                                   int lane, WmmaF32 (&acc)[2]) {
    const Lut books[2]               = {kE2m1Magnitudes, kE2m1Magnitudes};
    const std::uint16_t* activations = row(min(lane % 16, tokens - 1));
    Mxfp4Codec::Raw ring[2];
    WmmaBf16 a[8];
    const auto load_chunk = [&](Mxfp4Codec::Raw& raw, int q) {
        __builtin_amdgcn_sched_barrier(0);
        raw = Mxfp4Codec::load(first_chunk + q * Mxfp4Codec::kChunkBytes, lane);
        __builtin_amdgcn_sched_barrier(0);
    };
    const auto multiply = [&](Mxfp4Codec::Raw& raw) {
        Mxfp4Codec::launder_row(raw, 0);
        wmma_chunk<Mxfp4Codec>(raw, a, tile, lane, books, acc);
    };
    acc[0] = WmmaF32{};
    acc[1] = WmmaF32{};
    load_chunk(ring[0], 0);
    load_fragments(activations, 0, lane, a);
    load_chunk(ring[1], 1);
    int q = 0;
    do {
        multiply(ring[0]);
        load_fragments(activations, q + 1, lane, a);
        load_chunk(ring[0], q + 2);
        multiply(ring[1]);
        load_fragments(activations, q + 2, lane, a);
        load_chunk(ring[1], q + 3);
        q += 2;
    } while (q + 2 < chunks);
    multiply(ring[0]);
    load_fragments(activations, q + 1, lane, a);
    multiply(ring[1]);
}

// act(h) = max(0, 16 tanh(h / 16))^2 with the hardware exp2 and reciprocal (one ulp each).
__device__ __forceinline__ float clamped_relu2(float h) {
    return detail::clamped_relu2(
        h, [](float v) { return __builtin_amdgcn_exp2f(v); },
        [](float v) { return __builtin_amdgcn_rcpf(v); });
}

struct NanoRoute {
    static constexpr MoeGeometry kGeometry = kNanoMoe;
    static constexpr bool kBf16Output      = false;
    static constexpr int kUpItems          = 32; // four up tiles each
    static constexpr int kDownItems        = 24; // one down tile each
    static constexpr int kWmmaMinTokens    = kNanoSimtTokens + 1;
    static constexpr int kHidden           = kGeometry.hidden;
    static constexpr int kIntermediate     = kGeometry.intermediate;
    static constexpr int kUpChunks         = static_cast<int>(kGeometry.gate_up_k_chunks()); // 6
    static constexpr int kDownTileChunks   = static_cast<int>(kGeometry.down_k_chunks());    // 32
    static constexpr int kDownChunks       = kDownTileChunks / kWaves;                       // 8
    static_assert(kUpItems * kWaves == kGeometry.gate_up_tiles() &&
                  kDownItems == kGeometry.down_tiles() && kUpChunks % 2 == 0 &&
                  kDownChunks % 2 == 0 && kDownChunks * kWaves == kDownTileChunks &&
                  kUpChunks >= 4 && kDownChunks >= 4);

    // Writes contribution rows 32 tile .. +31 of the block's `tokens` tokens (from the job's token
    // `first`) from the four waves' partial sums [token][32 local rows] in their scratch. Barriers
    // on both sides publish the sums and free the scratch.
    __device__ __forceinline__ static void
    write_contributions(const Params& p, const std::uint8_t* lds, const JobView& job, int tile,
                        int first, int tokens, float down_scale) {
        const auto* sorted = reinterpret_cast<const std::uint16_t*>(lds + p.lds.sorted);
        lds_barrier();
        for (int task = static_cast<int>(threadIdx.x); task < 32 * tokens; task += kThreads) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                sum += reinterpret_cast<const float*>(lds + w * kWaveScratchBytes)[task];
            }
            const int entry    = sorted[job.begin + first + task / 32];
            const float weight = p.weights[entry];
            p.contributions[static_cast<std::int64_t>(entry) * kHidden + 32 * tile + task % 32] =
                sum * down_scale * weight;
        }
        lds_barrier();
    }

    // One SIMT block of `Tokens` tokens from the job's token `first`.
    template <int Tokens, class Row, class Finish>
    __device__ __forceinline__ static void run_simt(RecordBytes first_chunk, int chunks,
                                                    const Row& row, int first, int lane,
                                                    const Finish& finish) {
        float sums[Tokens];
        multiply_simt_nano<Tokens>(
            first_chunk, chunks, [&](int t) { return row(first + t); }, lane, sums);
        const int local_row = lane / 4 + 8 * (lane % 4);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) { finish(t, local_row, sums[t]); }
    }

    // One item of either plane (see "Geometry" at the top of the file). Both planes run the same
    // multiply code: the plane selects the record offset, the chunk count, the activation source
    // and the epilogue.
    template <bool kWmma>
    __device__ __forceinline__ static void run(const Params& p, std::uint8_t* lds,
                                               const JobView& job, bool down, int index,
                                               int& merge_count) {
        const int tid         = static_cast<int>(threadIdx.x);
        const int lane        = tid % kWaveSize;
        const int wave        = __builtin_amdgcn_readfirstlane(tid / kWaveSize);
        const auto* sorted    = reinterpret_cast<const std::uint16_t*>(lds + p.lds.sorted);
        std::uint8_t* scratch = lds + wave * kWaveScratchBytes;
        auto* partial         = reinterpret_cast<float*>(scratch);
        // Read once, as the stores below may alias it as far as the compiler knows: the plane's
        // matrix scale, uniform and so kept in a scalar register.
        const float matrix_scale =
            __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(
                                          int, p.matrix_scales[3 * job.expert + (down ? 2 : 1)])));
        const int up_tile = kWaves * index + wave;
        const int chunks  = down ? kDownChunks : kUpChunks;
        const int chunk   = down ? static_cast<int>(kGeometry.gate_up_chunks()) +
                                       kDownTileChunks * index + kDownChunks * wave
                                 : kUpChunks * up_tile;
        const RecordBytes first_chunk =
            job.record + static_cast<std::int64_t>(chunk) * Mxfp4Codec::kChunkBytes;
        const auto source = [&](int token) {
            return down ? p.gated + static_cast<std::int64_t>(job.begin + token) * kIntermediate +
                              128 * kDownChunks * wave
                        : p.x + static_cast<std::int64_t>(sorted[job.begin + token] / kRoutes) *
                                    kHidden;
        };
        for (int first = 0; first < job.count;) {
            // Token t of the block and local row: the up row's activation, or the wave's K quarter
            // of the down row, summed by write_contributions.
            const auto finish = [&](int t, int row, float sum) {
                if (down) {
                    partial[32 * t + row] = sum;
                } else {
                    p.gated[static_cast<std::int64_t>(job.begin + first + t) * kIntermediate +
                            32 * up_tile + row] = bf16_round(clamped_relu2(sum * matrix_scale));
                }
            };
            int tokens = 0;
            if (kWmma && job.count >= kWmmaMinTokens) {
                tokens = min(kWmmaTokens, job.count - first);
                WmmaF32 acc[2];
                multiply_wmma_nano(
                    first_chunk, chunks, [&](int t) { return source(first + t); }, tokens, scratch,
                    lane, acc);
                const int token0 = 8 * (lane / 16);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (token0 + e < tokens) {
                            finish(token0 + e, 16 * h + lane % 16, acc[h][e]);
                        }
                    }
                }
            } else {
                static_assert(kNanoSimtTokens == 2);
                tokens = min(kNanoSimtTokens, job.count - first);
                if (tokens == 1) {
                    run_simt<1>(first_chunk, chunks, source, first, lane, finish);
                } else {
                    run_simt<2>(first_chunk, chunks, source, first, lane, finish);
                }
            }
            if (down) { write_contributions(p, lds, job, index, first, tokens, matrix_scale); }
            first += tokens;
        }
        if (down) {
            merge_contributions<kHidden, kDownItems, kBf16Output>(p, lds, job, index, merge_count);
        }
    }
};

struct FlashNextRoute {
    static constexpr MoeGeometry kGeometry = kFlashNextMoe;
    static constexpr bool kBf16Output      = true;
    static constexpr int kUpItems          = kGateUpTiles;
    static constexpr int kDownItems        = kDownGroups;
    static constexpr int kWmmaMinTokens    = ninfer::ops::kWmmaMinTokens;

    template <bool kWmma>
    __device__ __forceinline__ static void run(const Params& p, std::uint8_t* lds,
                                               const JobView& job, bool down, int index,
                                               int& merge_count) {
        if (job.f3) {
            run_item<F3Codec, kWmma>(p, lds, job, down, index, merge_count);
        } else {
            run_item<Nvfp4Codec, kWmma>(p, lds, job, down, index, merge_count);
        }
    }
};

// --- Kernel ------------------------------------------------------------------------------------

// Number of keys[0, count) below `key`: the position of `key` among distinct keys. count is a
// multiple of four (keys 16-byte aligned); each LDS read returns four keys and four reads are in
// flight, so the loop costs a quarter of the LDS round trips of a scalar scan, which bound the
// prologue at decode extents.
__device__ __forceinline__ int rank_of(const std::uint32_t* keys, int count, std::uint32_t key) {
    const auto* quads = reinterpret_cast<const uint4*>(keys);
    int rank          = 0;
#pragma unroll 4
    for (int i = 0; i < count / 4; ++i) {
        const uint4 q = quads[i];
        rank +=
            (q.x < key ? 1 : 0) + (q.y < key ? 1 : 0) + (q.z < key ? 1 : 0) + (q.w < key ? 1 : 0);
    }
    return rank;
}

template <class Route>
constexpr int kItemsPerJob = Route::kUpItems + Route::kDownItems;

// Blocks until item `item`, if it is a down item, may read its job's gated rows (thread 0 only).
template <class Route>
__device__ __forceinline__ void wait_inputs(const Params& p, int item, int jobs) {
    const int down = item - Route::kUpItems * jobs;
    if (down < 0 || item >= kItemsPerJob<Route> * jobs) { return; }
    const std::uint32_t* done = p.job_done + down / Route::kDownItems;
    while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
           static_cast<std::uint32_t>(Route::kUpItems)) {
        __builtin_amdgcn_s_sleep(1);
    }
}

// The decode kernel's code alignment (see moe_helper_experts_kernel), applied to device code only:
// on the host the attribute would pad the kernel's launch stub.
#if defined(__HIP_DEVICE_COMPILE__)
#    define NINFER_HELPER_KERNEL_CODE_ALIGN __attribute__((aligned(65536)))
#else
#    define NINFER_HELPER_KERNEL_CODE_ALIGN
#endif

// Workgroups per workgroup processor (hipDeviceAttributeMultiprocessorCount counts WGPs on gfx12).
// The kernel is compiled for seven waves per SIMD32 (amdgpu_waves_per_eu, at most 216 VGPRs), so
// a WGP's four SIMDs hold seven four-wave workgroups. hipOccupancyMaxActiveBlocksPerMultiprocessor
// reports six, and an LDS bound that falls to three at max_tokens 48; on the R9700 seven per WGP
// measured faster at every extent (F3 T1 65.2 -> 61.5 us, T48 960 -> 897 us; NVFP4 T48 1279 ->
// 1203 us; T4..T20 unchanged), and eight (192 VGPRs, with spills) slower on real decode route
// sets. The grid affects only speed: items are claimed by running workgroups, so any grid
// completes.
constexpr int kWorkgroupsPerUnit = 7;
// Whether calls announce themselves in the workspace's busy word: only Nano prefills beside rounds.
template <class Route>
inline constexpr bool kSetsBusy = Route::kGeometry == kNanoMoe;
// A workgroup holds one wave on each of a WGP's four SIMD32s, so workgroups per WGP equal waves
// per SIMD (the amdgpu_waves_per_eu value).
static_assert(kWaves == 4);

// Grid: kWorkgroupsPerUnit per WGP, at most one per item (moe_helper_experts), block kThreads.
//
// Prologue (every workgroup, identically): read N with the route entries of all max_tokens rows,
// sort the active route entries by (expert, entry index) into `sorted` by counting sort (count
// and token mask per expert, a scan of the counts, which also makes the jobs, and placement by
// the expert's earlier tokens, or by key rank when a token names an expert more than once),
// order the jobs by descending token count, attach each job's expert-table entry, and zero the
// output rows of tokens without an active entry (token t by workgroup t mod grid).
//
// Main loop: claim items from control[0]; the first claim is issued at entry and each next one
// when an item starts, consumed when it ends, and thread 0 waits there for a down item's inputs
// before publishing it through s_item (double-buffered: a slot is rewritten only after the next
// barrier).
//
// Exit: the last workgroup to count itself on control[1] publishes the completion signal, if any,
// and resets the words it and the others changed (control and job_done; the merge counters
// were reset by their merges), so the next call starts from zero. Signal ordering: the barrier
// (__syncthreads: workgroup-scope release and acquire around s_barrier) orders every thread's
// stores of this workgroup, y rows included, before thread 0's agent-scope acq_rel exit count;
// the counter's release sequence carries every workgroup's stores to the last one, whose
// system-scope release store of the signal value then follows all of them and every store that
// preceded the call in stream order (happens-before is transitive across the agent- and
// system-scope synchronizations). In the gfx1201 lowering (ROCm core-10.0, AMD clang 23) the
// barrier is preceded by s_wait_storecnt 0 in every wave and the release store is global_wb
// scope:SCOPE_SYS, s_wait_storecnt 0, then global_store_b64 scope:SCOPE_SYS: the writeback of
// the device L2 that mapped y stores may still occupy precedes the flag.
//
// kWmma: whether jobs of Route::kWmmaMinTokens or more entries take the WMMA path. A call with
// max_tokens below that count reaches that count only when a token names one expert several
// times, so its kernel omits the path and every job takes SIMT. Without the WMMA code the
// Flash-Next SIMT path measured 1.2-1.7 us faster per call with F3 records and 0.7-1.6 us with
// mixed records at T1..T4 on the R9700 (bench/ops/r9700/moe_helper_experts_bench.hip, decode
// routing), and equal with NVFP4.
//
// Code placement: each instantiation starts on a 64 KiB boundary of its code object, so the
// instruction-cache sets its hot loops map to do not depend on what precedes it in the object.
// The Flash-Next SIMT loops span about 15 KiB (NVFP4) and 12 KiB (F3) of code; at some start
// addresses lines of the NVFP4 loop miss repeatedly (conflict misses): measured on the R9700 with
// the same ISA at another offset, 12x the instruction cache misses (SQC_ICACHE_MISSES) and 3-5 us
// more per NVFP4 call at T1..T16, the idle cycles concentrated on consecutive 128-byte lines of
// that loop (rocprofv3 thread trace).
template <class Route, bool kWmma>
__global__ void __launch_bounds__(kThreads) NINFER_HELPER_KERNEL_CODE_ALIGN
    __attribute__((amdgpu_waves_per_eu(kWorkgroupsPerUnit)))
    moe_helper_experts_kernel(const Params p) {
    extern __shared__ __attribute__((aligned(16))) std::uint8_t lds[];
    __shared__ int s_item[2];
    __shared__ int s_scan[kWaves];
    __shared__ int s_repeat;
    __shared__ int s_merges;
    __shared__ int s_last;

    constexpr int kHidden = Route::kGeometry.hidden;
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid % kWaveSize;
    const int wave        = tid / kWaveSize;
    // The first claim needs no prologue result; issued here, its latency overlaps the prologue.
    int first_claim = 0;
    // The signal value is loaded at entry too, so the last workgroup's publication issues at once.
    std::uint64_t signal = 0;
    if (tid == 0) {
        first_claim = static_cast<int>(atomic_add_agent(p.control, __ATOMIC_RELAXED));
        if constexpr (kSetsBusy<Route>) {
            // Workgroup 0 is dispatched first, so the others wait for places with the flag set.
            if (blockIdx.x == 0) {
                __hip_atomic_store(p.control + kBusyWord, 1U, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (p.signal_flag != nullptr) { signal = *p.signal_value; }
    }
    // Thread tid owns route entries e = tid + kThreads k (k < 4, 10 * 48 <= 4 * kThreads). The
    // entries of all max_tokens rows are requested together with N, so the prologue waits for one
    // global round trip, not two; rows at N and above lie within the operand's extent and are
    // discarded.
    static_assert(kMaxRoutes <= 4 * kThreads);
    const int capacity = kRoutes * p.max_tokens;
    int named[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = tid + kThreads * k;
        named[k]    = e < capacity ? p.experts[e] : kMoeHelperInactiveExpert;
    }
    const int tokens = __builtin_amdgcn_readfirstlane(min(max(*p.tokens, 0), p.max_tokens));
    const int routes = kRoutes * tokens;
    // Key count rounded up to whole rank_of reads; the padding keys are invalid.
    const int padded = (routes + 3) / 4 * 4;
    auto* keys       = reinterpret_cast<std::uint32_t*>(lds);
    auto* job_keys   = reinterpret_cast<std::uint32_t*>(lds + kJobKeyOffset);
    auto* words      = reinterpret_cast<unsigned long long*>(lds + kExpertWordOffset);
    auto* jobs       = reinterpret_cast<Job*>(lds + p.lds.jobs);
    auto* sorted     = reinterpret_cast<std::uint16_t*>(lds + p.lds.sorted);
    auto* mask       = reinterpret_cast<std::uint16_t*>(lds + p.lds.mask);

    // Sort keys (expert << 9 | e; an entry outside [0,512) is inactive), and a zero word per
    // expert (expert tid + kThreads k).
    static_assert(kMoeHelperExperts == 4 * kThreads);
    std::uint32_t own_keys[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e       = tid + kThreads * k;
        const int expert  = named[k];
        const bool active = e < routes && expert >= 0 && expert < kMoeHelperExperts;
        own_keys[k] =
            active ? (static_cast<std::uint32_t>(expert) << 9) | static_cast<std::uint32_t>(e)
                   : kInvalidKey;
        if (e < padded) { keys[e] = own_keys[k]; }
        words[tid + kThreads * k] = 0;
    }
    if (tid == 0) { s_repeat = 0; }
    lds_barrier();
    for (int t = tid; t < tokens; t += kThreads) {
        int bits = 0;
        for (int j = 0; j < kRoutes; ++j) {
            if (keys[t * kRoutes + j] != kInvalidKey) { bits |= 1 << j; }
        }
        mask[t] = static_cast<std::uint16_t>(bits);
    }
    // Each active entry counts itself and sets its token's bit in its expert's word; a bit found
    // already set means a token names that expert twice (placement below then ranks keys).
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (own_keys[k] == kInvalidKey) { continue; }
        auto* word       = &words[own_keys[k] >> 9];
        const auto token = static_cast<unsigned>((tid + kThreads * k) / kRoutes);
        atomicAdd(word, 1ULL << kExpertCountShift);
        if (((atomicOr(word, 1ULL << token) >> token) & 1U) != 0) { s_repeat = 1; }
    }
    lds_barrier();

    // Thread i owns experts 4 i .. 4 i + 3. A block scan of their entry and job counts, packed as
    // entries | jobs << 16 (each total at most 480), gives each expert's first sorted position and
    // each present expert's job index (jobs in expert order).
    std::uint64_t own_words[4];
    int own = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        own_words[i]    = words[4 * tid + i];
        const int count = static_cast<int>(own_words[i] >> kExpertCountShift);
        own += count | (count != 0 ? 1 << 16 : 0);
    }
    int inclusive = own;
#pragma unroll
    for (int offset = 1; offset < kWaveSize; offset *= 2) {
        const int lower = __shfl_up(inclusive, offset, kWaveSize);
        if (lane >= offset) { inclusive += lower; }
    }
    if (lane == kWaveSize - 1) { s_scan[wave] = inclusive; }
    lds_barrier();
    int total  = 0;
    int prefix = inclusive - own;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        total += s_scan[w];
        if (w < wave) { prefix += s_scan[w]; }
    }
    const int job_count = total >> 16;
    // Each job's order key: descending token count, ties by job index (expert order), so the
    // items that compute longest are claimed first and the call ends on one-token items. Count
    // and index are below 2^9; the padding keys up to whole rank_of reads are invalid. The order
    // is a pure function of the routes, identical in every workgroup, as the job indices of the
    // work items and job_done require. A job's expert-table entry is requested here and stored
    // with the job at the end of the prologue, which hides its latency.
    static_assert(kMaxRoutes < 512);
    const int padded_jobs = (job_count + 3) / 4 * 4;
    int position          = prefix & 0xFFFF;
    int job               = prefix >> 16;
    Job owned[4];
    int owned_job[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto count = static_cast<std::uint32_t>(own_words[i] >> kExpertCountShift);
        if (count == 0) { continue; }
        const int expert = 4 * tid + i;
        owned[i].entry   = p.expert_table[expert];
        owned[i].expert  = expert;
        owned[i].begin   = static_cast<std::uint16_t>(position);
        owned[i].count   = static_cast<std::uint16_t>(count);
        owned_job[i]     = job;
        // The count field takes the first sorted position.
        words[expert] = (own_words[i] & ((1ULL << kExpertCountShift) - 1)) |
                        static_cast<std::uint64_t>(position) << kExpertCountShift;
        job_keys[job] = ((static_cast<std::uint32_t>(kMaxRoutes) - count) << 9) |
                        static_cast<std::uint32_t>(job);
        position += static_cast<int>(count);
        ++job;
    }
    if (job_count + tid < padded_jobs) { job_keys[job_count + tid] = kInvalidKey; }
    lds_barrier();

    // Sorted position of each active entry e = 10 t + j: its expert's first position plus the
    // entries of that expert at smaller e. Without repeated experts in a token, those are one per
    // earlier token naming the expert (the mask bits below t); otherwise the entry's rank among
    // all keys counts them.
    const bool repeat = s_repeat != 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (own_keys[k] == kInvalidKey) { continue; }
        const int e = tid + kThreads * k;
        int at      = 0;
        if (repeat) {
            at = rank_of(keys, padded, own_keys[k]);
        } else {
            const std::uint64_t word  = words[own_keys[k] >> 9];
            const std::uint64_t below = (1ULL << (e / kRoutes)) - 1;
            at = static_cast<int>(word >> kExpertCountShift) + __popcll(word & below);
        }
        sorted[at] = static_cast<std::uint16_t>(e);
    }
    int rank[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((own_words[i] >> kExpertCountShift) != 0) {
            rank[i] = rank_of(job_keys, padded_jobs, job_keys[owned_job[i]]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((own_words[i] >> kExpertCountShift) != 0) { jobs[rank[i]] = owned[i]; }
    }
    for (int t = static_cast<int>(blockIdx.x); t < tokens; t += static_cast<int>(gridDim.x)) {
        if (mask[t] != 0) { continue; }
        const auto base = static_cast<std::int64_t>(t) * kHidden;
        if (Route::kBf16Output && p.output_dtype == MoeHelperOutputDtype::Bf16) {
            auto* row = reinterpret_cast<uint4*>(static_cast<std::uint16_t*>(p.y) + base);
            for (int i = tid; i < kHidden / 8; i += kThreads) {
                row[i] = make_uint4(0U, 0U, 0U, 0U);
            }
        } else {
            auto* row = reinterpret_cast<float4*>(static_cast<float*>(p.y) + base);
            for (int i = tid; i < kHidden / 4; i += kThreads) {
                row[i] = make_float4(0.F, 0.F, 0.F, 0.F);
            }
        }
    }

    const int items = kItemsPerJob<Route> * job_count;
    if (tid == 0) {
        wait_inputs<Route>(p, first_claim, job_count);
        s_item[0] = first_claim;
    }
    lds_barrier(); // also publishes the job table before any item reads it
    int item = s_item[0];
    for (int iteration = 0; item < items; ++iteration) {
        if (item >= Route::kUpItems * job_count) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
        int next = 0;
        if (tid == 0) {
            next     = static_cast<int>(atomic_add_agent(p.control, __ATOMIC_RELAXED));
            s_merges = 0;
        }
        const bool down    = item >= Route::kUpItems * job_count;
        const int local    = down ? item - Route::kUpItems * job_count : item;
        const int per_job  = down ? Route::kDownItems : Route::kUpItems;
        const JobView view = view_job(jobs, local / per_job);
        Route::template run<kWmma>(p, lds, view, down, local % per_job, s_merges);
        if (!down) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_barrier();
            if (tid == 0) {
                atomic_add_agent(p.job_done + item / Route::kUpItems, __ATOMIC_RELEASE);
            }
        }
        const int slot = (iteration + 1) & 1;
        if (tid == 0) {
            wait_inputs<Route>(p, next, job_count);
            s_item[slot] = next;
        }
        lds_barrier();
        item = s_item[slot];
    }

    __syncthreads();
    if (tid == 0) {
        s_last = atomic_add_agent(p.control + 1, __ATOMIC_ACQ_REL) + 1U == gridDim.x ? 1 : 0;
        if (s_last != 0 && p.signal_flag != nullptr) {
            __hip_atomic_store(p.signal_flag, signal, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    lds_barrier();
    if (s_last != 0) {
        for (int j = tid; j < job_count; j += kThreads) { p.job_done[j] = 0; }
        if (tid == 0) {
            p.control[0] = 0;
            p.control[1] = 0;
            // Workgroup 0's store precedes its exit count, so this one is the later.
            if constexpr (kSetsBusy<Route>) {
                __hip_atomic_store(p.control + kBusyWord, 0U, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// --- Host --------------------------------------------------------------------------------------

[[noreturn]] void reject(const std::string& message) {
    throw std::invalid_argument("moe_helper_experts: " + message);
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}

struct Span {
    const void* begin;
    std::size_t bytes;
};

bool overlaps(const Span& a, const Span& b) {
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.begin);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.begin);
    return a0 < b0 + b.bytes && b0 < a0 + a.bytes;
}

// The workspace serves both routes: the persistent route's region for min(max_tokens, 48) tokens
// from the base, then, when max_tokens exceeds 48, the grouped route's region.
struct WorkspaceSplit {
    std::int32_t persistent_tokens;
    std::size_t grouped;
    std::size_t bytes;
};

WorkspaceLayout persistent_layout(const MoeGeometry& geometry, std::int32_t max_tokens) {
    return geometry == kNanoMoe ? workspace_layout<NanoRoute>(max_tokens)
                                : workspace_layout<FlashNextRoute>(max_tokens);
}

WorkspaceSplit workspace_split(const MoeGeometry& geometry, std::int32_t max_tokens) {
    WorkspaceSplit split{};
    split.persistent_tokens = std::min(max_tokens, kMoeHelperPersistentMaxTokens);
    split.grouped           = persistent_layout(geometry, split.persistent_tokens).bytes;
    split.bytes             = split.grouped;
    if (max_tokens > kMoeHelperPersistentMaxTokens) {
        split.bytes += detail::moe_helper_grouped_workspace_bytes(geometry, max_tokens);
    }
    return split;
}

void check_geometry(const MoeGeometry& geometry) {
    static_assert(kFlashNextMoe.experts == kMoeHelperExperts &&
                  kFlashNextMoe.top_k == kMoeHelperRoutesPerToken &&
                  kNanoMoe.experts == kMoeHelperExperts &&
                  kNanoMoe.top_k == kMoeHelperRoutesPerToken);
    if (geometry != kFlashNextMoe && geometry != kNanoMoe) {
        reject("the helper serves only the kFlashNextMoe and kNanoMoe geometries");
    }
}

void check_extent(std::int32_t max_tokens, const char* what) {
    if (max_tokens < 1 || max_tokens > kMoeHelperExpertsMaxTokens) {
        reject(std::string(what) + " " + std::to_string(max_tokens) + " outside [1, " +
               std::to_string(kMoeHelperExpertsMaxTokens) + "]");
    }
}

// Launches the persistent route for validated `args` on the region at `base`, laid out for
// `capacity` tokens (args.max_tokens <= capacity <= kMoeHelperPersistentMaxTokens).
template <class Route>
void launch_persistent(const MoeHelperExpertsArgs& args, std::byte* base, std::int32_t capacity,
                       int device, hipStream_t stream) {
    const WorkspaceLayout layout = workspace_layout<Route>(capacity);
    Params params{};
    params.tokens        = args.tokens;
    params.x             = args.x;
    params.experts       = args.routes.experts;
    params.weights       = args.routes.weights;
    params.expert_table  = args.bank.expert_table;
    params.matrix_scales = args.bank.matrix_scales;
    params.y             = args.y;
    params.output_dtype  = args.output_dtype;
    params.signal_flag   = args.completion.flag;
    params.signal_value  = args.completion.value;
    params.control       = reinterpret_cast<std::uint32_t*>(base);
    params.job_done      = reinterpret_cast<std::uint32_t*>(base + layout.job_done);
    params.merge         = reinterpret_cast<std::uint32_t*>(base + layout.merge);
    params.gated         = reinterpret_cast<std::uint16_t*>(base + layout.gated);
    params.contributions = reinterpret_cast<float*>(base + layout.contributions);
    for (int m = 0; m < 3; ++m) { params.books[m] = make_lut(args.bank.f3_books[m]); }
    params.max_tokens = args.max_tokens;
    params.lds        = lds_layout(args.max_tokens);

    int units = 0;
    hip_check(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device),
              "multiprocessor count");
    // Items are bounded by kItemsPerJob per active route entry; extra workgroups find none and
    // exit.
    const int grid =
        std::min(kWorkgroupsPerUnit * units, kItemsPerJob<Route> * kRoutes * params.max_tokens);
    // hipLaunchKernel returns this launch's status, not an earlier error still latched in the
    // runtime's last-error state.
    void* kernel_args[] = {&params};
    const void* kernel =
        params.max_tokens >= Route::kWmmaMinTokens
            ? reinterpret_cast<const void*>(&moe_helper_experts_kernel<Route, true>)
            : reinterpret_cast<const void*>(&moe_helper_experts_kernel<Route, false>);
    hip_check(hipLaunchKernel(kernel, dim3(static_cast<unsigned>(grid)), dim3(kThreads),
                              kernel_args, static_cast<std::size_t>(params.lds.bytes), stream),
              "kernel launch");
}

} // namespace

MoeHelperExpertsWorkspace::MoeHelperExpertsWorkspace(const MoeGeometry& geometry,
                                                     std::int32_t max_tokens)
    : geometry_(geometry), max_tokens_(max_tokens) {
    check_geometry(geometry);
    check_extent(max_tokens, "workspace max_tokens");
    hip_check(hipGetDevice(&device_), "hipGetDevice");
    const WorkspaceSplit split = workspace_split(geometry, max_tokens);
    void* base                 = nullptr;
    hip_check(hipMalloc(&base, split.bytes), "workspace hipMalloc");
    base_ = static_cast<std::byte*>(base);
    try {
        // Only the persistent route's counters need zeroes; the grouped route resets its own.
        hip_check(hipMemset(base_, 0, split.grouped), "workspace hipMemset");
        hip_check(hipDeviceSynchronize(), "workspace zero fill");
    } catch (...) {
        (void)hipFree(base_);
        throw;
    }
}

MoeHelperExpertsWorkspace::~MoeHelperExpertsWorkspace() { (void)hipFree(base_); }

const std::uint32_t* MoeHelperExpertsWorkspace::busy() const noexcept {
    return reinterpret_cast<const std::uint32_t*>(base_) + kBusyWord;
}

std::size_t MoeHelperExpertsWorkspace::device_bytes(const MoeGeometry& geometry,
                                                    std::int32_t max_tokens) {
    check_geometry(geometry);
    check_extent(max_tokens, "workspace max_tokens");
    return workspace_split(geometry, max_tokens).bytes;
}

void MoeHelperExpertsWorkspace::reset(hipStream_t stream) {
    // control, job_done and merge are contiguous from the base, ending where gated starts.
    const std::int32_t persistent = workspace_split(geometry_, max_tokens_).persistent_tokens;
    hip_check(hipMemsetAsync(base_, 0, persistent_layout(geometry_, persistent).gated, stream),
              "workspace counter reset");
}

void moe_helper_experts(const MoeHelperExpertsArgs& args, MoeHelperExpertsWorkspace& workspace,
                        hipStream_t stream) {
    const MoeGeometry& geometry   = workspace.geometry();
    const std::int32_t max_tokens = args.max_tokens;
    check_extent(max_tokens, "max_tokens");
    if (max_tokens > workspace.max_tokens()) {
        reject("max_tokens " + std::to_string(max_tokens) + " exceeds the workspace's " +
               std::to_string(workspace.max_tokens()));
    }
    if (args.tokens == nullptr || args.routes.experts == nullptr ||
        args.routes.weights == nullptr || args.bank.expert_table == nullptr ||
        args.bank.matrix_scales == nullptr || args.y == nullptr) {
        reject("null operand");
    }
    const bool a8 = args.activation == MoeHelperActivationProfile::A8;
    switch (args.activation) {
    case MoeHelperActivationProfile::A16:
        if (args.x == nullptr) { reject("A16 requires x"); }
        if (args.x_e4m3.codes != nullptr || args.x_e4m3.scales != nullptr) {
            reject("A16 takes no x_e4m3");
        }
        break;
    case MoeHelperActivationProfile::A8:
        if (geometry != kFlashNextMoe) { reject("A8 exists only at the kFlashNextMoe geometry"); }
        if (max_tokens <= kMoeHelperPersistentMaxTokens) { reject("A8 requires max_tokens > 48"); }
        if (args.x_e4m3.codes == nullptr || args.x_e4m3.scales == nullptr) {
            reject("A8 requires x_e4m3 codes and scales");
        }
        if (args.x != nullptr) { reject("A8 takes no x"); }
        break;
    default:
        reject("invalid activation profile");
    }
    if (!aligned(args.tokens, 4) || !aligned(args.x, 16) || !aligned(args.x_e4m3.codes, 16) ||
        !aligned(args.x_e4m3.scales, 4) || !aligned(args.routes.experts, 4) ||
        !aligned(args.routes.weights, 4) || !aligned(args.bank.expert_table, 8) ||
        !aligned(args.bank.matrix_scales, 4) || !aligned(args.y, 16)) {
        reject("misaligned operand");
    }
    std::size_t output_bytes = 0;
    switch (args.output_dtype) {
    case MoeHelperOutputDtype::Fp32:
        output_bytes = sizeof(float);
        break;
    case MoeHelperOutputDtype::Bf16:
        if (geometry == kNanoMoe) { reject("the kNanoMoe geometry returns FP32 partials only"); }
        output_bytes = sizeof(std::uint16_t);
        break;
    default:
        reject("invalid output dtype");
    }
    if (args.completion.flag != nullptr &&
        (max_tokens > kMoeHelperPersistentMaxTokens || args.completion.value == nullptr ||
         !aligned(args.completion.flag, 8) || !aligned(args.completion.value, 8))) {
        reject("a completion signal requires max_tokens <= 48 and an aligned flag and value");
    }
    if (args.yield_while != nullptr &&
        (geometry != kNanoMoe || max_tokens <= kMoeHelperPersistentMaxTokens ||
         !aligned(args.yield_while, 4))) {
        reject("yield_while requires the kNanoMoe geometry, max_tokens > 48 and an aligned word");
    }
    const auto rows   = static_cast<std::size_t>(max_tokens);
    const auto hidden = static_cast<std::size_t>(geometry.hidden);
    const Span y{args.y, rows * hidden * output_bytes};
    const Span inputs[] = {
        {args.tokens, sizeof(std::int32_t)},
        a8 ? Span{args.x_e4m3.codes, rows * hidden}
           : Span{args.x, rows * hidden * sizeof(std::uint16_t)},
        {a8 ? args.x_e4m3.scales : nullptr, a8 ? rows * sizeof(float) : 0},
        {args.routes.experts, rows * kRoutes * sizeof(std::int32_t)},
        {args.routes.weights, rows * kRoutes * sizeof(float)},
        {args.bank.expert_table, kMoeHelperExperts * sizeof(std::uint64_t)},
        {args.bank.matrix_scales, kMoeHelperExperts * 3 * sizeof(float)},
        {args.yield_while, args.yield_while != nullptr ? sizeof(std::uint32_t) : 0},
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
    hip_check(hipGetDevice(&device), "hipGetDevice");
    if (device != workspace.device()) { reject("workspace belongs to another device"); }

    const WorkspaceSplit split = workspace_split(geometry, workspace.max_tokens());
    if (max_tokens > kMoeHelperPersistentMaxTokens) {
        detail::moe_helper_experts_grouped(args, geometry, workspace.base() + split.grouped,
                                           workspace.max_tokens(), device, stream);
        return;
    }

    if (geometry == kNanoMoe) {
        launch_persistent<NanoRoute>(args, workspace.base(), split.persistent_tokens, device,
                                     stream);
    } else {
        launch_persistent<FlashNextRoute>(args, workspace.base(), split.persistent_tokens, device,
                                          stream);
    }
}

} // namespace ninfer::ops
