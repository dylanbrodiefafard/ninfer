#include "ops/r9700/moe_helper_experts_grouped.h"

#include "ops/r9700/moe_helper_common.h"
#include "ops/r9700/moe_mxfp4_decode.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace ninfer::ops::detail {
namespace {

// --- Design --------------------------------------------------------------------------------------
//
// Five kernels on one stream (six with the A8 profile), all with fixed grids, reading N and the
// routes on the device:
//
//   count    per 4096-entry block of the N x 10 route entries, the active entries per expert.
//   scatter  a stable counting sort of the active entries by expert (ascending entry index
//            e = 10 t + j within an expert): for sorted position p, the token, the route weight
//            and, for entry e, its position (-1 when inactive). Block 0 also splits every expert's
//            entries into jobs of at most 128 consecutive positions, full jobs first, then the
//            partial ones in descending size. (Block 0 of count resets the GEMM kernels' item
//            counters.)
//   gate|up  item (job, tile group g in [0,5)): the job's gate/up products over K = 2560 for
//            record tiles 8 g .. 8 g + 7 (gate and up rows 16 r .. +15 of tile r), written as
//            gated[p][i] = BF16(SiLU(s_g G x) * (s_u U x)).
//   quantize A8 only: per sorted position p, the E4M3 codes and FP32 scale of gated[p] by the A8
//            activation rule (MoeHelperE4m3Rows), into down_codes[p] and down_scales[p].
//   down     item (job, tile group g in [0,10)): over K = 640, for down tiles 8 g .. 8 g + 7
//            (rows 32 r .. +31), each route's contribution s_d w_j (D gated)[row], computed in
//            FP32 and stored rounded once to BF16 in contributions[p][row].
//   combine  per token t < N: y[t,:] = the FP32 sum of its active entries' BF16 contributions in
//            route-slot order j = 0..9, starting from +0, then stores FP32 or rounds once to BF16.
//
// The extents above are Flash-Next's. Nano (H 768, I 4096, no gate, MXFP4G32, A16 only) runs the
// same kernels with its own planes: up items (job, g in [0,16)) over K = 768 write
// gated[p][32 r + rho] = BF16(act(s_u U x)) for record tiles r = 8 g .. +7, and down items
// (job, g in [0,3)) run over K = 4096.
//
// The GEMM kernels are persistent: each workgroup claims items from a counter in order (the next
// claim is in flight while an item runs), so the largest jobs start first and the partial ones
// fill the tail. Every contribution is computed by exactly one item and summed by the combine in
// slot order: no float atomics, and a token's output does not depend on its sorted position or on
// which workgroup computed it. With MoeHelperExpertsArgs::yield_while the workgroups give their
// places to other streams' work at item boundaries (gemm_kernel).
//
// The contributions round trip through memory: an expert-major down pass is what reads each record
// once per job, and a token's ten contributions come from ten different items. BF16 storage halves
// that traffic (measured at N = 16384, mixed codecs: the combine 0.79 to 0.48 ms); merging each
// token in the down item that completes it instead leaves that item waiting on scattered reads
// (measured 3x slower at N = 16384).
//
// Cost model (measured on the R9700 with a WMMA microbenchmark): a BF16 16x16x16 WMMA issues
// every 16 cycles per SIMD; vector ALU instructions do not overlap it (each adds about one issue
// cycle), and one 512-byte LDS fragment read per WMMA costs about 9%. Large calls are bound by
// WMMA plus the per-stage vector ALU work (decode, staging, addressing); calls up to a few
// thousand tokens by the record stream, which the pipeline below keeps in flight.
//
// GEMM item. M = the job's tokens in 16-token m-blocks (the kernel instantiates every count from
// one to eight and dispatches on the job's, so each stage is straight-line code), N = a wave's
// record rows, K in stages of 64 (half a 128-K record chunk).
//
// Pipeline. A stage's activations are staged in LDS by the whole workgroup (only the job's M
// m-blocks' rows; row strides chosen so the 16 rows of a fragment read fall in distinct banks),
// each eight-K run in pair order (K offsets 0, 2, 4, 6, 1, 3, 5, 7), double-buffered with one
// barrier per stage. Each lane loads the record words of its B-fragment positions straight from
// global memory into a register ring kRecordAhead stages ahead of the compute, and decodes them in
// registers. Loads complete in issue order, so the activation lookahead (one or two stages, in as
// many register sets) is kRecordAhead - 1: waiting for a stage's activations then never drains
// records still needed later than the stage after it.
//
// K order. A WMMA sums its 16 K in any consistent order of A and B, so a step needs no natural
// order; both profiles use the record's lane layout (ninfer/ops/moe_experts.h) with pair order on
// both sides.
//
// A16 (BF16 x and gated, BF16 WMMA). Eight waves, wave w owning record tile r = 8 g + w as two
// 16-row n-blocks, so each LDS A fragment feeds two WMMAs; four waves per SIMD (256 VGPRs, two
// workgroups per WGP), records two stages ahead, activations one.
//   columns      lane l = 16 h + n holds column n: local rows n (n-block 0) and 16 + n (n-block
//                1), both in record lane L = 4 (n % 8) + c at units k = n / 8 and 2 + n / 8. In
//                the gate|up plane they are gate and up row 16 r + n, so SiLU and the product
//                happen in the lane's registers; in the down plane down rows 32 r + n and +16.
//   K order      in stage t (chunk q = t / 2, half hc = t % 2), step s, lane half h takes run s of
//                unit c = 2 hc + h.
//   decode       a decoded weight is code value times its E4M3 block scale: at most two and four
//                significant bits, so the product is exact in BF16 and the scale needs no FP32
//                pass after the WMMA. Per workgroup, LDS holds for each codebook (gate, up or down
//                F3 book, and the E2M1 table of NVFP4) and each of the 256 scale bytes the eight
//                products as BF16 low and high byte planes; one 16-byte read per (row, scale group)
//                gives the byte-permute tables of the run decode.
//
// A8 (MoeHelperActivationProfile::A8: E4M3 x and down input, FP8 WMMA). Activations are E4M3
// codes and weights stay unscaled E4M3 values, so a scale group's products need an FP32 pass after
// the WMMA and every WMMA stays inside one scale group. Sixteen waves, wave w owning half-tile
// t = 16 g + w as one 16-row n-block (half A16's accumulators, the room the per-group partials
// need), eight waves per SIMD (192 VGPRs, two workgroups per WGP), records three stages ahead,
// activations two.
//   columns      half-tile t is record tile t / 2 and half s = t % 2 of its four row units k:
//                column n is local row rho = n % 8 + 8 k, k = 2 (n / 8) + s, in record lane
//                L = 4 (n % 8) + c. In the gate|up plane lanes n < 8 hold gate row
//                i = 16 (t / 2) + 8 s + n % 8 and lanes n + 8 its up row, so the epilogue pairs
//                lanes n and n + 8; in the down plane rho is down row 32 (t / 2) + rho;
//   K order      a stage covers record units c = 2 hc + u (u = 0, 1), 32 K each. WMMA (u, p),
//                p = 0, 1, takes in lane half h run 2 p + h of unit u (K 8 (2 p + h) .. +7 of the
//                unit): for NVFP4, p is the unit's 16-K scale half; for F3, both p share the
//                unit's 32-K scale. A run's activation bytes sit at 32 u + 8 (2 p + h) of the row;
//   weights      both halves of a column read record lane L's words (each its own runs). A code
//                expands exactly to its E4M3 byte (E2M1 values are E4M3 values) through an
//                eight-byte permute table: the row's F3 book (signs in the entries) or the E2M1
//                magnitudes with the NVFP4 sign bit applied;
//   scaling      per (m-block, scale group) the WMMA partial starts from zero (two chained WMMAs
//                for F3, one for NVFP4) and is added to the FP32 accumulator times
//                f = E4M3 block scale * FP32 matrix scale, one FMA per element; the epilogue
//                multiplies by the A row's FP32 scale (the token's x scale for gate|up, the
//                position's down scale for down).

constexpr int kWaveSize = 32;
constexpr int kRoutes   = kMoeHelperRoutesPerToken;

// Grouping kernels: 256 threads, 16 entries each.
constexpr int kGroupThreads     = 256;
constexpr int kGroupWaves       = kGroupThreads / kWaveSize;
constexpr int kEntriesPerThread = 16;
constexpr int kGroupEntries     = kGroupThreads * kEntriesPerThread; // 4096
constexpr int kWaveEntries      = kGroupEntries / kGroupWaves;       // 512

// GEMM kernels.
constexpr int kJobTokens          = 128;
constexpr int kMBlocks            = kJobTokens / 16;
constexpr int kItemTiles          = 8; // record tiles of an item
constexpr int kStageK             = 64;
constexpr int kScaleCodes         = 256;
constexpr int kTableBytes         = kScaleCodes * 16;
constexpr std::uint32_t kE2m1Book = 0x76543210U; // entry v = E2M1 code v (magnitudes)
// E4M3 bytes of the E2M1 magnitudes 0, 0.5, 1, 1.5 (low word) and 2, 3, 4, 6 (high word).
constexpr std::uint32_t kE2m1E4m3Low  = 0x3C383000U;
constexpr std::uint32_t kE2m1E4m3High = 0x4C484440U;

// A8 quantize kernel: one wave per row of 640 BF16, five eight-byte units per lane.
constexpr int kQuantizeThreads   = 256;
constexpr int kQuantizeWaves     = kQuantizeThreads / 32;
constexpr int kQuantizeLaneUnits = kMoeIntermediate / 4 / 32;
constexpr float kE4m3Max         = 448.0F;
static_assert(kQuantizeLaneUnits * 4 * 32 == kMoeIntermediate);

// Combine kernel.
// Threads of a combine workgroup for rows of `hidden` elements, a divisor of its four-element
// vectors: 128 of Flash-Next's 640, 96 of Nano's 192.
constexpr int combine_threads(int hidden) { return hidden == kNanoMoe.hidden ? 96 : 128; }

// Control words of the workspace region.
constexpr int kClaimGateUp = 0;
constexpr int kClaimDown   = 1;
constexpr int kJobCount    = 2;
constexpr int kEntryCount  = 3; // active route entries, the rows of gated

// One job: an expert and up to 128 consecutive sorted positions of its entries.
struct alignas(16) Job {
    std::uint64_t entry; // expert-table entry: record address | codec
    std::int32_t first;  // sorted position of the job's first entry
    std::uint32_t shape; // token count (bits 0..15) | expert << 16
};

// 32-bit indices are exact: every product below is at most 10 * 16384 * 2560 < 2^31.
static_assert(static_cast<std::int64_t>(kRoutes) * kMoeHelperExpertsMaxTokens * kMoeHidden <
              (std::int64_t{1} << 31));
// Nano's largest product is a gated row's, 10 * 16384 * 4096; its BF16 byte offsets, twice that,
// also fit (run_item's activation sources).
static_assert(static_cast<std::int64_t>(kRoutes) * kMoeHelperExpertsMaxTokens *
                  kNanoMoe.intermediate * 2 <
              (std::int64_t{1} << 31));

[[nodiscard]] constexpr std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
    return (a + b - 1) / b;
}

constexpr std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Workspace region for capacity Tm, R = 10 Tm route entries (offsets 256-byte aligned):
//   control        U32 [64]: item claims of the gate|up and down kernels, job count
//   counts         U32 [ceil(R / 4096)][512]: active entries per (entry block, expert)
//   jobs           Job [ceil(R / 128) + 512]
//   token_of       U32 [R]: token of sorted position p
//   weight_of      FP32 [R]: route weight of sorted position p
//   position       I32 [R]: sorted position of entry e, -1 when inactive
//   gated          BF16 [R][I] by sorted position
//   down_codes     E4M3 [R][I] by sorted position (A8; empty at Nano)
//   down_scales    FP32 [R] by sorted position (A8; empty at Nano)
//   contributions  BF16 [R][H] by sorted position
struct Layout {
    std::size_t counts;
    std::size_t jobs;
    std::size_t token_of;
    std::size_t weight_of;
    std::size_t position;
    std::size_t gated;
    std::size_t down_codes;
    std::size_t down_scales;
    std::size_t contributions;
    std::size_t bytes;
};

constexpr std::int64_t max_jobs(std::int64_t routes) {
    // sum over experts of ceil(n_e / 128) <= R / 128 + 512 (at most 512 experts are occupied).
    return ceil_div(routes, kJobTokens) + kMoeHelperExperts;
}

constexpr Layout layout_of(const MoeGeometry& geometry, std::int32_t capacity) {
    const auto routes = static_cast<std::size_t>(kRoutes) * static_cast<std::size_t>(capacity);
    const auto hidden = static_cast<std::size_t>(geometry.hidden);
    const auto inner  = static_cast<std::size_t>(geometry.intermediate);
    const bool a8     = geometry == kFlashNextMoe;
    const auto blocks =
        static_cast<std::size_t>(ceil_div(static_cast<std::int64_t>(routes), kGroupEntries));
    Layout layout{};
    layout.counts = 256;
    layout.jobs   = layout.counts + align256(blocks * kMoeHelperExperts * 4);
    layout.token_of =
        layout.jobs +
        align256(static_cast<std::size_t>(max_jobs(static_cast<std::int64_t>(routes))) *
                 sizeof(Job));
    layout.weight_of     = layout.token_of + align256(routes * 4);
    layout.position      = layout.weight_of + align256(routes * 4);
    layout.gated         = layout.position + align256(routes * 4);
    layout.down_codes    = layout.gated + align256(routes * inner * 2);
    layout.down_scales   = layout.down_codes + (a8 ? align256(routes * inner) : 0);
    layout.contributions = layout.down_scales + (a8 ? align256(routes * 4) : 0);
    layout.bytes         = layout.contributions + align256(routes * hidden * 2);
    return layout;
}

struct GroupParams {
    const std::int32_t* tokens;
    const std::int32_t* experts;
    const float* weights;
    const std::uint64_t* expert_table;
    std::uint32_t* control;
    std::uint32_t* counts;
    Job* jobs;
    std::uint32_t* token_of;
    float* weight_of;
    std::int32_t* position;
    std::int32_t max_tokens;
};

struct GemmParams {
    const std::uint32_t* control;
    std::uint32_t* claims;
    const std::uint32_t* yield_while; // null: every workgroup stays
    std::int32_t staying_from;        // the first workgroup that stays although the word is set
    const Job* jobs;
    // A16: BF16 x (gate|up) or gated (down). A8: E4M3 x codes (gate|up) or down_codes (down).
    const std::uint8_t* activations;
    const float* row_scales; // A8: x scales by token (gate|up) or down_scales by position (down)
    const std::uint32_t* token_of;
    const float* weight_of;
    const float* matrix_scales;
    std::uint16_t* gated;
    std::uint16_t* contributions;
    // A16, per scaled table: the F3 book, or kE2m1Book for NVFP4 and MXFP4.
    std::uint32_t books[3];
    // A8, per matrix of a plane (gate and up, or down twice): the F3 book's entries as E4M3
    // bytes, entry v in byte v of {fp8_books[m][1]:fp8_books[m][0]}.
    std::uint32_t fp8_books[2][2];
};

struct QuantizeParams {
    const std::uint16_t* x;
    const std::uint32_t* rows;
    std::uint8_t* codes;
    float* scales;
    std::int32_t capacity;
};

struct CombineParams {
    const std::int32_t* tokens;
    const std::int32_t* position;
    const std::uint16_t* contributions;
    void* y;
    std::int32_t max_tokens;
};

__device__ __forceinline__ int token_count(const std::int32_t* tokens, std::int32_t max_tokens) {
    return __builtin_amdgcn_readfirstlane(min(max(*tokens, 0), max_tokens));
}

__device__ __forceinline__ bool active_expert(std::int32_t expert) {
    return expert >= 0 && expert < kMoeHelperExperts;
}

// --- Grouping ------------------------------------------------------------------------------------

// Grid: one workgroup per 4096-entry block of max_tokens x 10 (blocks past the call's entries
// exit), kGroupThreads threads. Writes counts[block][expert]; block 0 resets the item claims.
__global__ void __launch_bounds__(kGroupThreads) count_routes_kernel(const GroupParams p) {
    __shared__ std::uint32_t histogram[kMoeHelperExperts];
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0 && tid < 2) { p.control[tid] = 0; }
    const int entries = kRoutes * token_count(p.tokens, p.max_tokens);
    const int begin   = static_cast<int>(blockIdx.x) * kGroupEntries;
    if (begin >= entries) { return; }
    for (int e = tid; e < kMoeHelperExperts; e += kGroupThreads) { histogram[e] = 0; }
    std::int32_t experts[kEntriesPerThread];
#pragma unroll
    for (int i = 0; i < kEntriesPerThread; ++i) {
        const int e = begin + tid + kGroupThreads * i;
        experts[i]  = e < entries ? p.experts[e] : kMoeHelperInactiveExpert;
    }
    lds_barrier();
#pragma unroll
    for (int i = 0; i < kEntriesPerThread; ++i) {
        if (active_expert(experts[i])) { atomicAdd(&histogram[experts[i]], 1U); }
    }
    lds_barrier();
    for (int e = tid; e < kMoeHelperExperts; e += kGroupThreads) {
        p.counts[static_cast<int>(blockIdx.x) * kMoeHelperExperts + e] = histogram[e];
    }
}

// Exclusive prefix over the workgroup of one value per thread (in thread order); `total`
// receives the sum. Uses `partials` (kGroupWaves words) and ends with a barrier.
__device__ __forceinline__ std::uint32_t
block_exclusive_scan(std::uint32_t value, std::uint32_t* partials, std::uint32_t& total) {
    const int lane    = static_cast<int>(threadIdx.x) % kWaveSize;
    const int wave    = static_cast<int>(threadIdx.x) / kWaveSize;
    std::uint32_t inc = value;
#pragma unroll
    for (int offset = 1; offset < kWaveSize; offset *= 2) {
        const std::uint32_t lower = __shfl_up(inc, offset, kWaveSize);
        if (lane >= offset) { inc += lower; }
    }
    if (lane == kWaveSize - 1) { partials[wave] = inc; }
    lds_barrier();
    std::uint32_t before = inc - value;
    total                = 0;
#pragma unroll
    for (int w = 0; w < kGroupWaves; ++w) {
        const std::uint32_t part = partials[w];
        if (w < wave) { before += part; }
        total += part;
    }
    lds_barrier();
    return before;
}

// Grid and block as count_routes_kernel. Every block recomputes, for each expert, its entries in
// earlier blocks and in total and the expert offsets, then ranks its own entries stably: wave w
// owns entries 512 w .. +511 of the block in 16 rounds of 32, ranked among equal experts with
// ballots and placed after the wave's earlier entries of that expert. Block 0 writes the jobs and
// the job and entry counts.
__global__ void __launch_bounds__(kGroupThreads) scatter_routes_kernel(const GroupParams p) {
    __shared__ std::uint32_t bases[kGroupWaves][kMoeHelperExperts];
    __shared__ std::uint32_t partials[kGroupWaves];
    __shared__ std::uint32_t bins[kJobTokens]; // partial jobs per size, then the size's cursor
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid % kWaveSize;
    const int wave    = tid / kWaveSize;
    const int block   = static_cast<int>(blockIdx.x);
    const int entries = kRoutes * token_count(p.tokens, p.max_tokens);
    const int blocks  = static_cast<int>(ceil_div(entries, kGroupEntries));
    if (block >= max(blocks, 1)) { return; }

    // Thread i owns experts 2 i and 2 i + 1.
    std::uint32_t before[2] = {0U, 0U};
    std::uint32_t total[2]  = {0U, 0U};
    for (int b = 0; b < blocks; ++b) {
        const auto pair =
            *reinterpret_cast<const U32x2*>(p.counts + b * kMoeHelperExperts + 2 * tid);
        if (b < block) {
            before[0] += pair.x;
            before[1] += pair.y;
        }
        total[0] += pair.x;
        total[1] += pair.y;
    }
    std::uint32_t entry_total = 0;
    const std::uint32_t pair_offset =
        block_exclusive_scan(total[0] + total[1], partials, entry_total);
    const std::uint32_t offset[2] = {pair_offset, pair_offset + total[0]};

    if (block == 0) {
        // Full jobs in expert order, then partial jobs by descending size (any order within a
        // size: it affects only scheduling).
        const std::uint32_t full[2] = {total[0] / kJobTokens, total[1] / kJobTokens};
        std::uint32_t full_count    = 0;
        const std::uint32_t full_first =
            block_exclusive_scan(full[0] + full[1], partials, full_count);
        for (int i = tid; i < kJobTokens; i += kGroupThreads) { bins[i] = 0; }
        lds_barrier();
        for (int x = 0; x < 2; ++x) {
            const std::uint32_t rest = total[x] % kJobTokens;
            if (rest != 0) { atomicAdd(&bins[rest], 1U); }
        }
        lds_barrier();
        if (tid == 0) {
            // First job of each size: full jobs, then sizes 127 down to 1.
            std::uint32_t cursor = full_count;
            for (int size = kJobTokens - 1; size >= 1; --size) {
                const std::uint32_t jobs = bins[size];
                bins[size]               = cursor;
                cursor += jobs;
            }
            p.control[kJobCount]   = cursor;
            p.control[kEntryCount] = entry_total;
        }
        lds_barrier();
        std::uint32_t job = full_first;
        for (int x = 0; x < 2; ++x) {
            const int expert = 2 * tid + x;
            if (total[x] == 0) { continue; }
            const std::uint64_t entry = p.expert_table[expert];
            const auto shape          = [&](std::uint32_t count) {
                return count | (static_cast<std::uint32_t>(expert) << 16);
            };
            for (std::uint32_t b = 0; b < full[x]; ++b) {
                p.jobs[job++] = Job{entry, static_cast<std::int32_t>(offset[x] + kJobTokens * b),
                                    shape(kJobTokens)};
            }
            const std::uint32_t rest = total[x] % kJobTokens;
            if (rest != 0) {
                const std::uint32_t slot = atomicAdd(&bins[rest], 1U);
                p.jobs[slot] =
                    Job{entry, static_cast<std::int32_t>(offset[x] + kJobTokens * full[x]),
                        shape(rest)};
            }
        }
    }
    if (entries == 0) { return; }

    // This block's entries: wave w, round i, lane l holds entry e = 4096 block + 512 w + 32 i + l.
    const int wave_begin = block * kGroupEntries + wave * kWaveEntries;
    std::int32_t experts[kEntriesPerThread];
    float weights[kEntriesPerThread];
#pragma unroll
    for (int i = 0; i < kEntriesPerThread; ++i) {
        const int e = wave_begin + kWaveSize * i + lane;
        experts[i]  = e < entries ? p.experts[e] : kMoeHelperInactiveExpert;
        weights[i]  = active_expert(experts[i]) ? p.weights[e] : 0.0F;
    }
    for (int e = tid; e < kGroupWaves * kMoeHelperExperts; e += kGroupThreads) {
        bases[e / kMoeHelperExperts][e % kMoeHelperExperts] = 0;
    }
    lds_barrier();
#pragma unroll
    for (int i = 0; i < kEntriesPerThread; ++i) {
        if (active_expert(experts[i])) { atomicAdd(&bases[wave][experts[i]], 1U); }
    }
    lds_barrier();
    for (int x = 0; x < 2; ++x) {
        std::uint32_t run = offset[x] + before[x];
        for (int w = 0; w < kGroupWaves; ++w) {
            const std::uint32_t count = bases[w][2 * tid + x];
            bases[w][2 * tid + x]     = run;
            run += count;
        }
    }
    lds_barrier();
    const std::uint32_t lower_lanes = (1U << lane) - 1U;
#pragma unroll
    for (int i = 0; i < kEntriesPerThread; ++i) {
        const int e         = wave_begin + kWaveSize * i + lane;
        const int expert    = experts[i];
        const bool valid    = active_expert(expert);
        std::uint32_t peers = __builtin_amdgcn_ballot_w32(valid);
#pragma unroll
        for (int bit = 0; bit < 9; ++bit) {
            const bool set           = ((expert >> bit) & 1) != 0;
            const std::uint32_t same = __builtin_amdgcn_ballot_w32(set);
            peers &= set ? same : ~same;
        }
        if (e < entries) {
            std::int32_t position = -1;
            if (valid) {
                const std::uint32_t at =
                    bases[wave][expert] +
                    static_cast<std::uint32_t>(__builtin_popcount(peers & lower_lanes));
                p.token_of[at]  = static_cast<std::uint32_t>(e / kRoutes);
                p.weight_of[at] = weights[i];
                position        = static_cast<std::int32_t>(at);
            }
            p.position[e] = position;
        }
        wave_lds_sync();
        if (valid && (peers & lower_lanes) == 0) {
            bases[wave][expert] += static_cast<std::uint32_t>(__builtin_popcount(peers));
        }
        wave_lds_sync();
    }
}

// --- Planes --------------------------------------------------------------------------------------

// What a plane's item stores per (route entry, row): the BF16 SwiGLU product of its gate and up
// rows, the BF16 clamped ReLU² of its up row, or the BF16 route contribution of its down row.
enum class PlaneOutput : std::uint8_t { GatedProduct, ClampedRelu2, Contribution };

// gate|up plane: K = 2560 over 40 stages; A rows are x rows of the entries' tokens. A record tile
// r holds gate rows 16 r .. +15 (local rows 0..15) and up rows 16 r .. +15 (local rows 16..31).
struct GateUpPlane {
    static constexpr int kStages     = kMoeHidden / kStageK;
    static constexpr int kGroups     = static_cast<int>(kMoeGateUpChunks) / 20 / kItemTiles;
    static constexpr int kTables     = 3; // A16 scaled tables: gate book, up book, E2M1
    static constexpr int kClaim      = kClaimGateUp;
    static constexpr int kChunkFirst = 0;
    static constexpr int kTileChunks = 20;
    static constexpr int kRowLength  = kMoeHidden;

    static constexpr MoeGeometry kGeometry = kFlashNextMoe;
    static constexpr PlaneOutput kOutput   = PlaneOutput::GatedProduct;

    __device__ __forceinline__ static int a_row(const GemmParams& p, int position) {
        return static_cast<int>(p.token_of[position]);
    }
};

// down plane: K = 640 over 10 stages; A rows are the entries' gated rows. A record tile r holds
// down rows 32 r .. +31.
struct DownPlane {
    static constexpr int kStages     = kMoeIntermediate / kStageK;
    static constexpr int kGroups     = static_cast<int>(kMoeDownChunks) / 5 / kItemTiles;
    static constexpr int kTables     = 2; // A16 scaled tables: down book, E2M1
    static constexpr int kClaim      = kClaimDown;
    static constexpr int kChunkFirst = static_cast<int>(kMoeGateUpChunks);
    static constexpr int kTileChunks = 5;
    static constexpr int kRowLength  = kMoeIntermediate;

    static constexpr MoeGeometry kGeometry = kFlashNextMoe;
    static constexpr PlaneOutput kOutput   = PlaneOutput::Contribution;

    __device__ __forceinline__ static int a_row(const GemmParams& /*p*/, int position) {
        return position;
    }
};

// Nano up plane: K = 768 over 12 stages; A rows are x rows of the entries' tokens. A record tile r
// holds up rows 32 r .. +31.
struct NanoUpPlane {
    static constexpr MoeGeometry kGeometry = kNanoMoe;
    static constexpr PlaneOutput kOutput   = PlaneOutput::ClampedRelu2;

    static constexpr int kStages     = kGeometry.hidden / kStageK;
    static constexpr int kGroups     = static_cast<int>(kGeometry.gate_up_tiles()) / kItemTiles;
    static constexpr int kTables     = 1; // E2M1
    static constexpr int kClaim      = kClaimGateUp;
    static constexpr int kChunkFirst = 0;
    static constexpr int kTileChunks = static_cast<int>(kGeometry.gate_up_k_chunks());
    static constexpr int kRowLength  = kGeometry.hidden;

    __device__ __forceinline__ static int a_row(const GemmParams& p, int position) {
        return static_cast<int>(p.token_of[position]);
    }
};

// Nano down plane: K = 4096 over 64 stages; A rows are the entries' gated rows. A record tile r
// holds down rows 32 r .. +31.
struct NanoDownPlane {
    static constexpr MoeGeometry kGeometry = kNanoMoe;
    static constexpr PlaneOutput kOutput   = PlaneOutput::Contribution;

    static constexpr int kStages     = kGeometry.intermediate / kStageK;
    static constexpr int kGroups     = static_cast<int>(kGeometry.down_tiles()) / kItemTiles;
    static constexpr int kTables     = 1; // E2M1
    static constexpr int kClaim      = kClaimDown;
    static constexpr int kChunkFirst = static_cast<int>(kGeometry.gate_up_chunks());
    static constexpr int kTileChunks = static_cast<int>(kGeometry.down_k_chunks());
    static constexpr int kRowLength  = kGeometry.intermediate;

    __device__ __forceinline__ static int a_row(const GemmParams& /*p*/, int position) {
        return position;
    }
};

static_assert(NanoUpPlane::kGroups * kItemTiles == kNanoMoe.gate_up_tiles() &&
              NanoDownPlane::kGroups * kItemTiles == kNanoMoe.down_tiles());

static_assert(GateUpPlane::kGroups * kItemTiles * 20 == kMoeGateUpChunks &&
              DownPlane::kGroups * kItemTiles * 5 == kMoeDownChunks);

template <class Plane>
inline constexpr bool kGateUp = std::is_same_v<Plane, GateUpPlane>;

// The matrix (0 gate, 1 up, 2 down) of the plane's row r (n-block r of A16).
template <class Plane>
constexpr int plane_matrix(int r) {
    return Plane::kOutput == PlaneOutput::GatedProduct   ? r
           : Plane::kOutput == PlaneOutput::ClampedRelu2 ? 1
                                                         : 2;
}

// SiLU in FP32 with the hardware exp2 and reciprocal (about 1 ulp each): z / (1 + exp(-z)). For
// z below about -88 the reciprocal of the infinite denominator is +0, giving -0.
__device__ __forceinline__ float silu_fast(float z) {
    return z * __builtin_amdgcn_rcpf(1.0F + __builtin_amdgcn_exp2f(-z * 1.4426950408889634F));
}

// act(h) = max(0, 16 tanh(h / 16))^2 in FP32 with the hardware exp2 and reciprocal.
__device__ __forceinline__ float clamped_relu2_fast(float h) {
    return clamped_relu2(
        h, [](float v) { return __builtin_amdgcn_exp2f(v); },
        [](float v) { return __builtin_amdgcn_rcpf(v); });
}

// --- Codecs --------------------------------------------------------------------------------------

// A16: eight codes of a run (nibble n at bits 4n..4n+3, low three bits used) through a scaled
// table {lo[0], lo[1], hi[0], hi[1]} to four BF16 pairs in pair order (0,2), (4,6), (1,3), (5,7).
// With `Signed`, nibble bit 3 flips the value's sign (NVFP4).
template <bool Signed>
__device__ __forceinline__ WmmaBf16 decode_run(std::uint32_t word, const U32x4& table) {
    const std::uint32_t even = word & 0x07070707U;
    const std::uint32_t odd  = (word >> 4) & 0x07070707U;
    const std::uint32_t el   = __builtin_amdgcn_perm(table.y, table.x, even);
    std::uint32_t eh         = __builtin_amdgcn_perm(table.w, table.z, even);
    const std::uint32_t ol   = __builtin_amdgcn_perm(table.y, table.x, odd);
    std::uint32_t oh         = __builtin_amdgcn_perm(table.w, table.z, odd);
    if constexpr (Signed) {
        eh ^= (word << 4) & 0x80808080U;
        oh ^= word & 0x80808080U;
    }
    const U32x4 pairs = {
        __builtin_amdgcn_perm(eh, el, 0x05010400U), __builtin_amdgcn_perm(eh, el, 0x07030602U),
        __builtin_amdgcn_perm(oh, ol, 0x05010400U), __builtin_amdgcn_perm(oh, ol, 0x07030602U)};
    return __builtin_bit_cast(WmmaBf16, pairs);
}

// A8: eight codes of a run (nibble n at bits 4n..4n+3, low three bits used) through an eight-byte
// E4M3 table {low, high} to a fragment run in pair order: dword 0 holds the bytes of codes 0, 2,
// 4, 6 and dword 1 those of 1, 3, 5, 7. With `Signed`, nibble bit 3 sets the byte's sign (NVFP4).
template <bool Signed>
__device__ __forceinline__ WmmaFp8 decode_run_fp8(std::uint32_t word, std::uint32_t low,
                                                  std::uint32_t high) {
    std::uint32_t even = __builtin_amdgcn_perm(high, low, word & 0x07070707U);
    std::uint32_t odd  = __builtin_amdgcn_perm(high, low, (word >> 4) & 0x07070707U);
    if constexpr (Signed) {
        even |= (word << 4) & 0x80808080U;
        odd |= word & 0x80808080U;
    }
    return WmmaFp8{static_cast<int>(even), static_cast<int>(odd)};
}

// The code word of run j of an F3 unit from its three words: word j < 3, or for j = 3 the codes
// gathered from the words' high bits.
__device__ __forceinline__ std::uint32_t f3_high_run(std::uint32_t w0, std::uint32_t w1,
                                                     std::uint32_t w2) {
    return ((w0 >> 3) & 0x11111111U) | ((w1 >> 2) & 0x22222222U) | ((w2 >> 1) & 0x44444444U);
}

// A16 tile codecs: in stage half hc, lane (n, h) reads record lane L = 4 (n % 8) + 2 hc + h at
// its two rows r = 0, 1 (local rows n and 16 + n, units k0 = n / 8 and k0 + 2): the code words
// and scale bytes ("Routed-expert record", ninfer/ops/moe_experts.h).
struct F3TileCodec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeF3ChunkBytes);

    struct Raw {
        std::uint32_t words[2][3]; // [r][j]
        std::uint32_t scales;      // bytes k = 0..3 of lane L
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, std::uint32_t unit_lane,
                                               std::uint32_t k0) {
        Raw raw;
        const std::uint32_t words = 128 + 16 * unit_lane + 4 * k0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                raw.words[r][j] =
                    load_record<std::uint32_t>(chunk + (words + 16 * kWaveSize * j + 8 * r));
            }
        }
        raw.scales = load_record<std::uint32_t>(chunk + 4 * unit_lane);
        return raw;
    }

    // Row r's scaled table: its 32-K scale through its matrix's F3 book table.
    __device__ __forceinline__ static U32x4 table(const Raw& raw, const std::uint8_t* book,
                                                  const std::uint8_t* /*e2m1*/, std::uint32_t k0,
                                                  int r, int /*half*/) {
        const std::uint32_t scale = (raw.scales >> (8 * (k0 + 2 * r))) & 0xFFU;
        return *reinterpret_cast<const U32x4*>(book + 16 * scale);
    }

    template <int J>
    __device__ __forceinline__ static WmmaBf16 decode(const Raw& raw, const U32x4& table, int r) {
        const std::uint32_t* w = raw.words[r];
        if constexpr (J < 3) {
            return decode_run<false>(w[J], table);
        } else {
            return decode_run<false>(f3_high_run(w[0], w[1], w[2]), table);
        }
    }
};

struct Nvfp4TileCodec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeNvfp4ChunkBytes);

    struct Raw {
        std::uint32_t words[2][4]; // [r][j]
        std::uint32_t scales[2];   // [r]: bytes 2 k + half of lane L for units k = 2 r, 2 r + 1
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, std::uint32_t unit_lane,
                                               std::uint32_t k0) {
        Raw raw;
        const std::uint32_t words = 256 + 16 * unit_lane + 4 * k0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                raw.words[r][j] =
                    load_record<std::uint32_t>(chunk + (words + 16 * kWaveSize * j + 8 * r));
            }
        }
        const auto scales = load_record<U32x2>(chunk + 8 * unit_lane);
        raw.scales[0]     = scales.x;
        raw.scales[1]     = scales.y;
        return raw;
    }

    // Row r's scaled table of its 16-K half `half`: unit k0 + 2 r holds byte 2 k0 + half of
    // scales[r]; every row reads the E2M1 table.
    __device__ __forceinline__ static U32x4 table(const Raw& raw, const std::uint8_t* /*book*/,
                                                  const std::uint8_t* e2m1, std::uint32_t k0, int r,
                                                  int half) {
        const std::uint32_t scale = (raw.scales[r] >> (8 * (2 * k0 + half))) & 0xFFU;
        return *reinterpret_cast<const U32x4*>(e2m1 + 16 * scale);
    }

    template <int J>
    __device__ __forceinline__ static WmmaBf16 decode(const Raw& raw, const U32x4& table, int r) {
        return decode_run<true>(raw.words[r][J], table);
    }
};

struct Mxfp4TileCodec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeMxfp4ChunkBytes);

    struct Raw {
        std::uint32_t words[2][4]; // [r][j]
        std::uint32_t scales;      // bytes k = 0..3 of lane L
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, std::uint32_t unit_lane,
                                               std::uint32_t k0) {
        Raw raw;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                raw.words[r][j] = load_record<std::uint32_t>(
                    chunk + (mxfp4_words_offset(unit_lane, static_cast<std::uint32_t>(j)) + 4 * k0 +
                             8 * r));
            }
        }
        raw.scales = load_record<std::uint32_t>(chunk + mxfp4_scales_offset(unit_lane));
        return raw;
    }

    // Row r's scaled table: its 32-K UE8M0 scale through the E2M1 table.
    __device__ __forceinline__ static U32x4 table(const Raw& raw, const std::uint8_t* /*book*/,
                                                  const std::uint8_t* e2m1, std::uint32_t k0, int r,
                                                  int /*half*/) {
        const std::uint32_t scale = (raw.scales >> (8 * (k0 + 2 * r))) & 0xFFU;
        return *reinterpret_cast<const U32x4*>(e2m1 + 16 * scale);
    }

    template <int J>
    __device__ __forceinline__ static WmmaBf16 decode(const Raw& raw, const U32x4& table, int r) {
        const ScaledE2m1Table scaled{{table.x, table.y}, {table.z, table.w}};
        std::uint32_t run[4];
        decode_mxfp4_run(raw.words[r][J], scaled, run);
        const U32x4 pairs = {run[0], run[1], run[2], run[3]};
        return __builtin_bit_cast(WmmaBf16, pairs);
    }
};

// A8 half-tile codecs: in stage half hc, lane (n, h) reads units u = 0, 1 at record lanes
// L_u = 4 (n % 8) + 2 hc + u and its row unit k: the code words its WMMAs (u, p) read in its half
// h (run 2 p + h), and the row's scale bytes.
struct F3HalfCodec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeF3ChunkBytes);
    static constexpr bool kSigned    = false;
    // One E4M3 scale per 32 K: both WMMAs (u, 0) and (u, 1) share unit u's scale.
    static constexpr bool kGroup32 = true;

    struct Raw {
        std::uint32_t words[2][3]; // [u][j]: all three code words (run 3 needs every one)
        std::uint32_t scales[2];   // [u]: the row's scale byte of L_u
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, std::uint32_t lane_base,
                                               std::uint32_t k, std::uint32_t /*h*/) {
        Raw raw;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::uint32_t lane  = lane_base + static_cast<std::uint32_t>(u);
            const std::uint32_t words = 128 + 16 * lane + 4 * k;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                raw.words[u][j] = load_record<std::uint32_t>(chunk + (words + 16 * kWaveSize * j));
            }
            raw.scales[u] = load_record<std::uint8_t>(chunk + (4 * lane + k));
        }
        return raw;
    }

    // Run 2 p + h: words 0 and 1 for p = 0; word 2, or for h = 1 run 3, for p = 1.
    __device__ __forceinline__ static std::uint32_t run(const Raw& raw, int u, int p, bool upper) {
        const std::uint32_t* w = raw.words[u];
        if (p == 0) { return upper ? w[1] : w[0]; }
        return upper ? f3_high_run(w[0], w[1], w[2]) : w[2];
    }

    __device__ __forceinline__ static std::uint32_t scale_code(const Raw& raw, int u, int /*p*/) {
        return raw.scales[u];
    }
};

struct Nvfp4HalfCodec {
    static constexpr int kChunkBytes = static_cast<int>(kMoeNvfp4ChunkBytes);
    static constexpr bool kSigned    = true;
    // One E4M3 scale per 16 K: WMMA (u, p) takes unit u's scale of half p.
    static constexpr bool kGroup32 = false;

    struct Raw {
        std::uint32_t words[2][2]; // [u][p]: code word 2 p + h
        std::uint32_t scales[2];   // [u]: the row's scale bytes of halves p = 0, 1 in bits 8 p
    };

    __device__ __forceinline__ static Raw load(RecordBytes chunk, std::uint32_t lane_base,
                                               std::uint32_t k, std::uint32_t h) {
        Raw raw;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::uint32_t lane  = lane_base + static_cast<std::uint32_t>(u);
            const std::uint32_t words = 256 + 16 * lane + 4 * k;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t j = 2 * static_cast<std::uint32_t>(p) + h;
                raw.words[u][p] = load_record<std::uint32_t>(chunk + (words + 16 * kWaveSize * j));
            }
            raw.scales[u] = load_record<std::uint16_t>(chunk + (8 * lane + 2 * k));
        }
        return raw;
    }

    __device__ __forceinline__ static std::uint32_t run(const Raw& raw, int u, int p,
                                                        bool /*upper*/) {
        return raw.words[u][p];
    }

    __device__ __forceinline__ static std::uint32_t scale_code(const Raw& raw, int u, int p) {
        return (raw.scales[u] >> (8 * p)) & 0xFFU;
    }
};

// --- Activation profiles -------------------------------------------------------------------------

// Each profile maps an item's (job, group) onto its waves (see "GEMM item"), stages one 16-byte
// activation unit in pair order (see "K order"), multiplies one stage and writes the epilogue.
// Wave<Plane> holds one wave's per-item values: its record tile, its lane's coordinates and its
// tables or books and matrix scales.

// A16: BF16 activations, 64 per staged row at a 144-byte stride (36 dwords, so the 16 rows of a
// fragment read start at distinct multiples of four dwords modulo 64 banks). Eight waves, wave w
// owning record tile 8 g + w as two n-blocks (local rows n and 16 + n of lane n); B is the decoded
// weight, exact in BF16, read through the scaled tables.
struct A16 {
    static constexpr int kWaves          = 8;
    static constexpr int kWavesPerEu     = 4;
    static constexpr int kActivationSets = 1;
    static constexpr int kRecordAhead    = 2;
    static constexpr int kRowBytes       = 144;
    static constexpr int kElementBytes   = 2;

    template <MoeExpertCodec C>
    using Codec = std::conditional_t<
        C == MoeExpertCodec::F3G32, F3TileCodec,
        std::conditional_t<C == MoeExpertCodec::Mxfp4G32, Mxfp4TileCodec, Nvfp4TileCodec>>;

    template <int M>
    struct Acc {
        WmmaF32 v[2][M]; // [n-block][m-block]
    };

    // Eight BF16 (x0..x7) -> (x0,x2) (x4,x6) (x1,x3) (x5,x7).
    __device__ __forceinline__ static uint4 pair_order(const uint4& s) {
        return make_uint4(__builtin_amdgcn_perm(s.y, s.x, 0x05040100U),
                          __builtin_amdgcn_perm(s.w, s.z, 0x05040100U),
                          __builtin_amdgcn_perm(s.y, s.x, 0x07060302U),
                          __builtin_amdgcn_perm(s.w, s.z, 0x07060302U));
    }

    template <class Plane>
    struct Wave {
        int n;
        int h;
        int tile;
        std::uint32_t k0;
        const std::uint8_t* books[2]; // [r]: row r's F3 book table
        const std::uint8_t* e2m1;
        float scales[2]; // [r]: row r's FP32 matrix scale

        __device__ __forceinline__ Wave(const GemmParams& p, const std::uint8_t* lds, int group,
                                        int wave, int lane, int expert)
            : n(lane % 16), h(lane / 16), tile(kItemTiles * group + wave),
              k0(static_cast<std::uint32_t>(n / 8)) {
            // gate|up: row 0 gate (book 0), row 1 up (book 1); down: both rows the down book.
            books[0]  = lds;
            books[1]  = lds + (kGateUp<Plane> ? kTableBytes : 0);
            e2m1      = lds + (Plane::kTables - 1) * kTableBytes;
            scales[0] = p.matrix_scales[3 * expert + plane_matrix<Plane>(0)];
            if constexpr (kGateUp<Plane>) {
                scales[1] = p.matrix_scales[3 * expert + plane_matrix<Plane>(1)];
            } else {
                scales[1] = scales[0];
            }
        }

        // The lane's A row in a stage buffer: row n, lane half h's 32 K of each step pair.
        __device__ __forceinline__ int a_offset() const { return n * kRowBytes + 64 * h; }

        template <class C>
        __device__ __forceinline__ typename C::Raw load(RecordBytes chunk, int half) const {
            return C::load(chunk, static_cast<std::uint32_t>(4 * (n % 8) + 2 * half + h), k0);
        }

        // Step s takes run s of the lane's unit (K 32 c + 8 s .. +7, c = 2 hc + h) on both sides.
        template <class C, int M>
        __device__ __forceinline__ void compute(const typename C::Raw& raw,
                                                const std::uint8_t* a_rows, Acc<M>& acc) const {
            U32x4 tables[2][2]; // [r][16-K half]
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    tables[r][half] = C::table(raw, books[r], e2m1, k0, r, half);
                }
            }
            // The scheduling barriers keep one step's fragments in flight (the register budget of
            // four waves per SIMD).
            const auto step = [&]<int S>() {
                const WmmaBf16 b0 = C::template decode<S>(raw, tables[0][S / 2], 0);
                const WmmaBf16 b1 = C::template decode<S>(raw, tables[1][S / 2], 1);
#pragma unroll
                for (int mb = 0; mb < M; ++mb) {
                    const WmmaBf16 a =
                        *reinterpret_cast<const WmmaBf16*>(a_rows + 16 * mb * kRowBytes + 16 * S);
                    acc.v[0][mb] = wmma(a, b0, acc.v[0][mb]);
                    acc.v[1][mb] = wmma(a, b1, acc.v[1][mb]);
                }
                __builtin_amdgcn_sched_barrier(0);
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }

        // One m-block: gate|up writes gated row 16 tile + n of each token (gate in n-block 0, up
        // in n-block 1); Nano up writes gated rows 32 tile + n and 32 tile + 16 + n, and down
        // contribution rows of the same numbers.
        __device__ __forceinline__ void finish_block(const GemmParams& p, int first, int count,
                                                     int mb, const WmmaF32& acc0,
                                                     const WmmaF32& acc1) const {
            const int token0 = 16 * mb + 8 * h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int token = token0 + e;
                if (token < count) {
                    const int position = first + token;
                    if constexpr (kGateUp<Plane>) {
                        p.gated[position * kMoeIntermediate + 16 * tile + n] =
                            bf16_round(silu_fast(acc0[e] * scales[0]) * (acc1[e] * scales[1]));
                    } else if constexpr (Plane::kOutput == PlaneOutput::ClampedRelu2) {
                        std::uint16_t* row =
                            p.gated + position * Plane::kGeometry.intermediate + 32 * tile + n;
                        row[0]  = bf16_round(clamped_relu2_fast(acc0[e] * scales[0]));
                        row[16] = bf16_round(clamped_relu2_fast(acc1[e] * scales[1]));
                    } else {
                        const float weight = p.weight_of[position];
                        std::uint16_t* row =
                            p.contributions + position * Plane::kGeometry.hidden + 32 * tile + n;
                        row[0]  = bf16_round(acc0[e] * scales[0] * weight);
                        row[16] = bf16_round(acc1[e] * scales[1] * weight);
                    }
                }
            }
        }

        // The epilogue loops over the m-blocks at run time, rotating the accumulators so that
        // every iteration reads m-block 0: one copy of its code instead of M.
        template <int M>
        __device__ __forceinline__ void finish(const GemmParams& p, int first, int count,
                                               Acc<M>& acc) const {
#pragma unroll 1
            for (int mb = 0; mb < M; ++mb) {
                finish_block(p, first, count, mb, acc.v[0][0], acc.v[1][0]);
#pragma unroll
                for (int i = 0; i + 1 < M; ++i) {
                    acc.v[0][i] = acc.v[0][i + 1];
                    acc.v[1][i] = acc.v[1][i + 1];
                }
            }
        }
    };
};

// A8: E4M3 activation codes, 64 per staged row at an 80-byte stride (20 dwords: the 16 rows x two
// K halves of a fragment read cover all 64 banks). Sixteen waves, wave w owning half-tile
// t = 16 g + w as one n-block; B is the code expanded exactly to E4M3 (E2M1 values are E4M3
// values), and each scale group's WMMA partial starts from zero and is added to the accumulator
// times f = E4M3 block scale * FP32 matrix scale.
struct A8 {
    static constexpr int kWaves          = 16;
    static constexpr int kWavesPerEu     = 8;
    static constexpr int kActivationSets = 2;
    static constexpr int kRecordAhead    = 3;
    static constexpr int kRowBytes       = 80;
    static constexpr int kElementBytes   = 1;

    template <MoeExpertCodec C>
    using Codec = std::conditional_t<C == MoeExpertCodec::F3G32, F3HalfCodec, Nvfp4HalfCodec>;

    template <int M>
    struct Acc {
        WmmaF32 v[M];
    };

    // Sixteen codes, two runs of eight (x0..x7) -> (x0,x2,x4,x6) (x1,x3,x5,x7).
    __device__ __forceinline__ static uint4 pair_order(const uint4& s) {
        return make_uint4(__builtin_amdgcn_perm(s.y, s.x, 0x06040200U),
                          __builtin_amdgcn_perm(s.y, s.x, 0x07050301U),
                          __builtin_amdgcn_perm(s.w, s.z, 0x06040200U),
                          __builtin_amdgcn_perm(s.w, s.z, 0x07050301U));
    }

    template <class Plane>
    struct Wave {
        int n;
        int h;
        int half_tile;
        int tile;
        std::uint32_t k;
        std::uint32_t low; // the lane's F3 book as E4M3 bytes, entry v in byte v of {high:low}
        std::uint32_t high;
        float matrix_scale;

        // Column n is local row n % 8 + 8 k, k = 2 (n / 8) + t % 2: in the gate|up plane lanes
        // n < 8 hold gate row 16 (t / 2) + 8 (t % 2) + n % 8 and lanes n + 8 its up row; in the
        // down plane down row 32 (t / 2) + n % 8 + 8 k.
        __device__ __forceinline__ Wave(const GemmParams& p, const std::uint8_t* /*lds*/, int group,
                                        int wave, int lane, int expert)
            : n(lane % 16), h(lane / 16), half_tile(2 * kItemTiles * group + wave),
              tile(half_tile / 2), k(static_cast<std::uint32_t>(2 * (n / 8) + half_tile % 2)) {
            // gate|up: lanes n < 8 the gate matrix, n >= 8 up; down: the down matrix. A select,
            // not an index: a lane-dependent index into the kernel arguments would copy them to
            // scratch.
            const bool up = kGateUp<Plane> && n >= 8;
            low           = up ? p.fp8_books[1][0] : p.fp8_books[0][0];
            high          = up ? p.fp8_books[1][1] : p.fp8_books[0][1];
            matrix_scale  = p.matrix_scales[3 * expert + (kGateUp<Plane> ? (up ? 1 : 0) : 2)];
        }

        // The lane's A row in a stage buffer: row n, lane half h of each 16-K group.
        __device__ __forceinline__ int a_offset() const { return n * kRowBytes + 8 * h; }

        template <class C>
        __device__ __forceinline__ typename C::Raw load(RecordBytes chunk, int half) const {
            return C::load(chunk, static_cast<std::uint32_t>(4 * (n % 8) + 2 * half), k,
                           static_cast<std::uint32_t>(h));
        }

        // WMMA (u, p) takes run 2 p + h of unit u: K 32 u + 16 p + 8 h .. +7 of the stage.
        template <class C, int M>
        __device__ __forceinline__ void compute(const typename C::Raw& raw,
                                                const std::uint8_t* a_rows, Acc<M>& acc) const {
            const std::uint32_t book_low  = C::kSigned ? kE2m1E4m3Low : low;
            const std::uint32_t book_high = C::kSigned ? kE2m1E4m3High : high;
            const bool upper              = h != 0;
            WmmaFp8 b[2][2]; // [u][p]
            float f[2][2];   // [u][p]: block scale times matrix scale
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    b[u][q] =
                        decode_run_fp8<C::kSigned>(C::run(raw, u, q, upper), book_low, book_high);
                    f[u][q] = e4m3_to_float(C::scale_code(raw, u, q)) * matrix_scale;
                }
            }
            const auto accumulate = [](WmmaF32& sum, const WmmaF32& partial, float factor) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { sum[e] = __builtin_fmaf(partial[e], factor, sum[e]); }
            };
            // A fragments [u][p] of one m-block, loaded one m-block ahead of their WMMAs; the
            // scheduling barrier keeps one m-block's partials in flight (the register budget of
            // eight waves per SIMD).
            const auto load_a = [&](WmmaFp8(&a)[2][2], int mb) {
                const std::uint8_t* row = a_rows + 16 * mb * kRowBytes;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    a[u][0] = *reinterpret_cast<const WmmaFp8*>(row + 32 * u);
                    a[u][1] = *reinterpret_cast<const WmmaFp8*>(row + 32 * u + 16);
                }
            };
            WmmaFp8 a[2][2];
            load_a(a, 0);
#pragma unroll
            for (int mb = 0; mb < M; ++mb) {
                WmmaFp8 next[2][2];
                if (mb + 1 < M) { load_a(next, mb + 1); }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if constexpr (C::kGroup32) {
                        WmmaF32 partial = wmma_fp8(a[u][0], b[u][0], WmmaF32{});
                        partial         = wmma_fp8(a[u][1], b[u][1], partial);
                        accumulate(acc.v[mb], partial, f[u][0]);
                    } else {
                        accumulate(acc.v[mb], wmma_fp8(a[u][0], b[u][0], WmmaF32{}), f[u][0]);
                        accumulate(acc.v[mb], wmma_fp8(a[u][1], b[u][1], WmmaF32{}), f[u][1]);
                    }
                }
                // The m-block's accumulators are complete here. Without this register fence the
                // compiler moves the stage's FMAs after all of its WMMAs, which keeps every
                // m-block's partials live at once and spills.
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float value = acc.v[mb][e];
                    // NOLINTNEXTLINE(portability-no-assembler): a register fence; no builtin
                    asm volatile("" : "+v"(value));
                    acc.v[mb][e] = value;
                }
                __builtin_amdgcn_sched_barrier(0);
                if (mb + 1 < M) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        a[u][0] = next[u][0];
                        a[u][1] = next[u][1];
                    }
                }
            }
        }

        // One m-block. The accumulators carry block and matrix scales; the A row's FP32 scale
        // completes the dot product (the token's x scale for gate|up, the position's down scale
        // for down). gate|up: lane n < 8 takes the up value of its row from lane n + 8 and writes
        // the product.
        __device__ __forceinline__ void finish_block(const GemmParams& p, int first, int count,
                                                     int mb, const WmmaF32& acc) const {
            const int token0 = 16 * mb + 8 * h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int token    = token0 + e;
                const int position = first + min(token, count - 1);
                if constexpr (kGateUp<Plane>) {
                    const float value = acc[e] * p.row_scales[p.token_of[position]];
                    const float up    = __shfl_xor(value, 8, kWaveSize);
                    if (n < 8 && token < count) {
                        p.gated[position * kMoeIntermediate + 16 * tile + 8 * (half_tile % 2) +
                                n % 8] = bf16_round(silu_fast(value) * up);
                    }
                } else if (token < count) {
                    p.contributions[position * kMoeHidden + 32 * tile + n % 8 +
                                    8 * static_cast<int>(k)] =
                        bf16_round(acc[e] * p.row_scales[position] * p.weight_of[position]);
                }
            }
            // One m-block's row-scale loads in flight.
            __builtin_amdgcn_sched_barrier(0);
        }

        template <int M>
        __device__ __forceinline__ void finish(const GemmParams& p, int first, int count,
                                               Acc<M>& acc) const {
#pragma unroll 1
            for (int mb = 0; mb < M; ++mb) {
                finish_block(p, first, count, mb, acc.v[0]);
#pragma unroll
                for (int i = 0; i + 1 < M; ++i) { acc.v[i] = acc.v[i + 1]; }
            }
        }
    };
};

// A16: builds the workgroup's MXFP4 table: entry s is the ScaledE2m1Table of scale byte s, exact
// for the scale bytes a record may hold and unspecified for the others.
__device__ __forceinline__ void build_mxfp4_table(std::uint8_t* lds) {
    for (int scale = static_cast<int>(threadIdx.x); scale < kScaleCodes;
         scale += static_cast<int>(blockDim.x)) {
        reinterpret_cast<ScaledE2m1Table*>(lds)[scale] =
            scaled_e2m1_table(static_cast<std::uint32_t>(scale));
    }
}

// A16: builds the workgroup's scaled tables: table i, scale byte s, entry v = BF16(book_i[v] * s).
template <int Tables>
__device__ __forceinline__ void build_tables(std::uint8_t* lds, const std::uint32_t (&books)[3]) {
    for (int index = static_cast<int>(threadIdx.x); index < Tables * kScaleCodes;
         index += static_cast<int>(blockDim.x)) {
        const int table          = index / kScaleCodes;
        const std::uint32_t book = books[table];
        const float scale        = e4m3_to_float(static_cast<std::uint32_t>(index % kScaleCodes));
        U32x4 bytes              = {0U, 0U, 0U, 0U};
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const std::uint32_t nibble = (book >> (4 * v)) & 0xFU;
            const std::uint32_t code   = nibble & 7U;
            // E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
            const float magnitude =
                code == 0   ? 0.0F
                : code == 1 ? 0.5F
                            : static_cast<float>((2U + (code & 1U)) << (code >> 1)) * 0.25F;
            const float value = (nibble & 8U) != 0 ? -magnitude : magnitude;
            // Exact: the product has at most six significant bits.
            const std::uint32_t bits = __float_as_uint(value * scale) >> 16;
            const int word           = v / 4;
            const int shift          = 8 * (v % 4);
            bytes[word] |= (bits & 0xFFU) << shift;
            bytes[2 + word] |= (bits >> 8) << shift;
        }
        *reinterpret_cast<U32x4*>(lds + index * 16) = bytes;
    }
}

// LDS of a GEMM workgroup: A16's scaled tables (kTables x [256][16 bytes]), then two activation
// stages [128][Profile::kRowBytes].
template <class Profile, class Plane>
constexpr int gemm_table_bytes() {
    return std::is_same_v<Profile, A16> ? Plane::kTables * kTableBytes : 0;
}

template <class Profile, class Plane>
constexpr int gemm_lds_bytes() {
    return gemm_table_bytes<Profile, Plane>() + 2 * kJobTokens * Profile::kRowBytes;
}

// One item: the job's tokens (M m-blocks) times the wave's record rows over Plane::kStages stages
// of 64 K (see "Pipeline").
template <class Profile, class Plane, MoeExpertCodec C, int M>
__device__ __forceinline__ void run_item(const GemmParams& p, std::uint8_t* lds, const Job& job,
                                         int group) {
    using Codec            = typename Profile::template Codec<C>;
    constexpr int kThreads = Profile::kWaves * kWaveSize;
    constexpr int kAhead   = Profile::kRecordAhead;
    constexpr int kSets    = Profile::kActivationSets;
    constexpr int kSlots   = kAhead + 1;
    // The ring slot and activation set of stage t are t % kSlots and t % kSets, compile-time
    // indices in an iteration unrolled kUnroll times.
    constexpr int kUnroll       = kSlots % kSets == 0 ? kSlots : kSlots * kSets;
    constexpr int kStages       = Plane::kStages;
    constexpr int kRowBytes     = Profile::kRowBytes;
    constexpr int kStageBytes   = kJobTokens * kRowBytes;
    constexpr int kRowUnits     = kStageK * Profile::kElementBytes / 16; // 16-byte units of a row
    constexpr int kUnits        = kJobTokens * kRowUnits / kThreads;     // per thread and stage
    constexpr int kWaveTokens   = kWaveSize / kRowUnits; // tokens one wave stages per unit index
    constexpr int kStageSrcStep = kStageK * Profile::kElementBytes;
    constexpr int kRows         = 16 * M;
    static_assert(kUnits * kThreads == kJobTokens * kRowUnits && 16 % kWaveTokens == 0);

    const int tid = static_cast<int>(threadIdx.x);
    // Uniform, so the record base and every per-wave value stay scalar.
    const int wave   = __builtin_amdgcn_readfirstlane(tid / kWaveSize);
    const int expert = __builtin_amdgcn_readfirstlane(static_cast<int>(job.shape >> 16));
    const int count  = __builtin_amdgcn_readfirstlane(static_cast<int>(job.shape & 0xFFFFU));
    const int first  = __builtin_amdgcn_readfirstlane(job.first);
    const typename Profile::template Wave<Plane> lanes(p, lds, group, wave, tid % kWaveSize,
                                                       expert);
    const auto entry_lo = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(job.entry & 0xFFFFFFFFU)));
    const auto entry_hi = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(job.entry >> 32)));
    const RecordBytes chunks =
        record_address((static_cast<std::uint64_t>(entry_hi) << 32) | entry_lo) +
        static_cast<std::int64_t>(Plane::kChunkFirst + Plane::kTileChunks * lanes.tile) *
            Codec::kChunkBytes;
    std::uint8_t* stages       = lds + gemm_table_bytes<Profile, Plane>();
    const std::uint8_t* a_lane = stages + lanes.a_offset();

    // Staging: thread tid takes units idx = tid + kThreads i: token idx / kRowUnits, unit
    // idx % kRowUnits. Only the job's M m-blocks' rows are staged; whether a unit index is, is
    // uniform over the wave (its kWaveTokens tokens share one m-block). Rows past the job's tokens
    // repeat its last token and are never read back.
    std::uint32_t sources[kUnits]; // byte offsets in the activation matrix
    int targets[kUnits];
    bool staged[kUnits];
#pragma unroll
    for (int i = 0; i < kUnits; ++i) {
        const int index = tid + kThreads * i;
        const int token = index / kRowUnits;
        const int unit  = index % kRowUnits;
        targets[i]      = token * kRowBytes + 16 * unit;
        sources[i] = static_cast<std::uint32_t>(Plane::a_row(p, first + min(token, count - 1)) *
                                                    Plane::kRowLength * Profile::kElementBytes +
                                                16 * unit);
        staged[i]  = (kThreads * i + kWaveSize * wave) / kRowUnits < kRows;
    }
    uint4 activations[kSets][kUnits];
    const auto activation_load = [&]<int Set>(int stage) {
#pragma unroll
        for (int i = 0; i < kUnits; ++i) {
            if (staged[i]) {
                activations[Set][i] = *reinterpret_cast<const uint4*>(p.activations + sources[i] +
                                                                      kStageSrcStep * stage);
            }
        }
    };
    const auto activation_store = [&]<int Set>(int stage) {
        std::uint8_t* buffer = stages + (stage % 2) * kStageBytes;
#pragma unroll
        for (int i = 0; i < kUnits; ++i) {
            if (staged[i]) {
                *reinterpret_cast<uint4*>(buffer + targets[i]) =
                    Profile::pair_order(activations[Set][i]);
            }
        }
    };
    typename Codec::Raw ring[kSlots];
    const auto record_load = [&]<int Slot>(int stage) {
        ring[Slot] =
            lanes.template load<Codec>(chunks + (stage / 2) * Codec::kChunkBytes, stage % 2);
    };

    typename Profile::template Acc<M> acc{}; // zero

    // Stage t: issue the activation loads of stage t + S (S = kSets, one or two register sets)
    // and the record loads of stage t + A (A = kAhead = S + 1; both clamped to the last stage, so
    // every iteration issues the same loads), multiply stage t from ring slot t % (A + 1) and LDS
    // buffer t % 2, then store the activations of stage t + 1 into buffer (t + 1) % 2 and
    // synchronize. Loads complete in issue order, so waiting for stage t + 1's activations (issued
    // in stage t + 1 - S) also waits for the records issued before them, those of stage t + A - S
    // = t + 1: records get A stages of latency and activations S. The barrier also orders every
    // wave's reads of buffer t % 2 before its next store.
    static_assert(kAhead == kSets + 1);
    const auto iteration = [&]<int I>(int t) {
        activation_load.template operator()<I % kSets>(min(t + kSets, kStages - 1));
        record_load.template operator()<(I + kAhead) % kSlots>(min(t + kAhead, kStages - 1));
        __builtin_amdgcn_sched_barrier(0);
        lanes.template compute<Codec, M>(ring[I % kSlots], a_lane + (t % 2) * kStageBytes, acc);
        __builtin_amdgcn_sched_barrier(0);
        if (t + 1 < kStages) {
            activation_store.template operator()<(I + 1) % kSets>(t + 1);
            lds_barrier();
        }
    };
    // Prologue: stage 0's activations into buffer 0, records of stages 0 .. A - 1 into their
    // slots, and with two sets stage 1's activations into set 1.
    activation_load.template operator()<0>(0);
    [&]<int... Slot>(std::integer_sequence<int, Slot...>) {
        (record_load.template operator()<Slot>(min(Slot, kStages - 1)), ...);
    }(std::make_integer_sequence<int, kAhead>{});
    activation_store.template operator()<0>(0);
    if constexpr (kSets == 2) { activation_load.template operator()<1>(min(1, kStages - 1)); }
    lds_barrier();
    constexpr int kFull = kStages / kUnroll * kUnroll;
    for (int t = 0; t < kFull; t += kUnroll) {
        [&]<int... I>(std::integer_sequence<int, I...>) {
            (iteration.template operator()<I>(t + I), ...);
        }(std::make_integer_sequence<int, kUnroll>{});
    }
    // The last kStages % kUnroll stages.
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (iteration.template operator()<I>(kFull + I), ...);
    }(std::make_integer_sequence<int, kStages % kUnroll>{});
    lanes.template finish<M>(p, first, count, acc);
}

// One item, specialized on the job's codec and m-block count (both uniform over the workgroup), so
// a stage's fragment loads and WMMAs are straight-line code the compiler can overlap.
template <class Profile, class Plane, MoeExpertCodec C>
__device__ __forceinline__ void run_job(const GemmParams& p, std::uint8_t* lds, const Job& job,
                                        int group) {
    const int m_blocks =
        (__builtin_amdgcn_readfirstlane(static_cast<int>(job.shape & 0xFFFFU)) + 15) / 16;
    switch (m_blocks) {
    case 1:
        run_item<Profile, Plane, C, 1>(p, lds, job, group);
        break;
    case 2:
        run_item<Profile, Plane, C, 2>(p, lds, job, group);
        break;
    case 3:
        run_item<Profile, Plane, C, 3>(p, lds, job, group);
        break;
    case 4:
        run_item<Profile, Plane, C, 4>(p, lds, job, group);
        break;
    case 5:
        run_item<Profile, Plane, C, 5>(p, lds, job, group);
        break;
    case 6:
        run_item<Profile, Plane, C, 6>(p, lds, job, group);
        break;
    case 7:
        run_item<Profile, Plane, C, 7>(p, lds, job, group);
        break;
    default:
        run_item<Profile, Plane, C, kMBlocks>(p, lds, job, group);
        break;
    }
}

// The persistent item loop of both GEMM kernels: each workgroup claims items in order until the
// jobs' items are exhausted. Grid: kGemmBlocksPerUnit per WGP, block Profile::kWaves waves, dynamic
// LDS gemm_lds_bytes<Profile, Plane>(); compiled for Profile::kWavesPerEu waves per SIMD (A16 four,
// at most 256 VGPRs; A8 eight, at most 192), so two workgroups share a WGP.
//
// With yield_while the grid is kYieldGrids times as large. A workgroup that finds the word set
// after an item leaves, and one of those still to be dispatched continues once it gets a place.
// The last kGemmBlocksPerUnit per WGP, from staying_from on, never leave early: each runs until no
// item is left, so every item is computed however often the others left. Leaving must not lose a
// claimed item, so a claim then follows its predecessor's item and the read of the word, which
// costs two round trips per item. The word is only a hint: its read is relaxed, and no data
// depends on it. Its device-scope load goes to the L2, so it sees the current value.
template <class Profile, class Plane>
__global__ void __launch_bounds__(Profile::kWaves* kWaveSize)
    __attribute__((amdgpu_waves_per_eu(Profile::kWavesPerEu))) gemm_kernel(const GemmParams p) {
    extern __shared__ __attribute__((aligned(16))) std::uint8_t lds[];
    __shared__ int s_item;
    if constexpr (Plane::kGeometry.record_codecs == MoeRecordCodecs::Mxfp4G32) {
        build_mxfp4_table(lds);
    } else if constexpr (std::is_same_v<Profile, A16>) {
        build_tables<Plane::kTables>(lds, p.books);
    }
    const int items = static_cast<int>(p.control[kJobCount]) * Plane::kGroups;
    // Only Nano takes the word (moe_helper_experts); the other kernels keep the plain loop.
    const bool yields = Plane::kGeometry == kNanoMoe && p.yield_while != nullptr;
    const bool stays  = static_cast<int>(blockIdx.x) >= p.staying_from;
    // Without yield_while thread 0 claims the next item when an item starts, so the claim's round
    // trip overlaps the item. It publishes the claim in s_item after the item, whose barriers
    // ordered every wave's read of the previous value before that write.
    if (threadIdx.x == 0) { s_item = static_cast<int>(atomicAdd(p.claims + Plane::kClaim, 1U)); }
    for (;;) {
        lds_barrier(); // also publishes the A16 tables before the first item
        const int item = s_item;
        if (item >= items) { return; }
        std::uint32_t next = 0;
        if (threadIdx.x == 0 && !yields) { next = atomicAdd(p.claims + Plane::kClaim, 1U); }
        const Job& job  = p.jobs[item / Plane::kGroups];
        const int group = item % Plane::kGroups;
        if constexpr (Plane::kGeometry.record_codecs == MoeRecordCodecs::Mxfp4G32) {
            run_job<Profile, Plane, MoeExpertCodec::Mxfp4G32>(p, lds, job, group);
        } else if ((job.entry & 1U) != 0) {
            run_job<Profile, Plane, MoeExpertCodec::F3G32>(p, lds, job, group);
        } else {
            run_job<Profile, Plane, MoeExpertCodec::Nvfp4G16>(p, lds, job, group);
        }
        if (threadIdx.x == 0) {
            if (yields) {
                const bool leaves =
                    !stays && __hip_atomic_load(p.yield_while, __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_AGENT) != 0;
                next = leaves ? static_cast<std::uint32_t>(items)
                              : atomicAdd(p.claims + Plane::kClaim, 1U);
            }
            s_item = static_cast<int>(next);
        }
    }
}

// --- A8 quantize ---------------------------------------------------------------------------------

// Grid: min(ceil(capacity / 8), kQuantizeBlocksPerUnit per WGP) (persistent), block
// kQuantizeThreads. Wave w of workgroup b quantizes rows 8 b + w, then every 8 * grid further,
// below min(*rows, capacity); lane l holds the row's BF16 elements 4 (l + 32 i) .. +3, i < 5. The
// row maximum is exact in any order (a wave butterfly of fmaxf); the scale and each quotient are
// IEEE FP32 divisions (HIP's default correctly rounded division). No LDS, no barriers.
__global__ void __launch_bounds__(kQuantizeThreads) quantize_rows_kernel(const QuantizeParams p) {
    const int lane  = static_cast<int>(threadIdx.x) % kWaveSize;
    const int wave  = static_cast<int>(threadIdx.x) / kWaveSize;
    const int rows  = static_cast<int>(min(*p.rows, static_cast<std::uint32_t>(p.capacity)));
    const int waves = static_cast<int>(gridDim.x) * kQuantizeWaves;
    for (int row = static_cast<int>(blockIdx.x) * kQuantizeWaves + wave; row < rows; row += waves) {
        const auto* source = reinterpret_cast<const U32x2*>(p.x + row * kMoeIntermediate);
        float values[kQuantizeLaneUnits][4];
        float maximum = 0.0F;
#pragma unroll
        for (int i = 0; i < kQuantizeLaneUnits; ++i) {
            const U32x2 bits = source[lane + kWaveSize * i];
            values[i][0]     = __uint_as_float(bits.x << 16);
            values[i][1]     = __uint_as_float(bits.x & 0xFFFF0000U);
            values[i][2]     = __uint_as_float(bits.y << 16);
            values[i][3]     = __uint_as_float(bits.y & 0xFFFF0000U);
#pragma unroll
            for (int v = 0; v < 4; ++v) { maximum = fmaxf(maximum, fabsf(values[i][v])); }
        }
#pragma unroll
        for (int offset = kWaveSize / 2; offset >= 1; offset /= 2) {
            maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kWaveSize));
        }
        const float scale = maximum / kE4m3Max;
        if (lane == 0) { p.scales[row] = scale; }
        auto* codes = reinterpret_cast<std::uint32_t*>(p.codes + row * kMoeIntermediate);
#pragma unroll
        for (int i = 0; i < kQuantizeLaneUnits; ++i) {
            std::uint32_t word = 0; // a zero row: scale +0, every code +0
            if (maximum != 0.0F) {
                word = e4m3_pair(values[i][0] / scale, values[i][1] / scale) |
                       (e4m3_pair(values[i][2] / scale, values[i][3] / scale) << 16);
            }
            codes[lane + kWaveSize * i] = word;
        }
    }
}

// E4M3 bytes of an F3 book's entries (E2M1 nibbles), entry v in byte v of {[1]:[0]}.
std::array<std::uint32_t, 2> fp8_book(std::uint32_t book) {
    constexpr std::uint8_t kMagnitudes[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
    std::array<std::uint32_t, 2> table{};
    for (int v = 0; v < 8; ++v) {
        const std::uint32_t nibble = (book >> (4 * v)) & 0xFU;
        const std::uint32_t byte   = kMagnitudes[nibble & 7U] | ((nibble & 8U) != 0 ? 0x80U : 0U);
        table[static_cast<std::size_t>(v / 4)] |= byte << (8 * (v % 4));
    }
    return table;
}

// --- Combine -------------------------------------------------------------------------------------

// Grid: min(max_tokens, kCombineBlocksPerUnit per WGP), block combine_threads(Hidden); token t by
// workgroup t mod grid. Each thread reads four columns of each active entry's BF16 contribution
// (eight bytes), sums them in FP32, then stores 16 FP32 bytes or eight BF16 bytes (one rounding
// per column). No LDS or barriers. Rows t >= N are not written;
// y is 16-byte aligned and its row stride is Hidden elements in the selected output dtype.
template <MoeHelperOutputDtype Dtype, int Hidden>
__global__ void __launch_bounds__(combine_threads(Hidden)) combine_kernel(const CombineParams p) {
    constexpr int kRowVectors = Hidden / 4;
    constexpr int kThreads    = combine_threads(Hidden);
    static_assert(kRowVectors % kThreads == 0);
    const int tokens          = token_count(p.tokens, p.max_tokens);
    const auto* contributions = reinterpret_cast<const U32x2*>(p.contributions);
    for (int t = static_cast<int>(blockIdx.x); t < tokens; t += static_cast<int>(gridDim.x)) {
        int positions[kRoutes];
#pragma unroll
        for (int j = 0; j < kRoutes; ++j) {
            positions[j] = __builtin_amdgcn_readfirstlane(p.position[t * kRoutes + j]);
        }
#pragma unroll
        for (int c = 0; c < kRowVectors / kThreads; ++c) {
            const int column = static_cast<int>(threadIdx.x) + kThreads * c;
            float4 sum       = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
            for (int j = 0; j < kRoutes; ++j) {
                if (positions[j] >= 0) {
                    const U32x2 v = contributions[positions[j] * kRowVectors + column];
                    sum.x += __uint_as_float(v.x << 16);
                    sum.y += __uint_as_float(v.x & 0xFFFF0000U);
                    sum.z += __uint_as_float(v.y << 16);
                    sum.w += __uint_as_float(v.y & 0xFFFF0000U);
                }
            }
            const int index = t * kRowVectors + column;
            if constexpr (Dtype == MoeHelperOutputDtype::Bf16) {
                *reinterpret_cast<U32x2*>(static_cast<std::uint16_t*>(p.y) + 4 * index) = {
                    static_cast<std::uint32_t>(bf16_round(sum.x)) |
                        (static_cast<std::uint32_t>(bf16_round(sum.y)) << 16),
                    static_cast<std::uint32_t>(bf16_round(sum.z)) |
                        (static_cast<std::uint32_t>(bf16_round(sum.w)) << 16)};
            } else {
                static_cast<float4*>(p.y)[index] = sum;
            }
        }
    }
}

// Persistent GEMM workgroups per WGP: two (A16 four waves per SIMD and 48 KiB of LDS each, A8
// eight waves per SIMD).
constexpr int kGemmBlocksPerUnit     = 2;
constexpr int kCombineBlocksPerUnit  = 16;
constexpr int kQuantizeBlocksPerUnit = 8;
// Grids of a GEMM kernel with yield_while, all but one of which may leave early. A round's call
// displaces about one grid, and about three such calls fall into one kernel of a 4096-token
// prefill call at Nano. Workgroups that find no item left cost their dispatch only.
constexpr int kYieldGrids = 6;

template <class Kernel, class Params>
void launch(Kernel kernel, int grid, int threads, int lds_bytes, const Params& params,
            hipStream_t stream, const char* what) {
    Params copy         = params;
    void* kernel_args[] = {&copy};
    // hipLaunchKernel returns this launch's status, not an earlier error still latched in the
    // runtime's last-error state.
    hip_check(hipLaunchKernel(reinterpret_cast<const void*>(kernel),
                              dim3(static_cast<unsigned>(grid)),
                              dim3(static_cast<unsigned>(threads)), kernel_args,
                              static_cast<std::size_t>(lds_bytes), stream),
              what);
}

} // namespace

std::size_t moe_helper_grouped_workspace_bytes(const MoeGeometry& geometry,
                                               std::int32_t max_tokens) {
    return layout_of(geometry, max_tokens).bytes;
}

namespace {

int unit_count(int device) {
    int units = 0;
    hip_check(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device),
              "multiprocessor count");
    return units;
}

void launch_quantize(const QuantizeParams& params, int units, hipStream_t stream) {
    const int grid = static_cast<int>(std::min<std::int64_t>(
        ceil_div(params.capacity, kQuantizeWaves), std::int64_t{kQuantizeBlocksPerUnit} * units));
    launch(&quantize_rows_kernel, grid, kQuantizeThreads, 0, params, stream, "quantize launch");
}

void launch_a16_gemms(const MoeHelperExpertsArgs& args, GemmParams gemm, const std::uint16_t* gated,
                      int units, hipStream_t stream) {
    const int grid   = kGemmBlocksPerUnit * units;
    gemm.activations = reinterpret_cast<const std::uint8_t*>(args.x);
    gemm.books[0]    = args.bank.f3_books[0];
    gemm.books[1]    = args.bank.f3_books[1];
    gemm.books[2]    = kE2m1Book;
    launch(&gemm_kernel<A16, GateUpPlane>, grid, A16::kWaves * kWaveSize,
           gemm_lds_bytes<A16, GateUpPlane>(), gemm, stream, "gate/up launch");
    gemm.activations = reinterpret_cast<const std::uint8_t*>(gated);
    gemm.books[0]    = args.bank.f3_books[2];
    gemm.books[1]    = kE2m1Book;
    gemm.books[2]    = 0;
    launch(&gemm_kernel<A16, DownPlane>, grid, A16::kWaves * kWaveSize,
           gemm_lds_bytes<A16, DownPlane>(), gemm, stream, "down launch");
}

void launch_nano_gemms(const MoeHelperExpertsArgs& args, GemmParams gemm,
                       const std::uint16_t* gated, int units, hipStream_t stream) {
    const int staying = kGemmBlocksPerUnit * units;
    const int grid    = args.yield_while != nullptr ? kYieldGrids * staying : staying;
    gemm.yield_while  = args.yield_while;
    gemm.staying_from = grid - staying;
    gemm.activations  = reinterpret_cast<const std::uint8_t*>(args.x);
    launch(&gemm_kernel<A16, NanoUpPlane>, grid, A16::kWaves * kWaveSize,
           gemm_lds_bytes<A16, NanoUpPlane>(), gemm, stream, "up launch");
    gemm.activations = reinterpret_cast<const std::uint8_t*>(gated);
    launch(&gemm_kernel<A16, NanoDownPlane>, grid, A16::kWaves * kWaveSize,
           gemm_lds_bytes<A16, NanoDownPlane>(), gemm, stream, "down launch");
}

template <MoeHelperOutputDtype Dtype, int Hidden>
void launch_combine(const CombineParams& params, int units, hipStream_t stream) {
    launch(&combine_kernel<Dtype, Hidden>,
           std::min(params.max_tokens, kCombineBlocksPerUnit * units), combine_threads(Hidden), 0,
           params, stream, "combine launch");
}

void launch_a8_gemms(const MoeHelperExpertsArgs& args, GemmParams gemm,
                     const QuantizeParams& quantize, int units, hipStream_t stream) {
    const int grid   = kGemmBlocksPerUnit * units;
    const auto books = [&](std::uint32_t first, std::uint32_t second) {
        const std::array<std::uint32_t, 2> tables[2] = {fp8_book(first), fp8_book(second)};
        for (int m = 0; m < 2; ++m) {
            gemm.fp8_books[m][0] = tables[m][0];
            gemm.fp8_books[m][1] = tables[m][1];
        }
    };
    gemm.activations = args.x_e4m3.codes;
    gemm.row_scales  = args.x_e4m3.scales;
    books(args.bank.f3_books[0], args.bank.f3_books[1]);
    launch(&gemm_kernel<A8, GateUpPlane>, grid, A8::kWaves * kWaveSize,
           gemm_lds_bytes<A8, GateUpPlane>(), gemm, stream, "gate/up launch");
    launch_quantize(quantize, units, stream);
    gemm.activations = quantize.codes;
    gemm.row_scales  = quantize.scales;
    books(args.bank.f3_books[2], args.bank.f3_books[2]);
    launch(&gemm_kernel<A8, DownPlane>, grid, A8::kWaves * kWaveSize,
           gemm_lds_bytes<A8, DownPlane>(), gemm, stream, "down launch");
}

} // namespace

void moe_helper_experts_grouped(const MoeHelperExpertsArgs& args, const MoeGeometry& geometry,
                                std::byte* region, std::int32_t capacity, int device,
                                hipStream_t stream) {
    const Layout layout = layout_of(geometry, capacity);
    auto* control       = reinterpret_cast<std::uint32_t*>(region);
    auto* jobs          = reinterpret_cast<Job*>(region + layout.jobs);
    auto* token_of      = reinterpret_cast<std::uint32_t*>(region + layout.token_of);
    auto* weight_of     = reinterpret_cast<float*>(region + layout.weight_of);
    auto* position      = reinterpret_cast<std::int32_t*>(region + layout.position);
    auto* gated         = reinterpret_cast<std::uint16_t*>(region + layout.gated);
    auto* contributions = reinterpret_cast<std::uint16_t*>(region + layout.contributions);
    const int units     = unit_count(device);

    const GroupParams group{args.tokens,
                            args.routes.experts,
                            args.routes.weights,
                            args.bank.expert_table,
                            control,
                            reinterpret_cast<std::uint32_t*>(region + layout.counts),
                            jobs,
                            token_of,
                            weight_of,
                            position,
                            args.max_tokens};
    const int group_grid = static_cast<int>(
        ceil_div(static_cast<std::int64_t>(kRoutes) * args.max_tokens, kGroupEntries));
    launch(&count_routes_kernel, group_grid, kGroupThreads, 0, group, stream, "count launch");
    launch(&scatter_routes_kernel, group_grid, kGroupThreads, 0, group, stream, "scatter launch");

    GemmParams gemm{};
    gemm.control       = control;
    gemm.claims        = control;
    gemm.jobs          = jobs;
    gemm.token_of      = token_of;
    gemm.weight_of     = weight_of;
    gemm.matrix_scales = args.bank.matrix_scales;
    gemm.gated         = gated;
    gemm.contributions = contributions;
    // A8: gated's rows are the active entries, at most 10 per token.
    const QuantizeParams quantize{
        gated, control + kEntryCount, reinterpret_cast<std::uint8_t*>(region + layout.down_codes),
        reinterpret_cast<float*>(region + layout.down_scales), kRoutes * args.max_tokens};
    if (geometry == kNanoMoe) {
        launch_nano_gemms(args, gemm, gated, units, stream);
    } else if (args.activation == MoeHelperActivationProfile::A8) {
        launch_a8_gemms(args, gemm, quantize, units, stream);
    } else {
        launch_a16_gemms(args, gemm, gated, units, stream);
    }

    const CombineParams combine{args.tokens, position, contributions, args.y, args.max_tokens};
    if (geometry == kNanoMoe) {
        launch_combine<MoeHelperOutputDtype::Fp32, kNanoMoe.hidden>(combine, units, stream);
    } else if (args.output_dtype == MoeHelperOutputDtype::Bf16) {
        launch_combine<MoeHelperOutputDtype::Bf16, kFlashNextMoe.hidden>(combine, units, stream);
    } else {
        launch_combine<MoeHelperOutputDtype::Fp32, kFlashNextMoe.hidden>(combine, units, stream);
    }
}

void moe_helper_quantize_rows(const std::uint16_t* x, const std::uint32_t* rows,
                              std::int32_t capacity, std::uint8_t* codes, float* scales, int device,
                              hipStream_t stream) {
    launch_quantize(QuantizeParams{x, rows, codes, scales, capacity}, unit_count(device), stream);
}

} // namespace ninfer::ops::detail
