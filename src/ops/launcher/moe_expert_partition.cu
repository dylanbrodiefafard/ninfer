#include "ops/launcher/moe_expert_partition.h"

#include "core/device.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kPartitionThreads = 256;
constexpr int kRoutes           = kMoeHelperRoutesPerToken;
// Warps whose ballots cover every token of the widest round (three for 96 tokens).
constexpr int kBallotWarps = (kMoeHelperMaxTokens + kWarpSize - 1) / kWarpSize;
static_assert(kBallotWarps * kWarpSize <= kPartitionThreads);

// The id moe_route promises ([0,512)), clamped so a violation still indexes the bitset.
__device__ __forceinline__ int clamped_expert(int id) {
    return min(max(id, 0), kMoeHelperExperts - 1);
}

__device__ __forceinline__ bool is_local(const std::uint32_t* local_experts, int expert) {
    return ((local_experts[expert / 32] >> (expert % 32)) & 1U) != 0;
}

constexpr int kPartitionWarps = kPartitionThreads / kWarpSize;
static_assert(kMoeExpertMaskWords == 2 * kPartitionWarps);

// Grid 1, block 256. Thread t < T first loads its token's 10 route ids into registers, so their
// latency overlaps phase 0. Phase 0: thread i decides locality of experts i and i + 256 (its
// static bit, or, while mirror_side selects the primary and mirror_slots names a nonzero count,
// resident: its table entry differs from its host record; with the helper's side or no mirror
// slot the tables are not read); the ballot of warp w over
// each half is word w, respectively w + 8, of the layer's local set, which lane 0 stores in
// shared memory and in routed_local. Phase 1, after a block barrier: thread t < T decides whether
// token t participates; the warp ballots of warps 0 .. kBallotWarps - 1, published in shared
// memory, give t its compact row (participants of lower t: its own warp's lower lanes plus every
// lower warp). It writes compact_map[t] and the inverse source[row] = t; thread 0 writes the
// count. Phase 2, after a block barrier: the block strides over the N compact rows' Hidden / 8
// 16-byte activation units (each a coalesced 16-byte copy) and their 10 route entries.
template <int Hidden>
__global__ void __launch_bounds__(kPartitionThreads) moe_expert_partition_kernel(
    const std::uint16_t* __restrict__ x, const std::int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_weights, const std::uint32_t* __restrict__ local_experts,
    const std::uint64_t* __restrict__ expert_ptr, const std::uint64_t* __restrict__ host_ptr,
    const std::int32_t* __restrict__ mirror_slots, const std::int32_t* __restrict__ mirror_side,
    std::uint32_t* __restrict__ routed_local, std::int32_t* __restrict__ compact_map,
    std::uint32_t* __restrict__ compact_count, std::uint16_t* __restrict__ compact_x,
    std::int32_t* __restrict__ compact_ids, float* __restrict__ compact_weights, int tokens) {
    constexpr int kRowUnits = Hidden / 8; // 16-byte units of one BF16 activation row
    static_assert(Hidden % 8 == 0);
    __shared__ unsigned ballots[kBallotWarps];
    __shared__ int source[kMoeHelperMaxTokens];
    __shared__ std::uint32_t local[kMoeExpertMaskWords];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    const int warp   = thread / kWarpSize;

    int routes[kRoutes];
#pragma unroll
    for (int j = 0; j < kRoutes; ++j) {
        routes[j] = thread < tokens ? clamped_expert(expert_ids[thread * kRoutes + j]) : 0;
    }
    // Uniform across the block: residency can add an expert only while the round's mirrored
    // routes run on the primary and a slot holds a mirror.
    const bool mirrors = mirror_slots != nullptr &&
                         *mirror_side == static_cast<std::int32_t>(MoeMirrorSide::Primary) &&
                         *mirror_slots != 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int expert      = thread + half * kPartitionThreads;
        const bool local_bit  = is_local(local_experts, expert);
        const bool resident   = mirrors && expert_ptr[expert] != host_ptr[expert];
        const unsigned ballot = __ballot_sync(kFullWarpMask, local_bit || resident);
        if (lane == 0) {
            local[warp + half * kPartitionWarps]        = ballot;
            routed_local[warp + half * kPartitionWarps] = ballot;
        }
    }
    __syncthreads();

    bool participates = false;
    if (thread < tokens) {
#pragma unroll
        for (int j = 0; j < kRoutes; ++j) { participates |= !is_local(local, routes[j]); }
    }
    if (warp < kBallotWarps) {
        const unsigned ballot = __ballot_sync(kFullWarpMask, participates);
        if (lane == 0) { ballots[warp] = ballot; }
    }
    __syncthreads();
    if (thread < tokens) {
        const unsigned below = (1U << lane) - 1U;
        int row              = __popc(ballots[warp] & below);
        for (int lower = 0; lower < warp; ++lower) { row += __popc(ballots[lower]); }
        compact_map[thread] = participates ? row : -1;
        if (participates) { source[row] = thread; }
    }
    int count = 0;
#pragma unroll
    for (int w = 0; w < kBallotWarps; ++w) { count += __popc(ballots[w]); }
    if (thread == 0) { *compact_count = static_cast<std::uint32_t>(count); }
    __syncthreads();

    for (int unit = thread; unit < count * kRowUnits; unit += kPartitionThreads) {
        const int row    = unit / kRowUnits;
        const int offset = 8 * (unit % kRowUnits);
        store_vec(compact_x + static_cast<std::int64_t>(row) * Hidden + offset,
                  load_vec<uint4>(x + static_cast<std::int64_t>(source[row]) * Hidden + offset));
    }
    for (int entry = thread; entry < count * kRoutes; entry += kPartitionThreads) {
        const int row          = entry / kRoutes;
        const int from         = source[row] * kRoutes + entry % kRoutes;
        const int expert       = clamped_expert(expert_ids[from]);
        const bool helper      = !is_local(local, expert);
        compact_ids[entry]     = helper ? expert : kMoeHelperInactiveExpert;
        compact_weights[entry] = helper ? route_weights[from] : 0.0F;
    }
}

constexpr int kPairedWarps = 2;
static_assert(kMoeHelperPersistentMaxTokens <= kPairedWarps * kWarpSize);

// One CTA, two warps, one lane per input column (T <= 48). Lanes classify the ten slots
// against both complement masks. Shared warp ballots and one CTA barrier give stable compact
// row prefixes; each lane scatters its own metadata. The inverse-map tail is initialized so
// transport can reject a count that would name an unwritten row. All planes are 16-byte aligned.
__global__ void __launch_bounds__(kPairedWarps* kWarpSize)
    moe_expert_partition_paired_kernel(const std::int32_t* __restrict__ ids,
                                       const float* __restrict__ weights,
                                       MoePairedPartitionOperands operands, int tokens) {
    __shared__ unsigned ballots[2][kPairedWarps];
    const int token = static_cast<int>(threadIdx.x);
    const int lane  = token % kWarpSize;
    const int warp  = token / kWarpSize;
    int routes[kRoutes];
    unsigned sends[2]{};
    if (token < tokens) {
#pragma unroll
        for (int j = 0; j < kRoutes; ++j) {
            const int expert = clamped_expert(ids[token * kRoutes + j]);
            routes[j]        = expert;
            // A set bit means elsewhere (including mirrors run by the primary). Weight is
            // deliberately not a participation test: even a signed zero is copied if owned.
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                sends[h] |= static_cast<unsigned>(!is_local(operands.panels[h].elsewhere, expert))
                            << j;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned ballot = __ballot_sync(kFullWarpMask, sends[h] != 0);
        if (lane == 0) { ballots[h][warp] = ballot; }
    }
    __syncthreads();
    if (token >= tokens) { return; }

    int rows[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto p    = operands.panels[h];
        const int count = __popc(ballots[h][0]) + __popc(ballots[h][1]);
        if (token == 0) { *p.count = static_cast<std::uint32_t>(count); }
        if (token >= count) { p.source[token] = -1; }
        const unsigned below = (1U << lane) - 1U;
        const int rank = (warp == 0 ? 0 : __popc(ballots[h][0])) + __popc(ballots[h][warp] & below);
        rows[h]        = sends[h] != 0 ? rank : -1;
        p.map[token]   = rows[h];
        if (rows[h] >= 0) { p.source[rows[h]] = token; }
    }
#pragma unroll
    for (int j = 0; j < kRoutes; ++j) {
        const unsigned bit = 1U << j;
        const float weight =
            ((sends[0] | sends[1]) & bit) != 0 ? weights[token * kRoutes + j] : 0.0F;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (rows[h] >= 0) {
                const bool send                 = (sends[h] & bit) != 0;
                const int dst                   = rows[h] * kRoutes + j;
                operands.panels[h].ids[dst]     = send ? routes[j] : kMoeHelperInactiveExpert;
                operands.panels[h].weights[dst] = send ? weight : 0.0F;
            }
        }
    }
}

constexpr int kRoutesThreads = 256;

// Grid ceil(10 T / 256), block 256: thread i owns entry i of the [10,T] route planes.
__global__ void __launch_bounds__(kRoutesThreads)
    moe_expert_prefill_routes_kernel(const std::int32_t* __restrict__ expert_ids,
                                     const float* __restrict__ route_weights,
                                     const std::uint32_t* __restrict__ local_experts,
                                     std::int32_t* __restrict__ helper_ids,
                                     float* __restrict__ helper_weights, int entries) {
    const int i = static_cast<int>(blockIdx.x) * kRoutesThreads + static_cast<int>(threadIdx.x);
    if (i >= entries) { return; }
    const int expert  = clamped_expert(expert_ids[i]);
    const bool helper = !is_local(local_experts, expert);
    helper_ids[i]     = helper ? expert : kMoeHelperInactiveExpert;
    helper_weights[i] = helper ? route_weights[i] : 0.0F;
}

constexpr int kPrefillJoinThreads    = 256;
constexpr int kJoinElementsPerThread = 8;

// Grid ceil(2560 T / 8 / 256), block 256: thread i adds elements 8 i .. 8 i + 7 of the flat
// [T][2560] partial and helper (2560 is a multiple of 8, so a vector never straddles a token) in
// FP32 and rounds each sum once to BF16 (two float4 and one 16-byte load, one 16-byte store).
__global__ void __launch_bounds__(kPrefillJoinThreads)
    moe_expert_prefill_join_kernel(const float* __restrict__ partial,
                                   const std::uint16_t* __restrict__ helper,
                                   std::uint16_t* __restrict__ y, std::int64_t vectors) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kPrefillJoinThreads +
                           static_cast<std::int64_t>(threadIdx.x);
    if (i >= vectors) { return; }
    const std::int64_t base = i * kJoinElementsPerThread;
    const float4 a          = load_vec<float4>(partial + base);
    const float4 b          = load_vec<float4>(partial + base + 4);
    const uint4 h           = load_vec<uint4>(helper + base);
    const auto widen        = [](unsigned bits, bool high) {
        return __uint_as_float(high ? (bits & 0xffff0000U) : (bits << 16U));
    };
    uint4 out;
    const float sums[8] = {a.x + widen(h.x, false), a.y + widen(h.x, true),
                           a.z + widen(h.y, false), a.w + widen(h.y, true),
                           b.x + widen(h.z, false), b.y + widen(h.z, true),
                           b.z + widen(h.w, false), b.w + widen(h.w, true)};
    unsigned packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(sums[2 * k], sums[2 * k + 1]);
        packed[k]                 = *reinterpret_cast<const unsigned*>(&pair);
    }
    out = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    store_vec(y + base, out);
}

constexpr int kJoinThreads = 256;
constexpr int kJoinHidden  = kNanoMoe.hidden;
constexpr int kJoinRows    = kJoinHidden / kJoinThreads; // elements of one thread
static_assert(kJoinHidden % kJoinThreads == 0);

// Grid (T), block 256: thread i owns elements i + 256 k of the token's column. It adds each
// helper's sums of the token's column to the local partial in helper order, in FP32, rounds once to
// BF16 and keeps the value in registers. The row's sum of squares and the epilogue are those of
// rmsnorm_generic_kernel, with the same assignment of elements to threads, so y has the bits of
// ops::rmsnorm. The barriers and the shared memory are rmsnorm_block_inverse's. All writers of a
// nonfinite word store the same value.
__global__ void __launch_bounds__(kJoinThreads)
    moe_expert_join_kernel(const __grid_constant__ MoeExpertJoinOperands p) {
    const int token         = static_cast<int>(blockIdx.x);
    const int thread        = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(token) * kJoinHidden + thread;
    float values[kJoinRows];
#pragma unroll
    for (int k = 0; k < kJoinRows; ++k) { values[k] = p.partial[base + k * kJoinThreads]; }
    for (int h = 0; h < p.helper_count; ++h) {
        const MoeExpertJoinHelper& helper = p.helpers[h];
        const int column =
            helper.map == nullptr ? token : min(helper.map[token], helper.last_column);
        if (column < 0) { continue; }
        const float* const source =
            helper.sums + static_cast<std::int64_t>(column) * kJoinHidden + thread;
        bool finite = true;
#pragma unroll
        for (int k = 0; k < kJoinRows; ++k) {
            const float sum = source[k * kJoinThreads];
            finite          = finite && __finitef(sum);
            values[k] += sum;
        }
        if (!finite) { p.nonfinite[h] = 1; }
    }
    float squares = 0.0F;
#pragma unroll
    for (int k = 0; k < kJoinRows; ++k) {
        values[k] = __bfloat162float(__float2bfloat16_rn(values[k]));
        squares += values[k] * values[k];
    }
    const float inverse     = rmsnorm_block_inverse(squares, kJoinHidden, p.eps);
    const auto* const norm  = reinterpret_cast<const __nv_bfloat16*>(p.norm);
    auto* const destination = reinterpret_cast<__nv_bfloat16*>(p.y);
#pragma unroll
    for (int k = 0; k < kJoinRows; ++k) {
        const float weight                   = __bfloat162float(norm[thread + k * kJoinThreads]);
        destination[base + k * kJoinThreads] = __float2bfloat16_rn(
            rmsnorm_epilogue<RmsEpilogue::Plain>(values[k], inverse, weight, 0.0F));
    }
}

} // namespace

void moe_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                      const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                      float* helper_weights, std::int32_t tokens,
                                      cudaStream_t stream) {
    const int entries = tokens * kRoutes;
    moe_expert_prefill_routes_kernel<<<(entries + kRoutesThreads - 1) / kRoutesThreads,
                                       kRoutesThreads, 0, stream>>>(
        expert_ids, route_weights, local_experts, helper_ids, helper_weights, entries);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_prefill_join_launch(const float* partial, const std::uint16_t* helper,
                                    std::uint16_t* y, std::int32_t tokens, cudaStream_t stream) {
    const std::int64_t vectors =
        static_cast<std::int64_t>(tokens) * kMoeHidden / kJoinElementsPerThread;
    moe_expert_prefill_join_kernel<<<static_cast<unsigned>((vectors + kPrefillJoinThreads - 1) /
                                                           kPrefillJoinThreads),
                                     kPrefillJoinThreads, 0, stream>>>(partial, helper, y, vectors);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_join_launch(const MoeExpertJoinOperands& operands, std::int32_t tokens,
                            cudaStream_t stream) {
    moe_expert_join_kernel<<<static_cast<unsigned>(tokens), kJoinThreads, 0, stream>>>(operands);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_partition_paired_launch(const std::int32_t* ids, const float* weights,
                                        const MoePairedPartitionOperands& operands,
                                        std::int32_t tokens, cudaStream_t stream) {
    moe_expert_partition_paired_kernel<<<1, kPairedWarps * kWarpSize, 0, stream>>>(
        ids, weights, operands, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_partition_launch(const std::uint16_t* x, const std::int32_t* expert_ids,
                                 const float* route_weights, const std::uint32_t* local_experts,
                                 const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                 const std::int32_t* mirror_slots, const std::int32_t* mirror_side,
                                 std::uint32_t* routed_local, std::int32_t* compact_map,
                                 std::uint32_t* compact_count, std::uint16_t* compact_x,
                                 std::int32_t* compact_ids, float* compact_weights,
                                 std::int32_t hidden, std::int32_t tokens, cudaStream_t stream) {
    const auto launch = [&]<int Hidden>() {
        moe_expert_partition_kernel<Hidden><<<1, kPartitionThreads, 0, stream>>>(
            x, expert_ids, route_weights, local_experts, expert_ptr, host_ptr, mirror_slots,
            mirror_side, routed_local, compact_map, compact_count, compact_x, compact_ids,
            compact_weights, tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    if (hidden == kNanoMoe.hidden) {
        launch.template operator()<kNanoMoe.hidden>();
    } else {
        launch.template operator()<kFlashNextMoe.hidden>();
    }
}

} // namespace ninfer::ops::detail
