#pragma once

// ninfer::ops::detail - target-neutral kernels of the expert-helper split's RTX 5090 end
// (Flash-Next's moe_expert_partition and moe_expert_prefill_routes, DeepSeek-V4.1-Flash's
// iq_expert_partition and iq_expert_prefill_routes), parameterized by the routing geometry (expert
// count, route entries per token, round width) and the activation payload a compact row copies.
// Each Op owns its contract and validation; only the computation is shared.

#include "ops/common/warp.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

/**
 * Geometry of one helper split: Experts routed experts (a multiple of 32; their bitset is
 * Experts / 32 U32 words), Routes route entries per token, and rounds of at most MaxTokens
 * columns (at most 256) on a CTA of kThreads threads.
 */
template <int Experts, int Routes, int MaxTokens>
struct MoePartitionGeometry {
    static_assert(Experts % kWarpSize == 0 && MaxTokens >= 1 && MaxTokens <= 256);
    static constexpr int kExperts     = Experts;
    static constexpr int kRoutes      = Routes;
    static constexpr int kMaxTokens   = MaxTokens;
    static constexpr int kMaskWords   = Experts / 32;
    static constexpr int kThreads     = 256;
    static constexpr int kWarps       = kThreads / kWarpSize;
    static constexpr int kBallotWarps = (MaxTokens + kWarpSize - 1) / kWarpSize;
};

// An id the router promises in [0, E), clamped so a violation still indexes the bitset.
template <int Experts>
__device__ __forceinline__ int moe_clamped_expert(int id) {
    return min(max(id, 0), Experts - 1);
}

__device__ __forceinline__ bool moe_bit_set(const std::uint32_t* bits, int expert) {
    return ((bits[expert / 32] >> (expert % 32)) & 1U) != 0;
}

// Expert id of a compact route entry the helper does not own (both targets' helper contracts).
inline constexpr std::int32_t kMoePartitionInactiveExpert = -1;

// Grid 1, block G::kThreads. Thread t < T first loads its token's route ids into registers, so
// their latency overlaps phase 0. Phase 0: thread i decides locality of experts i, i + 256, ...
// (its static bit, or, while mirror_side selects the primary (0) and mirror_slots names a nonzero
// count, resident: its table entry differs from its host record; with the helper's side or no
// mirror slot the tables are not read); the ballot of each warp over 32 consecutive experts is one
// word of the layer's local set, which lane 0 stores in shared memory and in routed_local. Phase
// 1, after a block barrier: thread t < T decides whether token t participates (one of its entries
// names a non-local expert); the warp ballots of warps 0 .. kBallotWarps - 1, published in shared
// memory, give t its compact row (participants of lower t: its own warp's lower lanes plus every
// lower warp). It writes compact_map[t] and the inverse source[row] = t; thread 0 writes the
// count. Phase 2, after a block barrier: Payload::copy copies the N compact rows' activations
// (each Payload documents its mapping), and the block strides over their route entries.
template <class G, class Payload>
__global__ void __launch_bounds__(G::kThreads) moe_partition_kernel(
    const typename Payload::Args payload, const std::int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_weights, const std::uint32_t* __restrict__ local_experts,
    const std::uint64_t* __restrict__ expert_ptr, const std::uint64_t* __restrict__ host_ptr,
    const std::int32_t* __restrict__ mirror_slots, const std::int32_t* __restrict__ mirror_side,
    std::uint32_t* __restrict__ routed_local, std::int32_t* __restrict__ compact_map,
    std::uint32_t* __restrict__ compact_count, std::int32_t* __restrict__ compact_ids,
    float* __restrict__ compact_weights, int tokens) {
    __shared__ unsigned ballots[G::kBallotWarps];
    __shared__ int source[G::kMaxTokens];
    __shared__ std::uint32_t local[G::kMaskWords];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    const int warp   = thread / kWarpSize;

    int routes[G::kRoutes];
#pragma unroll
    for (int j = 0; j < G::kRoutes; ++j) {
        routes[j] = thread < tokens
                        ? moe_clamped_expert<G::kExperts>(expert_ids[thread * G::kRoutes + j])
                        : 0;
    }
    // Uniform across the block: residency can add an expert only while the round's mirrored
    // routes run on the primary and a slot holds a mirror.
    const bool mirrors = mirror_slots != nullptr && *mirror_side == 0 && *mirror_slots != 0;
#pragma unroll
    for (int base = 0; base < G::kExperts; base += G::kThreads) {
        const int expert      = base + thread;
        const bool in_range   = expert < G::kExperts;
        const bool local_bit  = in_range && moe_bit_set(local_experts, expert);
        const bool resident   = in_range && mirrors && expert_ptr[expert] != host_ptr[expert];
        const unsigned ballot = __ballot_sync(kFullWarpMask, local_bit || resident);
        const int word        = expert / 32;
        if (lane == 0 && word < G::kMaskWords) {
            local[word]        = ballot;
            routed_local[word] = ballot;
        }
    }
    __syncthreads();

    bool participates = false;
    if (thread < tokens) {
#pragma unroll
        for (int j = 0; j < G::kRoutes; ++j) { participates |= !moe_bit_set(local, routes[j]); }
    }
    if (warp < G::kBallotWarps) {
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
    for (int w = 0; w < G::kBallotWarps; ++w) { count += __popc(ballots[w]); }
    if (thread == 0) { *compact_count = static_cast<std::uint32_t>(count); }
    __syncthreads();

    Payload::copy(payload, source, count, thread, G::kThreads);
    for (int entry = thread; entry < count * G::kRoutes; entry += G::kThreads) {
        const int row          = entry / G::kRoutes;
        const int from         = source[row] * G::kRoutes + entry % G::kRoutes;
        const int expert       = moe_clamped_expert<G::kExperts>(expert_ids[from]);
        const bool helper      = !moe_bit_set(local, expert);
        compact_ids[entry]     = helper ? expert : kMoePartitionInactiveExpert;
        compact_weights[entry] = helper ? route_weights[from] : 0.0F;
    }
}

inline constexpr int kMoePrefillRoutesThreads = 256;

// Grid ceil(entries / 256), block 256: thread i owns entry i of the [Routes, T] route planes; an
// entry of a non-local expert keeps its id and weight, a local one becomes (inactive, +0).
template <int Experts>
__global__ void __launch_bounds__(kMoePrefillRoutesThreads)
    moe_prefill_routes_kernel(const std::int32_t* __restrict__ expert_ids,
                              const float* __restrict__ route_weights,
                              const std::uint32_t* __restrict__ local_experts,
                              std::int32_t* __restrict__ helper_ids,
                              float* __restrict__ helper_weights, int entries) {
    const int i =
        static_cast<int>(blockIdx.x) * kMoePrefillRoutesThreads + static_cast<int>(threadIdx.x);
    if (i >= entries) { return; }
    const int expert  = moe_clamped_expert<Experts>(expert_ids[i]);
    const bool helper = !moe_bit_set(local_experts, expert);
    helper_ids[i]     = helper ? expert : kMoePartitionInactiveExpert;
    helper_weights[i] = helper ? route_weights[i] : 0.0F;
}

} // namespace ninfer::ops::detail
