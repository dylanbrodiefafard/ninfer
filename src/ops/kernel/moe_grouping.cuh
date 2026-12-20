#pragma once

// ninfer::ops::detail - target-neutral grouping and merge of the routed-expert Ops (Flash-Next's
// moe_experts and DeepSeek-V4.1-Flash's iq_clamped_experts), parameterized by the routing
// geometry: the stable expert grouping that turns a call's route entries into jobs of one expert
// each (ops/kernel/moe_jobs.h), and the deterministic per-token merge of the per-route
// contributions in slot order. Each Op owns its matmuls and its output contract; only these two
// steps are shared.
//
// Assignments. A call over T tokens with top-k K and S = K (+ 1 with a shared expert) slots per
// token names assignment a = S t + j for slot j of token t; slot K is the shared expert. The
// grouping writes `sorted`, the assignment ids in job order: with a shared expert its T
// assignments first in token order (positions [0, T)), then the routed ones grouped by ascending
// expert and in ascending a within an expert. Contributions are stored by assignment id, row a of
// a [S T][H] array, so the merge reads a token's slots in slot order whatever the job order.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/moe_jobs.h"
#include "ops/kernel/moe_route_id.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail {

/**
 * Routing geometry of one routed-expert Op: Experts routed experts (a multiple of 32, at most
 * 1024: one grouping thread per expert), TopK route entries per token, and an optional shared
 * expert computed for every token as slot TopK. AllowInactive enables empty routed slots.
 */
template <int Experts, int TopK, bool SharedExpert, bool AllowInactive = false>
struct MoeGroupingGeometry {
    static_assert(Experts % kWarpSize == 0 && Experts >= kWarpSize && Experts <= 1024);
    static_assert(TopK >= 1 && TopK <= Experts);
    static constexpr int kExperts        = Experts;
    static constexpr int kTopK           = TopK;
    static constexpr bool kSharedExpert  = SharedExpert;
    static constexpr bool kAllowInactive = AllowInactive;
    static constexpr int kSlots          = TopK + (SharedExpert ? 1 : 0);
    static constexpr int kSharedId       = Experts; // MoeJob::expert of a shared-expert job
    static constexpr int kMaskWords      = Experts / 32;
    static constexpr int kThreads        = Experts; // thread e owns routed expert e
    static constexpr int kWarps          = Experts / kWarpSize;
};

// Expert e is local (or every expert is, with no bitset); bit e % 32 of word e / 32.
__device__ __forceinline__ bool moe_expert_is_local(const std::uint32_t* local_experts,
                                                    int expert) {
    return local_experts == nullptr || ((local_experts[expert / 32] >> (expert % 32)) & 1U) != 0;
}

// Exclusive prefix sum over the Warps * 32 threads of the block; total receives the block sum.
// Contains three block barriers; every thread must call it.
template <int Warps, class T>
__device__ T moe_block_exclusive_sum(T value, T* scratch, T& total) {
    static_assert(Warps >= 1 && Warps <= kWarpSize);
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    T inclusive    = value;
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset *= 2) {
        const T lower = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += lower; }
    }
    if (lane == kWarpSize - 1) { scratch[warp] = inclusive; }
    __syncthreads();
    if (warp == 0) {
        const T warp_total = lane < Warps ? scratch[lane] : 0;
        T prefix           = warp_total;
#pragma unroll
        for (int offset = 1; offset < kWarpSize; offset *= 2) {
            const T lower = __shfl_up_sync(kFullWarpMask, prefix, offset);
            if (lane >= offset) { prefix += lower; }
        }
        if (lane < Warps) { scratch[lane] = prefix - warp_total; }
        if (lane == Warps - 1) { scratch[Warps] = prefix; }
    }
    __syncthreads();
    const T exclusive = scratch[warp] + inclusive - value;
    total             = scratch[Warps];
    __syncthreads();
    return exclusive;
}

// Grid: one CTA of G::kThreads threads. Builds the stable expert grouping and the job table.
//
// Warp w walks the routed entries r = K t + j of tokens [w ceil(T / W), (w + 1) ceil(T / W)) (W =
// G::kWarps) in ascending r, 32 at a time; __match_any_sync groups the lanes holding one expert,
// so a lane's rank among earlier entries of its expert in the warp is the running count plus the
// number of lower matching lanes. Shared memory counts[W][E] holds per-warp counts after the first
// walk and per-warp bases (exclusive over warps) after the plan phase; the second walk scatters
// assignment S t + j to sorted[shared + offset_e + base_{w,e} + rank] (shared = T with a shared
// expert, else 0). Jobs: the shared expert's ceil(T / C) first, then each routed expert's
// ceil(n_e / C) in ascending expert order, those of deferred experts (deferred non-null and
// deferred[e] != 0) after all others; job_count[0] counts the jobs before the deferred ones and
// job_count[1] all jobs. The next_item counters are zeroed. With a local-expert bitset, entries of
// non-local experts are not scheduled. An optional excluded bitset removes a disjoint codec
// group from those local routes. Inactive entries, when supported by G, are also omitted.
// Other IDs outside the active width are clamped to keep violations inside the record table.
template <class G, bool Exclude = false, class EmitJobs = std::nullptr_t>
__global__ void __launch_bounds__(G::kThreads)
    moe_group_kernel(const std::int32_t* __restrict__ expert_ids,
                     const std::uint64_t* __restrict__ deferred,
                     const std::uint32_t* __restrict__ local_experts, int tokens, int token_tile,
                     std::int32_t* __restrict__ sorted, MoeJob* __restrict__ jobs,
                     MoeJobSchedule* __restrict__ schedule, int width = G::kExperts,
                     const std::uint32_t* __restrict__ excluded = nullptr,
                     EmitJobs emit_jobs                         = nullptr) {
    constexpr int kWarps   = G::kWarps;
    constexpr int kExperts = G::kExperts;
    __shared__ int counts[kWarps][kExperts];
    __shared__ int routed_offset[kExperts];
    __shared__ int scratch[kWarps + 1];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
    // A programmatic dependent launched after this grid waits for its completion before reading
    // the job table, so it may be scheduled at once.
    if constexpr (std::is_same_v<EmitJobs, std::nullptr_t>) { pdl::trigger_dependents(); }
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { counts[w][tid] = 0; }
    __syncthreads();

    const int shared_positions = G::kSharedExpert ? tokens : 0;
    const int warp_tokens      = (tokens + kWarps - 1) / kWarps;
    const int first            = min(tokens, warp * warp_tokens) * G::kTopK;
    const int last             = min(tokens, (warp + 1) * warp_tokens) * G::kTopK;
    const unsigned lower       = (1U << lane) - 1U;
    const auto walk            = [&](bool scatter) {
        for (int base = first; base < last; base += kWarpSize) {
            const int r = base + lane;
            const int id =
                r < last
                    ? min(width - 1, moe_clamped_expert<kExperts, G::kAllowInactive>(expert_ids[r]))
                    : kInactiveExpertRoute;
            const bool valid     = id >= 0 && moe_expert_is_local(local_experts, id) &&
                                   (!Exclude || !moe_expert_is_local(excluded, id));
            const int expert     = valid ? id : -1;
            const unsigned peers = __match_any_sync(kFullWarpMask, expert);
            if (valid && scatter) {
                const int rank = counts[warp][expert] + __popc(peers & lower);
                sorted[shared_positions + routed_offset[expert] + rank] =
                    (r / G::kTopK) * G::kSlots + r % G::kTopK;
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
    for (int w = 0; w < kWarps; ++w) {
        const int count = counts[w][tid];
        counts[w][tid]  = assignments;
        assignments += count;
    }
    int unused            = 0;
    routed_offset[tid]    = moe_block_exclusive_sum<kWarps>(assignments, scratch, unused);
    const int expert_jobs = (assignments + token_tile - 1) / token_tile;
    if constexpr (!std::is_same_v<EmitJobs, std::nullptr_t>) {
        static_assert(!G::kSharedExpert && !Exclude);
        emit_jobs(tid, width, assignments, expert_jobs, routed_offset[tid], token_tile, jobs);
    } else {
        const int shared_jobs = G::kSharedExpert ? (tokens + token_tile - 1) / token_tile : 0;
        const bool late       = deferred != nullptr && expert_jobs > 0 && deferred[tid] != 0;
        int resident_jobs     = 0;
        int late_jobs         = 0;
        const int resident_offset =
            moe_block_exclusive_sum<kWarps>(late ? 0 : expert_jobs, scratch, resident_jobs);
        const int late_offset =
            moe_block_exclusive_sum<kWarps>(late ? expert_jobs : 0, scratch, late_jobs);
        const int job_base = shared_jobs + (late ? resident_jobs + late_offset : resident_offset);
        for (int i = 0; i < expert_jobs; ++i) {
            jobs[job_base + i] = MoeJob{tid, shared_positions + routed_offset[tid] + i * token_tile,
                                        min(token_tile, assignments - i * token_tile)};
        }
        if constexpr (G::kSharedExpert) {
            for (int i = tid; i < shared_jobs; i += G::kThreads) {
                jobs[i] =
                    MoeJob{G::kSharedId, i * token_tile, min(token_tile, tokens - i * token_tile)};
            }
            for (int t = tid; t < tokens; t += G::kThreads) {
                sorted[t] = t * G::kSlots + G::kTopK;
            }
        }
        if (tid == 0) {
            schedule->job_count[0] = shared_jobs + resident_jobs;
            schedule->job_count[1] = shared_jobs + resident_jobs + late_jobs;
        }
        if (tid < kMoeMatmulLaunches) { schedule->next_item[tid] = 0; }
    }
    __syncthreads();
    walk(true);
}

// --- Merge ------------------------------------------------------------------------------------

inline constexpr int kMoeMergeThreads      = 128;
inline constexpr int kMoeMergeRowsPerBlock = kMoeMergeThreads * 4;

// Four consecutive contribution rows of one slot as FP32: one float4 load of FP32 rows (16-byte
// aligned), or one 8-byte load of BF16 rows widened exactly.
__device__ __forceinline__ float4 moe_load_contribution_rows(const float* rows) {
    return load_vec<float4>(rows);
}

__device__ __forceinline__ float4 moe_load_contribution_rows(const std::uint16_t* rows) {
    const uint2 bits  = load_vec<uint2>(rows);
    const float2 low  = bf16x2_bits_to_float2(bits.x);
    const float2 high = bf16x2_bits_to_float2(bits.y);
    return make_float4(low.x, low.y, high.x, high.y);
}

// Grid: (H / 512, T); block 128. Thread i of block (b, t) sums rows 512 b + 4 i .. +3 of the
// contributions [S T][H] of token t (Contribution float or BF16 bits, the call's store) in FP32 in
// slot order: every routed slot, or with a local-expert bitset only the slots of local experts
// (the grouping's same id rules exclude any inactive slot), then the shared slot. A token with no
// added slot sums to +0. With `partial` non-null each sum is stored as FP32 [T][H]; otherwise it is
// rounded once to BF16 into y [T][H].
template <class G, int Hidden, class Contribution>
__global__ void __launch_bounds__(kMoeMergeThreads)
    moe_merge_kernel(const Contribution* __restrict__ contributions,
                     const std::int32_t* __restrict__ expert_ids,
                     const std::uint32_t* __restrict__ local_experts, std::uint16_t* __restrict__ y,
                     float* __restrict__ partial, int width = G::kExperts) {
    static_assert(Hidden % kMoeMergeRowsPerBlock == 0);
    // Launched as a programmatic dependent of the contributions' producer, or ordinarily (then
    // the wait returns at once).
    pdl::wait_for_dependencies();
    const int token = static_cast<int>(blockIdx.y);
    const int row =
        static_cast<int>(blockIdx.x) * kMoeMergeRowsPerBlock + static_cast<int>(threadIdx.x) * 4;
    const Contribution* source =
        contributions + static_cast<std::int64_t>(token) * G::kSlots * Hidden + row;
    // The sum starts as the first added contribution (not 0 + it, which would turn a -0 sum +0).
    float4 sum     = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    bool started   = false;
    const auto add = [&](int slot) {
        const float4 value = moe_load_contribution_rows(source + slot * Hidden);
        if (!started) {
            sum     = value;
            started = true;
            return;
        }
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    };
#pragma unroll
    for (int slot = 0; slot < G::kTopK; ++slot) {
        if constexpr (!G::kAllowInactive) {
            if (local_experts == nullptr) {
                add(slot);
                continue;
            }
        }
        const int id = min(width - 1, moe_clamped_expert<G::kExperts, G::kAllowInactive>(
                                          expert_ids[token * G::kTopK + slot]));
        if (id >= 0 && moe_expert_is_local(local_experts, id)) { add(slot); }
    }
    if constexpr (G::kSharedExpert) { add(G::kTopK); }
    if (partial != nullptr) {
        store_vec(partial + static_cast<std::int64_t>(token) * Hidden + row, sum);
        return;
    }
    const __nv_bfloat162 low  = __floats2bfloat162_rn(sum.x, sum.y);
    const __nv_bfloat162 high = __floats2bfloat162_rn(sum.z, sum.w);
    store_vec(y + static_cast<std::int64_t>(token) * Hidden + row,
              make_uint2(*reinterpret_cast<const unsigned*>(&low),
                         *reinterpret_cast<const unsigned*>(&high)));
}

} // namespace ninfer::ops::detail
