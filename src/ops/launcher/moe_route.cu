#include "ops/launcher/moe_route.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/launcher/moe_geometry.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarpsPerCta = 4;

// Facts of the geometry as class constants, which device code can read (it cannot call the
// geometry's host constexpr functions). SharedGateRow is instantiated only with a shared expert.
template <class Geometry>
struct RouteShape {
    static constexpr bool kShared = Geometry::kValue.has_shared_expert();
    static constexpr bool kBiasedSigmoid =
        Geometry::kValue.routing == MoeRoutingRule::BiasedSigmoid;
};

template <class Geometry>
struct SharedGateRow {
    static constexpr int kValue = Geometry::kValue.shared_gate_row();
};

// One router logit and its expert id.
struct Candidate {
    float value;
    int id;
};

// Whether a ranks before b: larger value first, the lower expert id among equal values. With
// finite logits and distinct ids this is a strict total order, so the sorting networks below
// yield the contract's stable descending order.
__device__ __forceinline__ bool ranks_before(const Candidate& a, const Candidate& b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

// Compare-exchange steps of the sorting networks: afterwards `first` ranks no later than
// `second`. Values alone order by magnitude (finite by contract; -0 and +0 compare equal, as the
// contract's logits do); candidates by ranks_before.
__device__ __forceinline__ void order(float& first, float& second) {
    const float high = fmaxf(first, second);
    second           = fminf(first, second);
    first            = high;
}

__device__ __forceinline__ void order(Candidate& first, Candidate& second) {
    if (ranks_before(second, first)) {
        const Candidate held = first;
        first                = second;
        second               = held;
    }
}

__device__ __forceinline__ float shuffle_xor(float value, int offset) {
    return __shfl_xor_sync(kFullWarpMask, value, offset);
}

__device__ __forceinline__ Candidate shuffle_xor(const Candidate& value, int offset) {
    return {__shfl_xor_sync(kFullWarpMask, value.value, offset),
            __shfl_xor_sync(kFullWarpMask, value.id, offset)};
}

// Bitonic sort of N elements into descending rank order. Every index is a compile-time constant
// after unrolling, so the list stays in registers.
template <int N, class T>
__device__ __forceinline__ void sort_descending(T (&c)[N]) {
    static_assert((N & (N - 1)) == 0);
#pragma unroll
    for (int size = 2; size <= N; size *= 2) {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const int j = i ^ stride;
                if (j > i) {
                    if ((i & size) == 0) {
                        order(c[i], c[j]);
                    } else {
                        order(c[j], c[i]);
                    }
                }
            }
        }
    }
}

// The warp's N best elements in descending rank order, in every lane, from each lane's N. After
// a local sort, five xor-butterfly steps merge lists: a lane takes its partner's list reversed,
// keeps the better of each pair (the top N of both lists, as a bitonic sequence) and sorts that
// sequence. A step's shuffles are independent of each other, so the dependent chain is five
// exchanges deep.
template <int N, class T>
__device__ __forceinline__ void warp_top(T (&c)[N]) {
    sort_descending(c);
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset *= 2) {
        T partner[N]{};
#pragma unroll
        for (int i = 0; i < N; ++i) { partner[i] = shuffle_xor(c[N - 1 - i], offset); }
#pragma unroll
        for (int i = 0; i < N; ++i) { order(c[i], partner[i]); }
#pragma unroll
        for (int stride = N / 2; stride > 0; stride /= 2) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const int j = i ^ stride;
                if (j > i) { order(c[i], c[j]); }
            }
        }
    }
}

// Grid (ceil(T/4)), block 128: warp w routes token 4*blockIdx.x + w. Lane l holds the N = E/32
// ranking values of experts l + 32 j (16 for Flash-Next and Nano, 8 for Qwen4; coalesced loads):
// the logits under Softmax, the keys sigmoid(r) + b under BiasedSigmoid. warp_top over the values
// alone gives every lane the k largest values v_0 >= ... >= v_{k-1} exactly. A single warp is
// issue-latency bound here, and a value compare-exchange is two instructions against about six
// for a (value, id) pair. When no other logit equals one of v_0 .. v_{k-1} (they are distinct and
// exactly one logit equals v_{k-1}), each of them names one expert, and the lane holding logit
// v_j writes rank j's id. Otherwise a tie decides the ids, and warp_top over (value, id)
// candidates ranks them exactly; it orders the same values. Softmax weights are exp(v_j - v_0)
// over their sum, lane j < k holding rank j. BiasedSigmoid weights need the unbiased scores, which
// the keys do not determine: after the ids are stored, __syncwarp orders those stores before lane
// j < k reads rank j's id back and recomputes its score from the logit (the same FP32 function
// that formed the key); the scores' sum scales them. With a shared expert lane 0 publishes its
// scale. Packed columns
// read their own logits when valid, otherwise the row's last valid logits. Each warp recomputes its
// source route, avoiding inter-warp communication or a second launch; output tokens remain
// disjoint. No shared memory or block barriers. All lanes in a warp share the source and active
// status. Token offsets use I64; the ceil(T/4) grid and its token indices fit I32 for positive I32
// T.
template <class Geometry, bool Packed>
__global__ void __launch_bounds__(kWarpsPerCta* kWarpSize)
    moe_route_kernel(const float* __restrict__ logits, const float* __restrict__ router_bias,
                     std::int32_t* __restrict__ expert_ids, float* __restrict__ route_weights,
                     float* __restrict__ shared_scale, int tokens,
                     const std::int32_t* __restrict__ valid_columns, int packed_width) {
    using Shape                  = RouteShape<Geometry>;
    constexpr MoeGeometry G      = Geometry::kValue;
    constexpr int kLogitsPerLane = G.experts / kWarpSize;
    static_assert(G.experts % kWarpSize == 0 && G.top_k <= kWarpSize);
    // A programmatic dependent (moe_experts' decode route) may launch now: before its own wait it
    // reads only immutable weights, so it can stream them while the route runs.
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const int token =
        static_cast<int>(blockIdx.x) * kWarpsPerCta + static_cast<int>(threadIdx.x) / kWarpSize;
    if (token >= tokens) { return; }
    int source = token;
    if constexpr (Packed) {
        const int row    = token / packed_width;
        const int column = token % packed_width;
        const int valid  = valid_columns[row];
        source           = row * packed_width + min(column, valid - 1);
    }
    const float* row = logits + static_cast<std::int64_t>(source) * G.control_rows;

    static_assert(kLogitsPerLane >= G.top_k);
    float values[kLogitsPerLane]{};
#pragma unroll
    for (int j = 0; j < kLogitsPerLane; ++j) { values[j] = row[j * kWarpSize + lane]; }
    if constexpr (Shape::kBiasedSigmoid) {
#pragma unroll
        for (int j = 0; j < kLogitsPerLane; ++j) {
            values[j] = sigmoid(values[j]) + router_bias[j * kWarpSize + lane];
        }
    }
    float top[kLogitsPerLane]{};
#pragma unroll
    for (int j = 0; j < kLogitsPerLane; ++j) { top[j] = values[j]; }
    warp_top(top);

    const float maximum  = top[0];
    float selected_value = 0.0F;
    float boundary       = 0.0F; // v_{k-1}
#pragma unroll
    for (int j = 0; j < G.top_k; ++j) {
        if (lane == j) { selected_value = top[j]; }
        boundary = top[j];
    }
    // Every lane holds the same top, so the branch below is warp-uniform.
    bool distinct = true;
#pragma unroll
    for (int j = 0; j + 1 < G.top_k; ++j) { distinct = distinct && top[j] != top[j + 1]; }
    int boundary_count = 0;
#pragma unroll
    for (int j = 0; j < kLogitsPerLane; ++j) { boundary_count += values[j] == boundary ? 1 : 0; }
    distinct = distinct && __reduce_add_sync(kFullWarpMask, boundary_count) == 1;

    std::int32_t* ids = expert_ids + static_cast<std::int64_t>(token) * G.top_k;
    if (distinct) {
#pragma unroll
        for (int j = 0; j < kLogitsPerLane; ++j) {
#pragma unroll
            for (int rank = 0; rank < G.top_k; ++rank) {
                if (values[j] == top[rank]) { ids[rank] = j * kWarpSize + lane; }
            }
        }
    } else {
        Candidate list[kLogitsPerLane]{};
#pragma unroll
        for (int j = 0; j < kLogitsPerLane; ++j) { list[j] = {values[j], j * kWarpSize + lane}; }
        warp_top(list);
#pragma unroll
        for (int rank = 0; rank < G.top_k; ++rank) {
            if (lane == rank) { ids[rank] = list[rank].id; }
        }
    }

    float* const weights = route_weights + static_cast<std::int64_t>(token) * G.top_k;
    if constexpr (Shape::kBiasedSigmoid) {
        __syncwarp();
        const float score = lane < G.top_k ? sigmoid(row[ids[lane]]) : 0.0F;
        const float total = warp_sum(score);
        if (lane < G.top_k) { weights[lane] = G.routed_scale * (score / total); }
    } else {
        const float exponent = lane < G.top_k ? expf(selected_value - maximum) : 0.0F;
        const float total    = warp_sum(exponent);
        if (lane < G.top_k) { weights[lane] = exponent / total; }
    }
    if constexpr (Shape::kShared) {
        if (lane == 0) { shared_scale[token] = sigmoid(row[SharedGateRow<Geometry>::kValue]); }
    }
}

// Grid (1), block E (one thread per expert, E = 256 or 512). Phase 1: threads clear the E/32-word
// shared bitset of the routed set (threads below E/32, one word each); barrier. Phase 2: the block
// strides over the k T ids (coalesced) and sets each id's bit with atomicOr, so repeated ids are
// race-free; barrier. Phase 3: thread e adds 1 to its counter when bit e is set, a plain
// read-modify-write that the wrapper's stream-order contract makes exclusive. Id offsets use I32:
// the wrapper bounds k T below 2^31.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_route_count_kernel(const std::int32_t* __restrict__ expert_ids, std::int32_t ids,
                           std::uint64_t* __restrict__ layer_counts) {
    constexpr int kWords = Geometry::kValue.experts / 32;
    __shared__ unsigned int routed[kWords];
    const int expert = static_cast<int>(threadIdx.x);
    if (expert < kWords) { routed[expert] = 0; }
    __syncthreads();
    for (std::int32_t i = expert; i < ids; i += Geometry::kValue.experts) {
        const int id = expert_ids[i];
        atomicOr(&routed[id / 32], 1U << (id % 32));
    }
    __syncthreads();
    if ((routed[expert / 32] >> (expert % 32) & 1U) != 0) { layer_counts[expert] += 1; }
}

} // namespace

void moe_route_count_launch(const MoeGeometry& geometry, const std::int32_t* expert_ids,
                            std::int32_t tokens, std::uint64_t* layer_counts, cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_route_count", [&]<class Geometry>() {
            static_assert(Geometry::kValue.experts % 32 == 0 && Geometry::kValue.experts <= 1024);
            moe_route_count_kernel<Geometry><<<1, Geometry::kValue.experts, 0, stream>>>(
                expert_ids, Geometry::kValue.top_k * tokens, layer_counts);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_route_launch(const MoeGeometry& geometry, const float* logits, const float* router_bias,
                      std::int32_t* expert_ids, float* route_weights, float* shared_scale,
                      std::int32_t tokens, const std::int32_t* valid_columns,
                      std::int32_t packed_width, cudaStream_t stream) {
    const int blocks = (tokens - 1) / kWarpsPerCta + 1;
    dispatch_moe_geometry(kMoeGeometries, geometry, "moe_route", [&]<class Geometry>() {
        if (valid_columns != nullptr) {
            moe_route_kernel<Geometry, true><<<blocks, kWarpsPerCta * kWarpSize, 0, stream>>>(
                logits, router_bias, expert_ids, route_weights, shared_scale, tokens, valid_columns,
                packed_width);
        } else {
            moe_route_kernel<Geometry, false><<<blocks, kWarpsPerCta * kWarpSize, 0, stream>>>(
                logits, router_bias, expert_ids, route_weights, shared_scale, tokens, nullptr, 1);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
