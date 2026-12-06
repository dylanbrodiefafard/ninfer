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

// The shared-gate row as a class constant, which device code can read (it cannot call the
// geometry's host constexpr functions).
template <class Geometry>
struct RouteShape {
    static constexpr int kSharedGateRow = Geometry::kValue.shared_gate_row();
};

// Whether candidate (value, id) ranks before (best_value, best_id): larger value first, the lower
// expert id among equal values.
__device__ __forceinline__ bool ranks_before(float value, int id, float best_value, int best_id) {
    return value > best_value || (value == best_value && id < best_id);
}

// Grid (ceil(T/4)), block 128: warp w routes token 4*blockIdx.x + w. Lane l holds logits
// l + 32 j (j < E/32: 16 for Flash-Next, 8 for Qwen4; coalesced loads). Each of the k rounds takes
// the lane's best unselected logit, reduces (value, id) across the warp with the xor butterfly so
// every lane learns the winner, and the owning lane removes it (its id has lane id % 32 and slot
// id / 32). Lane j < k then records round j's winner. The weights are exp(v_j - v_0) over their
// sum, v_0 being the maximum; lane 0 publishes the shared-expert scale. Packed columns read their
// own logits when valid, otherwise the row's last valid logits. Each warp recomputes its source
// route, avoiding inter-warp communication or a second launch; output tokens remain disjoint. No
// shared memory or block barriers. All lanes in a warp share the source and active status. Token
// offsets use I64; the ceil(T/4) grid and its token indices fit I32 for positive I32 T.
template <class Geometry, bool Packed>
__global__ void __launch_bounds__(kWarpsPerCta* kWarpSize)
    moe_route_kernel(const float* __restrict__ logits, std::int32_t* __restrict__ expert_ids,
                     float* __restrict__ route_weights, float* __restrict__ shared_scale,
                     int tokens, const std::int32_t* __restrict__ valid_columns, int packed_width) {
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

    float values[kLogitsPerLane];
#pragma unroll
    for (int j = 0; j < kLogitsPerLane; ++j) { values[j] = row[j * kWarpSize + lane]; }

    float selected_value = 0.0F;
    int selected_id      = 0;
    float maximum        = 0.0F;
#pragma unroll 1
    for (int round = 0; round < G.top_k; ++round) {
        float best_value = -INFINITY;
        int best_id      = G.experts;
#pragma unroll
        for (int j = 0; j < kLogitsPerLane; ++j) {
            const int id = j * kWarpSize + lane;
            if (ranks_before(values[j], id, best_value, best_id)) {
                best_value = values[j];
                best_id    = id;
            }
        }
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            const float other_value = __shfl_xor_sync(kFullWarpMask, best_value, offset);
            const int other_id      = __shfl_xor_sync(kFullWarpMask, best_id, offset);
            if (ranks_before(other_value, other_id, best_value, best_id)) {
                best_value = other_value;
                best_id    = other_id;
            }
        }
        if (round == 0) { maximum = best_value; }
        if (lane == best_id % kWarpSize) {
#pragma unroll
            for (int j = 0; j < kLogitsPerLane; ++j) {
                if (j == best_id / kWarpSize) { values[j] = -INFINITY; }
            }
        }
        if (lane == round) {
            selected_value = best_value;
            selected_id    = best_id;
        }
    }

    const float exponent = lane < G.top_k ? expf(selected_value - maximum) : 0.0F;
    const float total    = warp_sum(exponent);
    if (lane < G.top_k) {
        const std::int64_t out = static_cast<std::int64_t>(token) * G.top_k + lane;
        expert_ids[out]        = selected_id;
        route_weights[out]     = exponent / total;
    }
    if (lane == 0) { shared_scale[token] = sigmoid(row[RouteShape<Geometry>::kSharedGateRow]); }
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
    dispatch_moe_geometry(geometry, "moe_route_count", [&]<class Geometry>() {
        static_assert(Geometry::kValue.experts % 32 == 0 && Geometry::kValue.experts <= 1024);
        moe_route_count_kernel<Geometry><<<1, Geometry::kValue.experts, 0, stream>>>(
            expert_ids, Geometry::kValue.top_k * tokens, layer_counts);
    });
    CUDA_CHECK(cudaGetLastError());
}

void moe_route_launch(const MoeGeometry& geometry, const float* logits, std::int32_t* expert_ids,
                      float* route_weights, float* shared_scale, std::int32_t tokens,
                      const std::int32_t* valid_columns, std::int32_t packed_width,
                      cudaStream_t stream) {
    const int blocks = (tokens - 1) / kWarpsPerCta + 1;
    dispatch_moe_geometry(geometry, "moe_route", [&]<class Geometry>() {
        if (valid_columns != nullptr) {
            moe_route_kernel<Geometry, true><<<blocks, kWarpsPerCta * kWarpSize, 0, stream>>>(
                logits, expert_ids, route_weights, shared_scale, tokens, valid_columns,
                packed_width);
        } else {
            moe_route_kernel<Geometry, false><<<blocks, kWarpsPerCta * kWarpSize, 0, stream>>>(
                logits, expert_ids, route_weights, shared_scale, tokens, nullptr, 1);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
