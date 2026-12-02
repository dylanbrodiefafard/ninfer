#include "ops/launcher/iq_expert_partition.h"

#include "core/device.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/iq_expert_record.h"
#include "ops/kernel/moe_partition.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using IqPartition =
    MoePartitionGeometry<kIqExpertsPerLayer, kIqExpertRoutesPerToken, kIqPartitionMaxTokens>;
static_assert(kMoePartitionInactiveExpert == kIqPartitionInactiveExpert);

constexpr int kGroups = kIqExpertHidden / 32;

// A compact row is the token's A8 activation in the helper's row-major planes: for every group g,
// the 32 codes (two 16-byte copies from the group-major I8G32 codes) at compact_codes[r][32 g]
// and the group scale at compact_scales[r][g]. The block strides over the N rows' 160 x 2 code
// units, then their 160 scales.
struct I8G32RowPayload {
    struct Args {
        const std::int8_t* codes;
        std::int64_t code_stride; // bytes between groups
        const float* params;
        std::int64_t param_stride; // floats between groups
        std::int8_t* compact_codes;
        float* compact_scales;
    };

    __device__ static void copy(const Args& a, const int* source, int count, int thread,
                                int threads) {
        for (int unit = thread; unit < count * kGroups * 2; unit += threads) {
            const int row    = unit / (kGroups * 2);
            const int group  = (unit / 2) % kGroups;
            const int half   = unit % 2;
            const auto* from = reinterpret_cast<const uint4*>(
                a.codes + group * a.code_stride + 32 * static_cast<std::int64_t>(source[row]) +
                16 * half);
            *reinterpret_cast<uint4*>(a.compact_codes +
                                      static_cast<std::int64_t>(row) * kIqExpertHidden +
                                      32 * group + 16 * half) = __ldg(from);
        }
        for (int unit = thread; unit < count * kGroups; unit += threads) {
            const int row                                                      = unit / kGroups;
            const int group                                                    = unit % kGroups;
            a.compact_scales[static_cast<std::int64_t>(row) * kGroups + group] = __ldg(
                a.params + group * a.param_stride + 2 * static_cast<std::int64_t>(source[row]));
        }
    }
};

// Grid ceil(T/256), block 256: one thread owns all six routes of its token, so it can mark the
// token's contribution without atomics, shared memory or synchronization. T <= 4096.
__global__ void __launch_bounds__(kMoePrefillRoutesThreads)
    prefill_routes_with_map(const std::int32_t* __restrict__ ids, const float* __restrict__ weights,
                            const std::uint32_t* __restrict__ excluded,
                            std::int32_t* __restrict__ helper_ids,
                            float* __restrict__ helper_weights,
                            std::int32_t* __restrict__ column_map, int tokens) {
    const int token =
        static_cast<int>(blockIdx.x) * kMoePrefillRoutesThreads + static_cast<int>(threadIdx.x);
    if (token >= tokens) { return; }
    bool present = false;
#pragma unroll
    for (int slot = 0; slot < kIqExpertRoutesPerToken; ++slot) {
        const int i       = token * kIqExpertRoutesPerToken + slot;
        const int expert  = moe_clamped_expert<kIqExpertsPerLayer>(ids[i]);
        const bool owned  = !moe_bit_set(excluded, expert);
        helper_ids[i]     = owned ? expert : kIqPartitionInactiveExpert;
        helper_weights[i] = owned ? weights[i] : 0.0F;
        present |= owned;
    }
    column_map[token] = present ? token : -1;
}

// iq_expert_prefill_activation: one thread per 16-byte unit. Units [0, T * 320) are the code
// halves (unit u: token u / 320, group (u / 2) % 160, half u % 2), then units of four scales
// (token v / 40, groups 4 (v % 40) .. 4 (v % 40) + 3). Every index stays below 2^31: T <= 4096.
constexpr int kActivationThreads = 256;
constexpr int kScaleUnits        = kGroups / 4;

__global__ void __launch_bounds__(kActivationThreads)
    prefill_activation_kernel(const std::int8_t* __restrict__ codes, std::int64_t code_stride,
                              const float* __restrict__ params, std::int64_t param_stride,
                              std::int8_t* __restrict__ out_codes, float* __restrict__ out_scales,
                              int tokens) {
    const int unit =
        static_cast<int>(blockIdx.x) * kActivationThreads + static_cast<int>(threadIdx.x);
    const int code_units = tokens * kGroups * 2;
    if (unit < code_units) {
        const int token  = unit / (kGroups * 2);
        const int group  = (unit / 2) % kGroups;
        const int half   = unit % 2;
        const auto* from = reinterpret_cast<const uint4*>(
            codes + group * code_stride + 32 * static_cast<std::int64_t>(token) + 16 * half);
        *reinterpret_cast<uint4*>(out_codes + static_cast<std::int64_t>(token) * kIqExpertHidden +
                                  32 * group + 16 * half) = __ldg(from);
        return;
    }
    const int scale_unit = unit - code_units;
    if (scale_unit >= tokens * kScaleUnits) { return; }
    const int token = scale_unit / kScaleUnits;
    const int first = 4 * (scale_unit % kScaleUnits);
    float4 value;
    value.x = __ldg(params + first * param_stride + 2 * static_cast<std::int64_t>(token));
    value.y = __ldg(params + (first + 1) * param_stride + 2 * static_cast<std::int64_t>(token));
    value.z = __ldg(params + (first + 2) * param_stride + 2 * static_cast<std::int64_t>(token));
    value.w = __ldg(params + (first + 3) * param_stride + 2 * static_cast<std::int64_t>(token));
    *reinterpret_cast<float4*>(out_scales + static_cast<std::int64_t>(token) * kGroups + first) =
        value;
}

// iq_expert_join: grid (5120 / (8 x 128), T), block 128; thread i of block (b, t) owns hidden rows
// [8 (128 b + i), +8) of token t: one 16-byte BF16 load and two FP32 float4 read-modify-writes.
constexpr int kJoinThreads = 128;
constexpr int kJoinBlocks  = kIqExpertHidden / (8 * kJoinThreads);
static_assert(kJoinBlocks * 8 * kJoinThreads == kIqExpertHidden);

__device__ inline float widen_low(std::uint32_t pair) { return __uint_as_float(pair << 16U); }

__device__ inline float widen_high(std::uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000U);
}

__global__ void __launch_bounds__(kJoinThreads)
    join_kernel(const std::uint16_t* __restrict__ remote, int columns,
                const std::int32_t* __restrict__ compact_map, float* __restrict__ y) {
    const int token = static_cast<int>(blockIdx.y);
    const int c =
        compact_map == nullptr ? token : max(-1, min(__ldg(compact_map + token), columns - 1));
    if (c < 0) { return; }
    const int row =
        8 * (static_cast<int>(blockIdx.x) * kJoinThreads + static_cast<int>(threadIdx.x));
    const uint4 bits = __ldg(reinterpret_cast<const uint4*>(
        remote + static_cast<std::int64_t>(c) * kIqExpertHidden + row));
    auto* out =
        reinterpret_cast<float4*>(y + static_cast<std::int64_t>(token) * kIqExpertHidden + row);
    float4 lo = out[0];
    float4 hi = out[1];
    lo.x += widen_low(bits.x);
    lo.y += widen_high(bits.x);
    lo.z += widen_low(bits.y);
    lo.w += widen_high(bits.y);
    hi.x += widen_low(bits.z);
    hi.y += widen_high(bits.z);
    hi.z += widen_low(bits.w);
    hi.w += widen_high(bits.w);
    out[0] = lo;
    out[1] = hi;
}

} // namespace

void iq_expert_partition_launch(const std::int8_t* x_codes, std::int64_t x_code_stride,
                                const float* x_params, std::int64_t x_param_stride,
                                const std::int32_t* expert_ids, const float* route_weights,
                                const std::uint32_t* local_experts, std::uint32_t* routed_local,
                                std::int32_t* compact_map, std::uint32_t* compact_count,
                                std::int8_t* compact_codes, float* compact_scales,
                                std::int32_t* compact_ids, float* compact_weights,
                                std::int32_t tokens, cudaStream_t stream) {
    moe_partition_kernel<IqPartition, I8G32RowPayload><<<1, IqPartition::kThreads, 0, stream>>>(
        I8G32RowPayload::Args{x_codes, x_code_stride, x_params, x_param_stride, compact_codes,
                              compact_scales},
        expert_ids, route_weights, local_experts, nullptr, nullptr, nullptr, nullptr, routed_local,
        compact_map, compact_count, compact_ids, compact_weights, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                     const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                     float* helper_weights, std::int32_t* column_map,
                                     std::int32_t tokens, cudaStream_t stream) {
    if (column_map != nullptr) {
        prefill_routes_with_map<<<(tokens + kMoePrefillRoutesThreads - 1) /
                                      kMoePrefillRoutesThreads,
                                  kMoePrefillRoutesThreads, 0, stream>>>(
            expert_ids, route_weights, local_experts, helper_ids, helper_weights, column_map,
            tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int entries = tokens * kIqExpertRoutesPerToken;
    moe_prefill_routes_kernel<kIqExpertsPerLayer>
        <<<(entries + kMoePrefillRoutesThreads - 1) / kMoePrefillRoutesThreads,
           kMoePrefillRoutesThreads, 0, stream>>>(expert_ids, route_weights, local_experts,
                                                  helper_ids, helper_weights, entries);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_prefill_activation_launch(const std::int8_t* codes, std::int64_t code_stride,
                                         const float* params, std::int64_t param_stride,
                                         std::int8_t* out_codes, float* out_scales,
                                         std::int32_t tokens, cudaStream_t stream) {
    const int units = tokens * (kGroups * 2 + kScaleUnits);
    prefill_activation_kernel<<<(units + kActivationThreads - 1) / kActivationThreads,
                                kActivationThreads, 0, stream>>>(
        codes, code_stride, params, param_stride, out_codes, out_scales, tokens);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// iq_expert_route_counts: CTA l marks layer l's routed experts in a shared U32 [6] bitset
// (atomicOr, so threads that name one expert do not race), synchronizes once, then thread e < 192
// adds one to counts[l][e] when bit e is set. Entry indices stay below 6 * 4096.
constexpr int kRouteCountThreads = 256;
static_assert(kRouteCountThreads >= kIqExpertsPerLayer);

__global__ void __launch_bounds__(kRouteCountThreads)
    route_count_kernel(const std::int32_t* expert_ids, std::int64_t layer_stride, int entries,
                       std::int64_t* counts) {
    __shared__ unsigned routed[kIqExpertsPerLayer / 32];
    const int layer = static_cast<int>(blockIdx.x);
    if (threadIdx.x < kIqExpertsPerLayer / 32) { routed[threadIdx.x] = 0U; }
    __syncthreads();
    const std::int32_t* ids = expert_ids + layer * layer_stride;
    for (int i = static_cast<int>(threadIdx.x); i < entries; i += kRouteCountThreads) {
        const int expert = min(max(__ldg(ids + i), 0), kIqExpertsPerLayer - 1);
        atomicOr(&routed[expert / 32], 1U << (expert % 32));
    }
    __syncthreads();
    const int expert = static_cast<int>(threadIdx.x);
    if (expert < kIqExpertsPerLayer && ((routed[expert / 32] >> (expert % 32)) & 1U) != 0U) {
        counts[static_cast<std::int64_t>(layer) * kIqExpertsPerLayer + expert] += 1;
    }
}

} // namespace

void iq_expert_route_counts_launch(const std::int32_t* expert_ids, std::int64_t layer_stride,
                                   std::int32_t tokens, std::int32_t layers, std::int64_t* counts,
                                   cudaStream_t stream) {
    route_count_kernel<<<static_cast<unsigned>(layers), kRouteCountThreads, 0, stream>>>(
        expert_ids, layer_stride, kIqExpertRoutesPerToken * tokens, counts);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_join_launch(const std::uint16_t* remote, std::int32_t columns,
                           const std::int32_t* compact_map, float* y, std::int32_t tokens,
                           cudaStream_t stream) {
    join_kernel<<<dim3(kJoinBlocks, static_cast<unsigned>(tokens)), kJoinThreads, 0, stream>>>(
        remote, columns, compact_map, y);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
