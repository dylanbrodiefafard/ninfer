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
                                     float* helper_weights, std::int32_t tokens,
                                     cudaStream_t stream) {
    const int entries = tokens * kIqExpertRoutesPerToken;
    moe_prefill_routes_kernel<kIqExpertsPerLayer>
        <<<(entries + kMoePrefillRoutesThreads - 1) / kMoePrefillRoutesThreads,
           kMoePrefillRoutesThreads, 0, stream>>>(expert_ids, route_weights, local_experts,
                                                  helper_ids, helper_weights, entries);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
