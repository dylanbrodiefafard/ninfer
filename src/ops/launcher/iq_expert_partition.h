#pragma once

#include <cuda_runtime.h>

#include "ninfer/ops/iq_expert_partition.h"

#include <array>
#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (ninfer/ops/iq_expert_partition.h): shapes,
// alignment, disjointness and the token ranges. x is the I8G32 activation's codes and group
// parameters with their group strides (bytes and floats); local_experts and routed_local are U32
// [10] bitsets; the compact outputs have room for `tokens` columns.
void iq_expert_partition_launch(const std::int8_t* x_codes, std::int64_t x_code_stride,
                                const float* x_params, std::int64_t x_param_stride,
                                const std::int32_t* expert_ids, const float* route_weights,
                                const std::uint32_t* local_experts, std::uint32_t* routed_local,
                                std::int32_t* compact_map, std::uint32_t* compact_count,
                                std::int8_t* compact_codes, float* compact_scales,
                                std::int32_t* compact_ids, float* compact_weights,
                                std::int32_t tokens, cudaStream_t stream);

void iq_pair_round_partition_launch(const std::int32_t* expert_ids,
                                    const std::uint32_t* eligibility, IqPairRoundCost cost,
                                    std::uint32_t* partition, std::int32_t tokens,
                                    cudaStream_t stream);

// A non-null logits pointer selects the fused kernel and writes both ranked output planes.
struct IqPairRouteSelection {
    const float* logits;
    const float* bias;
    float scale;
    std::int32_t* ids;
    float* weights;
    std::int32_t stride;
    std::int32_t experts;
};

void iq_pair_mailbox_publish_launch(const I8G32Activation& x, const std::int32_t* expert_ids,
                                    const float* route_weights, IqPairRouteSelection router,
                                    const std::uint32_t* eligibility, IqPairRoundCost cost,
                                    std::uint32_t* primary,
                                    const std::array<const std::uint32_t*, 2>& excluded,
                                    const IqPairMailbox& banks, std::uint32_t layer,
                                    std::int32_t tokens, cudaStream_t stream);

void iq_pair_mailbox_acquire_join_launch(const IqPairMailbox& banks, std::uint32_t layer, float* y,
                                         std::int32_t tokens,
                                         const std::array<PartialCheck, 2>& checks,
                                         cudaStream_t stream);

void iq_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                     const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                     float* helper_weights, std::int32_t* column_map,
                                     std::int32_t tokens, cudaStream_t stream);

// The I8G32 activation's codes and group parameters with their group strides (bytes and floats)
// into out_codes [T][5120] and out_scales [T][160].
void iq_expert_prefill_activation_launch(const std::int8_t* codes, std::int64_t code_stride,
                                         const float* params, std::int64_t param_stride,
                                         std::int8_t* out_codes, float* out_scales,
                                         std::int32_t tokens, cudaStream_t stream);

// y FP32 [T][5120] (+=) the BF16 remote columns [C][5120] that compact_map (null: identity)
// names.
void iq_expert_join_launch(const std::uint16_t* remote, std::int32_t columns,
                           const std::int32_t* compact_map, float* y, std::int32_t tokens,
                           const PartialCheck& check, cudaStream_t stream);

// counts I64 [L][stride] (+= 1 per expert named in layer l's ids [T][6], read at
// expert_ids + l * layer_stride elements).
void iq_expert_route_counts_launch(const std::int32_t* expert_ids, std::int64_t layer_stride,
                                   std::int32_t tokens, std::int32_t layers, std::int32_t stride,
                                   std::int64_t* counts, const std::int32_t* offsets,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
