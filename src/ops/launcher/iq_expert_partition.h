#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (ninfer/ops/iq_expert_partition.h): shapes,
// alignment, disjointness and the token ranges. x is the I8G32 activation's codes and group
// parameters with their group strides (bytes and floats); local_experts and routed_local are U32
// [6] bitsets; the compact outputs have room for `tokens` columns.
void iq_expert_partition_launch(const std::int8_t* x_codes, std::int64_t x_code_stride,
                                const float* x_params, std::int64_t x_param_stride,
                                const std::int32_t* expert_ids, const float* route_weights,
                                const std::uint32_t* local_experts, std::uint32_t* routed_local,
                                std::int32_t* compact_map, std::uint32_t* compact_count,
                                std::int8_t* compact_codes, float* compact_scales,
                                std::int32_t* compact_ids, float* compact_weights,
                                std::int32_t tokens, cudaStream_t stream);

void iq_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                     const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                     float* helper_weights, std::int32_t tokens,
                                     cudaStream_t stream);

} // namespace ninfer::ops::detail
