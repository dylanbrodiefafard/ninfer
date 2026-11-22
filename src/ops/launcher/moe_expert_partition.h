#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (ninfer/ops/moe_expert_partition.h): shapes,
// alignment, disjointness, 1 <= tokens <= 96. local_experts and routed_local are U32 [16]
// bitsets; expert_ptr and host_ptr are the layer's U64 [512] table columns and mirror_slots the
// cache's mirror slot count (MoeMirrorState::activity + kMoeMirrorSlots), all three null without
// mirrors; the compact outputs have room for `tokens` columns.
void moe_expert_partition_launch(const std::uint16_t* x, const std::int32_t* expert_ids,
                                 const float* route_weights, const std::uint32_t* local_experts,
                                 const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                 const std::int32_t* mirror_slots, std::uint32_t* routed_local,
                                 std::int32_t* compact_map, std::uint32_t* compact_count,
                                 std::uint16_t* compact_x, std::int32_t* compact_ids,
                                 float* compact_weights, std::int32_t tokens, cudaStream_t stream);

// helper has helper_columns columns (>= tokens).
void moe_expert_partial_join_launch(const float* partial, const std::int32_t* compact_map,
                                    const std::uint16_t* helper, std::int32_t helper_columns,
                                    std::uint16_t* y, std::int32_t tokens, cudaStream_t stream);

// tokens in [1, 16384]; helper_ids and helper_weights are [10,tokens] planes.
void moe_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                      const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                      float* helper_weights, std::int32_t tokens,
                                      cudaStream_t stream);

void moe_expert_prefill_join_launch(const float* partial, const std::uint16_t* helper,
                                    std::uint16_t* y, std::int32_t tokens, cudaStream_t stream);

} // namespace ninfer::ops::detail
