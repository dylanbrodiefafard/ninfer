#pragma once

#include "ninfer/ops/moe_expert_partition.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (ninfer/ops/moe_expert_partition.h): shapes,
// alignment, disjointness, hidden 2560 or 768, 1 <= tokens <= 96. local_experts and routed_local
// are U32 [16] bitsets; expert_ptr and host_ptr are the layer's U64 [512] table columns,
// mirror_slots the cache's mirror slot count (MoeMirrorState::activity + kMoeMirrorSlots) and
// mirror_side the round's MoeMirrorSide word, all four null without mirrors; the compact outputs
// have room for `tokens` columns.
void moe_expert_partition_launch(const std::uint16_t* x, const std::int32_t* expert_ids,
                                 const float* route_weights, const std::uint32_t* local_experts,
                                 const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                 const std::int32_t* mirror_slots, const std::int32_t* mirror_side,
                                 std::uint32_t* routed_local, std::int32_t* compact_map,
                                 std::uint32_t* compact_count, std::uint16_t* compact_x,
                                 std::int32_t* compact_ids, float* compact_weights,
                                 std::int32_t hidden, std::int32_t tokens, cudaStream_t stream);

struct MoePairedPartitionOperands {
    struct Panel {
        const std::uint32_t* elsewhere;
        std::int32_t* map;
        std::uint32_t* count;
        std::int32_t* source;
        std::int32_t* ids;
        float* weights;
    };

    Panel panels[2];
};

void moe_expert_partition_paired_launch(const std::int32_t* ids, const float* weights,
                                        const MoePairedPartitionOperands& operands,
                                        std::int32_t tokens, cudaStream_t stream);

// tokens in [1, 16384]; helper_ids and helper_weights are [10,tokens] planes.
void moe_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                      const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                      float* helper_weights, std::int32_t tokens,
                                      cudaStream_t stream);

void moe_expert_prefill_join_launch(const float* partial, const std::uint16_t* helper,
                                    std::uint16_t* y, std::int32_t tokens, cudaStream_t stream);

// One helper of moe_expert_join: its sums, its column map (null: token t's sum is column t) and its
// last column C - 1.
struct MoeExpertJoinHelper {
    const float* sums        = nullptr;
    const std::int32_t* map  = nullptr;
    std::int32_t last_column = 0;
};

// Operands of moe_expert_join; the first `helper_count` helpers are used. The kernel takes the
// struct by value, so the helpers are a plain array, which device code can index.
struct MoeExpertJoinOperands {
    const float* partial = nullptr;
    MoeExpertJoinHelper helpers[kMoeJoinMaxHelpers];
    std::int32_t helper_count = 0;
    const std::uint16_t* norm = nullptr;
    float eps                 = 0.0F;
    std::uint16_t* y          = nullptr;
    std::int32_t* nonfinite   = nullptr; // one word per helper
};

void moe_expert_join_launch(const MoeExpertJoinOperands& operands, std::int32_t tokens,
                            cudaStream_t stream);

} // namespace ninfer::ops::detail
