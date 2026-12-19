#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The launcher trusts the wrapper's validation: geometry is registered, logits FP32
// [control_rows,tokens], router_bias FP32 [experts] under BiasedSigmoid (null under Softmax),
// expert_ids I32 [top_k,tokens], route_weights FP32 [top_k,tokens], shared_scale FP32 [tokens]
// with a shared expert (null without), tokens >= 1. valid_columns is null (packed_width=1), or
// I32 [tokens/packed_width] with counts in [1,packed_width]. All tensors are disjoint;
// packed_width divides tokens.
void moe_route_launch(const MoeGeometry& geometry, const float* logits, const float* router_bias,
                      std::int32_t* expert_ids, float* route_weights, float* shared_scale,
                      std::int32_t tokens, const std::int32_t* valid_columns,
                      std::int32_t packed_width, cudaStream_t stream);

// Trusts the wrapper: geometry is kFlashNextMoe or kQwen4Moe, expert_ids I32 [top_k,tokens] with
// ids in [0,experts), layer_counts the I64 column [experts] of the call's layer, disjoint.
void moe_route_count_launch(const MoeGeometry& geometry, const std::int32_t* expert_ids,
                            std::int32_t tokens, std::uint64_t* layer_counts, cudaStream_t stream);

} // namespace ninfer::ops::detail
