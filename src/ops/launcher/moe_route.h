#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The launcher trusts the wrapper's validation: geometry is kFlashNextMoe or kQwen4Moe, logits FP32
// [control_rows,tokens], expert_ids I32 [top_k,tokens], route_weights FP32 [top_k,tokens],
// shared_scale FP32 [tokens], tokens >= 1. valid_columns is null (packed_width=1), or I32
// [tokens/packed_width] with counts in [1,packed_width]. All tensors are disjoint; packed_width
// divides tokens.
void moe_route_launch(const MoeGeometry& geometry, const float* logits, std::int32_t* expert_ids,
                      float* route_weights, float* shared_scale, std::int32_t tokens,
                      const std::int32_t* valid_columns, std::int32_t packed_width,
                      cudaStream_t stream);

} // namespace ninfer::ops::detail
