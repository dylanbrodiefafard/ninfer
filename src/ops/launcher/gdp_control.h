#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Launchers of the validated GDP control Ops (ninfer/ops/gdp_control.h). Pointers are device
// addresses of the contiguous operands.
void gdp_gating_launch(const std::uint16_t* projection, const float* a_log, const float* dt_bias,
                       float* g, float* beta, std::int32_t tokens, cudaStream_t stream);
void gdp_gated_norm_launch(const std::uint16_t* o, const std::uint16_t* projection,
                           const std::uint16_t* weight, std::uint16_t* out, std::int32_t tokens,
                           cudaStream_t stream);

} // namespace ninfer::ops::detail
