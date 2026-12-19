#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Launchers of the validated wide-residual Ops (ninfer/ops/wide_residual.h). Pointers are device
// addresses of the contiguous operands; second_update may be null.
void wide_residual_broadcast_launch(const std::uint16_t* embedding, std::uint16_t* streams,
                                    std::int32_t tokens, cudaStream_t stream);
void wide_residual_read_launch(const std::uint16_t* streams, const float* logits,
                               const std::uint16_t* norm, std::uint16_t* x, std::int32_t tokens,
                               cudaStream_t stream);
void wide_residual_write_launch(const std::uint16_t* streams, const std::uint16_t* update,
                                const std::uint16_t* second_update, const float* write_logits,
                                const float* retention_logits, std::uint16_t* streams_out,
                                std::int32_t tokens, cudaStream_t stream);

} // namespace ninfer::ops::detail
