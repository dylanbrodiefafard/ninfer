#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

// The FP8 proposal heads of Flash-Next [248320,2560] and Qwen4 [248320,2048], the only FP8
// problems whose packed sequences aggregate (see linear_packed_sequences).
[[nodiscard]] bool is_fp8_proposal_head_problem(std::int32_t output_rows,
                                                std::int32_t input_rows) noexcept;

// The FP8 vocabulary projections [248320,5120], [248320,2560] and [248320,2048] and the
// GDN/attention outputs [2560,6144] (Flash-Next) and [2048,4096] (Qwen4); every other FP8 problem
// throws std::invalid_argument. They require no workspace.
void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  cudaStream_t stream);

// The registered MXFP8 problems (mxfp8_config.h) at every positive T. LinearPolicy::AllowA8 takes
// the A8 route (mxfp8_a8_plan.h), which needs the reported workspace, from kMxfp8A8MinTokens on
// every problem whose N is a multiple of 128; every other case runs the A16 routes and needs none.
// Another problem throws std::invalid_argument.
[[nodiscard]] std::size_t mxfp8_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                                std::int32_t input_rows,
                                                                LinearPolicy policy,
                                                                std::int32_t min_tokens,
                                                                std::int32_t max_tokens);

void mxfp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
