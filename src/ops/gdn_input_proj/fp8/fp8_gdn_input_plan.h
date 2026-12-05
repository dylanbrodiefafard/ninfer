#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_config.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// The Qwen4 [12288,2048] parent. It is not a Linear problem: only the GDN projection kernels
// instantiate it, with the tiles fp8_gdn_input_matrix.cu documents.
using Fp8Qwen4GdnInputGeometry =
    Fp8Geometry<kQwen4GdnInput.parent_rows(), kQwen4GdnInput.input_rows>;

static_assert(Fp8GdnInputGeometry::kOutputRows == k27bGdnInput.parent_rows() &&
              Fp8GdnInputGeometry::kInputRows == k27bGdnInput.input_rows);
static_assert(Fp8FlashNextGdnInputGeometry::kOutputRows == kFlashNextGdnInput.parent_rows() &&
              Fp8FlashNextGdnInputGeometry::kInputRows == kFlashNextGdnInput.input_rows);

// input_rows selects the registered parent: 27B (A16Only or AllowA8), Flash-Next or Qwen4
// (A16Only). Unregistered input rows, policies, or token intervals throw std::invalid_argument.
[[nodiscard]] std::size_t fp8_gdn_input_workspace_capacity_bytes(std::int32_t input_rows,
                                                                 LinearPolicy policy,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens);

// The T=1 GEMV of a registered parent, selected by weight.k.
void fp8_gdn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream);

// The A16 T>=2 routes of a registered parent, selected by weight.k.
void fp8_gdn_input_matrix_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream);

void fp8_gdn_input_a8_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                             Fp8A8Workspace workspace, cudaStream_t stream);

// Exact contraction mechanisms shared by G1/G2/G3. Semantic Ops own their route frontier and
// call one of these launchers after resolving their complete-form plan.
void fp8_gdn_input_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                cudaStream_t stream);

void fp8_gdn_input_a8_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                               WorkspaceArena& workspace, cudaStream_t stream);

void fp8_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                            LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
