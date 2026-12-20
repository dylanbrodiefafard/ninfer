#pragma once

// Private launchers of gated_delta_product. The wrapper validates every operand first.

#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "ninfer/ops/gated_delta_product.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::detail::gated_delta_product {

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, const Tensor& state_in, Tensor& state_out, Tensor& out,
                      cudaStream_t stream);

void launch_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, Tensor& states,
                               const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                               Tensor& out, cudaStream_t stream);

void launch_recurrent_batch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, const Tensor& states,
                            const Tensor& initial_state_slots, Tensor& out, cudaStream_t stream);

void launch_fold(const GdpFoldRecords& records, std::int32_t width,
                 const LinearAttentionStateAllLayersView& states, std::span<const GdpFoldRow> rows,
                 cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_product
