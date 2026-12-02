#pragma once

// ninfer::ops::detail - private launch entries of the mHC and Engram Ops. Arguments are
// validated by the wrapper (ops/wrapper/mhc.cpp).

#include "ninfer/ops/engram.h"
#include "ninfer/ops/mhc.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Largest compact-route scratch footprint (in FP32 elements) in the validated interval.
std::int32_t mhc_coefficients_scratch_elems(std::int32_t min_columns, std::int32_t max_columns);
void mhc_coefficients_launch(const Tensor& x, const Tensor& fn, const Tensor& scale,
                             const Tensor& base, Tensor& pre, Tensor& post, Tensor& comb,
                             float* partials, cudaStream_t stream);
void mhc_read_launch(const Tensor& x, const MhcRead& read, cudaStream_t stream);
void mhc_write_launch(const Tensor& f, const Tensor& x_in, const Tensor& post, const Tensor& comb,
                      Tensor& x_out, const MhcRead* then, const MhcWritePartials* partials,
                      cudaStream_t stream);
void engram_gate_inject_launch(const Tensor& kv, const Tensor& gate_weight, Tensor& x,
                               const MhcRead* then, cudaStream_t stream);
// Exactly one of rows (staged) and table (with row_ids) is non-null.
void engram_activation_launch(const Tensor* rows, const Tensor* table, const Tensor* row_ids,
                              std::int32_t columns, I8G32Activation& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
