#pragma once

// ninfer::ops::detail - private launch prototypes for embedding variants.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

inline constexpr int kEmbedDenseF32Width = 5120;

void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               cudaStream_t stream);
void embed_gather_w8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
// GGML_Q5_K [vocab,5120] rows from device memory or mapped pinned host memory into FP32 [5120,T].
void embed_gather_q5k_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream);
void embed_gather_fp8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream);

} // namespace ninfer::ops::detail
