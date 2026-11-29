#pragma once

// ninfer::ops::detail - private launch entries of the sparse MQA Ops and the state row encoder.
// Arguments are validated by the wrappers (ops/wrapper/sparse_mqa.cpp, kv_row_encode.cpp).

#include "ninfer/ops/sparse_mqa.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void kv_row_encode_launch(const Tensor& x, KvRowCodec codec, Tensor& codes, Tensor& scales,
                          cudaStream_t stream);

void swa_kv_row_launch(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                       const Tensor* lanes, TailRope rope, const SwaRing* ring,
                       const SwaStaging* staging, cudaStream_t stream);

void swa_ring_commit_launch(const SwaStaging& staging, std::int32_t count, std::int32_t lane,
                            SwaRing& ring, cudaStream_t stream);

void kv_compress_launch(const Tensor& kv, const Tensor& score, const Tensor& pending,
                        const Tensor& norm_weight, const Tensor& index_key_weight,
                        const Tensor& index_key_norm, const Tensor& positions, const Tensor& lanes,
                        TailRope rope, CompressedKvState& state, cudaStream_t stream);

void kv_compress_commit_launch(const Tensor& kv, const Tensor& score, const Tensor& positions,
                               const Tensor& lanes, const Tensor& columns, Tensor& pending,
                               cudaStream_t stream);

void index_select_launch(const Tensor& index_query, const Tensor& head_weights,
                         const Tensor& positions, const Tensor& lanes,
                         const CompressedKvState& state, TailRope rope, IndexSelectMode mode,
                         const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                         cudaStream_t stream);

// Exactly one of out_bf16 and out_i8g32 is non-null.
void sparse_mqa_attention_launch(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                                 const SwaRing& ring, const SwaStaging* staging,
                                 const SparseMqaSelection* selection, const Tensor& sinks,
                                 TailRope rope, Tensor* out_bf16, I8G32Activation* out_i8g32,
                                 cudaStream_t stream);

} // namespace ninfer::ops::detail
