#pragma once

// ninfer::ops::detail - private launch prototype for dspark_draft_sample. Included by the wrapper
// and defined by the launcher. Not part of the semantic contract.

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Bytes of the per-chunk candidate keys of one hop for `batch` rows.
[[nodiscard]] std::size_t dspark_draft_sample_candidate_bytes(std::int32_t batch);

// Assumes the wrapper validated every shape, dtype, alignment and overlap; `candidates` holds
// dspark_draft_sample_candidate_bytes(B) bytes, 16-byte aligned.
void dspark_draft_sample_launch(const Tensor& head_logits, const Tensor& residual,
                                const Tensor& pre, const Tensor& markov_embed,
                                const Tensor& markov_head, const Tensor& confidence,
                                const Tensor& anchors, const Tensor& positions,
                                const SamplingConfig* configs, std::int32_t hops, Tensor& drafts,
                                Tensor& selector_ids, Tensor& selector_q, Tensor& confidence_logits,
                                void* candidates, cudaStream_t stream);

} // namespace ninfer::ops::detail
