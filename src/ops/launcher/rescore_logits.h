#pragma once

// ninfer::ops::detail - private launch prototype for rescore_logits.

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t rescore_workspace_bytes(std::int32_t token_domain, std::int32_t columns);
void rescore_logits_launch(const Tensor& x, const Tensor& weight, std::int32_t token_domain,
                           const SamplingConfig* configs, std::int32_t columns_per_config,
                           Tensor& logits, void* workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
