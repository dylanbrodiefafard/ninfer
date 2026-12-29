// Implements: include/ninfer/ops/rescore_logits.h
// Match: operands validated by the wrapper. The workspace holds the group maxima of every column,
// then every column's ColumnState.
#include "ops/launcher/rescore_logits.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/rescore_logits.cuh"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Bytes of the maxima, rounded up so that the states behind them are aligned.
[[nodiscard]] std::size_t maxima_bytes(std::int32_t token_domain, std::int32_t columns) {
    const std::size_t bytes = static_cast<std::size_t>(div_up(token_domain, rescore::kGroupRows)) *
                              static_cast<std::size_t>(columns) * sizeof(std::uint16_t);
    constexpr std::size_t kAlign = 256;
    return (bytes + kAlign - 1) / kAlign * kAlign;
}

} // namespace

std::size_t rescore_workspace_bytes(std::int32_t token_domain, std::int32_t columns) {
    return maxima_bytes(token_domain, columns) +
           static_cast<std::size_t>(columns) * sizeof(rescore::ColumnState);
}

void rescore_logits_launch(const Tensor& x, const Tensor& weight, std::int32_t token_domain,
                           const SamplingConfig* configs, std::int32_t columns_per_config,
                           Tensor& logits, void* workspace, cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    const rescore::Logits view{.data          = static_cast<__nv_bfloat16*>(logits.data),
                               .physical_rows = logits.ne[0],
                               .token_domain  = token_domain,
                               .groups        = div_up(token_domain, rescore::kGroupRows)};
    auto* const maxima = static_cast<std::uint16_t*>(workspace);
    auto* const states = reinterpret_cast<rescore::ColumnState*>(
        static_cast<std::byte*>(workspace) + maxima_bytes(token_domain, columns));
    CUDA_CHECK(cudaMemsetAsync(
        states, 0, static_cast<std::size_t>(columns) * sizeof(rescore::ColumnState), stream));
    const dim3 grid(static_cast<unsigned>(div_up(view.groups, rescore::kCtaGroups)),
                    static_cast<unsigned>(columns));
    rescore::rescore_maxima_kernel<<<grid, rescore::kBlock, 0, stream>>>(
        view, configs, columns_per_config, maxima);
    CUDA_CHECK(cudaGetLastError());
    rescore::rescore_coarse_kernel<<<grid, rescore::kBlock, 0, stream>>>(
        view, configs, columns_per_config, maxima, states);
    CUDA_CHECK(cudaGetLastError());
    rescore::rescore_fine_kernel<<<grid, rescore::kBlock, 0, stream>>>(
        view, configs, columns_per_config, maxima, states);
    CUDA_CHECK(cudaGetLastError());
    rescore::rescore_collect_kernel<<<grid, rescore::kBlock, 0, stream>>>(
        view, configs, columns_per_config, maxima, states);
    CUDA_CHECK(cudaGetLastError());
    static_assert(kRescoreMaxTokens % rescore::kWarps == 0);
    const dim3 places(static_cast<unsigned>(kRescoreMaxTokens / rescore::kWarps),
                      static_cast<unsigned>(columns));
    rescore::rescore_score_kernel<<<places, rescore::kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        x.ne[0], view.data, view.physical_rows, states);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
