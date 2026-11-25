// Implements: include/ninfer/ops/speculative_round.h
// Match: validated speculative state and BF16 verification logits.
// Algorithm assumptions: the per-row kernel always launches for the small route;
// the multiblock partial/group/mass pipeline owns every large mode. Launchers do
// not read device SamplingConfig.
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/common/sampling_workspace.h"
#include "ops/kernel/speculative_round.cuh"
#include "core/device.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(base_positions.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(verify_ids.data), static_cast<std::int32_t*>(positions.data), k);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data), nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(verify_ids.data), nullptr, k);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_accept_greedy_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& current_extents, Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
    Tensor& licensed_counts, Tensor& accepted, std::int32_t token_domain,
    const SamplingConfig* configs, DeviceSpan workspace, cudaStream_t stream,
    const Tensor* selector_ids, const Tensor* selector_q, Tensor* proposal_calibration) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t cols          = drafts.ne[0] + 1;
    const std::int32_t batch         = drafts.ne[1];
    const std::int32_t selector_k    = selector_ids != nullptr ? selector_ids->ne[0] : 0;
    const std::int32_t* selector_id_ptr =
        selector_ids != nullptr ? static_cast<const std::int32_t*>(selector_ids->data) : nullptr;
    const float* selector_q_ptr =
        selector_q != nullptr ? static_cast<const float*>(selector_q->data) : nullptr;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (!layout.multiblock) {
        if (proposal_calibration != nullptr) {
            throw std::invalid_argument("speculative_accept_greedy_drafts: proposal calibration "
                                        "requires the multi-block sampler");
        }
        speculative_accept_greedy_drafts_kernel<<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            drafts.ne[0], selector_id_ptr, selector_q_ptr, selector_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, drafts.ne[0], scratch, layout.bytes, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
    const dim3 batched_group_grid(static_cast<unsigned int>(groups),
                                  static_cast<unsigned int>(cols),
                                  static_cast<unsigned int>(batch));
    speculative_sampling_group_finalize_kernel<<<batched_group_grid, kSamplerGroupBlock, 0,
                                                 stream>>>(
        static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, cols, partial_blocks, groups, scratch, layout.bytes, selector_id_ptr,
        selector_q_ptr, selector_k, nullptr, nullptr, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
    const dim3 p_less_grid(
        static_cast<unsigned int>(sampler_p_less_workers_per_column(partial_blocks, cols)),
        static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_p_less_mass_finalize_kernel<<<p_less_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, physical_rows, cols, partial_blocks, scratch, layout.bytes,
        selector_id_ptr, selector_q_ptr, selector_k, nullptr, nullptr, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (proposal_calibration != nullptr) {
        PLessProposalCalibrationGrid grid{};
        for (int g = 0; g < kPLessProposalCalibrationTemperatureCount; ++g) {
            grid.temperature[g] =
                kPLessProposalCalibrationTemperatures[static_cast<std::size_t>(g)];
        }
        speculative_p_less_proposal_calibration_kernel<<<dim3(static_cast<unsigned int>(cols - 1),
                                                              static_cast<unsigned int>(batch)),
                                                         32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
            physical_rows, cols, scratch, layout.bytes, selector_id_ptr, selector_q_ptr, selector_k,
            grid, static_cast<float*>(proposal_calibration->data));
        CUDA_CHECK(cudaGetLastError());
    }
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int rows       = hidden.ne[0];
    const int batch      = hidden.ne[2];
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(batch));
    speculative_select_accepted_hidden_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const std::int32_t*>(selectors.data), static_cast<__nv_bfloat16*>(out.data),
        rows, hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_rollback_token_counts_launch(const Tensor& tokens, const Tensor& produced,
                                              const Tensor& published, const Tensor& enabled,
                                              const Tensor& lanes, Tensor& counts,
                                              cudaStream_t stream) {
    speculative_rollback_token_counts_kernel<<<static_cast<unsigned int>(tokens.ne[1]), 32, 0,
                                               stream>>>(
        static_cast<const std::int32_t*>(tokens.data),
        static_cast<const std::int32_t*>(produced.data),
        static_cast<const std::int32_t*>(published.data),
        static_cast<const std::int32_t*>(enabled.data),
        static_cast<const std::int32_t*>(lanes.data), static_cast<std::int32_t*>(counts.data),
        tokens.ne[0], counts.ne[0], counts.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_remap_token_ids_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data), count, id_map, n);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_accept_tree_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& verify_ids,
    const Tensor& parent_index, const Tensor& valid_columns, const Tensor& current_extents,
    Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted, Tensor& accepted_column, Tensor& fold_path, std::int32_t token_domain,
    const SamplingConfig* configs, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t batch             = verify_ids.ne[1];
    const std::int32_t width             = verify_ids.ne[0];
    const std::int32_t physical_rows     = logits.ne[0];
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, width);
    if (!layout.multiblock) {
        speculative_accept_tree_drafts_kernel<<<static_cast<unsigned int>(batch), kSamplerBlock, 0,
                                                stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(verify_ids.data),
            static_cast<const std::int32_t*>(parent_index.data),
            static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data),
            static_cast<std::int32_t*>(accepted_column.data),
            static_cast<std::int32_t*>(fold_path.data), configs, token_domain, physical_rows,
            width);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(width), static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), nullptr,
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, width, width - 1, scratch, layout.bytes,
        static_cast<const std::int32_t*>(verify_ids.data),
        static_cast<const std::int32_t*>(parent_index.data),
        static_cast<const std::int32_t*>(valid_columns.data));
    CUDA_CHECK(cudaGetLastError());
    const dim3 batched_group_grid(static_cast<unsigned int>(groups),
                                  static_cast<unsigned int>(width),
                                  static_cast<unsigned int>(batch));
    speculative_sampling_group_finalize_kernel<<<batched_group_grid, kSamplerGroupBlock, 0,
                                                 stream>>>(
        static_cast<const std::int32_t*>(target_tokens.data), nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, width, partial_blocks, groups, scratch, layout.bytes, nullptr,
        nullptr, 0, static_cast<const std::int32_t*>(verify_ids.data),
        static_cast<const std::int32_t*>(parent_index.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<std::int32_t*>(accepted_column.data),
        static_cast<std::int32_t*>(fold_path.data));
    CUDA_CHECK(cudaGetLastError());
    const dim3 p_less_grid(
        static_cast<unsigned int>(sampler_p_less_workers_per_column(partial_blocks, width)),
        static_cast<unsigned int>(width), static_cast<unsigned int>(batch));
    speculative_sampling_p_less_mass_finalize_kernel<<<p_less_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, physical_rows, width, partial_blocks, scratch, layout.bytes, nullptr,
        nullptr, 0, static_cast<const std::int32_t*>(verify_ids.data),
        static_cast<const std::int32_t*>(parent_index.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<std::int32_t*>(accepted_column.data),
        static_cast<std::int32_t*>(fold_path.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
