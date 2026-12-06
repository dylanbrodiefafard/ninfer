// Implements: include/ninfer/ops/dspark_draft_sample.h
#include "ops/launcher/dspark_draft_sample.h"

#include "core/device.h"
#include "ops/kernel/dspark_draft_sample.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

std::size_t dspark_draft_sample_candidate_bytes(std::int32_t batch) {
    return static_cast<std::size_t>(kDsparkChunks) * static_cast<std::size_t>(batch) *
           kDsparkCandidates * sizeof(std::uint64_t);
}

void dspark_draft_sample_launch(const Tensor& head_logits, const Tensor& residual,
                                const Tensor& pre, const Tensor& markov_embed,
                                const Tensor& markov_head, const Tensor& confidence,
                                const Tensor& anchors, const Tensor& positions,
                                const SamplingConfig* configs, std::int32_t hops, Tensor& drafts,
                                Tensor& selector_ids, Tensor& selector_q, Tensor& confidence_logits,
                                void* candidates, cudaStream_t stream) {
    static_assert(kDsparkScoreThreads == kDsparkMarkovRank &&
                  kDsparkMergeThreads == kDsparkMarkovRank);
    const std::int32_t batch   = anchors.ne[0];
    auto* keys                 = static_cast<std::uint64_t*>(candidates);
    auto* draft_ids            = static_cast<int*>(drafts.data);
    constexpr int kNarrowBatch = 12;
    constexpr int kMiddleBatch = 16;
    static_assert(kNarrowBatch < kMiddleBatch && kMiddleBatch < kDsparkMaxBatch);
    // The tiles above 48 KiB of shared memory need the opt-in limit; setting it is idempotent and
    // cheap, and doing it per launch keeps the launcher free of per-device static state.
    const auto score = [&]<int MaxBatch>(int hop) {
        constexpr std::size_t shared = dspark_markov_topk_shared_bytes<MaxBatch>();
        const auto kernel            = dspark_markov_topk_kernel<MaxBatch>;
        if constexpr (shared > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(shared)));
        }
        kernel<<<kDsparkChunks, kDsparkScoreThreads, shared, stream>>>(
            static_cast<const float*>(head_logits.data),
            static_cast<const uint4*>(markov_head.data),
            static_cast<const __nv_bfloat16*>(markov_embed.data),
            static_cast<const int*>(anchors.data), draft_ids, hops, hop, batch, keys);
        CUDA_CHECK(cudaGetLastError());
    };
    for (std::int32_t hop = 0; hop < hops; ++hop) {
        if (batch <= kNarrowBatch) {
            score.template operator()<kNarrowBatch>(hop);
        } else if (batch <= kMiddleBatch) {
            score.template operator()<kMiddleBatch>(hop);
        } else {
            score.template operator()<kDsparkMaxBatch>(hop);
        }
        dspark_draft_merge_kernel<<<static_cast<unsigned int>(batch), kDsparkMergeThreads, 0,
                                    stream>>>(
            keys, static_cast<const float*>(residual.data), static_cast<const float*>(pre.data),
            static_cast<const __nv_bfloat16*>(markov_embed.data),
            static_cast<const float*>(confidence.data), static_cast<const int*>(anchors.data),
            static_cast<const int*>(positions.data), configs, hops, hop, batch, draft_ids,
            static_cast<int*>(selector_ids.data), static_cast<float*>(selector_q.data),
            static_cast<float*>(confidence_logits.data));
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail
