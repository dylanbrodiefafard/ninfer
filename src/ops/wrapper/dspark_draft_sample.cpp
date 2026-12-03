// ninfer::ops - dspark_draft_sample wrapper: validation and launch.
#include "ninfer/ops/dspark_draft_sample.h"

#include "ops/launcher/dspark_draft_sample.h"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool aligned_16(const void* pointer) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & 15U) == 0;
}

bool has_shape(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape) {
    if (tensor.dtype != dtype || !tensor.is_contiguous() || !aligned_16(tensor.data)) {
        return false;
    }
    int dim = 0;
    for (const std::int32_t extent : shape) {
        if (tensor.ne[dim] != extent) { return false; }
        ++dim;
    }
    for (; dim < 4; ++dim) {
        if (tensor.ne[dim] != 1) { return false; }
    }
    return true;
}

bool overlap(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

} // namespace

std::size_t dspark_draft_sample_workspace_bytes(std::int32_t batch) {
    if (batch < 1 || batch > kDsparkMaxBatch) {
        throw std::invalid_argument("dspark_draft_sample: batch must be in [1," +
                                    std::to_string(kDsparkMaxBatch) + "]");
    }
    return detail::dspark_draft_sample_candidate_bytes(batch);
}

void dspark_draft_sample(const Tensor& head_logits, const Tensor& residual, const Tensor& pre,
                         const Tensor& markov_embed, const Tensor& markov_head,
                         const Tensor& confidence, const Tensor& anchors, const Tensor& positions,
                         const SamplingConfig* configs, std::int32_t hops, Tensor& drafts,
                         Tensor& selector_ids, Tensor& selector_q, Tensor& confidence_logits,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t batch = anchors.ne[0];
    if (batch < 1 || batch > kDsparkMaxBatch || hops < 1 || hops > kDsparkBlock ||
        configs == nullptr) {
        throw std::invalid_argument("dspark_draft_sample: 1.." + std::to_string(kDsparkMaxBatch) +
                                    " rows, 1.." + std::to_string(kDsparkBlock) +
                                    " hops and device configs are required");
    }
    if (!has_shape(head_logits, DType::FP32, {kDsparkVocab, kDsparkBlock, batch}) ||
        !has_shape(residual, DType::FP32, {kDsparkHidden, 4, kDsparkBlock * batch}) ||
        !has_shape(pre, DType::FP32, {4, kDsparkBlock * batch}) ||
        !has_shape(markov_embed, DType::BF16, {kDsparkMarkovRank, kDsparkVocab}) ||
        !has_shape(markov_head, DType::BF16, {kDsparkMarkovRank, kDsparkVocab}) ||
        !has_shape(confidence, DType::FP32, {kDsparkConfidenceWidth}) ||
        !has_shape(anchors, DType::I32, {batch}) || !has_shape(positions, DType::I32, {batch})) {
        throw std::invalid_argument(
            "dspark_draft_sample: inputs must be contiguous 16-byte aligned FP32 [129280,5,B] "
            "logits, FP32 [5120,4,5B] residual and [4,5B] pre mix, BF16 {256,129280} Markov "
            "tables, FP32 [5376] "
            "confidence and I32 [B] anchors and positions");
    }
    if (!has_shape(drafts, DType::I32, {hops, batch}) ||
        !has_shape(selector_ids, DType::I32, {kDsparkCandidates, hops, batch}) ||
        !has_shape(selector_q, DType::FP32, {kDsparkCandidates, hops, batch}) ||
        !has_shape(confidence_logits, DType::FP32, {hops, batch})) {
        throw std::invalid_argument(
            "dspark_draft_sample: outputs must be contiguous 16-byte aligned I32 [K,B] drafts, "
            "I32 and FP32 [16,K,B] selectors and FP32 [K,B] confidence logits");
    }
    const std::array<const Tensor*, 4> outputs{&drafts, &selector_ids, &selector_q,
                                               &confidence_logits};
    const std::array<const Tensor*, 8> inputs{&head_logits, &residual,   &pre,     &markov_embed,
                                              &markov_head, &confidence, &anchors, &positions};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            if (overlap(*outputs.at(i), *outputs.at(j))) {
                throw std::invalid_argument("dspark_draft_sample: outputs overlap");
            }
        }
        for (const Tensor* input : inputs) {
            if (overlap(*outputs.at(i), *input)) {
                throw std::invalid_argument("dspark_draft_sample: an output overlaps an input");
            }
        }
    }
    const DeviceSpan candidates =
        workspace.alloc_bytes(detail::dspark_draft_sample_candidate_bytes(batch), 16);
    detail::dspark_draft_sample_launch(head_logits, residual, pre, markov_embed, markov_head,
                                       confidence, anchors, positions, configs, hops, drafts,
                                       selector_ids, selector_q, confidence_logits, candidates.data,
                                       stream);
}

} // namespace ninfer::ops
