#include "ninfer/ops/linear.h"

#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/s8/s8_a8_plan.h"
#include "ops/linear/w8/w8_dispatch.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

// The W8 vocabulary SmallT route keeps one eight-K-warp reduction for every T<=48, so verify
// requests (W=2..8) share weight passes of at most 48 columns; T=49 changes the route.
std::int32_t w8_vocabulary_group_width(const Tensor& x, const Weight& w,
                                       std::int32_t sequence_width, LinearPolicy policy) {
    constexpr std::int32_t kSameReductionTokens = 48;
    if (policy != LinearPolicy::A16Only || w.qtype != QType::W8G32_F16S ||
        !detail::is_w8_vocabulary_problem(w.n, w.k) || sequence_width < 2 || sequence_width > 8 ||
        x.ne[1] <= sequence_width) {
        return 0;
    }
    return std::min(x.ne[1], kSameReductionTokens / sequence_width * sequence_width);
}

// The Flash-Next FP8 proposal head [248320,2560] is a SmallT MMA launch at every T below the GEMM
// crossover, so packed drafts share weight passes of at most that many columns: each pass reads
// the head once. A request's columns may round differently from a solo-lane launch; drafts are
// proposals and verification is authoritative.
std::int32_t fp8_proposal_head_group_width(const Tensor& x, const Weight& w,
                                           std::int32_t sequence_width) {
    constexpr std::int32_t kPassTokens = detail::kFp8VocabularyFirstA16GemmT - 1;
    if (w.qtype != QType::FP8_E4M3FN_ROW_BF16S ||
        !detail::is_fp8_flash_next_vocabulary_problem(w.n, w.k) || sequence_width > kPassTokens) {
        return 0;
    }
    return std::min(x.ne[1], kPassTokens / sequence_width * sequence_width);
}

std::int32_t packed_sequence_group_width(const Tensor& x, const Weight& w,
                                         std::int32_t sequence_width, LinearPolicy policy) {
    if (const std::int32_t group = w8_vocabulary_group_width(x, w, sequence_width, policy);
        group > 0) {
        return group;
    }
    if (const std::int32_t group = fp8_proposal_head_group_width(x, w, sequence_width); group > 0) {
        return group;
    }
    if (w.qtype == QType::NVFP4 && sequence_width >= 2 &&
        detail::is_nvfp4_a16_mma_aggregate_problem(w.n, w.k, policy)) {
        if (detail::nvfp4_a16_k_split_problem(w.n, w.k) &&
            sequence_width <= detail::kNvfp4A16KSplitLastTokens) {
            return std::min(x.ne[1],
                            detail::kNvfp4A16KSplitLastTokens / sequence_width * sequence_width);
        }
        return x.ne[1];
    }
    if (w.qtype == QType::NVFP4 &&
        detail::is_nvfp4_dflash_w4a4_aggregate_problem(w.n, w.k, policy, sequence_width)) {
        return x.ne[1];
    }
    // The 27B DFlash conv projection [1280,5120] SmallT keeps one lane reduction for every pass
    // width.
    if (w.qtype == QType::NVFP4 && sequence_width >= 2 && sequence_width <= kDflash2MaxChainWidth &&
        x.ne[1] > sequence_width &&
        detail::is_nvfp4_dflash_conv_aggregate_problem(w.n, w.k, policy)) {
        constexpr std::int32_t kPassTokens = detail::kNvfp4DflashConvProjPassTokens;
        return std::min(x.ne[1], kPassTokens / sequence_width * sequence_width);
    }
    // The Q4 27B draft head reduces every column in the same order; one pass holds 48 columns.
    if (w.qtype == QType::Q4G64_F16S && policy == LinearPolicy::A16Only && sequence_width >= 2 &&
        x.ne[1] > sequence_width && detail::is_q4_27b_draft_head_problem(w.n, w.k)) {
        constexpr std::int32_t kSameReductionTokens = 48;
        return std::min(x.ne[1], kSameReductionTokens / sequence_width * sequence_width);
    }
    return sequence_width;
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q4G64_F16S:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5G64_F16S:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6G64_F16S:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::W8G32_F16S:
        detail::w8_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16S:
        detail::fp8_dispatch(x, w, out, policy, stream);
        return;
    case QType::GGML_Q5_K:
    case QType::BF16_CTRL:
    case QType::FP32_CTRL:
    case QType::I32_CTRL:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q4G64_F16S:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5G64_F16S:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6G64_F16S:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::W8G32_F16S:
        (void)detail::select_w8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_w8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::NVFP4:
        if (!detail::is_nvfp4_linear_problem(output_rows, input_rows) ||
            (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4)) {
            throw std::invalid_argument("linear workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16S:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::GGML_Q5_K:
    case QType::BF16_CTRL:
    case QType::FP32_CTRL:
    case QType::I32_CTRL:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

void linear(const I8G32Activation& x, const Weight& w, Tensor& out, cudaStream_t stream,
            I8G32WeightPrologue prologue) {
    const detail::S8A8Problem problem{w.qtype, w.n, w.k, 1};
    detail::validate_s8_a8_call(problem, w, x, out, "linear");
    detail::s8_a8_linear_launch(problem, w, x, out, stream, prologue);
}

void linear_packed_sequences(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                             WorkspaceArena& workspace, cudaStream_t stream,
                             std::int32_t sequence_width) {
    if (sequence_width <= 0) {
        throw std::invalid_argument("linear_packed_sequences: sequence_width must be positive");
    }
    if (x.ne[1] % sequence_width != 0) {
        throw std::invalid_argument(
            "linear_packed_sequences: T must be a multiple of sequence_width");
    }
    const std::int32_t group_width = packed_sequence_group_width(x, w, sequence_width, policy);
    for (std::int32_t offset = 0; offset < x.ne[1]; offset += group_width) {
        const std::int32_t active = std::min(group_width, x.ne[1] - offset);
        Tensor out_panel          = out.slice(1, offset, active);
        linear(x.slice(1, offset, active), w, out_panel, policy, workspace, stream);
    }
}

void linear_packed_sequences(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                             std::int32_t sequence_width) {
    if (sequence_width <= 0) {
        throw std::invalid_argument("linear_packed_sequences: sequence_width must be positive");
    }
    if (x.ne[1] % sequence_width != 0) {
        throw std::invalid_argument(
            "linear_packed_sequences: T must be a multiple of sequence_width");
    }
    const std::int32_t group_width =
        packed_sequence_group_width(x, w, sequence_width, LinearPolicy::A16Only);
    for (std::int32_t offset = 0; offset < x.ne[1]; offset += group_width) {
        const std::int32_t active = std::min(group_width, x.ne[1] - offset);
        Tensor out_panel          = out.slice(1, offset, active);
        linear(x.slice(1, offset, active), w, out_panel, stream);
    }
}

} // namespace ninfer::ops
