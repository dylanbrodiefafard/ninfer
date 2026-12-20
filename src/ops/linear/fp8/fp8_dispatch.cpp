#include "ops/linear/fp8/fp8_dispatch.h"

#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_launch.h"
#include "ops/linear/fp8/mxfp8_a8_plan.h"
#include "ops/linear/fp8/mxfp8_config.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// Every policy is admitted; none enables a lower-precision route.
void validate_fp8_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("fp8 linear: unsupported policy");
}

// Generic FP8 Linear serves the vocabulary heads and the Flash-Next and Qwen4 GDN/attention
// outputs, which retain BF16 activation compute under every policy; the other Text projections run
// through their fused Ops.
Fp8Problem require_linear_problem(std::int32_t output_rows, std::int32_t input_rows,
                                  std::int32_t tokens) {
    if (tokens <= 0 || !is_fp8_linear_problem(output_rows, input_rows)) {
        throw std::invalid_argument("fp8 linear: unsupported shape");
    }
    const Fp8Problem problem = resolve_fp8_problem(output_rows, input_rows);
    switch (problem) {
    case Fp8Problem::Vocabulary5120:
    case Fp8Problem::Vocabulary2560:
    case Fp8Problem::Vocabulary2048:
    case Fp8Problem::FlashNextMixerOut:
    case Fp8Problem::Qwen4MixerOut:
        return problem;
    case Fp8Problem::AttnInput:
    case Fp8Problem::GdnInput:
    case Fp8Problem::MlpGateUp:
    case Fp8Problem::Residual6144:
    case Fp8Problem::Residual17408:
    case Fp8Problem::FlashNextGdnInput:
        break;
    }
    throw std::invalid_argument("fp8 linear: the problem is registered only for its fused Op");
}

void launch_vocabulary(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] >= kFp8VocabularyFirstA16GemmT) {
        launch_fp8_vocabulary_a16_gemm(x, weight, out, stream);
        return;
    }
    // Every width below the GEMM crossover is one SmallT MMA launch.
    static_assert(kFp8VocabularyLastA16SmallTMmaT >= kFp8VocabularyFirstA16GemmT - 1);
    launch_fp8_vocabulary_a16_small_t(x, weight, out, stream);
}

// AllowA8 takes the A8 route at T >= kMxfp8A8MinTokens on every problem that has one; the other
// policies and widths keep A16.
bool mxfp8_takes_a8(std::int32_t output_rows, std::int32_t input_rows, LinearPolicy policy,
                    std::int32_t tokens) noexcept {
    return policy == LinearPolicy::AllowA8 && tokens >= kMxfp8A8MinTokens &&
           mxfp8_a8_problem(output_rows, input_rows);
}

} // namespace

bool is_fp8_proposal_head_problem(std::int32_t output_rows, std::int32_t input_rows) noexcept {
    return (output_rows == Fp8Vocabulary2560Geometry::kOutputRows &&
            input_rows == Fp8Vocabulary2560Geometry::kInputRows) ||
           (output_rows == Fp8Vocabulary2048Geometry::kOutputRows &&
            input_rows == Fp8Vocabulary2048Geometry::kInputRows);
}

std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                LinearPolicy policy, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 linear workspace: invalid token interval");
    }
    validate_fp8_policy(policy);
    (void)require_linear_problem(output_rows, input_rows, max_tokens);
    return 0;
}

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  cudaStream_t stream) {
    validate_fp8_weight(weight, "fp8 linear");
    validate_fp8_policy(policy);
    switch (require_linear_problem(weight.n, weight.k, x.ne[1])) {
    case Fp8Problem::FlashNextMixerOut:
    case Fp8Problem::Qwen4MixerOut:
        launch_fp8_mixer_out(x, weight, out, stream);
        return;
    case Fp8Problem::Vocabulary5120:
    case Fp8Problem::Vocabulary2560:
    case Fp8Problem::Vocabulary2048:
        launch_vocabulary(x, weight, out, stream);
        return;
    case Fp8Problem::AttnInput:
    case Fp8Problem::GdnInput:
    case Fp8Problem::MlpGateUp:
    case Fp8Problem::Residual6144:
    case Fp8Problem::Residual17408:
    case Fp8Problem::FlashNextGdnInput:
        break;
    }
    throw std::logic_error("fp8 linear: an admitted problem has no route");
}

std::size_t mxfp8_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("mxfp8 linear workspace: invalid token interval");
    }
    validate_fp8_policy(policy);
    if (!is_mxfp8_linear_problem(output_rows, input_rows)) {
        throw std::invalid_argument("mxfp8 linear: unsupported shape");
    }
    return mxfp8_takes_a8(output_rows, input_rows, policy, max_tokens)
               ? mxfp8_a8_workspace_capacity_bytes(max_tokens, input_rows)
               : 0;
}

void mxfp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    validate_mxfp8_weight(weight, "mxfp8 linear");
    validate_fp8_policy(policy);
    if (x.ne[1] <= 0 || !is_mxfp8_linear_problem(weight.n, weight.k)) {
        throw std::invalid_argument("mxfp8 linear: unsupported shape");
    }
    if (!mxfp8_takes_a8(weight.n, weight.k, policy, x.ne[1])) {
        launch_mxfp8_linear(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("mxfp8 A8 linear requires caller workspace");
    }
    const auto scope = workspace->scope();
    launch_mxfp8_a8_linear(x, weight, out,
                           allocate_mxfp8_a8_workspace(*workspace, x.ne[1], weight.k), stream);
}

} // namespace ninfer::ops::detail
