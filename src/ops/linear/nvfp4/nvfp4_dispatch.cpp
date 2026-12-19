#include "ops/linear/nvfp4/nvfp4_dispatch.h"

#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_w4a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_w4a8_plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

enum class Nvfp4LinearRoute : std::uint8_t {
    A16,
    W4A4,
};

// The DFlash qkv, attention-output and feature projections, the Flash-Next and Qwen4 drafters'
// feature, qkv, attention-output, MLP and conv projections, and the Flash-Next mixer output run
// BF16 activations on tensor cores for T>=2; T=1 keeps the GEMV decode kernel. The [640,2560] conv
// projection takes the MMA because it ties SmallT at T<=4 and is 2x faster from T=16 on the RTX
// 5090 (cold L2: T=16 8.2 us against 18.4 us); the Qwen4 [512,2048] conv projection follows it.
// The Mistral 5 draft head streams 384 MiB of codes, so it takes the MMA, which reads them once
// for every column, from T=2.
bool a16_uses_mma(Nvfp4Problem problem, std::int32_t tokens) {
    if (tokens < 2) { return false; }
    switch (problem) {
    case Nvfp4Problem::DflashFeature:
    case Nvfp4Problem::DflashQkv:
    case Nvfp4Problem::DflashAttnOut:
    case Nvfp4Problem::FlashNextMixerOut:
    case Nvfp4Problem::FlashNextDflashFeature:
    case Nvfp4Problem::FlashNextDflashQkv:
    case Nvfp4Problem::FlashNextDflashAttnOut:
    case Nvfp4Problem::FlashNextDflashGateUp:
    case Nvfp4Problem::FlashNextDflashDown:
    case Nvfp4Problem::FlashNextDflashConvProj:
    case Nvfp4Problem::Qwen4DflashFeature:
    case Nvfp4Problem::Qwen4DflashQkv:
    case Nvfp4Problem::Qwen4DflashAttnOut:
    case Nvfp4Problem::Qwen4DflashGateUp:
    case Nvfp4Problem::Qwen4DflashDown:
    case Nvfp4Problem::Qwen4DflashConvProj:
    case Nvfp4Problem::Mistral5DraftHead:
        return true;
    case Nvfp4Problem::AttnInput:
    case Nvfp4Problem::GdnInput:
    case Nvfp4Problem::MlpGateUp:
    case Nvfp4Problem::Residual6144:
    case Nvfp4Problem::Residual17408:
    case Nvfp4Problem::DflashConvProj:
    case Nvfp4Problem::DflashSelector:
    case Nvfp4Problem::MtpFc:
    case Nvfp4Problem::FlashNextDflashSelector:
    case Nvfp4Problem::Qwen4DflashSelector:
        return false;
    }
    return false;
}

// Width from which AllowA4 selects W4A4 for problem; the DFlash2-only problems, the Flash-Next
// problems and the Qwen4 drafter problems never do.
std::int32_t first_w4a4_tokens(Nvfp4Problem problem) {
    switch (problem) {
    case Nvfp4Problem::AttnInput:
        return kNvfp4FirstW4a4AttnInput;
    case Nvfp4Problem::GdnInput:
        return kNvfp4FirstW4a4GdnInput;
    case Nvfp4Problem::MlpGateUp:
        return kNvfp4FirstW4a4MlpGateUp;
    case Nvfp4Problem::Residual6144:
        return kNvfp4FirstW4a4Residual6144;
    case Nvfp4Problem::Residual17408:
        return kNvfp4FirstW4a4Residual17408;
    case Nvfp4Problem::MtpFc:
        return kNvfp4FirstW4a4MtpFc;
    case Nvfp4Problem::DflashFeature:
    case Nvfp4Problem::DflashQkv:
    case Nvfp4Problem::DflashAttnOut:
    case Nvfp4Problem::DflashConvProj:
    case Nvfp4Problem::DflashSelector:
    case Nvfp4Problem::FlashNextMixerOut:
    case Nvfp4Problem::FlashNextDflashFeature:
    case Nvfp4Problem::FlashNextDflashQkv:
    case Nvfp4Problem::FlashNextDflashAttnOut:
    case Nvfp4Problem::FlashNextDflashGateUp:
    case Nvfp4Problem::FlashNextDflashDown:
    case Nvfp4Problem::FlashNextDflashConvProj:
    case Nvfp4Problem::FlashNextDflashSelector:
    case Nvfp4Problem::Qwen4DflashFeature:
    case Nvfp4Problem::Qwen4DflashQkv:
    case Nvfp4Problem::Qwen4DflashAttnOut:
    case Nvfp4Problem::Qwen4DflashGateUp:
    case Nvfp4Problem::Qwen4DflashDown:
    case Nvfp4Problem::Qwen4DflashConvProj:
    case Nvfp4Problem::Qwen4DflashSelector:
    case Nvfp4Problem::Mistral5DraftHead:
        return std::numeric_limits<std::int32_t>::max();
    }
    throw std::logic_error("unreachable NVFP4 linear problem");
}

// Whether the A16 route has a kernel for every launch it splits tokens into: the T=1 GEMV, the
// A16 MMA, or kNvfp4LastSmallT-column SmallT chunks plus one remainder.
bool a16_tokens_registered(Nvfp4Problem problem, std::int32_t tokens) {
    if (tokens == 1 || a16_uses_mma(problem, tokens)) { return true; }
    const std::int32_t full_chunks = tokens / kNvfp4LastSmallT;
    const std::int32_t remainder   = tokens % kNvfp4LastSmallT;
    return (full_chunks == 0 || nvfp4_linear_small_t_admitted(problem, kNvfp4LastSmallT)) &&
           (remainder <= 1 || nvfp4_linear_small_t_admitted(problem, remainder));
}

Nvfp4LinearRoute resolve_route(std::int32_t output_rows, std::int32_t input_rows,
                               LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0 || !is_nvfp4_linear_problem(output_rows, input_rows)) {
        throw std::invalid_argument("nvfp4 linear: unsupported shape");
    }
    if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4) {
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    }
    const Nvfp4Problem problem = resolve_nvfp4_problem(output_rows, input_rows);
    if (policy == LinearPolicy::AllowA4 && tokens >= first_w4a4_tokens(problem)) {
        if (!nvfp4_linear_w4a4_admitted(problem, tokens)) {
            throw std::invalid_argument("nvfp4 linear: W4A4 is not registered for this problem/T");
        }
        return Nvfp4LinearRoute::W4A4;
    }
    if (!a16_tokens_registered(problem, tokens)) {
        throw std::invalid_argument("nvfp4 linear: A16 is not registered for this problem/T");
    }
    return Nvfp4LinearRoute::A16;
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (a16_uses_mma(resolve_nvfp4_problem(weight.n, weight.k), x.ne[1])) {
        launch_nvfp4_a16_mma(x, weight, out, stream);
        return;
    }
    constexpr std::int32_t kChunk = kNvfp4LastSmallT;
    for (std::int32_t token_begin = 0; token_begin < x.ne[1]; token_begin += kChunk) {
        const std::int32_t active = std::min(kChunk, x.ne[1] - token_begin);
        auto* input  = static_cast<std::uint8_t*>(x.data) +
                       static_cast<std::int64_t>(token_begin) * weight.k * sizeof(std::uint16_t);
        auto* output = static_cast<std::uint8_t*>(out.data) +
                       static_cast<std::int64_t>(token_begin) * weight.n * sizeof(std::uint16_t);
        Tensor input_chunk(input, DType::BF16, {weight.k, active});
        Tensor output_chunk(output, DType::BF16, {weight.n, active});
        if (active == 1) {
            launch_nvfp4_decode(input_chunk, weight, output_chunk, stream);
        } else {
            launch_nvfp4_small_t(input_chunk, weight, output_chunk, stream);
        }
    }
}

} // namespace

bool is_nvfp4_a16_mma_aggregate_problem(std::int32_t output_rows, std::int32_t input_rows,
                                        LinearPolicy policy) {
    if (!is_nvfp4_linear_problem(output_rows, input_rows) ||
        (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4)) {
        return false;
    }
    return a16_uses_mma(resolve_nvfp4_problem(output_rows, input_rows), 2);
}

bool is_nvfp4_dflash_w4a4_aggregate_problem(std::int32_t output_rows, std::int32_t input_rows,
                                            LinearPolicy policy, std::int32_t sequence_width) {
    if (policy != LinearPolicy::AllowA4 || sequence_width <= 0 ||
        !is_nvfp4_linear_problem(output_rows, input_rows)) {
        return false;
    }
    const Nvfp4Problem problem = resolve_nvfp4_problem(output_rows, input_rows);
    return (problem == Nvfp4Problem::MlpGateUp || problem == Nvfp4Problem::Residual17408) &&
           sequence_width >= first_w4a4_tokens(problem);
}

bool is_nvfp4_dflash_conv_aggregate_problem(std::int32_t output_rows, std::int32_t input_rows,
                                            LinearPolicy policy) {
    return policy == LinearPolicy::A16Only && is_nvfp4_linear_problem(output_rows, input_rows) &&
           resolve_nvfp4_problem(output_rows, input_rows) == Nvfp4Problem::DflashConvProj;
}

std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    }
    (void)resolve_route(output_rows, input_rows, policy, min_tokens);
    return resolve_route(output_rows, input_rows, policy, max_tokens) == Nvfp4LinearRoute::W4A4
               ? nvfp4_w4a4_workspace_capacity_bytes(max_tokens, input_rows)
               : 0;
}

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    validate_nvfp4_weight(weight, "nvfp4 linear");
    if (!is_nvfp4_linear_problem(weight.n, weight.k) || x.ne[1] <= 0) {
        throw std::invalid_argument("nvfp4 linear: unsupported shape");
    }

    if (resolve_route(weight.n, weight.k, policy, x.ne[1]) == Nvfp4LinearRoute::A16) {
        launch_a16(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("nvfp4 W4A4 linear requires caller workspace");
    }
    auto scope                       = workspace->scope();
    const Nvfp4W4a4Workspace scratch = allocate_nvfp4_w4a4_workspace(*workspace, x.ne[1], weight.k);
    launch_nvfp4_w4a4(x, weight, out, scratch, stream);
}

void launch_nvfp4_mtp_fc_splitk(const Tensor& embedding, const Tensor& hidden, const Weight& weight,
                                Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kChunk = kNvfp4LastSmallT;
    const std::int32_t tokens     = embedding.ne[1];
    const std::int32_t half_k     = weight.k / 2;
    for (std::int32_t token_begin = 0; token_begin < tokens; token_begin += kChunk) {
        const std::int32_t active = std::min(kChunk, tokens - token_begin);
        auto* emb    = static_cast<std::uint8_t*>(embedding.data) +
                       static_cast<std::int64_t>(token_begin) * half_k * sizeof(std::uint16_t);
        auto* hid    = static_cast<std::uint8_t*>(hidden.data) +
                       static_cast<std::int64_t>(token_begin) * half_k * sizeof(std::uint16_t);
        auto* output = static_cast<std::uint8_t*>(out.data) +
                       static_cast<std::int64_t>(token_begin) * weight.n * sizeof(std::uint16_t);
        Tensor embedding_chunk(emb, DType::BF16, {half_k, active});
        Tensor hidden_chunk(hid, DType::BF16, {half_k, active});
        Tensor output_chunk(output, DType::BF16, {weight.n, active});
        if (active == 1) {
            launch_nvfp4_decode_splitk(embedding_chunk, hidden_chunk, weight, output_chunk, stream);
        } else {
            launch_nvfp4_small_t_splitk(embedding_chunk, hidden_chunk, weight, output_chunk,
                                        stream);
        }
    }
}

} // namespace ninfer::ops::detail
