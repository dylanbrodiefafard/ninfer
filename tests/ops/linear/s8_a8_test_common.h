#pragma once

// Shared qualification driver of the I8G32 (A8) integer-code projections: `linear` over an
// I8G32Activation and `grouped_linear`.

#include "core/tensor.h"

#include <cstdint>
#include <span>

namespace ninfer::test::s8_a8 {

struct ProblemCase {
    const char* label;
    QType qtype; // GGML_Q5_K or W8G32_F16S
    std::int32_t n;
    std::int32_t k; // reduction length of one group
    std::int32_t groups;
    std::uint32_t seed;
};

// Runs the public Op (`linear` when groups == 1, else `grouped_linear`) at every T of `fp32_tokens`
// with FP32 output and every T of `bf16_tokens` with BF16 output, comparing sampled rows and
// columns against the FP64 oracle; with `graph_replay`, also checks that a captured T = 1 call
// replays to the eager bits. Columns sliced at a nonzero offset are checked at T = 1 and 73.
// Returns the failure count.
int run_problem(const ProblemCase& p, std::span<const std::int32_t> fp32_tokens,
                std::span<const std::int32_t> bf16_tokens, bool graph_replay);

// Checks strided I8G32 results of the grouped Q5_K projection against the FP64 oracle and
// the separate codec's bytes at each width. Returns the failure count.
int run_quantized_grouped(const ProblemCase& p, std::span<const std::int32_t> tokens);

// Runs the I8G32 `linear_pair` of two ungrouped problems of one format and K at every T of
// `tokens` (FP32 output, plus BF16 at T = 1 and the first T above the decode band), comparing
// sampled rows and columns of both outputs against the FP64 oracle and every output byte against
// the corresponding single `linear` call. Returns the failure count.
int run_pair(const ProblemCase& first, const ProblemCase& second,
             std::span<const std::int32_t> tokens);

// Qualifies the fused linear, clamped SwiGLU and activation codec at both projection routes.
int run_clamped_swiglu(const ProblemCase& gate, const ProblemCase& up,
                       std::span<const std::int32_t> tokens);

} // namespace ninfer::test::s8_a8
