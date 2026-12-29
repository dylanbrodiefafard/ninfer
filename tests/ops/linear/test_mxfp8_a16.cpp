// Qualification of the MXFP8 (FP8_E4M3FN_G32_UE8M0) Linear problems against the FP64 Linear
// oracle over the exactly decoded weight (quantized_weight.h).

#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

struct Problem {
    const char* name;
    std::int32_t n;
    std::int32_t k;
    Comparison comparison;
};

// The registered Mistral 5 Nano projections. K=768 takes the four-warp small-T group, K=1536 the
// eight-warp group, and every other K the sixteen-warp group in the T<=8 tier.
constexpr std::array kProblems{
    Problem{"latent down", 768, 3072, Comparison::Full},
    Problem{"latent up", 3072, 768, Comparison::Full},
    Problem{"shared up", 4096, 3072, Comparison::Full},
    Problem{"shared down", 3072, 4096, Comparison::Full},
    Problem{"dense up", 12288, 3072, Comparison::Sampled},
    Problem{"dense down", 3072, 12288, Comparison::Sampled},
    Problem{"GDP output", 3072, 1536, Comparison::Full},
    Problem{"MTP projection", 3072, 6144, Comparison::Full},
    Problem{"GDP q|k|v", 16896, 3072, Comparison::Sampled},
    Problem{"GDP z|a|b", 1632, 3072, Comparison::Full},
    Problem{"key|value", 512, 3072, Comparison::Full},
};

// Every small-T tile tier on both sides of its boundary, consecutive 48-column slices through
// T=96, the 32x64 GEMM through T=384 partial and full, and the 64x64 GEMM beyond, with each
// policy, both call forms and CUDA Graph replay.
constexpr Invocation kInvocations[]{
    Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA4},
    Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{97, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{128, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{384, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{385, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    Invocation{1000, CallForm::Policy, ops::LinearPolicy::A16Only},
};

// The vocabulary head at the widths of a round (one column, and up to 48 with drafts), every tile
// tier on both sides of its boundary, and the 64 columns of a score() call.
constexpr Problem kVocabulary{"vocabulary head", 262144, 3072, Comparison::Sampled};
constexpr Invocation kVocabularyInvocations[]{
    Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{2, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{8, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{9, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{16, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{17, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{24, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{25, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{32, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{33, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{48, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{64, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
};

// The A16 routes need no workspace; test_mxfp8_a8.cpp checks the AllowA8 capacities.
int workspace_cases() {
    int failures = 0;
    for (const Problem& problem : kProblems) {
        for (const ops::LinearPolicy policy :
             {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
            if (ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, problem.n,
                                                     problem.k, policy, 1, 4096) != 0) {
                std::cerr << "MXFP8 " << problem.name << " reported nonzero workspace\n";
                ++failures;
            }
        }
    }
    failures += test::expect_invalid_argument(
        [] {
            return ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, 2048, 4096,
                                                        ops::LinearPolicy::A16Only, 1, 1);
        },
        "MXFP8 accepted an unregistered problem");
    return failures;
}

int run_mxfp8_a16() {
    int failures       = workspace_cases();
    std::uint32_t seed = 901U;
    for (const Problem& problem : kProblems) {
        failures += run_shape(
            std::string("MXFP8_A16 ") + problem.name, ActivationCompute::A16, make_mxfp8_weight,
            {problem.n, problem.k, seed++, problem.comparison, true, kInvocations});
    }
    failures += run_shape(
        "MXFP8_A16 vocabulary head", ActivationCompute::A16, make_mxfp8_weight,
        {kVocabulary.n, kVocabulary.k, seed, kVocabulary.comparison, true, kVocabularyInvocations});
    return failures;
}

// One launch of each small-T K group (four, eight and sixteen warps), each small-T tile, a sliced
// pair and both GEMM schedules.
int run_sanitizer() {
    constexpr std::array invocations{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{40, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{60, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{130, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{400, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    int failures = 0;
    for (const auto& [n, k] :
         {std::array{3072, 768}, std::array{3072, 1536}, std::array{768, 3072}}) {
        failures += run_shape("MXFP8_A16 sanitizer", ActivationCompute::A16, make_mxfp8_weight,
                              {n, k, 911U, Comparison::Sampled, true, invocations});
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures =
            ninfer::test::sanitizer_scope(argc, argv) ? run_sanitizer() : run_mxfp8_a16();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " MXFP8 A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "MXFP8 A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
