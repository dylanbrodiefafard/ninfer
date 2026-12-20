// Qualification of the MXFP8 (FP8_E4M3FN_G32_UE8M0) Linear A8 route: AllowA8 from T=192 on every
// registered problem whose N is a multiple of 128, against the canonical FP64 Linear oracle with
// the A8 criterion and, as codec attribution, against the oracle over the exact MXFP8 activation
// codec with the A16 criterion (linear_test_common.h).

#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

struct Problem {
    const char* name;
    std::int32_t n;
    std::int32_t k;
    Comparison comparison;
};

// The registered problems with an A8 route (every one but the 1632-row GDP z|a|b).
constexpr std::array kA8Problems{
    Problem{"latent down", 768, 3072, Comparison::Full},
    Problem{"latent up", 3072, 768, Comparison::Full},
    Problem{"shared up", 4096, 3072, Comparison::Sampled},
    Problem{"shared down", 3072, 4096, Comparison::Sampled},
    Problem{"dense up", 12288, 3072, Comparison::Sampled},
    Problem{"dense down", 3072, 12288, Comparison::Sampled},
    Problem{"GDP output", 3072, 1536, Comparison::Full},
    Problem{"MTP projection", 3072, 6144, Comparison::Sampled},
    Problem{"GDP q|k|v", 16896, 3072, Comparison::Sampled},
    Problem{"key|value", 512, 3072, Comparison::Full},
};

// The first A8 width (a partial 128-token tile), a whole number of tiles, a partial tile past
// several, and the prefill sub-chunk, with CUDA Graph replay once.
constexpr Invocation kA8Invocations[]{
    Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    Invocation{1000, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{4096, CallForm::Policy, ops::LinearPolicy::AllowA8},
};

// AllowA8 keeps A16 below T=192 and on the GDP z|a|b at every width (test_mxfp8_a16.cpp covers
// AllowA8 at narrower widths on every problem).
constexpr Invocation kA16Invocations[]{
    Invocation{191, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{1000, CallForm::Policy, ops::LinearPolicy::AllowA8},
};

int workspace_cases() {
    int failures = 0;
    for (const Problem& problem : kA8Problems) {
        const auto capacity = [&](ops::LinearPolicy policy, std::int32_t max_tokens) {
            return ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, problem.n,
                                                        problem.k, policy, 1, max_tokens);
        };
        const std::size_t a8_floor = static_cast<std::size_t>(4096) * problem.k / 32 * 33;
        if (capacity(ops::LinearPolicy::A16Only, 4096) != 0 ||
            capacity(ops::LinearPolicy::AllowA4, 4096) != 0 ||
            capacity(ops::LinearPolicy::AllowA8, 191) != 0 ||
            capacity(ops::LinearPolicy::AllowA8, 4096) < a8_floor) {
            std::cerr << "MXFP8 " << problem.name << ": wrong workspace capacity\n";
            ++failures;
        }
    }
    if (ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, 1632, 3072,
                                             ops::LinearPolicy::AllowA8, 1, 4096) != 0) {
        std::cerr << "MXFP8 GDP z|a|b reported A8 workspace\n";
        ++failures;
    }
    return failures;
}

int run_mxfp8_a8() {
    int failures       = workspace_cases();
    std::uint32_t seed = 931U;
    for (const Problem& problem : kA8Problems) {
        for (const ActivationCompute compute :
             {ActivationCompute::A8, ActivationCompute::Mxfp8A8Codec}) {
            const char* path = compute == ActivationCompute::A8 ? "MXFP8_A8 " : "MXFP8_A8 codec ";
            failures +=
                run_shape(std::string(path) + problem.name, compute, make_mxfp8_weight,
                          {problem.n, problem.k, seed, problem.comparison, true, kA8Invocations});
        }
        failures += run_shape(std::string("MXFP8 AllowA8 A16 ") + problem.name,
                              ActivationCompute::A16, make_mxfp8_weight,
                              {problem.n, problem.k, seed, Comparison::Sampled, false,
                               std::span(kA16Invocations).first(1)});
        ++seed;
    }
    failures += run_shape("MXFP8 AllowA8 A16 GDP z|a|b", ActivationCompute::A16, make_mxfp8_weight,
                          {1632, 3072, seed, Comparison::Sampled, false, kA16Invocations});
    return failures;
}

// One partial and one whole token tile of each K tile count class (K 768, 1536 and 3072).
int run_sanitizer() {
    constexpr std::array invocations{
        Invocation{200, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    int failures = 0;
    for (const auto& [n, k] :
         {std::array{3072, 768}, std::array{3072, 1536}, std::array{768, 3072}}) {
        failures +=
            run_shape("MXFP8_A8 sanitizer", ActivationCompute::Mxfp8A8Codec, make_mxfp8_weight,
                      {n, k, 941U, Comparison::Sampled, true, invocations});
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
            ninfer::test::sanitizer_scope(argc, argv) ? run_sanitizer() : run_mxfp8_a8();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " MXFP8 A8 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "MXFP8 A8 Linear: " << error.what() << '\n';
        return 1;
    }
}
