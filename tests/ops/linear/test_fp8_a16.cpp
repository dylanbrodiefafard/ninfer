#include "ops/input_projection_test_common.h"
#include "ops/linear/linear_test_common.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

// Distinct rows make a misrouted output-row range visible to the oracle.
test::quantized_weight::PackedWeight make_distinct_fp8_weight(std::int32_t n, std::int32_t k,
                                                              std::uint32_t seed) {
    return test::input_projection::with_distinct_fp8_rows(make_fp8_weight(n, k, seed));
}

// Generic FP8 Linear registers the vocabulary heads and the Flash-Next and Qwen4 GDN/attention
// outputs, which keep A16 under every policy.

// The Qwen4 [248320,2048] head: every T of the T<=8 tier (whose sixteen-warp 1024-column K group
// is the K=5120 tier's, two groups at K=2048), one width in every wider small-T tile tier, the
// first GEMM width, each GEMM schedule partial and full, and 128-token prefixes with tails.
std::vector<Invocation> qwen4_vocabulary_invocations() {
    std::vector<Invocation> invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{42, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{97, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{161, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    };
    for (int t = 3; t <= 8; ++t) {
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    }
    return invocations;
}

// The Qwen4 GDN/attention output [2048,4096], compared in full over the routes of the Flash-Next
// output: the T=1 GEMV, every SIMT width T=2..8, the 16-, 24-, 32-, and 48-column small-T MMA
// tiles, consecutive 48-token small-T slices through T=144 (remainders on the GEMV, a SIMT width
// and each MMA tile), the 32x64 GEMM through T=384, and the 64x64 GEMM beyond, each on both sides
// of its boundary.
constexpr Invocation kQwen4MixerOutInvocations[]{
    Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
    Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
    Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{3, CallForm::Policy, ops::LinearPolicy::AllowA8},
    Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{6, CallForm::Policy, ops::LinearPolicy::AllowA4},
    Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA4},
    Invocation{12, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{33, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{53, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{144, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{145, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{300, CallForm::Policy, ops::LinearPolicy::AllowA4},
    Invocation{384, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{385, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{1000, CallForm::Policy, ops::LinearPolicy::A16Only},
    Invocation{4096, CallForm::Policy, ops::LinearPolicy::A16Only},
};

int run_fp8_a16() {
    std::vector<Invocation> vocabulary_invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{42, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{97, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{160, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{161, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA4},
    };
    for (int t = 1; t <= 41; ++t)
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    for (int t : {7, 25, 41, 65, 128})
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    int failures =
        run_shape("FP8_A16", ActivationCompute::A16, make_fp8_weight,
                  {248320, 5120, 823U, Comparison::Sampled, true, vocabulary_invocations});
    // The [248320,2560] head: one width in every small-T tile tier (8 to 48 columns), the first
    // GEMM width, each GEMM schedule partial and full, and 128-token prefixes with tails.
    const std::vector<Invocation> vocabulary_2560_invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{42, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{56, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        // Flash-Next proposal head: T = lanes * K for K=1..3 and up to twelve lanes.
        Invocation{3, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{6, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{12, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{36, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    failures +=
        run_shape("FP8_A16 K=2560", ActivationCompute::A16, make_fp8_weight,
                  {248320, 2560, 827U, Comparison::Sampled, true, vocabulary_2560_invocations});
    // Flash-Next proposal head: packed drafts of W=1..3 columns over up to twelve lanes (T<=36,
    // one SmallT launch) equal that launch exactly.
    constexpr std::array kProposalBatches{1, 2, 5, 8, 12};
    for (const std::int32_t width : {1, 2, 3}) {
        failures += run_packed_sequences_matches_single_launch(
            "FP8_A16 proposal head packed", make_fp8_weight, 248320, 2560,
            831U + static_cast<std::uint32_t>(width), width, kProposalBatches);
    }
    const std::vector<Invocation> vocabulary_2048_invocations = qwen4_vocabulary_invocations();
    failures +=
        run_shape("FP8_A16 K=2048", ActivationCompute::A16, make_fp8_weight,
                  {248320, 2048, 835U, Comparison::Sampled, true, vocabulary_2048_invocations});
    // Qwen4 proposal head: packed drafts of W=1..3 columns over up to twelve lanes.
    for (const std::int32_t width : {1, 2, 3}) {
        failures += run_packed_sequences_matches_single_launch(
            "FP8_A16 Qwen4 proposal head packed", make_fp8_weight, 248320, 2048,
            837U + static_cast<std::uint32_t>(width), width, kProposalBatches);
    }
    // The Flash-Next GDN/attention output [2560,6144], compared in full: the T=1 GEMV, every SIMT
    // width T=2..8, the 16-, 24-, 32-, and 48-column small-T MMA tiles, consecutive 48-token
    // small-T slices through T=96, the 32x64 GEMM through T=384, and the 64x64 GEMM beyond, each on
    // both sides of its boundary.
    const std::vector<Invocation> mixer_out_invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{6, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{12, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{36, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{56, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{97, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{1000, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    failures += run_shape("FP8_A16 Flash-Next mixer output", ActivationCompute::A16,
                          make_distinct_fp8_weight,
                          {2560, 6144, 829U, Comparison::Full, true, mixer_out_invocations});
    failures +=
        run_shape("FP8_A16 Qwen4 mixer output", ActivationCompute::A16, make_distinct_fp8_weight,
                  {2048, 4096, 841U, Comparison::Full, true, kQwen4MixerOutInvocations});
    constexpr std::array vocabulary_policies{
        ops::LinearPolicy::A16Only,
        ops::LinearPolicy::AllowA8,
        ops::LinearPolicy::AllowA4,
    };
    for (const ops::LinearPolicy policy : vocabulary_policies) {
        for (const std::int32_t hidden : {5120, 2560, 2048}) {
            try {
                const std::size_t capacity = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16S, 248320, hidden, policy, 1, 2048);
                if (capacity != 0) {
                    std::cerr << "FP8 vocabulary A16 route reported nonzero workspace\n";
                    ++failures;
                }
            } catch (const std::exception& error) {
                std::cerr << "FP8 vocabulary policy was rejected: " << error.what() << '\n';
                ++failures;
            }
        }
        for (const auto& [rows, hidden] : {std::array{2560, 6144}, std::array{2048, 4096}}) {
            try {
                if (ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16S, rows, hidden,
                                                         policy, 1, 4096) != 0) {
                    std::cerr << "FP8 mixer output [" << rows << ',' << hidden
                              << "] reported nonzero workspace\n";
                    ++failures;
                }
            } catch (const std::exception& error) {
                std::cerr << "FP8 mixer output [" << rows << ',' << hidden
                          << "] policy was rejected: " << error.what() << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

int run_sanitizer() {
    constexpr std::array invocations{
        Invocation{9, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{36, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    int failures = run_shape("FP8_A16 mixer output sanitizer", ActivationCompute::A16,
                             make_distinct_fp8_weight,
                             {2560, 6144, 829U, Comparison::Sampled, true, invocations});
    // The Qwen4 output takes every listed tile at N=2048 and K=4096, plus its GEMV, a SIMT width,
    // sliced small-T launches and a GEMM; the Qwen4 head adds the sixteen-warp T<=8 tier at K=2048
    // (two K groups).
    constexpr std::array qwen4_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{36, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{145, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    failures += run_shape("FP8_A16 Qwen4 mixer output sanitizer", ActivationCompute::A16,
                          make_distinct_fp8_weight,
                          {2048, 4096, 841U, Comparison::Sampled, true, qwen4_invocations});
    constexpr std::array qwen4_head_invocations{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    failures += run_shape("FP8_A16 K=2048 head sanitizer", ActivationCompute::A16, make_fp8_weight,
                          {248320, 2048, 835U, Comparison::Sampled, true, qwen4_head_invocations});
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
            ninfer::test::sanitizer_scope(argc, argv) ? run_sanitizer() : run_fp8_a16();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " FP8 A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FP8 A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
