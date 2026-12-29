#include "ops/linear/linear_test_common.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <utility>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

int run_nvfp4_a16() {
    // Every registered problem keeps the T=1 GEMV; the Text projections run no other generic A16
    // width.
    constexpr std::array decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // The DFlash MLP down runs A16 SmallT only at the k=1 proposal width.
    constexpr std::array down_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // The DFlash feature, QKV and attention-output projections run the A16 MMA at every T>=2.
    constexpr std::array mma_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{10, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{15, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{20, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{30, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{56, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // One width inside every DFlash feature-projection prefill tier
    // (nvfp4_dflash_feature_a16_tile).
    constexpr std::array feature_prefill_invocations{
        Invocation{60, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{100, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{200, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{450, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{600, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{1000, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // Conv projection passes: m blocks of a W=2..8 proposal width within one 32-column pass.
    constexpr std::array conv_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{10, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{15, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{20, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{30, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // The selector projection runs at T=k for a draft window k=1..7.
    constexpr std::array selector_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // MTP fc keeps every A16 SmallT width.
    constexpr std::array mtp_fc_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{10, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{15, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{20, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{30, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // The Flash-Next mixer output [2560,6144] runs the A16 MMA at every T>=2: both sides of each
    // narrow token-tile boundary (M16/M32/M48, then repeated M64 tiles) through prefill-chunk
    // widths; AllowA4 keeps A16. Its weight carries no input divisor, as the A16-only artifact
    // stores it.
    constexpr std::array flash_next_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{1000, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    // The Flash-Next DFlash2 drafter's feature, QKV, attention-output, MLP and conv projections run
    // the A16 MMA at every T>=2: both sides of each narrow token-tile boundary (M16/M32/M48, then
    // repeated M64 tiles) and, for the 15360-row gate/up, of every eight-token panel count; the
    // packed proposal reaches T=C*(K+1)<=96 and context prefill chunks are wider. AllowA4 keeps
    // A16.
    constexpr std::array drafter_mma_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{15, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{57, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{300, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    int failures = 0;

    struct TextProblem {
        std::int32_t n;
        std::int32_t k;
        std::uint32_t seed;
    };

    failures += run_shape("NVFP4_A16 Flash-Next", ActivationCompute::A16, make_nvfp4_a16_weight,
                          {2560, 6144, 745U, Comparison::Sampled, true, flash_next_invocations});

    for (const TextProblem problem :
         {TextProblem{14336, 5120, 701U}, TextProblem{16384, 5120, 703U},
          TextProblem{34816, 5120, 704U}, TextProblem{5120, 6144, 705U}}) {
        failures += run_shape(
            "NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
            {problem.n, problem.k, problem.seed, Comparison::Sampled, true, decode_invocations});
    }
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 17408, 707U, Comparison::Sampled, true, down_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 25600, 709U, Comparison::Sampled, true, mma_invocations});
    failures +=
        run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                  {5120, 25600, 710U, Comparison::Sampled, true, feature_prefill_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {6144, 5120, 711U, Comparison::Sampled, true, mma_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 4096, 713U, Comparison::Sampled, true, mma_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {1280, 5120, 719U, Comparison::Sampled, true, conv_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {256, 5120, 721U, Comparison::Sampled, true, selector_invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 10240, 723U, Comparison::Sampled, true, mtp_fc_invocations});
    for (const TextProblem problem : {TextProblem{2560, 12800, 751U}, TextProblem{6144, 2560, 753U},
                                      TextProblem{2560, 4096, 755U}, TextProblem{15360, 2560, 757U},
                                      TextProblem{2560, 7680, 759U}}) {
        failures +=
            run_shape("NVFP4_A16 Flash-Next drafter", ActivationCompute::A16, make_nvfp4_a16_weight,
                      {problem.n, problem.k, problem.seed, Comparison::Sampled, true,
                       drafter_mma_invocations});
    }
    failures +=
        run_shape("NVFP4_A16 Flash-Next drafter", ActivationCompute::A16, make_nvfp4_a16_weight,
                  {640, 2560, 761U, Comparison::Sampled, true, drafter_mma_invocations});
    failures +=
        run_shape("NVFP4_A16 Flash-Next drafter", ActivationCompute::A16, make_nvfp4_a16_weight,
                  {256, 2560, 763U, Comparison::Sampled, true, selector_invocations});
    // Packed drafter requests: one to twelve proposals of W=k+1 columns share the MMA reduction
    // (W>=2) or keep per-request GEMV panels (W=1).
    constexpr std::array<std::int32_t, 4> drafter_batches{2, 5, 6, 12};
    for (const std::int32_t width : {1, 2, 4, 8}) {
        for (const TextProblem problem :
             {TextProblem{6144, 2560, 765U}, TextProblem{2560, 4096, 767U},
              TextProblem{15360, 2560, 769U}, TextProblem{2560, 7680, 771U},
              TextProblem{2560, 12800, 773U}, TextProblem{640, 2560, 775U}}) {
            failures += run_packed_sequences_matches_panels(
                "NVFP4_A16 Flash-Next drafter packed", make_nvfp4_a16_weight, problem.n, problem.k,
                problem.seed, width, drafter_batches, ops::LinearPolicy::AllowA4);
        }
    }
    // The Qwen4 drafter's projections of the same roles: feature [2048,10240], QKV [2560,2048],
    // attention output [2048,2048], gate/up [12288,2048], down [2048,6144], conv [512,2048] and
    // selector [256,2048], single and packed.
    for (const TextProblem problem :
         {TextProblem{2048, 10240, 781U}, TextProblem{2560, 2048, 783U},
          TextProblem{2048, 2048, 785U}, TextProblem{12288, 2048, 787U},
          TextProblem{2048, 6144, 789U}, TextProblem{512, 2048, 791U}}) {
        failures +=
            run_shape("NVFP4_A16 Qwen4 drafter", ActivationCompute::A16, make_nvfp4_a16_weight,
                      {problem.n, problem.k, problem.seed, Comparison::Sampled, true,
                       drafter_mma_invocations});
    }
    failures += run_shape("NVFP4_A16 Qwen4 drafter", ActivationCompute::A16, make_nvfp4_a16_weight,
                          {256, 2048, 793U, Comparison::Sampled, true, selector_invocations});
    for (const std::int32_t width : {1, 2, 4, 8}) {
        for (const TextProblem problem :
             {TextProblem{2560, 2048, 795U}, TextProblem{2048, 2048, 797U},
              TextProblem{12288, 2048, 799U}, TextProblem{2048, 6144, 801U},
              TextProblem{2048, 10240, 803U}, TextProblem{512, 2048, 805U}}) {
            failures += run_packed_sequences_matches_panels(
                "NVFP4_A16 Qwen4 drafter packed", make_nvfp4_a16_weight, problem.n, problem.k,
                problem.seed, width, drafter_batches, ops::LinearPolicy::AllowA4);
        }
    }
    // The Mistral 5 Nano output head's copy reads one to twelve columns in a draft step and up to
    // 48 in a verification round: the GEMV at T=1 and the A16 MMA above it.
    constexpr std::array draft_head_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{7, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{12, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    failures +=
        run_shape("NVFP4_A16 Mistral 5 output head", ActivationCompute::A16, make_nvfp4_a16_weight,
                  {262144, 3072, 807U, Comparison::Sampled, true, draft_head_invocations});
    constexpr std::array<std::int32_t, 5> dflash_batches{2, 3, 4, 5, 6};
    // W=1 must remain GEMV panels; widths 2..6 share the same MMA reduction.
    for (const std::int32_t width : {1, 2, 3, 4, 5, 6}) {
        failures +=
            run_packed_sequences_matches_panels("NVFP4_A16 DFlash QKV packed", make_nvfp4_weight,
                                                6144, 5120, 727U, width, dflash_batches);
        failures += run_packed_sequences_matches_panels("NVFP4_A16 DFlash attention-output packed",
                                                        make_nvfp4_weight, 5120, 4096, 729U, width,
                                                        dflash_batches);
        failures += run_packed_sequences_matches_panels("NVFP4_A16 DFlash feature packed",
                                                        make_nvfp4_weight, 5120, 25600, 739U, width,
                                                        dflash_batches, ops::LinearPolicy::AllowA4);
    }
    for (const std::int32_t width : {2, 3, 4, 5, 6, 7, 8}) {
        failures +=
            run_packed_sequences_matches_panels("NVFP4_A16 DFlash conv packed", make_nvfp4_weight,
                                                1280, 5120, 731U, width, dflash_batches);
    }
    return failures;
}

int run_sanitizer() {
    // Exercise both K-split token tiles, including masked columns, at the real drafter widths.
    constexpr std::array invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{15, CallForm::Policy, ops::LinearPolicy::A16Only},
    };
    int failures = 0;
    for (const auto& [n, k] : {std::pair{2560, 12800}, std::pair{6144, 2560}, std::pair{2560, 4096},
                               std::pair{2560, 7680}, std::pair{640, 2560}}) {
        failures +=
            run_shape("NVFP4_A16 Flash-Next sanitizer", ActivationCompute::A16,
                      make_nvfp4_a16_weight, {n, k, 751U, Comparison::Sampled, true, invocations});
    }
    for (const auto& [n, k] : {std::pair{2048, 10240}, std::pair{2560, 2048}, std::pair{2048, 2048},
                               std::pair{2048, 6144}, std::pair{512, 2048}}) {
        failures +=
            run_shape("NVFP4_A16 Qwen4 sanitizer", ActivationCompute::A16, make_nvfp4_a16_weight,
                      {n, k, 781U, Comparison::Sampled, true, invocations});
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (!ninfer::test::linear::cuda_available()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    try {
        const int failures =
            ninfer::test::sanitizer_scope(argc, argv) ? run_sanitizer() : run_nvfp4_a16();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
