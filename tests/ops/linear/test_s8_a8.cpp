// linear over an I8G32 activation: the DeepSeek-V4.1-Flash GGML_Q5_K and W8G32_F16S problems (the
// target's and the DSpark drafter's) at
// the P2 token widths (plans/deepseek-v4.1-flash.md §6.2) and the decode-band/tiled route
// boundaries, against the FP64 oracle of tests/ops/linear/s8_a8_test_common.cpp.

#include "ops/linear/s8_a8_test_common.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>

namespace {

using ninfer::QType;
using ninfer::test::s8_a8::ProblemCase;

constexpr std::array kProblems{
    ProblemCase{"Q5_K attn_q_b [32768,1280]", QType::GGML_Q5_K, 32768, 1280, 1, 101U},
    ProblemCase{"Q5_K attn_output_b [5120,8192]", QType::GGML_Q5_K, 5120, 8192, 1, 102U},
    ProblemCase{"Q5_K shexp_gate_up [2304,5120]", QType::GGML_Q5_K, 2304, 5120, 1, 103U},
    ProblemCase{"Q5_K shexp_down [5120,2304]", QType::GGML_Q5_K, 5120, 2304, 1, 104U},
    ProblemCase{"Q5_K engram_kv [25600,6144]", QType::GGML_Q5_K, 25600, 6144, 1, 105U},
    ProblemCase{"Q5_K output [129280,5120]", QType::GGML_Q5_K, 129280, 5120, 1, 106U},
    ProblemCase{"W8 attn_q_a [1280,5120]", QType::W8G32_F16S, 1280, 5120, 1, 107U},
    ProblemCase{"W8 attn_kv [512,5120]", QType::W8G32_F16S, 512, 5120, 1, 108U},
    ProblemCase{"W8 dspark attn_q_b [32768,1280]", QType::W8G32_F16S, 32768, 1280, 1, 109U},
    ProblemCase{"W8 dspark attn_output_b [5120,8192]", QType::W8G32_F16S, 5120, 8192, 1, 110U},
    ProblemCase{"W8 dspark shexp_gate_up [2304,5120]", QType::W8G32_F16S, 2304, 5120, 1, 111U},
    ProblemCase{"W8 dspark shexp_down [5120,2304]", QType::W8G32_F16S, 5120, 2304, 1, 112U},
    ProblemCase{"W8 dspark main_proj [5120,15360]", QType::W8G32_F16S, 5120, 15360, 1, 113U},
};

// The P2 widths plus the route boundaries: the decode band ends at T = 16 or 24 by problem (its
// token tile changes at 9, and at 17 for the three-tile problems; 20 is the widest decode round),
// the staged route's token tile grows to 72 columns and then repeats (73, 137).
constexpr std::array<std::int32_t, 21> kFp32Tokens{1,  2,  3,  4,  6,  8,  9,  12, 16,  17,  18,
                                                   20, 24, 25, 36, 48, 64, 72, 73, 137, 4096};
constexpr std::array<std::int32_t, 8> kBf16Tokens{1, 9, 16, 17, 20, 25, 72, 4096};
constexpr std::array<std::int32_t, 6> kSanitizerTokens{1, 16, 17, 24, 25, 137};

} // namespace

int main(int argc, char** argv) {
    if (const int status = ninfer::test::require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = ninfer::test::sanitizer_scope(argc, argv);
        for (const ProblemCase& problem : kProblems) {
            if (sanitizer) {
                failures += ninfer::test::s8_a8::run_problem(problem, kSanitizerTokens, {}, false);
            } else {
                failures += ninfer::test::s8_a8::run_problem(problem, kFp32Tokens, kBf16Tokens,
                                                             problem.n == 5120);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "linear I8G32: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " linear I8G32\n";
    return failures == 0 ? 0 : 1;
}
