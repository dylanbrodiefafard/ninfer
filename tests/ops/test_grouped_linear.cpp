// grouped_linear: the DeepSeek-V4.1-Flash attn_output_a problem (8 GGML_Q5_K groups of
// [1024,4096]) at the P2 token widths and route boundaries, against the FP64 oracle of
// tests/ops/linear/s8_a8_test_common.cpp applied per group.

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

constexpr ProblemCase kAttnOutputA{
    "Q5_K attn_output_a [8x1024,4096]", QType::GGML_Q5_K, 8192, 4096, 8, 201U};
constexpr std::array<std::int32_t, 16> kFp32Tokens{1,  2,  3,  4,  6,  8,  9,   12,
                                                   16, 24, 36, 48, 72, 73, 137, 4096};
constexpr std::array<std::int32_t, 5> kBf16Tokens{1, 9, 72, 73, 4096};
constexpr std::array<std::int32_t, 3> kSanitizerTokens{1, 72, 73};

} // namespace

int main(int argc, char** argv) {
    if (const int status = ninfer::test::require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (ninfer::test::sanitizer_scope(argc, argv)) {
            failures += ninfer::test::s8_a8::run_problem(kAttnOutputA, kSanitizerTokens, {}, false);
        } else {
            failures +=
                ninfer::test::s8_a8::run_problem(kAttnOutputA, kFp32Tokens, kBf16Tokens, true);
        }
    } catch (const std::exception& error) {
        std::cerr << "grouped_linear: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " grouped_linear\n";
    return failures == 0 ? 0 : 1;
}
