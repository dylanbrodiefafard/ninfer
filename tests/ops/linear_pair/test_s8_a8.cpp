// linear_pair over an I8G32 activation: the DeepSeek-V4.1-Flash pairs (attn_q_a with attn_kv, the
// shared expert's gate with up) in and above the decode band, against the FP64 oracle and bitwise
// against single `linear` calls (tests/ops/linear/s8_a8_test_common.cpp).

#include "ops/linear/s8_a8_test_common.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>

namespace {

using ninfer::QType;
using ninfer::test::s8_a8::ProblemCase;

constexpr ProblemCase kQa{"W8 attn_q_a [1280,5120]", QType::W8G32_F16S, 1280, 5120, 1, 207U};
constexpr ProblemCase kKv{"W8 attn_kv [512,5120]", QType::W8G32_F16S, 512, 5120, 1, 208U};
constexpr ProblemCase kGate{"Q5_K shexp_gate [2304,5120]", QType::GGML_Q5_K, 2304, 5120, 1, 203U};
constexpr ProblemCase kUp{"Q5_K shexp_up [2304,5120]", QType::GGML_Q5_K, 2304, 5120, 1, 204U};
constexpr ProblemCase kDsparkGate{
    "W8 dspark shexp_gate [2304,5120]", QType::W8G32_F16S, 2304, 5120, 1, 205U};
constexpr ProblemCase kDsparkUp{
    "W8 dspark shexp_up [2304,5120]", QType::W8G32_F16S, 2304, 5120, 1, 206U};

// The decode band's two token tiles (1..8, 9..16) and its first staged width.
constexpr std::array<std::int32_t, 6> kTokens{1, 2, 8, 9, 16, 17};
constexpr std::array<std::int32_t, 2> kSanitizerTokens{1, 17};
constexpr std::array<std::int32_t, 3> kSwiGluSanitizerTokens{1, 12, 17};
constexpr std::array<std::int32_t, 8> kSwiGluTokens{1, 7, 8, 9, 12, 15, 16, 17};

} // namespace

int main(int argc, char** argv) {
    if (const int status = ninfer::test::require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = ninfer::test::sanitizer_scope(argc, argv);
        const auto tokens    = sanitizer ? std::span<const std::int32_t>(kSanitizerTokens)
                                         : std::span<const std::int32_t>(kTokens);
        failures += ninfer::test::s8_a8::run_pair(kQa, kKv, tokens);
        failures += ninfer::test::s8_a8::run_pair(kGate, kUp, tokens);
        failures += ninfer::test::s8_a8::run_pair(kDsparkGate, kDsparkUp, tokens);
        failures += ninfer::test::s8_a8::run_clamped_swiglu(
            kGate, kUp,
            sanitizer ? std::span<const std::int32_t>(kSwiGluSanitizerTokens)
                      : std::span<const std::int32_t>(kSwiGluTokens));
    } catch (const std::exception& error) {
        std::cerr << "linear_pair I8G32: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_pair I8G32\n";
    return failures == 0 ? 0 : 1;
}
