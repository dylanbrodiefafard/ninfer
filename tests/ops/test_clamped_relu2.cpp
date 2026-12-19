// clamped_relu2 against an independent FP64 oracle (ninfer/ops/clamped_relu2.h).
#include "ninfer/ops/clamped_relu2.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// One BF16 output rounding (2^-8 relative) over FP32 tanhf (a few ulps, amplified at most 2x by
// the square); the absolute term covers small outputs where tanh's relative error dominates.
constexpr PointwiseCriterion criterion() { return {/*absolute*/ 1.0e-6, /*relative*/ 3.92e-3}; }

double ideal(double x) {
    const double clamped = std::max(0.0, 16.0 * std::tanh(x / 16.0));
    return clamped * clamped;
}

// Mistral 5 Nano's FFN widths: the shared expert's 4096 and the dense FFN's 12288 rows.
int run_case(std::int32_t rows, std::int32_t tokens, std::uint32_t seed) {
    const std::string label =
        "clamped_relu2 [" + std::to_string(rows) + "," + std::to_string(tokens) + "]";
    std::vector<float> x(static_cast<std::size_t>(rows) * tokens);
    // Pre-activations from -60 to 60: negatives, the quadratic range and deep into the clamp.
    fill_uniform(x, seed, -60.0F, 60.0F);
    round_to_bf16(x);
    std::vector<double> expected(x.size());
    std::vector<std::uint16_t> bits(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        expected[i] = ideal(x[i]);
        bits[i]     = f32_to_bf16(x[i]);
    }
    GuardedDeviceBuffer device_x(bits.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(bits.data(), device_x.bytes());
    Tensor x_tensor(device_x.data(), DType::BF16, {rows, tokens});
    ops::clamped_relu2(x_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(device_x.data(), expected.size()),
                                    expected, criterion());
    failures += device_x.verify_guards(label);
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures = 0;
        if (sanitizer_scope(argc, argv)) {
            failures += run_case(4096, 3, 3U);
        } else {
            for (const std::int32_t tokens : {1, 7, 300}) {
                failures += run_case(4096, tokens, 5U + static_cast<std::uint32_t>(tokens));
                failures += run_case(12288, tokens, 7U + static_cast<std::uint32_t>(tokens));
            }
            // Past the kernel's grid cap: the grid-stride loop covers every word.
            failures += run_case(12288, 2731, 11U);
            failures += expect_invalid_argument(
                [] {
                    Tensor odd(reinterpret_cast<void*>(256), DType::BF16, {12, 1});
                    ops::clamped_relu2(odd, nullptr);
                },
                "clamped_relu2 accepted 12 elements");
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " clamped_relu2\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "clamped_relu2: " << error.what() << '\n';
        return 1;
    }
}
