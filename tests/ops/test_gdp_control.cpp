// Mistral 5 Nano GDP control Ops against independent FP64 oracles (ninfer/ops/gdp_control.h).
#include "ninfer/ops/gdp_control.h"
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

constexpr std::int32_t kHeads    = ops::kGdpControlHeads;
constexpr std::int32_t kValueDim = ops::kGdpControlValueDim;
constexpr std::int32_t kBetas    = ops::kGdpControlUpdates * kHeads;
constexpr std::int32_t kRows     = ops::kGdpControlProjectionRows;
constexpr std::int32_t kGate     = ops::kGdpControlGateRows;

// FP32 exp, log1p and the sigmoid's division are each within a few ulps; through g = -exp(A) *
// softplus(x) the relative error stays below about 8 FP32 ulps (5e-7), allowed with margin.
constexpr PointwiseCriterion gating_criterion() {
    return {/*absolute*/ 1.0e-7, /*relative*/ 2.0e-6};
}

// One BF16 output rounding (2^-8 relative at the bottom of a binade) over FP32 arithmetic.
constexpr PointwiseCriterion norm_criterion() {
    return {/*absolute*/ 1.0e-6, /*relative*/ 3.91e-3};
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double silu(double x) { return x * sigmoid(x); }

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

GuardedDeviceBuffer upload(const void* host, std::size_t bytes) {
    GuardedDeviceBuffer buffer(bytes);
    buffer.copy_from_host(host, bytes);
    return buffer;
}

// The projection: z uniform in [-6,6] (SiLU's curved range and its tails), a in [-8,8] and b in
// [-10,10]; `extreme` puts a past softplus's linear threshold and b where the sigmoid saturates.
std::vector<float> make_projection(std::int32_t tokens, std::uint32_t seed, bool extreme) {
    std::vector<float> projection(static_cast<std::size_t>(kRows) * tokens);
    fill_uniform(projection, seed, -1.0F, 1.0F);
    for (std::size_t i = 0; i < projection.size(); ++i) {
        const auto row = static_cast<std::int32_t>(i % kRows);
        if (row < kGate) {
            projection[i] *= 6.0F;
        } else if (row < ops::kGdpControlBetaRow) {
            projection[i] = extreme ? 30.0F * projection[i] : 8.0F * projection[i];
        } else {
            projection[i] = extreme ? 40.0F * projection[i] : 10.0F * projection[i];
        }
    }
    round_to_bf16(projection);
    return projection;
}

int gating_case(std::int32_t tokens, bool extreme, std::uint32_t seed) {
    const std::string label =
        "gdp_gating T=" + std::to_string(tokens) + (extreme ? " extreme" : "");
    const auto projection = make_projection(tokens, seed, extreme);
    std::vector<float> a_log(kHeads);
    std::vector<float> dt_bias(kHeads);
    fill_uniform(a_log, seed + 1, -3.0F, 2.5F);
    fill_uniform(dt_bias, seed + 2, -4.0F, 1.0F);

    std::vector<double> expected_g(static_cast<std::size_t>(kHeads) * tokens);
    std::vector<double> expected_beta(static_cast<std::size_t>(kBetas) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * kRows;
        for (std::int32_t h = 0; h < kHeads; ++h) {
            const double x = static_cast<double>(projection[base + ops::kGdpControlDecayRow + h]) +
                             dt_bias[static_cast<std::size_t>(h)];
            expected_g[static_cast<std::size_t>(t) * kHeads + h] =
                -std::exp(static_cast<double>(a_log[static_cast<std::size_t>(h)])) *
                std::log1p(std::exp(x));
        }
        for (std::int32_t i = 0; i < kBetas; ++i) {
            expected_beta[static_cast<std::size_t>(t) * kBetas + i] =
                sigmoid(projection[base + ops::kGdpControlBetaRow + i]);
        }
    }

    const auto projection_bits = encode_bf16(projection);
    auto device_projection =
        upload(projection_bits.data(), projection_bits.size() * sizeof(std::uint16_t));
    auto device_a_log   = upload(a_log.data(), a_log.size() * sizeof(float));
    auto device_dt_bias = upload(dt_bias.data(), dt_bias.size() * sizeof(float));
    GuardedDeviceBuffer device_g(expected_g.size() * sizeof(float));
    GuardedDeviceBuffer device_beta(expected_beta.size() * sizeof(float));
    const Tensor projection_tensor(device_projection.data(), DType::BF16, {kRows, tokens});
    const Tensor a_log_tensor(device_a_log.data(), DType::FP32, {kHeads});
    const Tensor dt_bias_tensor(device_dt_bias.data(), DType::FP32, {kHeads});
    Tensor g_tensor(device_g.data(), DType::FP32, {kHeads, tokens});
    Tensor beta_tensor(device_beta.data(), DType::FP32, {ops::kGdpControlUpdates, kHeads, tokens});
    ops::gdp_gating(projection_tensor, a_log_tensor, dt_bias_tensor, g_tensor, beta_tensor,
                    nullptr);
    cuda_synchronize();

    const auto g_words    = from_device<float>(device_g.data(), expected_g.size());
    const auto beta_words = from_device<float>(device_beta.data(), expected_beta.size());
    int failures =
        verify_pointwise(label + " g", std::vector<double>(g_words.begin(), g_words.end()),
                         expected_g, gating_criterion());
    failures +=
        verify_pointwise(label + " beta", std::vector<double>(beta_words.begin(), beta_words.end()),
                         expected_beta, gating_criterion());
    failures += device_g.verify_guards(label + " g");
    failures += device_beta.verify_guards(label + " beta");
    return failures;
}

int norm_case(std::int32_t tokens, bool flat_view, std::uint32_t seed) {
    const std::string label =
        "gdp_gated_norm T=" + std::to_string(tokens) + (flat_view ? " flat o" : " head o");
    const auto projection = make_projection(tokens, seed, false);
    std::vector<float> o(static_cast<std::size_t>(kGate) * tokens);
    std::vector<float> weight(kGate);
    fill_uniform(o, seed + 1, -0.5F, 0.5F);
    fill_uniform(weight, seed + 2, 0.1F, 3.0F);
    // One head per token carries values a thousand times smaller: the norm rescales any magnitude.
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::int32_t head = t % kHeads;
        for (std::int32_t d = 0; d < kValueDim; ++d) {
            o[static_cast<std::size_t>(t) * kGate + static_cast<std::size_t>(head) * kValueDim +
              d] *= 1.0e-3F;
        }
    }
    round_to_bf16(o);
    round_to_bf16(weight);

    std::vector<double> expected(o.size());
    std::vector<double> y(kValueDim);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t h = 0; h < kHeads; ++h) {
            double squares = 0.0;
            for (std::int32_t d = 0; d < kValueDim; ++d) {
                const std::int32_t row = h * kValueDim + d;
                y[static_cast<std::size_t>(d)] =
                    static_cast<double>(o[static_cast<std::size_t>(t) * kGate + row]) *
                    silu(projection[static_cast<std::size_t>(t) * kRows + row]);
                squares += y[static_cast<std::size_t>(d)] * y[static_cast<std::size_t>(d)];
            }
            const double inverse_rms =
                1.0 / std::sqrt(squares / kValueDim + static_cast<double>(ops::kGdpControlNormEps));
            for (std::int32_t d = 0; d < kValueDim; ++d) {
                const std::int32_t row = h * kValueDim + d;
                expected[static_cast<std::size_t>(t) * kGate + row] =
                    y[static_cast<std::size_t>(d)] * inverse_rms *
                    weight[static_cast<std::size_t>(row)];
            }
        }
    }

    const auto projection_bits = encode_bf16(projection);
    const auto o_bits          = encode_bf16(o);
    const auto weight_bits     = encode_bf16(weight);
    auto device_projection =
        upload(projection_bits.data(), projection_bits.size() * sizeof(std::uint16_t));
    auto device_o      = upload(o_bits.data(), o_bits.size() * sizeof(std::uint16_t));
    auto device_weight = upload(weight_bits.data(), weight_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(expected.size() * sizeof(std::uint16_t));
    const Tensor projection_tensor(device_projection.data(), DType::BF16, {kRows, tokens});
    const Tensor o_tensor = flat_view
                                ? Tensor(device_o.data(), DType::BF16, {kGate, tokens})
                                : Tensor(device_o.data(), DType::BF16, {kValueDim, kHeads, tokens});
    const Tensor weight_tensor(device_weight.data(), DType::BF16, {kGate});
    Tensor out_tensor(device_out.data(), DType::BF16, {kGate, tokens});
    ops::gdp_gated_norm(o_tensor, projection_tensor, weight_tensor, out_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_out.data(), expected.size()),
                                    expected, norm_criterion());
    failures += device_out.verify_guards(label + " out");
    return failures;
}

int invalid_argument_cases() {
    constexpr std::int32_t kTokens = 2;
    GuardedDeviceBuffer projection(static_cast<std::size_t>(kRows) * kTokens * 2);
    GuardedDeviceBuffer small(4096);
    GuardedDeviceBuffer out(static_cast<std::size_t>(kGate) * kTokens * 2);
    const Tensor projection_tensor(projection.data(), DType::BF16, {kRows, kTokens});
    const Tensor parameters(small.data(), DType::FP32, {kHeads});
    int failures = 0;
    failures += expect_invalid_argument(
        [&] {
            Tensor g(out.data(), DType::FP32, {kHeads, kTokens});
            Tensor beta(static_cast<std::byte*>(out.data()) + 1024, DType::FP32, {kBetas, kTokens});
            ops::gdp_gating(projection_tensor, parameters, parameters, g, beta, nullptr);
        },
        "gdp_gating accepted a two-dimensional beta");
    failures += expect_invalid_argument(
        [&] {
            Tensor g(projection.data(), DType::FP32, {kHeads, kTokens});
            Tensor beta(out.data(), DType::FP32, {ops::kGdpControlUpdates, kHeads, kTokens});
            ops::gdp_gating(projection_tensor, parameters, parameters, g, beta, nullptr);
        },
        "gdp_gating accepted g inside the projection");
    failures += expect_invalid_argument(
        [&] {
            const Tensor o(out.data(), DType::BF16, {kGate, kTokens});
            Tensor result(out.data(), DType::BF16, {kGate, kTokens});
            const Tensor weight(small.data(), DType::BF16, {kGate});
            ops::gdp_gated_norm(o, projection_tensor, weight, result, nullptr);
        },
        "gdp_gated_norm accepted an output aliasing o");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures = 0;
        if (sanitizer_scope(argc, argv)) {
            failures += gating_case(3, false, 41U);
            failures += norm_case(3, false, 43U);
        } else {
            for (const std::int32_t tokens : {1, 7, 300}) {
                failures += gating_case(tokens, false, 47U + static_cast<std::uint32_t>(tokens));
                failures += gating_case(tokens, true, 53U + static_cast<std::uint32_t>(tokens));
                failures += norm_case(tokens, false, 59U + static_cast<std::uint32_t>(tokens));
            }
            failures += norm_case(5, true, 61U);
            failures += invalid_argument_cases();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " gdp_control\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gdp_control: " << error.what() << '\n';
        return 1;
    }
}
