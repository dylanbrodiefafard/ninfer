// sqrt_softplus_route: FP64 oracle of forward.py _moe's routing (sqrt-softplus scores, bias-only
// top-6 of 192, normalization times 1.5), plus the DSpark-sized (128, top-3) geometry. Selections
// compare exactly outside near-tie margins; weights pointwise.

#include "ninfer/ops/sqrt_softplus_route.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

// FP32 softplus, square root and bias add: a few ulps of the biased score.
constexpr double kTieMargin = 1e-5;
constexpr PointwiseCriterion kWeightCriterion{1e-7, 1e-5};

int run(int experts, int top_k, int t, std::uint32_t seed, bool plant_ties, int stride = 0,
        bool unordered_bias = false) {
    stride = stride == 0 ? experts : stride;
    std::vector<float> logits(static_cast<std::size_t>(stride) * t),
        bias(static_cast<std::size_t>(stride));
    fill_uniform(logits, seed, -8.0F, 8.0F);
    fill_uniform(bias, seed + 1, -0.5F, 0.5F);
    if (plant_ties) {
        // Column 0: every expert identical, so the lowest K experts win in index order.
        std::fill_n(logits.begin(), experts, 1.25F);
        std::fill(bias.begin(), bias.end(), 0.0F);
        // Column 1: very large and very negative logits (softplus overflow and underflow paths).
        for (int e = 0; e < experts; ++e) {
            logits[static_cast<std::size_t>(stride) + e] = e % 2 == 0 ? 90.0F + e : -90.0F - e;
        }
    }
    if (stride > experts) {
        std::fill(bias.begin(), bias.begin() + experts, -20.0F);
        std::fill(bias.begin() + experts, bias.end(), 100.0F);
        bias[experts - 1] = -18.0F; // A high live ID wins even though all live scores are negative.
    }
    if (unordered_bias) {
        // Fewer than K ordered scores: select -infinity before NaNs, then break NaN ties by ID.
        std::fill_n(bias.begin(), experts, std::numeric_limits<float>::quiet_NaN());
        bias[experts - 1] = -std::numeric_limits<float>::infinity();
    }
    std::vector<int> want_ids(static_cast<std::size_t>(top_k) * t);
    std::vector<double> want_w(static_cast<std::size_t>(top_k) * t);
    std::vector<bool> ambiguous(static_cast<std::size_t>(t), false);
    for (int c = 0; c < t; ++c) {
        std::vector<double> s(static_cast<std::size_t>(experts)),
            b(static_cast<std::size_t>(experts));
        for (int e = 0; e < experts; ++e) {
            const double x = logits[static_cast<std::size_t>(c) * stride + e];
            s[static_cast<std::size_t>(e)] =
                std::sqrt(std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x))));
            b[static_cast<std::size_t>(e)] =
                s[static_cast<std::size_t>(e)] + bias[static_cast<std::size_t>(e)];
        }
        std::vector<int> order(static_cast<std::size_t>(experts));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
            const double left  = b[static_cast<std::size_t>(x)];
            const double right = b[static_cast<std::size_t>(y)];
            return !std::isnan(left) && (std::isnan(right) || left > right);
        });
        double sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            sum += s[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
        }
        for (int k = 0; k < top_k; ++k) {
            want_ids[static_cast<std::size_t>(c) * top_k + k] = order[static_cast<std::size_t>(k)];
            want_w[static_cast<std::size_t>(c) * top_k + k] =
                s[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] / (sum + 1e-20) *
                1.5;
        }
        // Any adjacent pair within the margin makes the order (or the cut) ambiguous.
        for (int k = 0; k < top_k && k + 1 < experts; ++k) {
            const double gap = b[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] -
                               b[static_cast<std::size_t>(order[static_cast<std::size_t>(k) + 1])];
            if (gap < kTieMargin && gap != 0.0) { ambiguous[static_cast<std::size_t>(c)] = true; }
        }
    }
    DeviceBuffer d_logits = to_device(logits), d_bias = to_device(bias);
    GuardedDeviceBuffer ids(static_cast<std::size_t>(top_k) * t * 4),
        w(static_cast<std::size_t>(top_k) * t * 4);
    Tensor ids_t(ids.data(), DType::I32, {top_k, t}), w_t(w.data(), DType::FP32, {top_k, t});
    ops::sqrt_softplus_route(Tensor(d_logits.p, DType::FP32, {stride, t}),
                             Tensor(d_bias.p, DType::FP32, {stride}), 1.5F, ids_t, w_t, nullptr, {},
                             experts);
    cuda_synchronize();
    std::vector<int> got_ids(want_ids.size());
    ids.copy_to_host(got_ids.data(), got_ids.size() * 4);
    std::vector<float> got_w32(want_w.size());
    w.copy_to_host(got_w32.data(), got_w32.size() * 4);
    const std::string label = "sqrt_softplus_route E=" + std::to_string(experts) +
                              " K=" + std::to_string(top_k) + " T=" + std::to_string(t);
    int failures            = 0;
    int skipped             = 0;
    std::vector<double> got_w, ref_w;
    for (int c = 0; c < t; ++c) {
        if (ambiguous[static_cast<std::size_t>(c)]) {
            ++skipped;
            continue;
        }
        for (int k = 0; k < top_k; ++k) {
            const std::size_t i = static_cast<std::size_t>(c) * top_k + k;
            if (got_ids[i] != want_ids[i]) {
                std::cerr << label << ": column " << c << " slot " << k << " id " << got_ids[i]
                          << " want " << want_ids[i] << '\n';
                return 1;
            }
            got_w.push_back(got_w32[i]);
            ref_w.push_back(want_w[i]);
        }
    }
    if (skipped * 20 > t) {
        std::cerr << label << ": " << skipped << " near-tie columns of " << t << '\n';
        ++failures;
    }
    failures += verify_pointwise(label, got_w, ref_w, kWeightCriterion);
    if (experts == 192 && t == 20) {
        // B4/K4 with row 0 at extent 0. Compare every live route bit, including near ties.
        std::vector<std::int32_t> positions(static_cast<std::size_t>(t), 0);
        std::fill_n(positions.begin() + 1, 4, -1);
        const DeviceBuffer d_positions = to_device(positions);
        ops::sqrt_softplus_route(Tensor(d_logits.p, DType::FP32, {experts, t}),
                                 Tensor(d_bias.p, DType::FP32, {experts}), 1.5F, ids_t, w_t,
                                 nullptr, Tensor(d_positions.p, DType::I32, {t}));
        cuda_synchronize();
        std::vector<int> masked_ids(got_ids.size());
        std::vector<float> masked_weights(got_w32.size());
        ids.copy_to_host(masked_ids.data(), ids_t.bytes());
        w.copy_to_host(masked_weights.data(), w_t.bytes());
        for (std::size_t i = 0; i < masked_ids.size(); ++i) {
            const bool padding          = positions[i / top_k] < 0;
            const int expected_id       = padding ? ops::kInactiveExpertRoute : got_ids[i];
            const float expected_weight = padding ? 0.0F : got_w32[i];
            if (masked_ids[i] != expected_id || std::bit_cast<std::uint32_t>(masked_weights[i]) !=
                                                    std::bit_cast<std::uint32_t>(expected_weight)) {
                std::cerr << label << ": unexpected masked route at slot " << i << '\n';
                ++failures;
                break;
            }
        }
    }
    return failures + ids.verify_guards(label) + w.verify_guards(label);
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        failures += run(192, 6, 20, 81U, true);
        failures += run(193, 6, 16, 87U, true, 224);
        failures += run(201, 6, 1, 88U, false, 224, true);
        failures += run(257, 6, 1, 89U, false, 320, true);
        failures += run(309, 6, 48, 90U, true, 320);
        if (!sanitizer_scope(argc, argv)) {
            failures += run(192, 6, 1, 82U, false);
            failures += run(192, 6, 4096, 83U, false);
            failures += run(128, 3, 77, 84U, true);
            failures += run(200, 8, 33, 85U, false); // E not a multiple of 32, the largest K
            failures += run(201, 6, 48, 86U, true, 224);
            failures += run(320, 6, 128, 91U, true);
        }
    } catch (const std::exception& error) {
        std::cerr << "sqrt_softplus_route: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " sqrt_softplus_route\n";
    return failures == 0 ? 0 : 1;
}
