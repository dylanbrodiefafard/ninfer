#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/moe_route.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// One registered routing geometry and the id stride of its tied maxima, chosen so that more than
// k of them fall below E: Flash-Next and Nano 3 + 41 i (13 ids below 512), Qwen4 3 + 23 i (11
// below 256).
struct Geometry {
    const char* name;
    ops::MoeGeometry moe;
    std::int32_t tie_stride;
};

constexpr Geometry kGeometries[] = {{"flash-next", ops::kFlashNextMoe, 41},
                                    {"qwen4", ops::kQwen4Moe, 23},
                                    {"nano", ops::kNanoMoe, 41}};

// Weights are ratios of FP32 exponentials of differences of FP32 logits, or of FP32 sigmoids, times
// the FP32 routed scale (a few ulps); the shared scale is one FP32 sigmoid.
constexpr PointwiseCriterion weight_criterion() {
    return {/*absolute*/ 1.0e-7, /*relative*/ 2.0e-6};
}

// Rank tolerance of BiasedSigmoid keys (|key| < 2): an FP32 key carries the FP32 sigmoid's error
// (a few ulp of a value below 1, under 3e-7) and the bias addition's rounding (one half ulp of a
// value below 2, 1.2e-7), so keys within 1e-6 in FP64 may rank either way.
constexpr double kKeyTolerance = 1.0e-6;

double sigmoid64(float logit) { return 1.0 / (1.0 + std::exp(-double(logit))); }

// BiasedSigmoid's selection against the FP64 keys of the represented inputs: k distinct ids in
// [0,E), each rank's key no more than the tolerance above the previous one, every unselected key no
// more than the tolerance above the last selected one, and the lower id first wherever two experts'
// (logit, bias) pairs are equal (bitwise-equal FP32 keys). Returns the number of violations.
int verify_biased_selection(const std::string& label, const float* row, const float* bias,
                            const std::int32_t* ids, std::int32_t experts, std::int32_t top_k) {
    const auto key  = [&](std::int32_t e) { return sigmoid64(row[e]) + double(bias[e]); };
    const auto same = [&](std::int32_t a, std::int32_t b) {
        return row[a] == row[b] && bias[a] == bias[b];
    };
    std::vector<bool> selected(experts, false);
    int failures = 0;
    for (std::int32_t k = 0; k < top_k; ++k) {
        const std::int32_t id = ids[k];
        if (id < 0 || id >= experts || selected[id]) {
            std::cerr << label << ": rank " << k << " id " << id
                      << " is out of range or repeated\n";
            return failures + 1;
        }
        selected[id] = true;
        if (k > 0) {
            const std::int32_t previous = ids[k - 1];
            if (key(id) > key(previous) + kKeyTolerance || (same(id, previous) && id < previous)) {
                std::cerr << label << ": rank " << k << " (expert " << id << ") outranks rank "
                          << k - 1 << " (expert " << previous << ")\n";
                ++failures;
            }
        }
    }
    const std::int32_t last = ids[top_k - 1];
    for (std::int32_t e = 0; e < experts; ++e) {
        if (!selected[e] && (key(e) > key(last) + kKeyTolerance || (same(e, last) && e < last))) {
            std::cerr << label << ": unselected expert " << e << " outranks the last selected "
                      << last << "\n";
            ++failures;
        }
    }
    return failures;
}

int run_case(const Geometry& geometry, std::int32_t tokens, std::uint32_t seed, cudaStream_t stream,
             std::int32_t packed_width = 1, std::int32_t rows = 0) {
    const std::int32_t control_rows = geometry.moe.control_rows;
    const std::int32_t experts      = geometry.moe.experts;
    const std::int32_t top_k        = geometry.moe.top_k;
    const bool biased               = geometry.moe.routing == ops::MoeRoutingRule::BiasedSigmoid;
    const bool shared               = geometry.moe.has_shared_expert();
    std::vector<float> logits(static_cast<std::size_t>(control_rows) * tokens);
    fill_uniform(logits, seed, -6.0F, 6.0F);
    // Biases over the checkpoint's range (-0.91 .. 0.15), equal on the tied experts below so that
    // their keys tie exactly too; token 0's tied maxima take 0.5, so that their keys (1.4991) beat
    // every other key (at most sigmoid(6) + 0.15 = 1.1475).
    std::vector<float> bias(biased ? experts : 0);
    if (biased) {
        fill_uniform(bias, seed + 1U, -0.9F, 0.15F);
        for (std::int32_t e = 0; e < experts; e += 7) { bias[e] = 0.0625F; }
        for (std::int32_t e = 3; e < experts; e += geometry.tie_stride) { bias[e] = 0.5F; }
    }
    // Exact ties: some tokens repeat values across experts, including at the top-k boundary.
    for (std::int32_t t = 0; t < tokens; t += 3) {
        float* row = logits.data() + static_cast<std::size_t>(t) * control_rows;
        for (std::int32_t e = 0; e < experts; e += 7) { row[e] = 5.5F; }
    }
    // More than k tied maxima, spread over lanes and slots: the lowest k ids win, each 1/k.
    for (std::int32_t e = 3; e < experts; e += geometry.tie_stride) { logits[e] = 7.0F; }
    std::vector<std::int32_t> expected_ids(static_cast<std::size_t>(top_k) * tokens);
    std::vector<double> expected_weights(expected_ids.size()), expected_scale(tokens);
    for (std::int32_t t = 0; t < tokens && !biased; ++t) {
        const float* row = logits.data() + static_cast<std::size_t>(t) * control_rows;
        double maximum   = row[0];
        for (std::int32_t e = 1; e < experts; ++e) { maximum = std::max(maximum, double(row[e])); }
        std::vector<double> p(experts);
        double sum = 0.0;
        for (std::int32_t e = 0; e < experts; ++e) {
            sum += p[e] = std::exp(double(row[e]) - maximum);
        }
        for (auto& value : p) { value /= sum; }
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::int32_t a, std::int32_t b) { return p[a] > p[b]; });
        double selected = 0.0;
        for (std::int32_t k = 0; k < top_k; ++k) { selected += p[order[k]]; }
        for (std::int32_t k = 0; k < top_k; ++k) {
            expected_ids[std::size_t(t) * top_k + k]     = order[k];
            expected_weights[std::size_t(t) * top_k + k] = p[order[k]] / selected;
        }
        expected_scale[t] = 1.0 / (1.0 + std::exp(-double(row[geometry.moe.shared_gate_row()])));
    }

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(float));
    GuardedDeviceBuffer device_bias(std::max<std::size_t>(bias.size(), 1) * sizeof(float));
    GuardedDeviceBuffer device_ids(expected_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_weights(expected_weights.size() * sizeof(float));
    GuardedDeviceBuffer device_scale(static_cast<std::size_t>(tokens) * sizeof(float));
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    if (biased) { device_bias.copy_from_host(bias.data(), device_bias.bytes()); }
    Tensor logits_tensor(device_logits.data(), DType::FP32, {control_rows, tokens});
    const Tensor bias_tensor =
        biased ? Tensor(device_bias.data(), DType::FP32, {experts}) : Tensor{};
    Tensor ids_tensor(device_ids.data(), DType::I32, {top_k, tokens});
    Tensor weights_tensor(device_weights.data(), DType::FP32, {top_k, tokens});
    Tensor scale_tensor = shared ? Tensor(device_scale.data(), DType::FP32, {tokens}) : Tensor{};
    ops::moe_route(logits_tensor, bias_tensor, ids_tensor, weights_tensor, scale_tensor, {}, 1,
                   stream);
    cuda_synchronize(stream);

    const std::string label =
        std::string("moe_route ") + geometry.name + " T=" + std::to_string(tokens);
    const auto routed_ids = from_device<std::int32_t>(device_ids.data(), expected_ids.size());
    int failures          = 0;
    if (biased) {
        // The selection is checked against the FP64 keys; the weights' oracle then takes the
        // kernel's ids, and the more than k tied maxima of token 0 must be exactly the lowest k.
        for (std::int32_t t = 0; t < tokens; ++t) {
            const float* row       = logits.data() + static_cast<std::size_t>(t) * control_rows;
            const std::int32_t* id = routed_ids.data() + static_cast<std::size_t>(t) * top_k;
            failures += verify_biased_selection(label + " t=" + std::to_string(t), row, bias.data(),
                                                id, experts, top_k);
            double selected = 0.0;
            for (std::int32_t k = 0; k < top_k; ++k) { selected += sigmoid64(row[id[k]]); }
            for (std::int32_t k = 0; k < top_k; ++k) {
                expected_ids[std::size_t(t) * top_k + k] = id[k];
                expected_weights[std::size_t(t) * top_k + k] =
                    double(geometry.moe.routed_scale) * sigmoid64(row[id[k]]) / selected;
            }
        }
        std::vector<std::int32_t> tied(top_k);
        for (std::int32_t k = 0; k < top_k; ++k) { tied[k] = 3 + k * geometry.tie_stride; }
        failures += verify_exact(
            (label + " tied maxima").c_str(),
            std::vector<std::int32_t>(routed_ids.begin(), routed_ids.begin() + top_k), tied);
    } else {
        failures += verify_exact((label + " ids").c_str(), routed_ids, expected_ids);
    }
    const auto weights = from_device<float>(device_weights.data(), expected_weights.size());
    failures +=
        verify_pointwise(label + " weights", std::vector<double>(weights.begin(), weights.end()),
                         expected_weights, weight_criterion());
    std::vector<float> scale;
    if (shared) {
        scale = from_device<float>(device_scale.data(), static_cast<std::size_t>(tokens));
        failures += verify_pointwise(label + " shared scale",
                                     std::vector<double>(scale.begin(), scale.end()),
                                     expected_scale, weight_criterion());
    }
    if (rows != 0) {
        GuardedDeviceBuffer device_valid(static_cast<std::size_t>(rows) * sizeof(std::int32_t));
        Tensor valid_tensor(device_valid.data(), DType::I32, {rows});
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(stream, [&] {
            ops::moe_route(logits_tensor, bias_tensor, ids_tensor, weights_tensor, scale_tensor,
                           valid_tensor, packed_width, stream);
        });
        graph.instantiate(definition);
        // Replay with different counts at the same addresses, including full-width rows.
        for (std::int32_t pass = 0; pass < 2; ++pass) {
            std::vector<std::int32_t> valid(rows);
            for (std::int32_t b = 0; b < rows; ++b) { valid[b] = 1 + (b + pass) % packed_width; }
            device_valid.copy_from_host(valid.data(), device_valid.bytes());
            graph.launch(stream);
            cuda_synchronize(stream);
            const auto ids    = from_device<std::int32_t>(device_ids.data(), expected_ids.size());
            const auto routed = from_device<float>(device_weights.data(), expected_weights.size());
            const auto shared_out =
                shared ? from_device<float>(device_scale.data(), expected_scale.size())
                       : std::vector<float>(expected_scale.size(), 0.0F);
            std::vector<std::int32_t> exact_ids(ids.size());
            std::vector<float> exact_weights(routed.size()), exact_scale(shared_out.size());
            std::vector<double> oracle_weights(routed.size()), oracle_scale(shared_out.size());
            for (std::int32_t t = 0; t < tokens; ++t) {
                const auto b      = t / packed_width;
                const auto c      = t % packed_width;
                const auto source = b * packed_width + std::min(c, valid[b] - 1);
                for (std::int32_t k = 0; k < top_k; ++k) {
                    const auto dst      = static_cast<std::size_t>(t) * top_k + k;
                    const auto src      = static_cast<std::size_t>(source) * top_k + k;
                    exact_ids[dst]      = expected_ids[src];
                    exact_weights[dst]  = weights[src];
                    oracle_weights[dst] = expected_weights[src];
                }
                exact_scale[t]  = shared ? scale[source] : 0.0F;
                oracle_scale[t] = expected_scale[source];
            }
            const std::string packed_label = label + " W=" + std::to_string(packed_width) +
                                             " B=" + std::to_string(rows) +
                                             " replay=" + std::to_string(pass);
            failures += verify_exact((packed_label + " ids").c_str(), ids, exact_ids);
            failures +=
                verify_exact((packed_label + " exact weights").c_str(), routed, exact_weights);
            failures +=
                verify_exact((packed_label + " exact scale").c_str(), shared_out, exact_scale);
            failures += verify_pointwise(packed_label + " oracle weights",
                                         std::vector<double>(routed.begin(), routed.end()),
                                         oracle_weights, weight_criterion());
            if (shared) {
                failures +=
                    verify_pointwise(packed_label + " oracle scale",
                                     std::vector<double>(shared_out.begin(), shared_out.end()),
                                     oracle_scale, weight_criterion());
            }
            failures += device_valid.verify_guards(packed_label + " counts");
            failures +=
                verify_exact((packed_label + " preserved counts").c_str(),
                             from_device<std::int32_t>(device_valid.data(), valid.size()), valid);
        }
    }
    failures += device_logits.verify_guards(label + " logits");
    failures += device_bias.verify_guards(label + " bias");
    failures += device_ids.verify_guards(label + " ids");
    failures += device_weights.verify_guards(label + " weights");
    failures += device_scale.verify_guards(label + " shared scale");
    return failures;
}

// moe_route_count against the set definition: three layer calls of T tokens (two on one layer, one
// replayed from a graph) over counts that start at nonzero values, with heavy repetition among
// the ids so that most routed experts occur several times in a call.
int run_count_case(const Geometry& geometry, std::int32_t tokens, std::uint32_t seed,
                   cudaStream_t stream) {
    constexpr std::int32_t kLayers = 3;
    const std::int32_t experts     = geometry.moe.experts;
    const std::int32_t top_k       = geometry.moe.top_k;
    const std::size_t id_count     = static_cast<std::size_t>(top_k) * tokens;
    std::vector<std::int32_t> calls[3];
    std::uint32_t state = seed;
    for (auto& ids : calls) {
        ids.resize(id_count);
        for (auto& id : ids) {
            state = state * 1664525U + 1013904223U;
            // Half the ids from a 13-expert subset, half anywhere, the top expert included.
            id = (state >> 31) != 0 ? static_cast<std::int32_t>(state % 13U) * 19 % experts
                                    : static_cast<std::int32_t>((state >> 8) % experts);
        }
    }
    calls[2][0] = experts - 1;
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(experts) * kLayers);
    for (std::size_t i = 0; i < counts.size(); ++i) { counts[i] = 1000U + i; }
    counts[0] = ~std::uint64_t{0}; // wraps to 0 when expert 0 is routed in layer 0
    constexpr std::int32_t kCallLayer[3] = {0, 0, 2};
    std::vector<std::uint64_t> expected  = counts;
    for (std::int32_t call = 0; call < 3; ++call) {
        std::vector<bool> routed(experts, false);
        for (const std::int32_t id : calls[call]) { routed[id] = true; }
        for (std::int32_t e = 0; e < experts; ++e) {
            if (routed[e]) {
                expected[static_cast<std::size_t>(kCallLayer[call]) * experts + e] += 1;
            }
        }
    }

    GuardedDeviceBuffer device_ids(id_count * sizeof(std::int32_t));
    GuardedDeviceBuffer device_counts(counts.size() * sizeof(std::uint64_t));
    device_counts.copy_from_host(counts.data(), device_counts.bytes());
    Tensor ids_tensor(device_ids.data(), DType::I32, {top_k, tokens});
    Tensor counts_tensor(device_counts.data(), DType::I64, {experts, kLayers});
    for (std::int32_t call = 0; call < 2; ++call) {
        device_ids.copy_from_host(calls[call].data(), device_ids.bytes());
        ops::moe_route_count(ids_tensor, counts_tensor, kCallLayer[call], stream);
        cuda_synchronize(stream);
    }
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(
        stream, [&] { ops::moe_route_count(ids_tensor, counts_tensor, kCallLayer[2], stream); });
    graph.instantiate(definition);
    device_ids.copy_from_host(calls[2].data(), device_ids.bytes());
    graph.launch(stream);
    cuda_synchronize(stream);

    const std::string label =
        std::string("moe_route_count ") + geometry.name + " T=" + std::to_string(tokens);
    int failures = verify_exact(
        label.c_str(), from_device<std::uint64_t>(device_counts.data(), counts.size()), expected);
    failures += device_ids.verify_guards(label + " ids");
    failures += device_counts.verify_guards(label + " counts");
    return failures;
}

// The rule's operands: Nano requires a router bias and takes no shared scale; a softmax geometry
// takes no router bias.
int invalid_argument_cases(cudaStream_t stream) {
    constexpr std::int32_t kTokens = 2;
    GuardedDeviceBuffer logits(std::size_t{544} * kTokens * sizeof(float));
    GuardedDeviceBuffer bias(512 * sizeof(float));
    GuardedDeviceBuffer ids(std::size_t{10} * kTokens * sizeof(std::int32_t));
    GuardedDeviceBuffer weights(std::size_t{10} * kTokens * sizeof(float));
    GuardedDeviceBuffer scale(kTokens * sizeof(float));
    Tensor ids_tensor(ids.data(), DType::I32, {10, kTokens});
    Tensor weights_tensor(weights.data(), DType::FP32, {10, kTokens});
    const Tensor bias_tensor(bias.data(), DType::FP32, {512});
    const auto call = [&](std::int32_t rows, const Tensor& router_bias, bool with_scale) {
        const Tensor logits_tensor(logits.data(), DType::FP32, {rows, kTokens});
        Tensor scale_tensor = with_scale ? Tensor(scale.data(), DType::FP32, {kTokens}) : Tensor{};
        ops::moe_route(logits_tensor, router_bias, ids_tensor, weights_tensor, scale_tensor, {}, 1,
                       stream);
    };
    int failures = 0;
    failures += expect_invalid_argument([&] { call(512, Tensor{}, false); },
                                        "moe_route accepted Nano logits without a router bias");
    failures += expect_invalid_argument([&] { call(512, bias_tensor, true); },
                                        "moe_route accepted a shared scale at Nano");
    failures += expect_invalid_argument([&] { call(544, bias_tensor, true); },
                                        "moe_route accepted a router bias under softmax routing");
    failures +=
        expect_invalid_argument([&] { call(512, Tensor(bias.data(), DType::FP32, {256}), false); },
                                "moe_route accepted a [256] router bias at Nano");
    return failures;
}

} // namespace

int main() {
    if (require_cuda() != 0) { return 1; }
    try {
        DeviceContext context;
        int failures = invalid_argument_cases(context.stream);
        for (const Geometry& geometry : kGeometries) {
            for (const std::int32_t tokens : {1, 5, 4099}) {
                failures += run_case(geometry, tokens, 77U + static_cast<std::uint32_t>(tokens),
                                     context.stream);
            }
            for (const std::int32_t width : {1, 2, 3, 4, 8}) {
                for (const std::int32_t rows : {1, 5, 12}) {
                    failures += run_case(geometry, width * rows, 143U, context.stream, width, rows);
                }
            }
            for (const std::int32_t tokens : {1, 12, 96, 4099}) {
                failures += run_count_case(
                    geometry, tokens, 91U + static_cast<std::uint32_t>(tokens), context.stream);
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " moe_route\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "moe_route: " << error.what() << '\n';
        return 1;
    }
}
