// Mistral 5 Nano FP8-KV multi-query attention against independent oracles
// (ninfer/ops/mqa_attention.h): the KV codec exactly, attention in FP64 over the decoded cache.
#include "ninfer/ops/mqa_attention.h"
#include "ops/moe_a8_activation_reference.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHeads  = ops::kMqaHeads;
constexpr std::int32_t kDim    = ops::kMqaHeadDim;
constexpr std::int32_t kGroup  = ops::kMqaKvGroup;
constexpr std::int32_t kGroups = ops::kMqaKvGroups;
constexpr std::int32_t kKvRows = 2 * kDim;

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

// The FP8 KV rule of one 128-value group, from the contract: the exact exponent of the FP32
// quotient amax / 448 rounded up, 0 for a zero group, clamped below at -127, and RNE saturating
// E4M3FN codes of x / 2^e.
struct GroupCodes {
    std::uint8_t scale         = 0;
    std::uint8_t codes[kGroup] = {};
};

GroupCodes quantize_group(const float* x) {
    float amax = 0.0F;
    for (int i = 0; i < kGroup; ++i) { amax = std::max(amax, std::abs(x[i])); }
    int exponent = 0;
    if (amax != 0.0F) {
        const float ratio    = amax / 448.0F;
        const float mantissa = std::frexp(ratio, &exponent);
        if (mantissa == 0.5F) { --exponent; }
        exponent = std::max(exponent, -127);
    }
    GroupCodes out;
    out.scale = static_cast<std::uint8_t>(exponent + 127);
    for (int i = 0; i < kGroup; ++i) {
        out.codes[i] = moe_a8::e4m3fn_round(std::ldexp(x[i], -exponent));
    }
    return out;
}

struct HostCache {
    std::vector<std::uint8_t> k_codes, v_codes, k_scales, v_scales;

    explicit HostCache(std::int32_t capacity)
        : k_codes(static_cast<std::size_t>(kDim) * capacity),
          v_codes(static_cast<std::size_t>(kDim) * capacity),
          k_scales(static_cast<std::size_t>(kGroups) * capacity),
          v_scales(static_cast<std::size_t>(kGroups) * capacity) {}
};

void quantize_into(const std::vector<float>& kv, std::int32_t first_position, std::int32_t tokens,
                   HostCache& cache) {
    for (std::int32_t t = 0; t < tokens; ++t) {
        const auto position =
            static_cast<std::size_t>(first_position) + static_cast<std::size_t>(t);
        for (int plane = 0; plane < 2; ++plane) {
            for (int g = 0; g < kGroups; ++g) {
                const GroupCodes group = quantize_group(&kv[static_cast<std::size_t>(t) * kKvRows +
                                                            static_cast<std::size_t>(plane) * kDim +
                                                            static_cast<std::size_t>(g) * kGroup]);
                auto& codes            = plane == 0 ? cache.k_codes : cache.v_codes;
                auto& scales           = plane == 0 ? cache.k_scales : cache.v_scales;
                scales[position * kGroups + g] = group.scale;
                std::copy(group.codes, group.codes + kGroup,
                          codes.begin() +
                              static_cast<std::ptrdiff_t>(position * kDim +
                                                          static_cast<std::size_t>(g) * kGroup));
            }
        }
    }
}

double decoded(const std::vector<std::uint8_t>& codes, const std::vector<std::uint8_t>& scales,
               std::size_t position, int d) {
    return moe_a8::e4m3fn_value(codes[position * kDim + d]) *
           std::ldexp(1.0, static_cast<int>(scales[position * kGroups + d / kGroup]) - 127);
}

// Key/value rows: uniform values whose 128-value groups span 1e-3 to 1e2 in magnitude, so the
// scale exponents vary across groups and positions; every 97th group is zero.
std::vector<float> make_kv(std::int32_t tokens, std::uint32_t seed) {
    std::vector<float> kv(static_cast<std::size_t>(kKvRows) * tokens);
    fill_uniform(kv, seed, -1.0F, 1.0F);
    for (std::size_t group = 0; group < kv.size() / kGroup; ++group) {
        const float magnitude =
            group % 97 == 5 ? 0.0F : std::pow(10.0F, static_cast<float>(group % 6) - 3.0F);
        for (int i = 0; i < kGroup; ++i) { kv[group * kGroup + i] *= magnitude; }
    }
    round_to_bf16(kv);
    return kv;
}

struct DeviceCache {
    GuardedDeviceBuffer k_codes, v_codes, k_scales, v_scales;
    ops::MqaFp8Cache view;

    explicit DeviceCache(std::int32_t capacity)
        : k_codes(static_cast<std::size_t>(kDim) * capacity),
          v_codes(static_cast<std::size_t>(kDim) * capacity),
          k_scales(static_cast<std::size_t>(kGroups) * capacity),
          v_scales(static_cast<std::size_t>(kGroups) * capacity),
          view{Tensor(k_codes.data(), DType::U8, {kDim, capacity}),
               Tensor(v_codes.data(), DType::U8, {kDim, capacity}),
               Tensor(k_scales.data(), DType::U8, {kGroups, capacity}),
               Tensor(v_scales.data(), DType::U8, {kGroups, capacity})} {
        k_codes.fill(0);
        v_codes.fill(0);
        k_scales.fill(0);
        v_scales.fill(0);
    }

    int verify(const std::string& label, const HostCache& expected) const {
        int failures = 0;
        failures += verify_exact((label + " k codes").c_str(),
                                 from_device<std::uint8_t>(k_codes.data(), expected.k_codes.size()),
                                 expected.k_codes);
        failures += verify_exact((label + " v codes").c_str(),
                                 from_device<std::uint8_t>(v_codes.data(), expected.v_codes.size()),
                                 expected.v_codes);
        failures +=
            verify_exact((label + " k scales").c_str(),
                         from_device<std::uint8_t>(k_scales.data(), expected.k_scales.size()),
                         expected.k_scales);
        failures +=
            verify_exact((label + " v scales").c_str(),
                         from_device<std::uint8_t>(v_scales.data(), expected.v_scales.size()),
                         expected.v_scales);
        failures += k_codes.verify_guards(label + " k codes");
        failures += v_codes.verify_guards(label + " v codes");
        failures += k_scales.verify_guards(label + " k scales");
        failures += v_scales.verify_guards(label + " v scales");
        return failures;
    }
};

void append(DeviceCache& cache, const std::vector<float>& kv, std::int32_t first_position,
            std::int32_t tokens) {
    const auto bits = encode_bf16(kv);
    GuardedDeviceBuffer device_kv(bits.size() * sizeof(std::uint16_t));
    device_kv.copy_from_host(bits.data(), device_kv.bytes());
    const Tensor kv_tensor(device_kv.data(), DType::BF16, {kKvRows, tokens});
    ops::mqa_fp8_kv_append(kv_tensor, first_position, cache.view, nullptr);
    cuda_synchronize();
}

// Prefill `context` positions in two appends (exercising a nonzero first position), then attend
// `tokens` queries at positions [context - tokens, context). query_scale sharpens the softmax.
int attention_case(std::int32_t context, std::int32_t tokens, float query_scale,
                   std::uint32_t seed) {
    const std::string label = "mqa_fp8_attention context " + std::to_string(context) +
                              " T=" + std::to_string(tokens) + " q x" + std::to_string(query_scale);
    const std::int32_t capacity = context + 5;
    DeviceCache cache(capacity);
    HostCache expected_cache(capacity);
    const std::int32_t first_append = context / 3;
    const auto kv_first             = make_kv(first_append, seed);
    const auto kv_second            = make_kv(context - first_append, seed + 1);
    if (first_append > 0) {
        append(cache, kv_first, 0, first_append);
        quantize_into(kv_first, 0, first_append, expected_cache);
    }
    append(cache, kv_second, first_append, context - first_append);
    quantize_into(kv_second, first_append, context - first_append, expected_cache);
    int failures = cache.verify(label, expected_cache);

    std::vector<float> q(static_cast<std::size_t>(kDim) * kHeads * tokens);
    fill_uniform(q, seed + 2, -query_scale, query_scale);
    round_to_bf16(q);
    const std::int32_t first_position = context - tokens;

    std::vector<double> expected(q.size());
    std::vector<double> scores(static_cast<std::size_t>(context));
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::int32_t visible = first_position + t + 1;
        for (std::int32_t h = 0; h < kHeads; ++h) {
            const float* query = &q[(static_cast<std::size_t>(t) * kHeads + h) * kDim];
            double maximum     = -std::numeric_limits<double>::infinity();
            for (std::int32_t p = 0; p < visible; ++p) {
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    dot += static_cast<double>(query[d]) * decoded(expected_cache.k_codes,
                                                                   expected_cache.k_scales,
                                                                   static_cast<std::size_t>(p), d);
                }
                scores[static_cast<std::size_t>(p)] = dot / 16.0;
                maximum = std::max(maximum, scores[static_cast<std::size_t>(p)]);
            }
            double total = 0.0;
            for (std::int32_t p = 0; p < visible; ++p) {
                scores[static_cast<std::size_t>(p)] =
                    std::exp(scores[static_cast<std::size_t>(p)] - maximum);
                total += scores[static_cast<std::size_t>(p)];
            }
            for (int d = 0; d < kDim; ++d) {
                double sum = 0.0;
                for (std::int32_t p = 0; p < visible; ++p) {
                    sum += scores[static_cast<std::size_t>(p)] *
                           decoded(expected_cache.v_codes, expected_cache.v_scales,
                                   static_cast<std::size_t>(p), d);
                }
                expected[(static_cast<std::size_t>(t) * kHeads + h) * kDim + d] = sum / total;
            }
        }
    }

    const auto q_bits = encode_bf16(q);
    GuardedDeviceBuffer device_q(q_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(q_bits.size() * sizeof(std::uint16_t));
    device_q.copy_from_host(q_bits.data(), device_q.bytes());
    const Tensor q_tensor(device_q.data(), DType::BF16, {kDim, kHeads, tokens});
    Tensor out_tensor(device_out.data(), DType::BF16, {kDim, kHeads, tokens});
    WorkspaceArena workspace(ops::mqa_fp8_attention_workspace_bytes());
    ops::mqa_fp8_attention(q_tensor, cache.view, first_position, out_tensor, workspace, nullptr);
    cuda_synchronize();

    // One BF16 output rounding (2^-8 relative) over FP32 scores, exponentials and sums; outputs
    // that average values of mixed sign toward zero carry the FP32 error of the value magnitudes
    // (up to 1e2 here), which the absolute term bounds.
    const PointwiseCriterion criterion{/*absolute*/ 2.0e-4, /*relative*/ 3.92e-3};
    failures += verify_pointwise(label, from_device_bf16(device_out.data(), expected.size()),
                                 expected, criterion);
    failures += device_out.verify_guards(label + " out");
    return failures;
}

// A zero key row and a clamped group: magnitudes below 2^-127 * 448 take exponent -127.
int codec_edge_case() {
    const std::string label = "mqa_fp8_kv_append edges";
    std::vector<float> kv(static_cast<std::size_t>(kKvRows) * 2, 0.0F);
    for (int i = 0; i < kGroup; ++i) {
        kv[static_cast<std::size_t>(kDim) + i] = std::ldexp(static_cast<float>(i % 7) - 3.0F, -129);
        kv[static_cast<std::size_t>(kKvRows) + i]       = 448.0F * static_cast<float>(i % 3);
        kv[static_cast<std::size_t>(kKvRows) + 300 + i] = -1.0e30F * static_cast<float>(i % 5);
    }
    round_to_bf16(kv);
    DeviceCache cache(4);
    HostCache expected(4);
    append(cache, kv, 1, 2);
    quantize_into(kv, 1, 2, expected);
    return cache.verify(label, expected);
}

int invalid_argument_cases() {
    DeviceCache cache(8);
    GuardedDeviceBuffer buffer(static_cast<std::size_t>(kDim) * kHeads * 4 * 2);
    int failures = 0;
    failures += expect_invalid_argument(
        [&] {
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 4});
            ops::mqa_fp8_kv_append(kv, 5, cache.view, nullptr);
        },
        "mqa_fp8_kv_append accepted positions past the capacity");
    failures += expect_invalid_argument(
        [&] {
            const Tensor q(buffer.data(), DType::BF16, {kDim, kHeads, 2});
            Tensor out(cache.k_codes.data(), DType::BF16, {kDim, kHeads, 2});
            WorkspaceArena workspace(ops::mqa_fp8_attention_workspace_bytes());
            ops::mqa_fp8_attention(q, cache.view, 0, out, workspace, nullptr);
        },
        "mqa_fp8_attention accepted an output inside the cache");
    failures += expect_invalid_argument(
        [&] {
            ops::MqaFp8Cache aliased = cache.view;
            aliased.v_codes          = aliased.k_codes;
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 1});
            ops::mqa_fp8_kv_append(kv, 0, aliased, nullptr);
        },
        "mqa_fp8_kv_append accepted aliased cache planes");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures = 0;
        if (sanitizer_scope(argc, argv)) {
            failures += attention_case(40, 3, 1.0F, 71U);
        } else {
            failures += codec_edge_case();
            failures += attention_case(1, 1, 1.0F, 3U);
            failures += attention_case(37, 37, 1.0F, 5U);
            failures += attention_case(300, 300, 1.0F, 7U);
            failures += attention_case(301, 1, 1.0F, 11U);
            failures += attention_case(70, 16, 8.0F, 13U);
            failures += attention_case(2048, 1, 4.0F, 17U);
            // Eight splits of eight tiles, the last ragged, and splits past early tokens' ends.
            failures += attention_case(2000, 40, 2.0F, 19U);
            failures += invalid_argument_cases();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mqa_attention\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "mqa_attention: " << error.what() << '\n';
        return 1;
    }
}
