// rescore_logits against a host oracle that sorts each column: the chosen tokens and every logit,
// bit for bit. Weights and inputs are small multiples of powers of two, so that every sum is exact
// in FP32 and only the final rounding to BF16 remains.

#include "ninfer/ops/rescore_logits.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

using Bits  = std::vector<std::uint16_t>;
using Words = std::vector<std::uint32_t>;

struct Shape {
    std::int32_t physical_rows;
    std::int32_t token_domain;
    std::int32_t inputs;
    std::int32_t columns;
};

// Which tokens a masked case allows, per configuration and column of it.
struct Masks {
    std::int32_t columns_per_config = 1;
    // Per configuration; an empty entry has no bitset, so that all tokens are eligible.
    std::vector<Words> words;
    std::int32_t stride = 0;
};

const std::uint32_t* column_words(const Masks* masks, std::int32_t column) {
    const Words& words = masks->words[static_cast<std::size_t>(column / masks->columns_per_config)];
    if (words.empty()) { return nullptr; }
    return words.data() + static_cast<std::ptrdiff_t>(column % masks->columns_per_config) *
                              static_cast<std::ptrdiff_t>(masks->stride);
}

Bits oracle(const Shape& shape, const Bits& x, const Bits& weight, const Bits& logits,
            const Masks* masks, std::size_t& replaced) {
    Bits expected = logits;
    replaced      = 0;
    for (std::int32_t column = 0; column < shape.columns; ++column) {
        const std::uint32_t* words = masks == nullptr ? nullptr : column_words(masks, column);
        const std::size_t base =
            static_cast<std::size_t>(column) * static_cast<std::size_t>(shape.physical_rows);
        std::vector<std::int32_t> eligible;
        std::vector<float> values;
        for (std::int32_t token = 0; token < shape.token_domain; ++token) {
            if (words != nullptr && ((words[token / 32] >> (token % 32)) & 1U) == 0U) { continue; }
            eligible.push_back(token);
            values.push_back(bf16_to_f32(logits[base + static_cast<std::size_t>(token)]));
        }
        std::vector<float> sorted = values;
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        const auto limit = static_cast<std::size_t>(ops::kRescoreMaxTokens);
        const float cut =
            sorted.size() <= limit ? -std::numeric_limits<float>::infinity() : sorted[limit];
        for (std::size_t i = 0; i < eligible.size(); ++i) {
            if (!(values[i] > cut)) { continue; }
            double sum       = 0.0;
            const auto token = static_cast<std::size_t>(eligible[i]);
            const auto k     = static_cast<std::size_t>(shape.inputs);
            for (std::size_t j = 0; j < k; ++j) {
                sum +=
                    static_cast<double>(bf16_to_f32(weight[token * k + j])) *
                    static_cast<double>(bf16_to_f32(x[static_cast<std::size_t>(column) * k + j]));
            }
            expected[base + token] = f32_to_bf16(static_cast<float>(sum));
            ++replaced;
        }
    }
    return expected;
}

Bits multiples(std::size_t count, int largest, float unit, std::mt19937& random) {
    std::uniform_int_distribution<int> pick(-largest, largest);
    Bits out(count);
    for (std::uint16_t& value : out) {
        value = f32_to_bf16(static_cast<float>(pick(random)) * unit);
    }
    return out;
}

int run(const std::string& name, const Shape& shape,
        const std::function<float(std::mt19937&)>& draw, const Masks* masks = nullptr) {
    std::mt19937 random(static_cast<std::uint32_t>(shape.columns * 31 + shape.inputs));
    const auto k       = static_cast<std::size_t>(shape.inputs);
    const auto rows    = static_cast<std::size_t>(shape.physical_rows);
    const auto columns = static_cast<std::size_t>(shape.columns);
    const Bits x       = multiples(k * columns, 4, 0.125F, random);
    const Bits weight  = multiples(k * rows, 3, 0.25F, random);
    Bits logits(rows * columns);
    for (std::uint16_t& value : logits) { value = f32_to_bf16(draw(random)); }
    std::size_t replaced = 0;
    const Bits expected  = oracle(shape, x, weight, logits, masks, replaced);

    const DeviceBuffer device_x      = to_device(x);
    const DeviceBuffer device_weight = to_device(weight);
    const DeviceBuffer device_logits = to_device(logits);
    std::vector<DeviceBuffer> device_words;
    std::optional<DeviceBuffer> device_configs;
    if (masks != nullptr) {
        std::vector<ops::SamplingConfig> configs(masks->words.size());
        for (std::size_t i = 0; i < configs.size(); ++i) {
            if (masks->words[i].empty()) { continue; }
            device_words.push_back(to_device(masks->words[i]));
            configs[i].allowed_token_words =
                static_cast<const std::uint32_t*>(device_words.back().p);
            configs[i].allowed_token_column_stride = masks->stride;
        }
        device_configs.emplace(to_device(configs));
    }
    Tensor out(device_logits.p, DType::BF16, {shape.physical_rows, shape.columns});
    WorkspaceArena workspace(
        ops::rescore_logits_workspace_bytes(shape.token_domain, shape.columns));
    ops::rescore_logits(Tensor(device_x.p, DType::BF16, {shape.inputs, shape.columns}),
                        Tensor(device_weight.p, DType::BF16, {shape.inputs, shape.physical_rows}),
                        shape.token_domain,
                        device_configs ? static_cast<const ops::SamplingConfig*>(device_configs->p)
                                       : nullptr,
                        masks == nullptr ? 1 : masks->columns_per_config, out, workspace, nullptr);
    cuda_synchronize();
    const Bits got        = from_device<std::uint16_t>(device_logits, logits.size());
    const auto difference = std::mismatch(got.begin(), got.end(), expected.begin());
    const bool same       = difference.first == got.end();
    std::cout << (same ? "ok " : "FAIL ") << name << ": " << shape.columns << " columns, "
              << replaced << " logits replaced";
    if (!same) {
        const auto at = static_cast<std::size_t>(difference.first - got.begin());
        std::cout << "; first difference at token " << at % rows << " of column " << at / rows
                  << ": " << bf16_to_f32(got[at]) << ", not " << bf16_to_f32(expected[at])
                  << ", from " << bf16_to_f32(logits[at]);
    }
    std::cout << '\n';
    return same ? 0 : 1;
}

float normal(std::mt19937& random) { return std::normal_distribution<float>(0.0F, 2.9F)(random); }

// A bitset of `columns` columns with `count` random tokens each.
Words random_words(std::int32_t domain, std::int32_t columns, std::int32_t count,
                   std::uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_int_distribution<std::int32_t> pick(0, domain - 1);
    const std::int32_t stride = domain / 32;
    Words words(static_cast<std::size_t>(stride) * static_cast<std::size_t>(columns));
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int32_t token = pick(random);
            words[static_cast<std::size_t>(column) * static_cast<std::size_t>(stride) +
                  static_cast<std::size_t>(token / 32)] |= 1U << (token % 32);
        }
    }
    return words;
}

// Bitsets that allow exactly `count` tokens per column, spread over the domain.
Words spread_words(std::int32_t domain, std::int32_t columns, std::int32_t count) {
    const std::int32_t stride = domain / 32;
    Words words(static_cast<std::size_t>(stride) * static_cast<std::size_t>(columns));
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int32_t token = i * (domain / count) + column;
            words[static_cast<std::size_t>(column) * static_cast<std::size_t>(stride) +
                  static_cast<std::size_t>(token / 32)] |= 1U << (token % 32);
        }
    }
    return words;
}

int run_masks(std::int32_t domain, std::int32_t inputs) {
    constexpr std::int32_t kWidth = 3;
    const std::int32_t stride     = domain / 32;
    // Few allowed tokens, no bitset, a few more than the limit, most of the domain, exactly the
    // limit and one more.
    const Masks own{.columns_per_config = kWidth,
                    .words  = {random_words(domain, kWidth, 5, 1),
                               {},
                               random_words(domain, kWidth, ops::kRescoreMaxTokens + 8, 2),
                               random_words(domain, kWidth, domain * 2, 3),
                               spread_words(domain, kWidth, ops::kRescoreMaxTokens),
                               spread_words(domain, kWidth, ops::kRescoreMaxTokens + 1)},
                    .stride = stride};
    // One bitset for all columns of a configuration.
    const Masks shared{
        .columns_per_config = kWidth, .words = {random_words(domain, 1, 400, 4)}, .stride = 0};
    return run("own masks", {domain, domain, inputs, 6 * kWidth}, normal, &own) +
           run(
               "negative logits under masks", {domain, domain, inputs, 6 * kWidth},
               [](std::mt19937& random) { return -20.0F - std::fabs(normal(random)); }, &own) +
           run("a shared mask", {domain, domain, inputs, kWidth}, normal, &shared);
}

int run_distributions(const Shape& shape) {
    int failures = 0;
    failures += run("normal", shape, normal);
    failures += run("coarse values", shape, [](std::mt19937& random) {
        return std::round(normal(random)); // thousands of equal logits, and zeros of both signs
    });
    failures += run("negative", shape,
                    [](std::mt19937& random) { return -0.001F - std::fabs(normal(random)); });
    // More tokens at the maximum than the limit: none is replaced.
    failures += run("flat", shape, [](std::mt19937&) { return 1.5F; });
    failures += run("tiny to huge", shape, [](std::mt19937& random) {
        return std::ldexp(normal(random), std::uniform_int_distribution<int>(-120, 100)(random));
    });
    return failures;
}

template <class F>
int rejects(const char* name, F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return 0; }
    std::cout << "FAIL " << name << " was accepted\n";
    return 1;
}

int run_rejections() {
    const DeviceBuffer storage(std::size_t{1} << 20);
    auto* const base = static_cast<std::byte*>(storage.p);
    WorkspaceArena workspace(ops::rescore_logits_workspace_bytes(256, 1));
    const Tensor x(base, DType::BF16, {256, 1});
    const Tensor weight(base + 4096, DType::BF16, {256, 256});
    Tensor logits(base + 262144, DType::BF16, {256, 1});
    Tensor inside_weight(base + 4096, DType::BF16, {256, 1});
    const auto call = [&](const Tensor& input, const Tensor& matrix, std::int32_t domain,
                          Tensor& out) {
        ops::rescore_logits(input, matrix, domain, nullptr, 1, out, workspace, nullptr);
    };
    return rejects("a domain beyond the rows", [&] { call(x, weight, 512, logits); }) +
           rejects("a domain of 40 tokens", [&] { call(x, weight, 40, logits); }) +
           rejects("an overlap", [&] { call(x, weight, 256, inside_weight); }) +
           rejects("another input width",
                   [&] { call(Tensor(base, DType::BF16, {512, 1}), weight, 256, logits); });
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) { return 77; }
    try {
        // The model's domain with a narrow weight, and the model's input width.
        constexpr std::int32_t kDomain = 262144;
        int failures                   = 0;
        if (sanitizer_scope(argc, argv)) {
            failures += run("normal", {kDomain, kDomain, 256, 4}, normal);
            failures += run_masks(8192, 256);
        } else {
            for (const std::int32_t columns : {1, 12, 48}) {
                failures += run_distributions({kDomain, kDomain, 256, columns});
            }
            failures += run_distributions({8192, 8192, 3072, 5});
            failures += run("rows beyond the domain", {8200, 4128, 256, 3}, normal);
            failures += run("a domain below the limit", {256, 160, 256, 3}, normal);
            failures += run_masks(kDomain, 256);
            failures += run_rejections();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " rescore_logits\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
