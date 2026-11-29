#include "ninfer/ops/argmax.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::uint16_t kBf16PositiveZero = 0x0000;
constexpr std::uint16_t kBf16NegativeZero = 0x8000;
constexpr std::uint16_t kBf16NegativeInf  = 0xff80;
constexpr std::uint16_t kBf16Nan          = 0x7fc0;

// One column's eligibility: an allowed-token bitset (empty: unrestricted) and suppressed ids.
struct ColumnRule {
    std::vector<std::uint32_t> words;
    std::vector<std::int32_t> suppressed;
};

bool eligible(const ColumnRule* rule, std::int32_t row) {
    if (rule == nullptr) { return true; }
    if (!rule->words.empty() &&
        (rule->words[static_cast<std::size_t>(row / 32)] & (1u << (row % 32))) == 0u) {
        return false;
    }
    return std::find(rule->suppressed.begin(), rule->suppressed.end(), row) ==
           rule->suppressed.end();
}

// Independent exact oracle: the lowest-index maximum of float(BF16) over eligible rows in
// [0, valid_rows), ignoring NaN (+0 and -0 compare equal); -1 when nothing is eligible.
std::vector<std::int32_t> argmax_oracle(const std::uint16_t* logits, std::int32_t physical_rows,
                                        std::int32_t columns, std::int32_t valid_rows,
                                        const std::vector<ColumnRule>* rules = nullptr) {
    std::vector<std::int32_t> expected(static_cast<std::size_t>(columns), -1);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        const ColumnRule* rule =
            rules != nullptr ? &(*rules)[static_cast<std::size_t>(column)] : nullptr;
        std::int32_t best = -1;
        float best_value  = 0.0F;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            const float value = bf16_to_f32(logits[base + static_cast<std::size_t>(row)]);
            if (std::isnan(value) || !eligible(rule, row)) { continue; }
            if (best < 0 || value > best_value) {
                best       = row;
                best_value = value;
            }
        }
        expected[static_cast<std::size_t>(column)] = best;
    }
    return expected;
}

// Pseudo-random logits in [-24,24) with one planted structure per column (c % 6):
//   0 equal maxima straddling vector-tile quanta (rows 2047/2048 and 8191/8192);
//   1 a -0/+0 tie above an all-negative column;
//   2 a NaN above the true maximum;
//   3 an all -inf column;
//   4 the maximum on the last valid row, inside the final partial vector;
//   5 equal maxima on row 0 and the last valid row.
// Padding rows [valid_rows, physical_rows) hold 100, which must never win.
std::vector<std::uint16_t> make_planted_logits(std::int32_t physical_rows, std::int32_t columns,
                                               std::int32_t valid_rows) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        std::uint16_t* x = logits.data() + static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                        static_cast<std::uint32_t>(column + 1) * 1013904223u;
            x[row] = f32_to_bf16(-24.0F + static_cast<float>(mixed % 12288u) * (1.0F / 256.0F));
        }
        const auto at = [&](std::int32_t row) -> std::uint16_t& {
            return x[static_cast<std::size_t>(std::min(row, valid_rows - 1))];
        };
        switch (column % 6) {
        case 0:
            at(2047) = at(2048) = f32_to_bf16(40.0F);
            at(8191) = at(8192) = f32_to_bf16(40.0F);
            break;
        case 1:
            for (std::int32_t row = 0; row < valid_rows; ++row) {
                x[row] = f32_to_bf16(-1.0F - static_cast<float>(row % 7));
            }
            at(valid_rows / 3)     = kBf16NegativeZero;
            at(valid_rows / 3 * 2) = kBf16PositiveZero;
            break;
        case 2:
            at(valid_rows / 5)     = kBf16Nan;
            at(valid_rows / 5 * 4) = f32_to_bf16(50.0F);
            break;
        case 3:
            std::fill_n(x, valid_rows, kBf16NegativeInf);
            break;
        case 4:
            at(valid_rows - 1) = f32_to_bf16(60.0F);
            break;
        default:
            at(0) = at(valid_rows - 1) = f32_to_bf16(70.0F);
            break;
        }
        std::fill(x + valid_rows, x + physical_rows, f32_to_bf16(100.0F));
    }
    return logits;
}

// Rules that remove each column's unmasked winner through the bitset (a single cleared bit inside
// its 32-row word) and, on even columns, its runner-up through the suppressed list.
std::vector<ColumnRule> make_rules(const std::vector<std::uint16_t>& logits,
                                   std::int32_t physical_rows, std::int32_t columns,
                                   std::int32_t valid_rows) {
    const auto words = static_cast<std::size_t>((valid_rows + 31) / 32);
    std::vector<ColumnRule> rules(static_cast<std::size_t>(columns));
    const auto first = argmax_oracle(logits.data(), physical_rows, columns, valid_rows);
    for (std::int32_t column = 0; column < columns; ++column) {
        ColumnRule& rule = rules[static_cast<std::size_t>(column)];
        rule.words.assign(words, 0xffffffffu);
        const std::int32_t winner = first[static_cast<std::size_t>(column)];
        rule.words[static_cast<std::size_t>(winner / 32)] &= ~(1u << (winner % 32));
    }
    const auto second = argmax_oracle(logits.data(), physical_rows, columns, valid_rows, &rules);
    for (std::int32_t column = 0; column < columns; column += 2) {
        rules[static_cast<std::size_t>(column)].suppressed.push_back(
            second[static_cast<std::size_t>(column)]);
    }
    return rules;
}

// Device copies of per-column rules: config c owns column c (columns_per_config 1).
struct DeviceRules {
    DeviceBuffer words;
    DeviceBuffer configs;
};

DeviceRules upload_rules(const std::vector<ColumnRule>& rules) {
    const std::size_t stride = rules.front().words.size();
    std::vector<std::uint32_t> words;
    words.reserve(rules.size() * stride);
    for (const ColumnRule& rule : rules) {
        words.insert(words.end(), rule.words.begin(), rule.words.end());
    }
    DeviceRules device{.words = to_device(words), .configs = {}};
    std::vector<ops::SamplingConfig> configs(rules.size());
    for (std::size_t column = 0; column < rules.size(); ++column) {
        configs[column].allowed_token_words =
            static_cast<const std::uint32_t*>(device.words.p) + column * stride;
        configs[column].allowed_token_column_stride = static_cast<std::int32_t>(stride);
        configs[column].suppressed_token_count =
            static_cast<std::int32_t>(rules[column].suppressed.size());
        for (std::size_t i = 0; i < rules[column].suppressed.size(); ++i) {
            configs[column].suppressed_tokens[i] = rules[column].suppressed[i];
        }
    }
    device.configs = to_device(configs);
    return device;
}

int run_view(const Tensor& logits, std::int32_t valid_rows, const ops::SamplingConfig* configs,
             const std::vector<std::int32_t>& expected, const std::string& label) {
    const std::int32_t columns = logits.ne[1];
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(columns) * sizeof(std::int32_t));
    device_output.fill(0xcd);
    Tensor output(device_output.data(), DType::I32, {columns});
    if (configs != nullptr) {
        ops::argmax(logits, output, valid_rows, configs, 1, nullptr);
    } else {
        ops::argmax(logits, output, valid_rows, nullptr);
    }
    cuda_synchronize();
    int failures = verify_exact(
        label.c_str(),
        from_device<std::int32_t>(device_output.data(), static_cast<std::size_t>(columns)),
        expected);
    failures += device_output.verify_guards(label.c_str());
    return failures;
}

// Every column count in `counts` reduces the leading columns of one planted buffer, unmasked and
// with per-column rules; a column's result does not depend on how many columns run beside it.
int run_planted_sweep(std::int32_t physical_rows, std::int32_t valid_rows,
                      const std::vector<std::int32_t>& counts) {
    const std::int32_t columns = *std::max_element(counts.begin(), counts.end());
    const auto logits          = make_planted_logits(physical_rows, columns, valid_rows);
    const auto rules           = make_rules(logits, physical_rows, columns, valid_rows);
    const auto plain           = argmax_oracle(logits.data(), physical_rows, columns, valid_rows);
    const auto filtered = argmax_oracle(logits.data(), physical_rows, columns, valid_rows, &rules);
    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    const DeviceRules device_rules = upload_rules(rules);
    const auto* configs = static_cast<const ops::SamplingConfig*>(device_rules.configs.p);

    int failures = 0;
    for (const std::int32_t count : counts) {
        const Tensor view(device_logits.data(), DType::BF16, {physical_rows, count});
        const std::string label = "argmax rows=" + std::to_string(physical_rows) +
                                  " valid=" + std::to_string(valid_rows) +
                                  " T=" + std::to_string(count);
        failures +=
            run_view(view, valid_rows, nullptr,
                     std::vector<std::int32_t>(plain.begin(), plain.begin() + count), label);
        failures += run_view(view, valid_rows, configs,
                             std::vector<std::int32_t>(filtered.begin(), filtered.begin() + count),
                             label + " masked");
    }
    // A column slice of an aligned buffer keeps the vector route.
    if (columns > 20) {
        Tensor whole(device_logits.data(), DType::BF16, {physical_rows, columns});
        failures += run_view(whole.slice(1, 3, 17), valid_rows, nullptr,
                             std::vector<std::int32_t>(plain.begin() + 3, plain.begin() + 20),
                             "argmax column slice [3,20)");
    }
    failures +=
        verify_exact("argmax preserves logits",
                     from_device<std::uint16_t>(device_logits.data(), logits.size()), logits);
    failures += device_logits.verify_guards("argmax planted logits");
    return failures;
}

// A logits base that is 8- but not 16-byte aligned takes the scalar route.
int run_unaligned_base(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t columns) {
    constexpr std::size_t kOffsetElems = 4;
    const auto logits                  = make_planted_logits(physical_rows, columns, valid_rows);
    const auto expected = argmax_oracle(logits.data(), physical_rows, columns, valid_rows);
    GuardedDeviceBuffer device_logits((logits.size() + kOffsetElems) * sizeof(std::uint16_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t),
                                 kOffsetElems * sizeof(std::uint16_t));
    const Tensor view(static_cast<std::uint16_t*>(device_logits.data()) + kOffsetElems, DType::BF16,
                      {physical_rows, columns});
    return run_view(view, valid_rows, nullptr, expected,
                    "argmax 8-byte-aligned base T=" + std::to_string(columns));
}

// More columns than one grid's y extent: every later launch slice must map its configs from its
// column offset. Config c suppresses column c's own winner.
int run_column_offset_case() {
    constexpr std::int32_t physical_rows = 1032;
    constexpr std::int32_t valid_rows    = 1030;
    constexpr std::int32_t columns       = 65535 + 72;
    const auto logits                    = make_planted_logits(physical_rows, columns, valid_rows);
    const auto plain = argmax_oracle(logits.data(), physical_rows, columns, valid_rows);
    std::vector<ColumnRule> rules(static_cast<std::size_t>(columns));
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(columns));
    for (std::size_t column = 0; column < configs.size(); ++column) {
        rules[column].suppressed               = {plain[column]};
        configs[column].suppressed_token_count = 1;
        configs[column].suppressed_tokens[0]   = plain[column];
    }
    const auto expected = argmax_oracle(logits.data(), physical_rows, columns, valid_rows, &rules);
    const DeviceBuffer device_logits  = to_device(logits);
    const DeviceBuffer device_configs = to_device(configs);
    const Tensor view(device_logits.p, DType::BF16, {physical_rows, columns});
    return run_view(view, valid_rows, static_cast<const ops::SamplingConfig*>(device_configs.p),
                    expected, "argmax column offsets beyond one grid");
}

int run_suppressed_case(std::int32_t physical_rows, std::int32_t valid_rows, const char* label) {
    constexpr std::int32_t width  = 3;
    constexpr std::int32_t batch  = 2;
    constexpr std::int32_t tokens = width * batch;
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * tokens,
                                      f32_to_bf16(-20.0f));
    for (int column = 0; column < tokens; ++column) {
        const int suppressed      = column < width ? 11 : 17;
        const std::size_t base    = static_cast<std::size_t>(column) * physical_rows;
        logits[base + suppressed] = f32_to_bf16(9.0f);
        logits[base + 23]         = f32_to_bf16(8.0f);
    }
    for (int token = 0; token < valid_rows; ++token) {
        logits[static_cast<std::size_t>(token)] = f32_to_bf16(-INFINITY);
    }
    std::vector<ops::SamplingConfig> configs(batch);
    configs[0].suppressed_token_count = 2;
    configs[0].suppressed_tokens[0]   = 0;
    configs[0].suppressed_tokens[1]   = 11;
    configs[1].suppressed_token_count = 1;
    configs[1].suppressed_tokens[0]   = 17;

    DeviceBuffer device_logits  = to_device(logits);
    DeviceBuffer device_configs = to_device(configs);
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    Tensor logits_tensor(device_logits.p, DType::BF16, {physical_rows, tokens});
    Tensor output_tensor(device_output.data(), DType::I32, {tokens});
    ops::argmax(logits_tensor, output_tensor, valid_rows,
                static_cast<const ops::SamplingConfig*>(device_configs.p), width, nullptr);
    cuda_synchronize();

    std::vector<std::int32_t> expected(tokens, 23);
    expected[0]  = 1;
    int failures = verify_exact(
        label, from_device<std::int32_t>(device_output.data(), static_cast<std::size_t>(tokens)),
        expected);
    failures += device_output.verify_guards(label);
    return failures;
}

int column_masks(int physical, int domain) {
    constexpr int width = 6, batch = 2;
    const int stride              = (domain + 31) / 32 + 1;
    constexpr std::size_t columns = static_cast<std::size_t>(batch) * width;
    std::vector<std::uint32_t> masks(columns * stride, 0);
    std::vector<std::uint16_t> logits(columns * physical, f32_to_bf16(0));
    std::vector<std::int32_t> expected;
    for (int col = 0; col < batch * width; ++col) {
        const int token               = domain - 1 - col;
        const std::size_t mask_base   = static_cast<std::size_t>(col) * stride;
        const std::size_t logits_base = static_cast<std::size_t>(col) * physical;
        expected.push_back(token);
        masks[mask_base + token / 32] |= 1u << (token % 32);
        masks[mask_base] |= 1u << 8;
        logits[logits_base]     = f32_to_bf16(100);
        logits[logits_base + 8] = f32_to_bf16(90);
    }
    auto device_masks = to_device(masks);
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[row].allowed_token_words = static_cast<const std::uint32_t*>(device_masks.p) +
                                           static_cast<std::ptrdiff_t>(row) * width * stride;
        configs[row].allowed_token_column_stride = stride;
        configs[row].suppressed_token_count      = 1;
        configs[row].suppressed_tokens[0]        = 8;
    }
    auto device_logits  = to_device(logits);
    auto device_configs = to_device(configs);
    auto device_output  = to_device(std::vector<std::int32_t>(columns, -1));
    Tensor x(device_logits.p, DType::BF16, {physical, batch * width});
    Tensor y(device_output.p, DType::I32, {batch * width});
    ops::argmax(x, y, domain, static_cast<const ops::SamplingConfig*>(device_configs.p), width,
                nullptr);
    cuda_synchronize();
    return verify_exact("argmax per-node masks and row isolation",
                        from_device<std::int32_t>(device_output, expected.size()), expected);
}

std::vector<std::int32_t> column_range(std::int32_t first, std::int32_t last) {
    std::vector<std::int32_t> counts;
    for (std::int32_t count = first; count <= last; ++count) { counts.push_back(count); }
    return counts;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }

    int failures = 0;
    if (sanitizer_scope(argc, argv)) {
        // Each route once at its boundary shapes: single tile, vector (product vocabulary and
        // short list, unmasked and masked), and the scalar fallback.
        failures += run_planted_sweep(512, 500, {3});
        failures += run_planted_sweep(248320, 248077, {1, 9, 24});
        failures += run_planted_sweep(131072, 131072, {8});
        failures += run_unaligned_base(248320, 248077, 9);
        failures += run_unaligned_base(248077, 248077, 2);
    } else {
        // The product vocabulary of Qwen3.8-Flash-Next and the 27B verify head: every column
        // count up to the widest round (K7 x 12 lanes).
        failures += run_planted_sweep(248320, 248077, column_range(1, 96));
        // The 27B proposal-head short list.
        failures += run_planted_sweep(131072, 131072, {1, 8, 33});
        failures += run_planted_sweep(512, 500, {1, 6});
        failures += run_planted_sweep(1024, 1000, {1, 9, 15});
        failures += run_unaligned_base(248320, 248077, 13);
        failures += run_unaligned_base(248077, 248077, 1);
        failures += run_unaligned_base(248077, 248077, 37);
        failures += run_column_offset_case();
        failures += column_masks(1024, 1000);
        failures += column_masks(248320, 248077);
        failures += run_suppressed_case(1024, 1000, "argmax row-local suppressed tokens small");
        failures += run_suppressed_case(248320, 248077, "argmax row-local suppressed tokens tiled");
    }
    std::cout << (failures ? "FAIL" : "OK") << " argmax\n";
    return failures ? 1 : 0;
}
