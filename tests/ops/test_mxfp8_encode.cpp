// mxfp8_encode against a host oracle that follows the converter's rule in FP64: the scale by a
// search over the powers of two, and every code by a search over all finite E4M3FN values.

#include "ninfer/ops/mxfp8_encode.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

using Bits = std::vector<std::uint16_t>;

constexpr std::int32_t kColumns = 3072;
constexpr std::int32_t kGroup   = 32;

double e4m3(int code) {
    const int exponent = code >> 3;
    const int fraction = code & 7;
    return exponent == 0 ? std::ldexp(fraction, -9) : std::ldexp(8 + fraction, exponent - 10);
}

// The code of |value| / 2^exponent, nearest and ties to even, and the value's sign bit.
std::uint8_t encode(double value, bool negative, int exponent) {
    static const std::array<double, 127> kValues = [] {
        std::array<double, 127> values{};
        for (int code = 0; code < 127; ++code) {
            values.at(static_cast<std::size_t>(code)) = e4m3(code);
        }
        return values;
    }();
    const double scaled = std::ldexp(std::fabs(value), -exponent);
    int best            = 0;
    for (int code = 1; code < 127; ++code) {
        const double mine  = std::fabs(kValues.at(static_cast<std::size_t>(code)) - scaled);
        const double other = std::fabs(kValues.at(static_cast<std::size_t>(best)) - scaled);
        if (mine < other || (mine == other && code % 2 == 0)) { best = code; }
    }
    return static_cast<std::uint8_t>(best | (negative ? 0x80 : 0));
}

int scale_exponent(double amax) {
    if (amax == 0.0) { return 0; }
    int exponent = -200;
    while (std::ldexp(448.0, exponent) < amax) { ++exponent; }
    return exponent;
}

// Every finite BF16 magnitude in the format's range is the largest of some group; the others of the
// group are at most as large, mostly within the 20 binades below it, some far below or zero.
Bits make_matrix(std::int32_t rows) {
    std::mt19937 random(5);
    // Scale bytes 10 and 246: amax in (448 * 2^-118, 448 * 2^119]. BF16 values are 2 apart at 448.
    const std::uint16_t smallest = f32_to_bf16(std::ldexp(450.0F, -118));
    const std::uint16_t largest  = f32_to_bf16(std::ldexp(448.0F, 119));
    Bits out(static_cast<std::size_t>(rows) * kColumns);
    std::uint32_t next = smallest;
    for (std::size_t group = 0; group < out.size() / kGroup; ++group) {
        std::uint32_t amax = next;
        next               = next == largest ? smallest : next + 1;
        if (group % 1000 == 999) { amax = 0; }
        for (std::size_t i = 0; i < kGroup; ++i) {
            const std::uint32_t below = random() % 16 == 0
                                            ? random() % (amax + 1)
                                            : random() % (std::min(amax, 20U * 128U) + 1);
            out[group * kGroup + i] =
                static_cast<std::uint16_t>((amax - below) | ((random() & 1U) << 15U));
        }
        out[group * kGroup + random() % kGroup] =
            static_cast<std::uint16_t>(amax | ((random() & 1U) << 15U));
    }
    return out;
}

int compare(std::int32_t rows) {
    const Bits matrix         = make_matrix(rows);
    const DeviceBuffer weight = to_device(matrix);
    const std::size_t bytes   = ops::mxfp8_encoded_bytes(rows, kColumns);
    const DeviceBuffer storage(bytes);
    const Weight encoded = ops::mxfp8_encode(Tensor(weight.p, DType::BF16, {kColumns, rows}),
                                             {.data = storage.p, .bytes = bytes}, nullptr);
    const std::vector<std::uint8_t> codes = from_device<std::uint8_t>(encoded.qdata, matrix.size());
    const std::vector<std::uint8_t> scales =
        from_device<std::uint8_t>(encoded.scales, matrix.size() / kGroup);
    std::size_t wrong = 0;
    for (std::size_t group = 0; group < scales.size(); ++group) {
        double amax = 0.0;
        for (std::size_t i = 0; i < kGroup; ++i) {
            amax = std::max(
                amax, std::fabs(static_cast<double>(bf16_to_f32(matrix[group * kGroup + i]))));
        }
        const int exponent = scale_exponent(amax);
        wrong += scales[group] == exponent + 127 ? 0U : 1U;
        for (std::size_t i = 0; i < kGroup; ++i) {
            const std::uint16_t bits = matrix[group * kGroup + i];
            const std::uint8_t want  = encode(bf16_to_f32(bits), (bits & 0x8000U) != 0U, exponent);
            wrong += codes[group * kGroup + i] == want ? 0U : 1U;
        }
    }
    std::cout << (wrong == 0 ? "ok " : "FAIL ") << rows << " rows: " << wrong
              << " codes or scales differ\n";
    return wrong == 0 ? 0 : 1;
}

int rejects(const char* name, std::uint16_t value) {
    Bits matrix(static_cast<std::size_t>(kColumns), f32_to_bf16(1.0F));
    matrix[40]                = value;
    const DeviceBuffer weight = to_device(matrix);
    const DeviceBuffer storage(ops::mxfp8_encoded_bytes(1, kColumns));
    try {
        static_cast<void>(ops::mxfp8_encode(Tensor(weight.p, DType::BF16, {kColumns, 1}),
                                            {.data = storage.p, .bytes = storage.bytes}, nullptr));
    } catch (const std::invalid_argument&) { return 0; }
    std::cout << "FAIL " << name << " was accepted\n";
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) { return 77; }
    try {
        int failures = 0;
        // 330 rows hold every amax: 31,680 groups for about 30,340 values.
        failures += compare(sanitizer_scope(argc, argv) ? 8 : 330);
        failures += rejects("an infinite value", 0x7f80);
        failures += rejects("a NaN", 0x7fc0);
        failures += rejects("a value above the scale range", 0x7f7f);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mxfp8_encode\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
