// i8g32_quantize: exact codec oracle (tests/ops/s8_a8_reference.h) at the DeepSeek-V4.1-Flash
// activation widths, for BF16 and FP32 inputs. Every code and group-parameter word compares bit
// for bit. clamped_swiglu_i8g32: the FP64 clamped SwiGLU, then the represented values against it
// within half a quantum plus the FP32 profile of h.

#include "ninfer/ops/clamped_swiglu.h"
#include "ninfer/ops/i8g32_activation.h"

#include "ops/op_tester.h"
#include "ops/s8_a8_reference.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

// Values exercising the codec boundaries, written into the first groups of column 0: an all-zero
// group, BF16 subnormals, round-half ties (amax 127 gives scale 1, so k + 0.5 quotients tie), a
// single outlier, and the largest finite BF16 magnitudes.
void plant_edge_groups(std::vector<float>& v, std::int32_t k) {
    const auto group = [&](int g) { return v.begin() + 32 * static_cast<std::ptrdiff_t>(g); };
    if (k < 32 * 5) { return; }
    std::fill(group(0), group(1), 0.0F);
    for (int i = 0; i < 32; ++i) {
        v[32 + i] = bf16_to_f32(static_cast<std::uint16_t>(((i & 1) << 15) | (1 + i)));
    }
    v[64] = 127.0F;
    for (int i = 1; i < 32; ++i) { v[64 + i] = static_cast<float>(i % 8) - 3.5F; }
    for (int i = 0; i < 32; ++i) { v[96 + i] = i == 7 ? -1000.0F : 0.001F * static_cast<float>(i); }
    for (int i = 0; i < 32; ++i) { v[128 + i] = bf16_to_f32(i % 2 == 0 ? 0x7F7FU : 0xFF7FU); }
}

enum class Input : std::uint8_t { Bf16, Fp32 };

int run_case(std::int32_t k, std::int32_t t, std::uint32_t seed, Input input = Input::Bf16) {
    std::vector<float> v(static_cast<std::size_t>(k) * t);
    fill_uniform(v, seed, -6.0F, 6.0F);
    if (input == Input::Bf16) { round_to_bf16(v); }
    plant_edge_groups(v, k);
    const i8g32::HostActivation expected = i8g32::quantize(v, k, t);

    DeviceBuffer x = input == Input::Bf16 ? to_device_bf16(v) : to_device_f32(v);
    GuardedDeviceBuffer codes(static_cast<std::size_t>(k) * t);
    GuardedDeviceBuffer params(expected.params.size() * sizeof(float));
    codes.fill(0x5a);
    params.fill(0x5a);
    Tensor values(x.p, input == Input::Bf16 ? DType::BF16 : DType::FP32, {k, t});
    ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, k / 32}),
                             Tensor(params.data(), DType::FP32, {2, t, k / 32})};
    ops::i8g32_quantize(values, out, nullptr);
    cuda_synchronize();

    const std::string label = std::string("i8g32_quantize ") +
                              (input == Input::Bf16 ? "BF16" : "FP32") + " K=" + std::to_string(k) +
                              " T=" + std::to_string(t);
    std::vector<std::int8_t> got_codes(expected.codes.size());
    codes.copy_to_host(got_codes.data(), got_codes.size());
    std::vector<std::uint32_t> got_params(expected.params.size());
    params.copy_to_host(got_params.data(), got_params.size() * sizeof(float));
    std::vector<std::uint32_t> want_params(expected.params.size());
    std::memcpy(want_params.data(), expected.params.data(), want_params.size() * sizeof(float));

    int failures = verify_exact((label + " codes").c_str(), got_codes, expected.codes);
    failures += verify_exact((label + " group parameters").c_str(), got_params, want_params);
    failures += codes.verify_guards(label + " codes");
    failures += params.verify_guards(label + " group parameters");
    return failures;
}

// clamped_swiglu_i8g32 against h = SiLU(min(g, 10)) clamp(u, -10, 10) in FP64. Each group's
// scale must equal its FP64 amax / 127 within the FP32 profile of h (expf, two products: a few
// ulps), and each represented value must lie within half a quantum of h plus that profile.
int run_swiglu_case(std::int32_t rows, std::int32_t t, std::uint32_t seed) {
    const std::size_t n = static_cast<std::size_t>(rows) * t;
    std::vector<float> gate(n), up(n);
    // Past both clamps on either side, so every branch of the formula is taken.
    fill_uniform(gate, seed, -14.0F, 14.0F);
    fill_uniform(up, seed + 1, -14.0F, 14.0F);
    std::fill(gate.begin(), gate.begin() + 32, 0.0F); // an all-zero group of column 0
    std::vector<double> h(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double g = std::min<double>(gate[i], 10.0);
        const double u = std::clamp<double>(up[i], -10.0, 10.0);
        h[i]           = g / (1.0 + std::exp(-g)) * u;
    }
    DeviceBuffer dg = to_device_f32(gate);
    DeviceBuffer du = to_device_f32(up);
    GuardedDeviceBuffer codes(n);
    GuardedDeviceBuffer params(n / 32 * 2 * sizeof(float));
    codes.fill(0x5a);
    params.fill(0x5a);
    ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, rows / 32}),
                             Tensor(params.data(), DType::FP32, {2, t, rows / 32})};
    ops::clamped_swiglu_i8g32(Tensor(dg.p, DType::FP32, {rows, t}),
                              Tensor(du.p, DType::FP32, {rows, t}), out, nullptr);
    cuda_synchronize();

    i8g32::HostActivation got;
    got.k = rows;
    got.t = t;
    got.codes.resize(n);
    got.params.resize(n / 32 * 2);
    codes.copy_to_host(got.codes.data(), n);
    params.copy_to_host(got.params.data(), got.params.size() * sizeof(float));
    const std::string label =
        "clamped_swiglu_i8g32 I=" + std::to_string(rows) + " T=" + std::to_string(t);
    constexpr double kProfile = 8.0 * std::numeric_limits<float>::epsilon();
    int failures              = 0;
    for (std::int32_t column = 0; column < t && failures < 8; ++column) {
        for (std::int32_t group = 0; group < rows / 32; ++group) {
            double amax = 0.0;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(h[static_cast<std::size_t>(column) * rows +
                                                  32 * static_cast<std::size_t>(group) + i]));
            }
            const double scale = got.scale(32 * group, column);
            if (std::fabs(scale - amax / 127.0) > kProfile * amax / 127.0 + 1e-30) {
                std::cerr << label << ": column " << column << " group " << group << " scale "
                          << scale << " expected " << amax / 127.0 << '\n';
                ++failures;
                continue;
            }
            for (int i = 0; i < 32; ++i) {
                const std::int32_t row = 32 * group + i;
                const double want      = h[static_cast<std::size_t>(column) * rows + row];
                if (std::fabs(got.value(row, column) - want) >
                    0.5 * scale * (1.0 + kProfile) + kProfile * std::fabs(want)) {
                    std::cerr << label << ": row " << row << " column " << column << " value "
                              << got.value(row, column) << " expected " << want << '\n';
                    ++failures;
                }
            }
        }
    }
    failures += codes.verify_guards(label + " codes");
    failures += params.verify_guards(label + " group parameters");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (sanitizer_scope(argc, argv)) {
            failures += run_case(5120, 1, 11U);
            failures += run_case(32768, 73, 12U);
            failures += run_case(8192, 5, 13U, Input::Fp32);
            failures += run_swiglu_case(2304, 3, 14U);
        } else {
            // The six activation widths of the integer-code projections; the 32768-row grouped
            // input stops at T = 512 to bound host memory (the mapping does not depend on T).
            for (const std::int32_t k : {1280, 2304, 5120, 6144, 8192, 32768}) {
                for (const std::int32_t t : {1, 3, 72, k == 32768 ? 512 : 4096}) {
                    failures += run_case(k, t, static_cast<std::uint32_t>(k + t));
                }
            }
            failures += run_case(32, 1, 5U);
            // FP32 inputs: the grouped output projection's [8192, T] result.
            for (const std::int32_t t : {1, 3, 4096}) {
                failures += run_case(8192, t, static_cast<std::uint32_t>(90 + t), Input::Fp32);
            }
            // The shared expert's intermediate.
            for (const std::int32_t t : {1, 3, 72, 4096}) {
                failures += run_swiglu_case(2304, t, static_cast<std::uint32_t>(70 + t));
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "i8g32_quantize: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " i8g32_quantize\n";
    return failures == 0 ? 0 : 1;
}
