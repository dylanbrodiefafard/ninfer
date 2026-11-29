// i8g32_quantize: exact codec oracle (tests/ops/s8_a8_reference.h) at the DeepSeek-V4.1-Flash
// activation widths. Every code and group-parameter word compares bit for bit.

#include "ninfer/ops/i8g32_activation.h"

#include "ops/op_tester.h"
#include "ops/s8_a8_reference.h"
#include "ops/sanitizer_scope.h"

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

int run_case(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(k) * t);
    fill_uniform(v, seed, -6.0F, 6.0F);
    round_to_bf16(v);
    plant_edge_groups(v, k);
    const i8g32::HostActivation expected = i8g32::quantize(v, k, t);

    DeviceBuffer x = to_device_bf16(v);
    GuardedDeviceBuffer codes(static_cast<std::size_t>(k) * t);
    GuardedDeviceBuffer params(expected.params.size() * sizeof(float));
    codes.fill(0x5a);
    params.fill(0x5a);
    Tensor input(x.p, DType::BF16, {k, t});
    ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, k / 32}),
                             Tensor(params.data(), DType::FP32, {2, t, k / 32})};
    ops::i8g32_quantize(input, out, nullptr);
    cuda_synchronize();

    const std::string label = "i8g32_quantize K=" + std::to_string(k) + " T=" + std::to_string(t);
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

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (sanitizer_scope(argc, argv)) {
            failures += run_case(5120, 1, 11U);
            failures += run_case(32768, 73, 12U);
        } else {
            // The six activation widths of the integer-code projections; the 32768-row grouped
            // input stops at T = 512 to bound host memory (the mapping does not depend on T).
            for (const std::int32_t k : {1280, 2304, 5120, 6144, 8192, 32768}) {
                for (const std::int32_t t : {1, 3, 72, k == 32768 ? 512 : 4096}) {
                    failures += run_case(k, t, static_cast<std::uint32_t>(k + t));
                }
            }
            failures += run_case(32, 1, 5U);
        }
    } catch (const std::exception& error) {
        std::cerr << "i8g32_quantize: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " i8g32_quantize\n";
    return failures == 0 ? 0 : 1;
}
