// rmsnorm_i8g32: the FP64 rmsnorm of forward.py (the attention q_a norm at D = 1280, and the
// admitted range's edges) into BF16 and the I8G32 activation, including a grid-stride column count.

#include "ninfer/ops/rmsnorm.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

// An FP32 mean of squares over at most 8192 terms, an FP32 rsqrt and products, then one BF16
// rounding.
constexpr ReductionCriterion kBf16Criterion{0x1p-8, 0.0, 0x1p-7};
// The I8G32 codes: half a codec step plus the FP32 profile per element of a group; the scale
// within the FP32 profile of amax / 127.
constexpr double kProfile = 0x1p-14;
constexpr float kEps      = 1e-20F;

int run(int dim, int t, std::uint32_t seed) {
    const std::string label = "D=" + std::to_string(dim) + " T=" + std::to_string(t);
    std::vector<float> x(static_cast<std::size_t>(dim) * t);
    std::vector<float> w(static_cast<std::size_t>(dim));
    fill_uniform(x, seed, -1.0F, 1.0F);
    fill_uniform(w, seed + 1, 0.5F, 1.5F);
    for (std::size_t i = 0; i < x.size(); i += 97) { x[i] *= 20.0F; } // outliers
    for (int c = 0; c < t; c += 5) {                                  // column magnitudes vary
        for (int d = 0; d < dim; ++d) { x[static_cast<std::size_t>(c) * dim + d] *= 1e-3F; }
    }
    // Column 1 (when present) is all zero: y is zero, the codes zero and the scale zero.
    if (t > 1) {
        std::fill(x.begin() + dim, x.begin() + 2 * static_cast<std::ptrdiff_t>(dim), 0.0F);
    }

    std::vector<double> want(x.size());
    for (int c = 0; c < t; ++c) {
        double squares = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = x[static_cast<std::size_t>(c) * dim + d];
            squares += v * v;
        }
        const double r = 1.0 / std::sqrt(squares / dim + static_cast<double>(kEps));
        for (int d = 0; d < dim; ++d) {
            const std::size_t i = static_cast<std::size_t>(c) * dim + d;
            want[i]             = static_cast<double>(x[i]) * r * w[static_cast<std::size_t>(d)];
        }
    }

    DeviceBuffer dx = to_device(x);
    DeviceBuffer dw = to_device(w);
    GuardedDeviceBuffer bf16(x.size() * 2);
    GuardedDeviceBuffer codes(x.size());
    GuardedDeviceBuffer params(static_cast<std::size_t>(t) * (dim / 32) * 8);
    Tensor xt(dx.p, DType::FP32, {dim, t});
    Tensor wt(dw.p, DType::FP32, {dim});
    Tensor bt(bf16.data(), DType::BF16, {dim, t});
    ops::I8G32Activation y{Tensor(codes.data(), DType::I8, {32, t, dim / 32}),
                           Tensor(params.data(), DType::FP32, {2, t, dim / 32})};
    ops::rmsnorm_i8g32(xt, wt, kEps, &y, &bt, nullptr);
    cuda_check(cudaDeviceSynchronize(), "rmsnorm_i8g32");

    int failures = verify_reduction(label + " BF16", from_device_bf16(bf16.data(), x.size()), want,
                                    kBf16Criterion);
    std::vector<std::int8_t> c(x.size());
    codes.copy_to_host(c.data(), c.size());
    std::vector<float> p(static_cast<std::size_t>(t) * (dim / 32) * 2);
    params.copy_to_host(p.data(), p.size() * 4);
    for (int col = 0; col < t && failures == 0; ++col) {
        for (int g = 0; g < dim / 32 && failures == 0; ++g) {
            const std::size_t slot = static_cast<std::size_t>(g) * t + col;
            const std::size_t base =
                static_cast<std::size_t>(col) * dim + 32 * static_cast<std::size_t>(g);
            double amax  = 0.0;
            int code_sum = 0;
            for (std::size_t i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(want[base + i]));
                code_sum += c[slot * 32 + i];
            }
            const double scale = p[2 * slot];
            if (p[2 * slot + 1] != p[2 * slot] * static_cast<float>(code_sum) ||
                std::fabs(scale - amax / 127.0) > kProfile * amax / 127.0) {
                std::cerr << label << ": I8G32 scale or scaled sum mismatch at column " << col
                          << " group " << g << '\n';
                ++failures;
            }
            for (std::size_t i = 0; i < 32 && failures == 0; ++i) {
                if (scale == 0.0 && c[slot * 32 + i] != 0) {
                    std::cerr << label << ": nonzero code in a zero-scale group at column " << col
                              << '\n';
                    ++failures;
                }
                const double got = c[slot * 32 + i] * scale;
                if (std::fabs(got - want[base + i]) >
                    0.5 * scale * (1.0 + 0x1p-10) + kProfile * amax) {
                    std::cerr << label << ": I8G32 column " << col << " row "
                              << 32 * static_cast<std::size_t>(g) + i << " got " << got << " want "
                              << want[base + i] << '\n';
                    ++failures;
                }
            }
        }
    }
    // Each output alone matches the two-output call bit for bit.
    GuardedDeviceBuffer bf16_only(x.size() * 2);
    GuardedDeviceBuffer codes_only(x.size());
    GuardedDeviceBuffer params_only(p.size() * 4);
    Tensor bo(bf16_only.data(), DType::BF16, {dim, t});
    ops::I8G32Activation yo{Tensor(codes_only.data(), DType::I8, {32, t, dim / 32}),
                            Tensor(params_only.data(), DType::FP32, {2, t, dim / 32})};
    ops::rmsnorm_i8g32(xt, wt, kEps, nullptr, &bo, nullptr);
    ops::rmsnorm_i8g32(xt, wt, kEps, &yo, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "rmsnorm_i8g32 single outputs");
    const auto bytes = [](const GuardedDeviceBuffer& b, std::size_t n) {
        std::vector<std::uint8_t> v(n);
        b.copy_to_host(v.data(), n);
        return v;
    };
    failures += verify_exact((label + " BF16 alone").c_str(), bytes(bf16_only, x.size() * 2),
                             bytes(bf16, x.size() * 2));
    failures += verify_exact((label + " codes alone").c_str(), bytes(codes_only, x.size()),
                             bytes(codes, x.size()));
    failures += verify_exact((label + " params alone").c_str(), bytes(params_only, p.size() * 4),
                             bytes(params, p.size() * 4));
    return failures + bf16.verify_guards(label) + codes.verify_guards(label) +
           params.verify_guards(label) + bf16_only.verify_guards(label) +
           codes_only.verify_guards(label) + params_only.verify_guards(label);
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    const bool sanitizer = sanitizer_scope(argc, argv);
    int failures         = 0;
    try {
        if (sanitizer) {
            failures += run(1280, 3, 11U);
            failures += run(256, 4097, 7U); // columns reuse a CTA's shared memory
        } else {
            for (const int t : {1, 2, 9, 64}) { failures += run(1280, t, 100U + t); }
            failures += run(256, 4100, 7U); // more columns than the grid
            failures += run(8192, 5, 9U);
            failures += run(512, 17, 13U);
        }
    } catch (const std::exception& error) {
        std::cerr << "rmsnorm_i8g32: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " rmsnorm_i8g32\n";
    return failures == 0 ? 0 : 1;
}
