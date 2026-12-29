// The error of the E4M3 tensor-core dot that dsa_index_select's wide scoring starts from. The PTX
// ISA promises single precision but leaves the order, the rounding and subnormal inputs open, so
// this test measures it: 128-feature dots accumulated by four m16n8k32 MMAs, as wide_score_kernel
// accumulates them, against the exact sums of the represented codes. The error must stay below half
// of the bound from which select_kernel decides what to score again (kDsaDotErrorBound), as a
// fraction of |query| * kDsaKeyNormBound. It prints the largest errors and the share of inexact
// dots.

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/launcher/dsa.h"
#include "ops/moe_a8_activation_reference.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kFeatures = 128;
constexpr int kQueries  = 16;
constexpr int kKeys     = 8;
constexpr int kTiles    = 4096;

// Grid (kTiles), block 32: CTA i forms the 16 x 8 dots of its query rows [i][16][128] and key rows
// [i][8][128] into dots[i][16][8]. Shared memory: the 24 rows. One __syncthreads separates the
// copies from the ldmatrix reads. Rows are 16-byte aligned.
__global__ void dot_kernel(const std::uint8_t* queries, const std::uint8_t* keys, float* dots) {
    __shared__ __align__(16) std::uint8_t query_rows[kQueries][kFeatures];
    __shared__ __align__(16) std::uint8_t key_rows[kKeys][kFeatures];
    const int lane = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x);
    const auto* q  = reinterpret_cast<const std::uint32_t*>(queries) +
                     static_cast<std::int64_t>(tile) * kQueries * (kFeatures / 4);
    const auto* k  = reinterpret_cast<const std::uint32_t*>(keys) +
                     static_cast<std::int64_t>(tile) * kKeys * (kFeatures / 4);
    for (int i = lane; i < kQueries * kFeatures / 4; i += 32) {
        reinterpret_cast<std::uint32_t*>(&query_rows[0][0])[i] = q[i];
    }
    for (int i = lane; i < kKeys * kFeatures / 4; i += 32) {
        reinterpret_cast<std::uint32_t*>(&key_rows[0][0])[i] = k[i];
    }
    __syncthreads();
    float dot[4] = {};
#pragma unroll
    for (int step = 0; step < kFeatures / 32; ++step) {
        unsigned a[4];
        unsigned b[2];
        ops::ldmatrix_x4(a[0], a[1], a[2], a[3],
                         ops::smem_addr(query_rows[lane % 16] + 32 * step + lane / 16 * 16));
        ops::ldmatrix_x2(b[0], b[1],
                         ops::smem_addr(key_rows[lane % 8] + 32 * step + lane / 8 % 2 * 16));
        ops::mma_fp8_e4m3(dot[0], dot[1], dot[2], dot[3], a[0], a[1], a[2], a[3], b[0], b[1]);
    }
    float* const out = dots + static_cast<std::int64_t>(tile) * kQueries * kKeys;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[(lane / 4 + i / 2 * 8) * kKeys + 2 * (lane % 4) + i % 2] = dot[i];
    }
}

// The value of every finite code in units of 2^-9, of which each is an integer multiple.
std::array<std::int64_t, 256> code_units() {
    std::array<std::int64_t, 256> units{};
    for (int code = 0; code < 256; ++code) {
        if ((code & 0x7F) == 0x7F) { continue; }
        units[static_cast<std::size_t>(code)] = static_cast<std::int64_t>(
            std::ldexp(moe_a8::e4m3fn_value(static_cast<std::uint8_t>(code)), 9));
    }
    return units;
}

enum class Codes : std::uint8_t { Normal, Uniform, Subnormal, Cancelling, Correlated };

std::vector<std::uint8_t> make_rows(int rows, Codes kind, bool key, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0, 110.0);
    std::uniform_int_distribution<int> any(0, 0x7E);
    std::uniform_int_distribution<int> small(0, 9);
    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * kFeatures);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const int sign = coin(generator) << 7;
        int magnitude  = 0;
        switch (kind) {
        case Codes::Normal:
        case Codes::Correlated: {
            const double value = std::min(std::abs(normal(generator)), 448.0);
            while (magnitude < 0x7E &&
                   moe_a8::e4m3fn_value(static_cast<std::uint8_t>(magnitude + 1)) <= value) {
                ++magnitude;
            }
            break;
        }
        case Codes::Uniform:
        case Codes::Cancelling:
            magnitude = any(generator);
            break;
        case Codes::Subnormal:
            magnitude = i % 16 == 0 ? any(generator) : small(generator);
            break;
        }
        codes[i] = static_cast<std::uint8_t>(magnitude | sign);
        // Equal query features and opposite key features: every large product is taken back.
        if (kind == Codes::Cancelling && i % kFeatures >= kFeatures / 2 && i % 64 != 5) {
            codes[i] = static_cast<std::uint8_t>(codes[i - kFeatures / 2] ^ (key ? 0x80 : 0));
        }
    }
    return codes;
}

// Keys that resemble the queries of their tile, as those of the selected tokens do: key r is query
// 2r with every magnitude moved by at most two codes. All products are positive, so the sums reach
// the largest values the norms allow.
std::vector<std::uint8_t> correlated_keys(const std::vector<std::uint8_t>& queries,
                                          std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> step(-2, 2);
    std::vector<std::uint8_t> keys(std::size_t{kTiles} * kKeys * kFeatures);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const std::size_t row  = i / kFeatures;
        const std::size_t from = (row / kKeys * kQueries + 2 * (row % kKeys)) * kFeatures;
        const int code         = queries[from + i % kFeatures];
        keys[i] = static_cast<std::uint8_t>(std::clamp((code & 0x7F) + step(generator), 0, 0x7E) |
                                            (code & 0x80));
    }
    return keys;
}

int measure(const std::string& name, Codes kind, std::uint32_t seed) {
    const auto queries = make_rows(kTiles * kQueries, kind, false, seed);
    const auto keys = kind == Codes::Correlated ? correlated_keys(queries, seed + 1)
                                                : make_rows(kTiles * kKeys, kind, true, seed + 1);
    const DeviceBuffer device_queries = to_device(queries);
    const DeviceBuffer device_keys    = to_device(keys);
    const std::size_t count           = std::size_t{kTiles} * kQueries * kKeys;
    DeviceBuffer device_dots(count * sizeof(float));
    dot_kernel<<<kTiles, 32, 0, cudaStreamLegacy>>>(
        static_cast<const std::uint8_t*>(device_queries.p),
        static_cast<const std::uint8_t*>(device_keys.p), static_cast<float*>(device_dots.p));
    CUDA_CHECK(cudaGetLastError());
    cuda_synchronize();
    const auto dots     = from_device<float>(device_dots, count);
    const auto units    = code_units();
    double worst_bound  = 0.0;
    double worst_mass   = 0.0;
    std::size_t inexact = 0;
    std::size_t rounded = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t tile    = i / (kQueries * kKeys);
        const std::size_t row     = i % (kQueries * kKeys);
        const auto* q             = &queries[(tile * kQueries + row / kKeys) * kFeatures];
        const auto* k             = &keys[(tile * kKeys + row % kKeys) * kFeatures];
        std::int64_t sum          = 0;
        std::int64_t mass         = 0;
        std::int64_t query_square = 0;
        for (int f = 0; f < kFeatures; ++f) {
            const std::int64_t query   = units[q[f]];
            const std::int64_t product = query * units[k[f]];
            sum += product;
            mass += std::abs(product);
            query_square += query * query;
        }
        // The units are 2^-18; the sums stay below 2^43, exact in FP64.
        const double exact = std::ldexp(static_cast<double>(sum), -18);
        const double error = std::abs(static_cast<double>(dots[i]) - exact);
        if (!std::isfinite(dots[i])) {
            std::cerr << "dsa dot error " << name << ": a dot is not finite\n";
            return 1;
        }
        inexact += error != 0.0 ? 1U : 0U;
        rounded += static_cast<float>(exact) != dots[i] ? 1U : 0U;
        if (query_square > 0) {
            worst_bound = std::max(
                worst_bound, error / (std::ldexp(std::sqrt(static_cast<double>(query_square)), -9) *
                                      ops::detail::kDsaKeyNormBound));
        }
        if (mass > 0) {
            worst_mass = std::max(worst_mass, error / std::ldexp(static_cast<double>(mass), -18));
        }
    }
    const double limit = ops::detail::kDsaDotErrorBound / 2.0;
    std::cout << "dsa dot error " << name << ": largest " << worst_bound << " of the bound's sum ("
              << worst_bound / limit * 100.0 << "% of the limit), " << worst_mass
              << " of the absolute products; inexact "
              << static_cast<double>(inexact) / static_cast<double>(count)
              << ", not the exact sum rounded to FP32 "
              << static_cast<double>(rounded) / static_cast<double>(count) << '\n';
    if (worst_bound > limit) {
        std::cerr << "dsa dot error " << name << ": the error exceeds the limit " << limit << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures = measure("normal", Codes::Normal, 11U);
        failures += measure("uniform codes", Codes::Uniform, 13U);
        failures += measure("mostly subnormal", Codes::Subnormal, 17U);
        failures += measure("cancelling", Codes::Cancelling, 19U);
        failures += measure("correlated", Codes::Correlated, 23U);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dsa dot error\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dsa dot error: " << error.what() << '\n';
        return 1;
    }
}
