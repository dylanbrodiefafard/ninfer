// engram_activation and engram_activation_gather: exact oracle of the IQ4_NL row decode into the
// I8G32 activation storage (codes = kvalues, scale = d, scaled_sum = FP32(d * sum codes)); staged
// rows and gathered rows from device and mapped pinned host tables. Every byte compares exactly.

#include "ninfer/ops/engram.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kRows       = 24;
constexpr int kRowBytes   = 144;
constexpr int kGroups     = 192;
constexpr int kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                             1,    13,   25,  38,  53,  69,  89,  113};

// A random IQ4_NL row; d is a random finite FP16 (including subnormals, zero and negatives).
void random_row(std::mt19937& rng, std::uint8_t* row) {
    for (int b = 0; b < 8; ++b) {
        std::uint16_t d = static_cast<std::uint16_t>(rng());
        if (((d >> 10) & 0x1F) == 0x1F) { d = static_cast<std::uint16_t>(d & 0x83FF); } // finite
        std::memcpy(row + static_cast<std::ptrdiff_t>(18) * b, &d, 2);
        for (int j = 0; j < 16; ++j) { row[18 * b + 2 + j] = static_cast<std::uint8_t>(rng()); }
    }
}

// Expected codes [192][T][32] and params [192][T][2] of the activation of `rows` (column-major
// 24 rows of 144 bytes per column).
void expected(const std::vector<std::uint8_t>& rows, int t, std::vector<std::int8_t>& codes,
              std::vector<float>& params) {
    codes.assign(static_cast<std::size_t>(t) * kGroups * 32, 0);
    params.assign(static_cast<std::size_t>(t) * kGroups * 2, 0.0F);
    for (int c = 0; c < t; ++c) {
        for (int g = 0; g < kGroups; ++g) {
            const std::uint8_t* block =
                rows.data() + static_cast<std::size_t>(c) * kRows * kRowBytes +
                static_cast<std::size_t>(g / 8) * kRowBytes + static_cast<std::size_t>(g % 8) * 18;
            std::uint16_t bits = 0;
            std::memcpy(&bits, block, 2);
            __half_raw raw{};
            raw.x                  = bits;
            const float d          = __half2float(__half(raw));
            int sum                = 0;
            const std::size_t slot = static_cast<std::size_t>(g) * t + c;
            for (int j = 0; j < 16; ++j) {
                const int lo              = kValues[block[2 + j] & 15];
                const int hi              = kValues[block[2 + j] >> 4];
                codes[slot * 32 + j]      = static_cast<std::int8_t>(lo);
                codes[slot * 32 + 16 + j] = static_cast<std::int8_t>(hi);
                sum += lo + hi;
            }
            params[slot * 2]     = d;
            params[slot * 2 + 1] = d * static_cast<float>(sum);
        }
    }
}

int compare(GuardedDeviceBuffer& codes, GuardedDeviceBuffer& params,
            const std::vector<std::int8_t>& want_codes, const std::vector<float>& want_params,
            const std::string& label) {
    std::vector<std::int8_t> got_codes(want_codes.size());
    codes.copy_to_host(got_codes.data(), got_codes.size());
    std::vector<std::uint32_t> got(want_params.size()), want(want_params.size());
    params.copy_to_host(got.data(), got.size() * 4);
    std::memcpy(want.data(), want_params.data(), want.size() * 4);
    return verify_exact((label + " codes").c_str(), got_codes, want_codes) +
           verify_exact((label + " params").c_str(), got, want) + codes.verify_guards(label) +
           params.verify_guards(label);
}

int run(int t, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::uint8_t> staged(static_cast<std::size_t>(t) * kRows * kRowBytes);
    for (int r = 0; r < t * kRows; ++r) {
        random_row(rng, staged.data() + static_cast<std::size_t>(r) * kRowBytes);
    }
    std::vector<std::int8_t> want_codes;
    std::vector<float> want_params;
    expected(staged, t, want_codes, want_params);
    int failures = 0;
    {
        DeviceBuffer d_rows = to_device(staged);
        GuardedDeviceBuffer codes(want_codes.size()), params(want_params.size() * 4);
        ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, kGroups}),
                                 Tensor(params.data(), DType::FP32, {2, t, kGroups})};
        ops::engram_activation(Tensor(d_rows.p, DType::U8, {kRows * kRowBytes, t}), out, nullptr);
        cuda_synchronize();
        failures += compare(codes, params, want_codes, want_params,
                            "engram_activation T=" + std::to_string(t));
    }
    // A table of 3 T rows holding the staged rows at shuffled indices, read from device memory
    // and from mapped pinned host memory.
    const int table_rows = 3 * t * kRows;
    std::vector<std::uint8_t> table(static_cast<std::size_t>(table_rows) * kRowBytes);
    for (int r = 0; r < table_rows; ++r) {
        random_row(rng, table.data() + static_cast<std::size_t>(r) * kRowBytes);
    }
    std::vector<std::int64_t> ids(static_cast<std::size_t>(t) * kRows);
    for (int i = 0; i < t * kRows; ++i) {
        ids[static_cast<std::size_t>(i)] = (static_cast<std::int64_t>(i) * 7 + 3) % table_rows;
    }
    std::vector<std::uint8_t> gathered(staged.size());
    for (int i = 0; i < t * kRows; ++i) {
        std::memcpy(gathered.data() + static_cast<std::size_t>(i) * kRowBytes,
                    table.data() +
                        static_cast<std::size_t>(ids[static_cast<std::size_t>(i)]) * kRowBytes,
                    kRowBytes);
    }
    expected(gathered, t, want_codes, want_params);
    DeviceBuffer d_ids = to_device(ids);
    for (const bool mapped : {false, true}) {
        DeviceBuffer d_table;
        void* host       = nullptr;
        const void* base = nullptr;
        if (mapped) {
            cuda_check(cudaHostAlloc(&host, table.size(), cudaHostAllocMapped), "cudaHostAlloc");
            std::memcpy(host, table.data(), table.size());
            void* device = nullptr;
            cuda_check(cudaHostGetDevicePointer(&device, host, 0), "cudaHostGetDevicePointer");
            base = device;
        } else {
            d_table = to_device(table);
            base    = d_table.p;
        }
        GuardedDeviceBuffer codes(want_codes.size()), params(want_params.size() * 4);
        ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, kGroups}),
                                 Tensor(params.data(), DType::FP32, {2, t, kGroups})};
        ops::engram_activation_gather(
            Tensor(const_cast<void*>(base), DType::U8, {kRowBytes, table_rows}),
            Tensor(d_ids.p, DType::I64, {kRows, t}), out, nullptr);
        cuda_synchronize();
        failures += compare(codes, params, want_codes, want_params,
                            std::string("engram_activation_gather ") +
                                (mapped ? "mapped " : "device ") + "T=" + std::to_string(t));
        if (host != nullptr) { cuda_check(cudaFreeHost(host), "cudaFreeHost"); }
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (sanitizer_scope(argc, argv)) {
            failures += run(3, 71U);
        } else {
            for (const int t : {1, 6, 73, 4096}) {
                failures += run(t, 70U + static_cast<std::uint32_t>(t));
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "engram_activation: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " engram_activation\n";
    return failures == 0 ? 0 : 1;
}
