// The output head of a mistral5-nano verification round, [262144, 3072], per number of columns:
// all logits from the BF16 matrix, against all from its MXFP8 copy with the best of every column
// rescored, and the same with a second selection under a token mask. Device time by events, median
// over the calls. Random weights and inputs; the matrices are larger than the L2 cache, so every
// call reads them from memory.

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/mxfp8_encode.h"
#include "ninfer/ops/rescore_logits.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <vector>

namespace {

using namespace ninfer;

constexpr std::int32_t kRows    = 262144;
constexpr std::int32_t kInputs  = 3072;
constexpr std::int32_t kWidest  = 48;
constexpr int kWarmUp           = 5;
constexpr int kCalls            = 41;
constexpr std::size_t kDistinct = 4096; // rows of random numbers, repeated with a shift

DeviceBuffer random_matrix(std::size_t rows, float deviation) {
    std::mt19937 random(3);
    std::normal_distribution<float> normal(0.0F, deviation);
    std::vector<std::uint16_t> values(kDistinct * kInputs);
    for (std::uint16_t& value : values) {
        value = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random)) >> 16U);
    }
    DeviceBuffer out(rows * kInputs * sizeof(std::uint16_t));
    const std::size_t block = values.size() * sizeof(std::uint16_t);
    for (std::size_t at = 0; at < out.bytes; at += block) {
        // Another start in the numbers for every block, so that its rows are other ones.
        std::rotate(values.begin(), values.begin() + 1021, values.end());
        out.copy_from_host(values.data(), std::min(block, out.bytes - at), at);
    }
    return out;
}

template <class F>
double median_us(cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end, F&& call) {
    std::vector<float> times;
    for (int i = 0; i < kWarmUp + kCalls; ++i) {
        CUDA_CHECK(cudaEventRecord(begin, stream));
        call();
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float milliseconds = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
        if (i >= kWarmUp) { times.push_back(milliseconds); }
    }
    std::ranges::nth_element(times, times.begin() + kCalls / 2);
    return 1e3 * static_cast<double>(times[kCalls / 2]);
}

} // namespace

int main() {
    try {
        const DeviceContext device(0);
        const cudaStream_t stream = device.stream;
        // Logits of a deviation near the model's, 2.9.
        const DeviceBuffer weight_storage = random_matrix(kRows, 0.0525F);
        const DeviceBuffer inputs         = random_matrix(kWidest, 1.0F);
        const DeviceBuffer outputs(static_cast<std::size_t>(kRows) * kWidest * 2);
        const Tensor weight(weight_storage.p, DType::BF16, {kInputs, kRows});
        const std::size_t bytes = ops::mxfp8_encoded_bytes(kRows, kInputs);
        const DeviceBuffer encoded(bytes);
        const auto started = std::chrono::steady_clock::now();
        const Weight copy  = ops::mxfp8_encode(weight, {.data = encoded.p, .bytes = bytes}, stream);
        std::printf("encoding the copy: %.1f ms\n", std::chrono::duration<double, std::milli>(
                                                        std::chrono::steady_clock::now() - started)
                                                        .count());

        // Every second token allowed.
        DeviceBuffer words(kRows / 8);
        words.fill(0x55);
        ops::SamplingConfig config;
        config.allowed_token_words = static_cast<const std::uint32_t*>(words.p);
        DeviceBuffer configs(sizeof(config));
        configs.copy_from_host(&config, sizeof(config));
        const auto* const masked = static_cast<const ops::SamplingConfig*>(configs.p);

        cudaEvent_t begin = nullptr;
        cudaEvent_t end   = nullptr;
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
        WorkspaceArena workspace(ops::rescore_logits_workspace_bytes(kRows, kWidest));
        std::printf("columns   BF16 us  MXFP8 us  rescore us  sum us  saved us  masked us\n");
        for (const std::int32_t columns : {1, 2, 4, 8, 12, 16, 24, 28, 32, 36, 40, 45, 48}) {
            const Tensor x(inputs.p, DType::BF16, {kInputs, columns});
            Tensor logits(outputs.p, DType::BF16, {kRows, columns});
            const double exact = median_us(
                stream, begin, end, [&] { ops::bf16_projection(x, weight, logits, stream); });
            const double eight =
                median_us(stream, begin, end, [&] { ops::linear(x, copy, logits, stream); });
            const double both = median_us(stream, begin, end, [&] {
                ops::linear(x, copy, logits, stream);
                ops::rescore_logits(x, weight, kRows, nullptr, 1, logits, workspace, stream);
            });
            const double all  = median_us(stream, begin, end, [&] {
                ops::linear(x, copy, logits, stream);
                ops::rescore_logits(x, weight, kRows, nullptr, 1, logits, workspace, stream);
                ops::rescore_logits(x, weight, kRows, masked, columns, logits, workspace, stream);
            });
            std::printf("%7d %9.1f %9.1f %11.1f %7.1f %9.1f %10.1f\n", columns, exact, eight,
                        both - eight, both, exact - both, all - both);
        }
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
