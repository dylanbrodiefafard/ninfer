// The exact step of the mistral5-nano output head, [262144, 3072], per number of columns:
// rescore_logits with the BF16 matrix in device-mapped pinned host memory, without and with a
// token mask, against bf16_projection from device memory, which it replaces together with the NVFP4
// linear (ninfer_linear_bench --qtype NVFP4 --n 262144 --k 3072). Device time by events, median
// over the calls. Random weights, inputs and logits; every call selects other rows than the one
// before, because the replaced logits are new random values.

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/rescore_logits.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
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
        cudaStream_t stream               = device.stream;
        const DeviceBuffer weight_storage = random_matrix(kRows, 0.0525F);
        PinnedHostBuffer host_weight(weight_storage.bytes);
        CUDA_CHECK(cudaMemcpy(host_weight.data(), weight_storage.p, weight_storage.bytes,
                              cudaMemcpyDeviceToHost));
        const DeviceBuffer inputs = random_matrix(kWidest, 1.0F);
        const DeviceBuffer outputs(static_cast<std::size_t>(kRows) * kWidest * 2);
        const Tensor weight(weight_storage.p, DType::BF16, {kInputs, kRows});
        const Tensor mapped(host_weight.data(), DType::BF16, {kInputs, kRows});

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
        std::printf("columns   BF16 us  rescore us  masked us\n");
        for (const std::int32_t columns : {1, 2, 4, 8, 12, 16, 20, 24, 32}) {
            const Tensor x(inputs.p, DType::BF16, {kInputs, columns});
            Tensor logits(outputs.p, DType::BF16, {kRows, columns});
            const double exact = median_us(
                stream, begin, end, [&] { ops::bf16_projection(x, weight, logits, stream); });
            const double rescored = median_us(stream, begin, end, [&] {
                ops::rescore_logits(x, mapped, kRows, nullptr, 1, logits, workspace, stream);
            });
            const double allowed  = median_us(stream, begin, end, [&] {
                ops::rescore_logits(x, mapped, kRows, masked, columns, logits, workspace, stream);
            });
            std::printf("%7d %9.1f %11.1f %10.1f\n", columns, exact, rescored, allowed);
        }
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
