#include "targets/deepseek_v4_1_flash/impl/runtime/mask_exchange.h"

#include "core/device.h"
#include "core/nvtx.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {

MaskExchange::MaskExchange(std::size_t capacity, std::size_t words, cudaStream_t host)
    : capacity_(capacity), words_(words), host_(host),
      device_(capacity * words * sizeof(std::uint32_t)),
      staging_(capacity * words * sizeof(std::uint32_t)), masked_(capacity, 0), errors_(capacity) {
    if (capacity == 0 || words == 0 || host == nullptr) {
        throw std::invalid_argument("mask exchange needs rows, words and a host stream");
    }
    // The NVTX name is registered here, so the host node's range does no first-use
    // registration. The owner drains every round before the exchange is destroyed.
    static_cast<void>(nvtx::registered_message(nvtx::Name::TokenGrammarMasks));
}

void MaskExchange::bind(std::span<const std::uint8_t> masked, Fill fill) {
    if (masked.empty() || masked.size() > capacity_ || !fill) {
        throw std::invalid_argument("mask exchange binding needs 1..capacity rows and a fill");
    }
    std::fill(masked_.begin(), masked_.end(), std::uint8_t{0});
    std::transform(masked.begin(), masked.end(), masked_.begin(),
                   [](std::uint8_t flag) { return static_cast<std::uint8_t>(flag != 0 ? 1 : 0); });
    fill_ = std::move(fill);
    std::fill(errors_.begin(), errors_.end(), nullptr);
}

cudaEvent_t MaskExchange::enqueue(cudaStream_t compute, std::size_t rows) {
    if (rows == 0 || rows > capacity_) {
        throw std::invalid_argument("mask exchange round has 1..capacity rows");
    }
    CUDA_CHECK(cudaEventRecord(forked_.get(), compute));
    CUDA_CHECK(cudaStreamWaitEvent(host_, forked_.get(), 0));
    CUDA_CHECK(cudaLaunchHostFunc(host_, &MaskExchange::run, this));
    // Rows without a mask are copied but never read: their sampling configurations carry no
    // bitset.
    CUDA_CHECK(cudaMemcpyAsync(device_.p, staging_.data(), rows * words_ * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice, host_));
    CUDA_CHECK(cudaEventRecord(ready_.get(), host_));
    return ready_.get();
}

const std::uint32_t* MaskExchange::device_row(std::size_t row) const noexcept {
    return static_cast<const std::uint32_t*>(device_.p) + row * words_;
}

void MaskExchange::drain(cudaStream_t compute) noexcept {
    static_cast<void>(cudaStreamSynchronize(compute));
    static_cast<void>(cudaStreamSynchronize(host_));
}

void CUDART_CB MaskExchange::run(void* self) noexcept { static_cast<MaskExchange*>(self)->fill(); }

void MaskExchange::fill() noexcept {
    const auto rows = static_cast<std::size_t>(std::count(masked_.begin(), masked_.end(), 1));
    const nvtx::ScopedRange range(nvtx::Name::TokenGrammarMasks, nvtx::Category::Control, rows);
    auto* staging = static_cast<std::uint32_t*>(staging_.data());
    for (std::size_t row = 0; row < capacity_; ++row) {
        if (masked_[row] == 0) { continue; }
        const std::span<std::uint32_t> words(staging + row * words_, words_);
        try {
            fill_(row, words);
        } catch (...) {
            // A host node cannot abort the graph: the row samples unrestricted and fails after
            // the round instead of publishing.
            errors_[row] = std::current_exception();
            std::fill(words.begin(), words.end(), ~std::uint32_t{0});
        }
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
