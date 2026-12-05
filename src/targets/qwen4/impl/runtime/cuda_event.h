#pragma once

#include "targets/qwen4/impl/leaf_namespace.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Owns one CUDA event created with `flags`; creation failures throw through CUDA_CHECK.
class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags) { CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags)); }

    ~CudaEvent() {
        if (event_ != nullptr) { static_cast<void>(cudaEventDestroy(event_)); }
    }

    CudaEvent(const CudaEvent&)            = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

// Scheduling priority of a CudaStream's kernels. While CTAs of several streams are pending, the
// device dispatches the higher-priority stream's first as SM resources free up. Among equal
// priorities, NVIDIA GPUs in practice dispatch an earlier grid's CTAs before a later grid's (not a
// documented guarantee), so a large grid delays every kernel queued behind it. Lowest is the
// default priority of every other stream.
enum class StreamPriority : std::uint8_t { Lowest, Highest };

// Owns one non-blocking CUDA stream; creation failures throw through CUDA_CHECK. Destruction
// synchronizes the stream first, so no enqueued work outlives its owner's buffers.
class CudaStream {
public:
    explicit CudaStream(StreamPriority priority = StreamPriority::Lowest) {
        int lowest  = 0;
        int highest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
        CUDA_CHECK(
            cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking,
                                         priority == StreamPriority::Highest ? highest : lowest));
    }

    ~CudaStream() {
        if (stream_ != nullptr) {
            static_cast<void>(cudaStreamSynchronize(stream_));
            static_cast<void>(cudaStreamDestroy(stream_));
        }
    }

    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
