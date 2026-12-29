#pragma once

// Owning handles for the CUDA events and streams a runtime orders its work with.

#include "core/device.h"
#include "core/sm_partition.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace ninfer {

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
// documented guarantee), so a large grid delays every kernel queued behind it. Raised is one step
// above Lowest. Lowest is the default priority of every other stream.
enum class StreamPriority : std::uint8_t { Lowest, Raised, Highest };

// The SMs a stream's kernels may occupy: all of them, or one side of a partition, which must
// outlive the stream.
struct StreamSms {
    const SmPartition* partition = nullptr;
    SmPartition::Side side       = SmPartition::Side::Limited;
};

// Owns one non-blocking CUDA stream; creation failures throw through CUDA_CHECK. Destruction
// synchronizes the stream first, so no enqueued work outlives its owner's buffers.
class CudaStream {
public:
    explicit CudaStream(StreamPriority priority = StreamPriority::Lowest, StreamSms sms = {}) {
        // A lower number is a higher priority.
        int lowest  = 0;
        int highest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
        const int raised = std::max(lowest - 1, highest);
        const int number = priority == StreamPriority::Highest  ? highest
                           : priority == StreamPriority::Raised ? raised
                                                                : lowest;
        if (sms.partition != nullptr) {
            stream_ = sms.partition->create_stream(sms.side, number);
            return;
        }
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, number));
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

} // namespace ninfer
