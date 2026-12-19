#pragma once

// RAII for the CUDA events and streams the Mistral 5 runtime orders its work with.

#include "core/device.h"

#include <cuda_runtime.h>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Owns one CUDA event created with `flags`; creation failures throw through CUDA_CHECK. The
// paged-Program EngineProgram constructs it the same way (engine_program_impl.h).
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

// Owns one non-blocking CUDA stream; creation failures throw through CUDA_CHECK. Destruction
// does not synchronize: the owner waits for the stream's work before releasing what it reads.
class CudaStream {
public:
    CudaStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }

    ~CudaStream() {
        if (stream_ != nullptr) { static_cast<void>(cudaStreamDestroy(stream_)); }
    }

    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
