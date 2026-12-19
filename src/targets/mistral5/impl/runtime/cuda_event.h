#pragma once

// RAII for the CUDA events the Mistral 5 runtime orders its streams with.

#include "core/device.h"

#include <cuda_runtime.h>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Owns one CUDA event created without timing; creation failures throw through CUDA_CHECK.
class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming)); }

    ~CudaEvent() {
        if (event_ != nullptr) { static_cast<void>(cudaEventDestroy(event_)); }
    }

    CudaEvent(const CudaEvent&)            = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
