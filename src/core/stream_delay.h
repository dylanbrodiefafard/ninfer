#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer {

// Qualification only: holds `stream` for at least `microseconds` (1 to 1,000,000) with one thread
// that polls the device's global timer, so the work queued behind it starts that much later. Used
// to widen the window in which a missing cross-stream dependency would let another stream overwrite
// memory this stream has yet to read. std::invalid_argument for a duration outside that range;
// launch failures throw like CUDA_CHECK.
void delay_stream(cudaStream_t stream, std::uint32_t microseconds);

} // namespace ninfer
