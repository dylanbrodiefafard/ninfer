#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer {

// Copies rows in stream order with a kernel, so the transfer never queues behind copy-engine work.
// Either side may be device memory or pinned host memory, which the device reaches through its
// mapped address; a kernel that writes host memory makes its writes visible to the host once the
// stream work completes. Buffers must cover the pitched row spans and remain valid until the
// stream completes. No source row may overlap a destination row; the pitched spans may
// interleave (for example, the same slot of every layer of a slot-major state pool, copied to
// another slot). Addresses, pitches and row_bytes must be four-byte aligned; each pitch must be at
// most INT32_MAX bytes, and rows must not exceed 65535. Empty copies enqueue no work. Invalid
// inputs throw std::invalid_argument.
// A nonempty transfer is one kernel node, whose parameters can change during CUDA Graph
// updates. Captured multidimensional memcpy nodes cannot change their workspace addresses.
void copy_device_rows_async(void* destination, std::size_t destination_pitch_bytes,
                            const void* source, std::size_t source_pitch_bytes,
                            std::size_t row_bytes, std::size_t rows, cudaStream_t stream);

} // namespace ninfer
