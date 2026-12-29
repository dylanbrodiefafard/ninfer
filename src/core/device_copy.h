#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <span>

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

// One row of a copy_device_row_list_async call.
struct DeviceRowCopy {
    void* destination  = nullptr;
    const void* source = nullptr;
};

// The most rows of one copy_device_row_list_async call.
inline constexpr std::size_t kMaxDeviceRowCopies = 32;

// Copies row_bytes from each row's source to its destination with one kernel, in stream order: for
// rows of equal length at addresses without a common pitch. The kernel takes the list by value, so
// `rows` need not outlive the call. Every address must be 16-byte aligned device memory, or pinned
// host memory as above, that stays valid until the stream completes; row_bytes must be a multiple
// of 16 and at most INT32_MAX. No destination row may overlap another row of the call. At most
// kMaxDeviceRowCopies rows; an empty copy enqueues no work. Invalid inputs throw
// std::invalid_argument.
void copy_device_row_list_async(std::span<const DeviceRowCopy> rows, std::size_t row_bytes,
                                cudaStream_t stream);

} // namespace ninfer
