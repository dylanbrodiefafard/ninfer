#pragma once

// A limit on which streaming multiprocessors (SMs) a stream's kernels may occupy, built on CUDA
// green contexts.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer {

/**
 * Two disjoint sets of the current device's SMs. Kernels of a stream made by create_stream run on
 * the stream's set alone; kernels of every other stream may run on all SMs, so they share the
 * partition's SMs and have the rest for themselves. Memory, events and code belong to the device
 * and are common to all streams.
 *
 * NVIDIA gives no guarantee that kernels on disjoint sets run at the same time, since other
 * resources (hardware queues) can still order them.
 *
 * It calls the driver's green-context API directly, whose functions driver 580 exports. Streams
 * must be destroyed before the partition.
 */
class SmPartition {
public:
    enum class Side : std::uint8_t { Limited, Rest };

    // Splits off at least `sms` SMs (the driver rounds up to its granularity, 8 SMs on compute
    // capability 12). Throws std::invalid_argument when nothing would remain, and
    // std::runtime_error with the driver's error name when the device refuses the split, or cannot
    // order streams on it and streams of the primary context by events.
    explicit SmPartition(std::uint32_t sms);
    ~SmPartition();
    SmPartition(const SmPartition&)            = delete;
    SmPartition& operator=(const SmPartition&) = delete;

    // SMs of a side, as the driver reports them.
    [[nodiscard]] std::uint32_t sms(Side side) const noexcept;

    // A non-blocking stream on `side`'s SMs with a priority of cudaDeviceGetStreamPriorityRange.
    // The caller destroys it with cudaStreamDestroy.
    [[nodiscard]] cudaStream_t create_stream(Side side, int priority) const;

private:
    struct Context {
        void* handle      = nullptr; // CUgreenCtx
        std::uint32_t sms = 0;
    };

    void destroy() noexcept;

    Context limited_;
    Context rest_;
};

} // namespace ninfer
