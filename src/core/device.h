#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

// Per-thread device stack that DeviceContext sets with cudaLimitStackSize. The driver reserves
// this much local memory for every resident thread (about 0.25 MiB per byte on the RTX 5090's
// 170 SMs), so the limit is sized to the largest kernel stack frame rather than the 1024-byte
// default. A launch that needs more silently grows the reservation outside the Automatic KV
// capacity plan, so every compiled kernel must fit; ninfer_device_stack_limit_test enforces it.
inline constexpr std::size_t kDeviceStackBytesPerThread = 384;

struct DeviceContext {
    int device               = 0;
    cudaStream_t stream      = nullptr;
    cudaStream_t load_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    // Host callback exchanges run independently of compute and KV copies.
    cudaStream_t host_stream     = nullptr;
    cudaEvent_t copy_order_event = nullptr;
    // Interrupt wait for host-side stream completion. CUDA's default schedule
    // spins a CPU core; this event is created with cudaEventBlockingSync so
    // synchronize() sleeps instead of busy-waiting on GPU work.
    cudaEvent_t host_wait = nullptr;
    cudaDeviceProp props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    int sm() const noexcept;
    std::size_t total_vram() const noexcept;
    void synchronize() const;
    void synchronize_all() const;
    void order_copy_after_compute() const;

    // Replaces the compute stream with one a step above the default priority, so that its kernels
    // go before those of streams left at the default. Comes before anything has taken `stream`:
    // the old handle is destroyed.
    void raise_compute_priority();
};

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

} // namespace ninfer
