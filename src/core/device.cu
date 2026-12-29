#include "core/device.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_stream(cudaStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("cudaStreamDestroy", cudaStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(event));
        event = nullptr;
    }
}

} // namespace

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    std::abort();
}

DeviceContext::DeviceContext(int device_id) : device(device_id) {
    int count       = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id < 0 || device_id >= count) { throw std::runtime_error("invalid CUDA device id"); }

    // Must run before the context is created. Default Auto/Spin makes every
    // cudaStreamSynchronize / cudaEventSynchronize busy-wait a host core for
    // the entire GPU kernel, which is the 100% CPU seen during requests.
    // Third arg MUST be cudaInitDeviceFlagsAreValid: without that bit the
    // scheduling flag above is silently ignored and the device stays Auto/Spin.
    err = cudaInitDevice(device_id, cudaDeviceScheduleBlockingSync, cudaInitDeviceFlagsAreValid);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaInitDevice failed", err));
    }

    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice failed", err));
    }

    // Shrink the driver's local-memory reservation before any allocation so capacity planning
    // sees the freed memory. The value covers every compiled kernel, so no launch grows it.
    err = cudaDeviceSetLimit(cudaLimitStackSize, kDeviceStackBytesPerThread);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaDeviceSetLimit(stack) failed", err));
    }

    err = cudaGetDeviceProperties(&props, device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceProperties failed", err));
    }

    cudaStream_t compute = nullptr;
    cudaStream_t load    = nullptr;
    cudaStream_t copy    = nullptr;
    cudaEvent_t wait     = nullptr;
    err                  = cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(stream) failed", err));
    }

    err = cudaStreamCreateWithFlags(&load, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(load_stream) failed", err));
    }

    err = cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_stream(load);
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(copy_stream) failed", err));
    }

    cudaEvent_t order_event = nullptr;
    err                     = cudaEventCreateWithFlags(&order_event, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        destroy_stream(copy);
        destroy_stream(load);
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaEventCreateWithFlags(copy_order_event) failed", err));
    }

    err = cudaEventCreateWithFlags(&wait, cudaEventDisableTiming | cudaEventBlockingSync);
    if (err != cudaSuccess) {
        destroy_event(order_event);
        destroy_stream(copy);
        destroy_stream(load);
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaEventCreateWithFlags(host_wait) failed", err));
    }

    cudaStream_t host = nullptr;
    err               = cudaStreamCreateWithFlags(&host, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_event(wait);
        destroy_event(order_event);
        destroy_stream(copy);
        destroy_stream(load);
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(host_stream) failed", err));
    }

    host_stream      = host;
    stream           = compute;
    load_stream      = load;
    copy_stream      = copy;
    copy_order_event = order_event;
    host_wait        = wait;
}

DeviceContext::~DeviceContext() {
    if (stream != nullptr || load_stream != nullptr || copy_stream != nullptr ||
        host_stream != nullptr || copy_order_event != nullptr || host_wait != nullptr) {
        log_cuda_error("cudaSetDevice", cudaSetDevice(device));
    }
    if (host_stream != nullptr) {
        log_cuda_error("cudaStreamSynchronize(host_stream)", cudaStreamSynchronize(host_stream));
    }
    destroy_stream(host_stream);
    destroy_event(host_wait);
    destroy_event(copy_order_event);
    destroy_stream(copy_stream);
    destroy_stream(load_stream);
    destroy_stream(stream);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device(other.device), stream(other.stream), load_stream(other.load_stream),
      copy_stream(other.copy_stream), host_stream(other.host_stream),
      copy_order_event(other.copy_order_event), host_wait(other.host_wait), props(other.props) {
    other.stream           = nullptr;
    other.load_stream      = nullptr;
    other.copy_stream      = nullptr;
    other.host_stream      = nullptr;
    other.copy_order_event = nullptr;
    other.host_wait        = nullptr;
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream != nullptr || load_stream != nullptr || copy_stream != nullptr ||
        host_stream != nullptr || copy_order_event != nullptr || host_wait != nullptr) {
        log_cuda_error("cudaSetDevice", cudaSetDevice(device));
    }
    if (host_stream != nullptr) {
        log_cuda_error("cudaStreamSynchronize(host_stream)", cudaStreamSynchronize(host_stream));
    }
    destroy_stream(host_stream);
    destroy_event(host_wait);
    destroy_event(copy_order_event);
    destroy_stream(copy_stream);
    destroy_stream(load_stream);
    destroy_stream(stream);

    device           = other.device;
    props            = other.props;
    stream           = other.stream;
    load_stream      = other.load_stream;
    copy_stream      = other.copy_stream;
    host_stream      = other.host_stream;
    copy_order_event = other.copy_order_event;
    host_wait        = other.host_wait;

    other.stream           = nullptr;
    other.load_stream      = nullptr;
    other.copy_stream      = nullptr;
    other.host_stream      = nullptr;
    other.copy_order_event = nullptr;
    other.host_wait        = nullptr;
    return *this;
}

void DeviceContext::raise_compute_priority() {
    // A lower number is a higher priority.
    int lowest  = 0;
    int highest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
    cudaStream_t raised = nullptr;
    CUDA_CHECK(cudaStreamCreateWithPriority(&raised, cudaStreamNonBlocking,
                                            lowest > highest ? lowest - 1 : highest));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    destroy_stream(stream);
    stream = raised;
}

void DeviceContext::bind_to_current_thread() const {
    const cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_cuda_error("cudaSetDevice", cudaSetDevice(device));
}

int DeviceContext::sm() const noexcept { return props.major * 10 + props.minor; }

std::size_t DeviceContext::total_vram() const noexcept { return props.totalGlobalMem; }

void DeviceContext::synchronize() const {
    CUDA_CHECK(cudaEventRecord(host_wait, stream));
    CUDA_CHECK(cudaEventSynchronize(host_wait));
}

void DeviceContext::synchronize_all() const {
    CUDA_CHECK(cudaEventRecord(host_wait, stream));
    CUDA_CHECK(cudaEventSynchronize(host_wait));
    CUDA_CHECK(cudaEventRecord(host_wait, host_stream));
    CUDA_CHECK(cudaEventSynchronize(host_wait));
    CUDA_CHECK(cudaEventRecord(host_wait, copy_stream));
    CUDA_CHECK(cudaEventSynchronize(host_wait));
}

void DeviceContext::order_copy_after_compute() const {
    CUDA_CHECK(cudaEventRecord(copy_order_event, stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream, copy_order_event, 0));
}

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : stream_(ctx.stream) {
    cudaError_t err = cudaSetDevice(ctx.device);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice(timer) failed", err));
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    err               = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreate(start) failed", err));
    }

    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        destroy_event(start);
        throw std::runtime_error(cuda_error_message("cudaEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

CudaEventTimer::~CudaEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void CudaEventTimer::start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

void CudaEventTimer::record_stop() { CUDA_CHECK(cudaEventRecord(stop_, stream_)); }

float CudaEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(cudaEventSynchronize(stop_));
    return elapsed_ms();
}

} // namespace ninfer
